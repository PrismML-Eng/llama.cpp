#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-fastdiv.cuh"
#include "common-math.cuh"
#include "norm.cuh"
#include "fwht.cuh"
#include "convert.cuh"
#include <cstdint>

// The float4 path reorders the row reduction, so outputs are not bit-identical to the scalar path.
// GGML_CUDA_RMS_NORM_VECTOR=0 restores the scalar reduction order.
static bool rms_norm_vector_enabled() {
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_RMS_NORM_VECTOR");
        return !env || std::atoi(env) != 0;
    }();
    return enabled;
}

// Sum of squares of one float4 and the row scale in a fixed rounding order (no fast-math contraction choice), so
// kernels that fuse rms_norm can reproduce the float4 path bit for bit.
static __device__ __forceinline__ float rms_norm_sumsq4(const float4 v) {
    return __fmaf_rn(v.w, v.w, __fmaf_rn(v.z, v.z, __fmaf_rn(v.y, v.y, __fmul_rn(v.x, v.x))));
}

static __device__ __forceinline__ float rms_norm_row_scale(const float sum, const int ncols, const float eps) {
    return rsqrtf(__fadd_rn(__fdiv_rn(sum, (float) ncols), eps));
}

template <int block_size, bool do_multiply = false, bool do_add = false>
static __global__ void norm_f32(const float * x,
                                float *       dst,
                                const int     ncols,
                                const int     nchannels,
                                const int     nsamples,
                                const int64_t stride_row,
                                const int64_t stride_channel,
                                const int64_t stride_sample,
                                const float   eps,
                                const float * mul,
                                const float * add) {
    const int nrows = gridDim.x;
    const int row   = blockIdx.x;
    const int tid   = threadIdx.x;

    extern __shared__ float2 s_sum2[];

    ggml_cuda_pdl_sync();

    // grid.y and grid.z are clamped to the CUDA limit, iterate over the excess channels/samples
    for (int sample = blockIdx.z; sample < nsamples; sample += gridDim.z) {
        for (int channel = blockIdx.y; channel < nchannels; channel += gridDim.y) {
            const float * xc   = x   + sample*stride_sample + channel*stride_channel + row*stride_row;
            float       * dstc = dst + ((sample*nchannels + channel)*nrows + row)*ncols;

            float2 mean_var = make_float2(0.0f, 0.0f);

            for (int col = tid; col < ncols; col += block_size) {
                const float xi = xc[col];
                mean_var.x += xi;
                mean_var.y += xi * xi;
            }

            // sum up partial sums
            mean_var = block_reduce<block_reduce_method::SUM, block_size>(mean_var, s_sum2);

            const float mean = mean_var.x / ncols;
            const float var = mean_var.y / ncols - mean * mean;
            const float inv_std = rsqrtf(var + eps);

            for (int col = tid; col < ncols; col += block_size) {
                float v = (xc[col] - mean) * inv_std;
                if constexpr (do_multiply) {
                    v *= mul[col];
                }
                if constexpr (do_add) {
                    v += add[col];
                }
                dstc[col] = v;
            }

            if constexpr (block_size > WARP_SIZE) {
                // sync is needed as we reuse s_sum2 across block_reduce invocations, see #26385
                __syncthreads();
            }
        }
    }
}

template <int block_size>
static __global__ void group_norm_f32(const float * x, float * dst, const int group_size, const int ne_elements, const float eps) {
    // blockIdx.x: num_groups idx
    // threadIdx.x: block_size idx
    const int start =     blockIdx.x*group_size + threadIdx.x;
    const int end   = min(blockIdx.x*group_size + group_size,  ne_elements);

    float tmp = 0.0f; // partial sum for thread in warp

    ggml_cuda_pdl_sync();
    for (int j = start; j < end; j += block_size) {
        tmp += x[j];
    }

    extern __shared__ float s_sum[];
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

    const float mean = tmp / group_size;
    tmp = 0.0f;

    for (int j = start; j < end; j += block_size) {
        const float xi = x[j] - mean;
        dst[j] = xi;
        tmp += xi * xi;
    }

    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum + 32);

    const float variance = tmp / group_size;
    const float scale = rsqrtf(variance + eps);
    for (int j = start; j < end; j += block_size) {
        dst[j] *= scale;
    }
}

// 4 consecutive values of x as float4, x + 4*i is aligned to 4 values
template <typename T>
static __device__ __forceinline__ float4 rms_norm_load4(const T * x, const int i) {
    if constexpr (std::is_same_v<T, nv_bfloat16>) {
        __align__(8) nv_bfloat162 v[2];
        ggml_cuda_memcpy_1<sizeof(v)>(v, x + 4*i);
        const float2 lo = ggml_cuda_cast<float2>(v[0]);
        const float2 hi = ggml_cuda_cast<float2>(v[1]);
        return make_float4(lo.x, lo.y, hi.x, hi.y);
    } else {
        return ((const float4 *) x)[i];
    }
}

template <typename T>
static __device__ __forceinline__ void rms_norm_store4(T * dst, const int i, const float4 r) {
    if constexpr (std::is_same_v<T, nv_bfloat16>) {
        const __align__(8) nv_bfloat16 v[4] = {
            ggml_cuda_cast<nv_bfloat16>(r.x), ggml_cuda_cast<nv_bfloat16>(r.y), ggml_cuda_cast<nv_bfloat16>(r.z), ggml_cuda_cast<nv_bfloat16>(r.w) };
        ggml_cuda_memcpy_1<sizeof(v)>(dst + 4*i, v);
    } else {
        ((float4 *) dst)[i] = r;
    }
}

// converted copy of dst, see [TAG_CONVERT_SCRATCH]; strides in blocks
template <typename T_convert>
struct rms_norm_convert_dst {
    T_convert * data           = nullptr;
    int64_t     stride_row     = 0;
    int64_t     stride_channel = 0;
    int64_t     stride_sample  = 0;
};

// x and dst are float or nv_bfloat16, mul is float, add is float or the type of x
// T_convert block_q8_1: also write dst as q8_1 rows in the MMVQ src1 layout, same bits as quantize_q8_1
template <typename T, int block_size, int vpt, bool do_vec, bool do_multiply = false, bool do_add = false, bool do_scale = false, typename T_add = float, typename T_convert = void>
static __global__ void rms_norm_f32(const T *     x,
                                    T *           dst,
                                    const int     ncols,
                                    const int     nchannels,
                                    const int     nsamples,
                                    const int64_t stride_row,
                                    const int64_t stride_channel,
                                    const int64_t stride_sample,
                                    const float   eps,
                                    const float * mul                  = nullptr,
                                    const int64_t mul_stride_row       = 0,
                                    const int64_t mul_stride_channel   = 0,
                                    const int64_t mul_stride_sample    = 0,
                                    const uint3   mul_ncols_packed     = make_uint3(0, 0, 0),
                                    const uint3   mul_nrows_packed     = make_uint3(0, 0, 0),
                                    const uint3   mul_nchannels_packed = make_uint3(0, 0, 0),
                                    const uint3   mul_nsamples_packed  = make_uint3(0, 0, 0),
                                    const T_add * add                  = nullptr,
                                    const int64_t add_stride_row       = 0,
                                    const int64_t add_stride_channel   = 0,
                                    const int64_t add_stride_sample    = 0,
                                    const uint3   add_ncols_packed     = make_uint3(0, 0, 0),
                                    const uint3   add_nrows_packed     = make_uint3(0, 0, 0),
                                    const uint3   add_nchannels_packed = make_uint3(0, 0, 0),
                                    const uint3   add_nsamples_packed  = make_uint3(0, 0, 0),
                                    const float   scale_out            = 1.0f,
                                    const rms_norm_convert_dst<T_convert> convert = {}) {
    constexpr bool do_convert = !std::is_void_v<T_convert>;
    ggml_cuda_pdl_lc();
    const int nrows = gridDim.x;
    const int row   = blockIdx.x;
    const int tid   = threadIdx.x;

    static_assert(!do_add || do_multiply, "fusing add is not supported without multiplying");
    static_assert(!do_scale || !do_multiply, "fusing scale is not supported with multiplying");
    static_assert(!do_convert || std::is_same_v<T_convert, block_q8_1>, "only q8_1 conversion is supported");
    static_assert(!do_convert || (do_vec && block_size % 8 == 0), "q8_1 output needs the vec path, 8 lanes per block");

    extern __shared__ float s_sum[];

    ggml_cuda_pdl_sync();

    // grid.y and grid.z are clamped to the CUDA limit, iterate over the excess channels/samples
    for (int sample = blockIdx.z; sample < nsamples; sample += gridDim.z) {
        for (int channel = blockIdx.y; channel < nchannels; channel += gridDim.y) {
            const T * xc   = x   + sample*stride_sample + channel*stride_channel + row*stride_row;
            T       * dstc = dst + ((sample*nchannels + channel)*nrows + row)*ncols;

            [[maybe_unused]] const float * mulc = nullptr;
            if constexpr (do_multiply) {
                const uint32_t mul_row     = fastmodulo(row, mul_nrows_packed);
                const uint32_t mul_channel = fastmodulo(channel, mul_nchannels_packed);
                const uint32_t mul_sample  = fastmodulo(sample, mul_nsamples_packed);
                mulc = mul + mul_sample * mul_stride_sample + mul_channel * mul_stride_channel + mul_row * mul_stride_row;
            }

            [[maybe_unused]] const T_add * addc = nullptr;
            if constexpr (do_add) {
                const int add_row     = fastmodulo(row, add_nrows_packed);
                const int add_channel = fastmodulo(channel, add_nchannels_packed);
                const int add_sample  = fastmodulo(sample, add_nsamples_packed);
                addc = add + add_sample * add_stride_sample + add_channel * add_stride_channel + add_row * add_stride_row;
            }

            if constexpr (do_vec) {
                const int      ncols4 = ncols / 4;
                const float4 * mul4   = (const float4 *) mulc;

                float4 xs[vpt];
                float  tmp = 0.0f;

#pragma unroll
                for (int k = 0; k < vpt; k++) {
                    const int i = tid + k*block_size;
                    if (i < ncols4) {
                        xs[k] = rms_norm_load4(xc, i);
                        tmp = __fadd_rn(tmp, rms_norm_sumsq4(xs[k]));
                    }
                }
                tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
                const float scale = rms_norm_row_scale(tmp, ncols, eps);

#pragma unroll
                for (int k = 0; k < vpt; k++) {
                    const int i = tid + k*block_size;
                    if (i < ncols4) {
                        float4 r = make_float4(__fmul_rn(scale, xs[k].x), __fmul_rn(scale, xs[k].y),
                                               __fmul_rn(scale, xs[k].z), __fmul_rn(scale, xs[k].w));
                        if constexpr (do_multiply && do_add) {
                            const float4 m = mul4[i];
                            const float4 a = rms_norm_load4(addc, i);
                            r.x = __fmaf_rn(r.x, m.x, a.x);
                            r.y = __fmaf_rn(r.y, m.y, a.y);
                            r.z = __fmaf_rn(r.z, m.z, a.z);
                            r.w = __fmaf_rn(r.w, m.w, a.w);
                        } else if constexpr (do_multiply) {
                            const float4 m = mul4[i];
                            r.x = __fmul_rn(r.x, m.x);
                            r.y = __fmul_rn(r.y, m.y);
                            r.z = __fmul_rn(r.z, m.z);
                            r.w = __fmul_rn(r.w, m.w);
                        }
                        if constexpr (do_scale) {
                            r.x *= scale_out;
                            r.y *= scale_out;
                            r.z *= scale_out;
                            r.w *= scale_out;
                        }
                        rms_norm_store4(dstc, i, r);
                        if constexpr (do_convert) {
                            xs[k] = r;
                        }
                    }
                }

                if constexpr (do_convert) {
                    block_q8_1 * q8c = convert.data + sample*convert.stride_sample + channel*convert.stride_channel + row*convert.stride_row;

                    // one q8_1 block = 8 float4 on 8 consecutive lanes; ncols4 % 8 == 0, so a group agrees on i < ncols4
#pragma unroll
                    for (int k = 0; k < vpt; k++) {
                        const int  i     = tid + k*block_size;
                        const bool valid = i < ncols4;

                        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        if (valid) {
                            // quantize the value after the cast to T
                            v = make_float4(ggml_cuda_cast<float>(ggml_cuda_cast<T>(xs[k].x)), ggml_cuda_cast<float>(ggml_cuda_cast<T>(xs[k].y)),
                                            ggml_cuda_cast<float>(ggml_cuda_cast<T>(xs[k].z)), ggml_cuda_cast<float>(ggml_cuda_cast<T>(xs[k].w)));
                        }

                        float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
                        amax = warp_reduce_max<8>(amax);

                        const float d = amax / 127.0f;
                        const int8_t q0 = amax == 0.0f ? 0 : roundf(v.x / d);
                        const int8_t q1 = amax == 0.0f ? 0 : roundf(v.y / d);
                        const int8_t q2 = amax == 0.0f ? 0 : roundf(v.z / d);
                        const int8_t q3 = amax == 0.0f ? 0 : roundf(v.w / d);

                        const int sum = warp_reduce_sum<8>((int) q0 + q1 + q2 + q3);

                        if (valid) {
                            block_q8_1 * b = q8c + i/8;
                            char4 qv;
                            qv.x = q0; qv.y = q1; qv.z = q2; qv.w = q3;
                            ((char4 *) b->qs)[i % 8] = qv;
                            if (i % 8 == 0) {
                                b->ds = make_half2(d, d * sum);
                            }
                        }
                    }

                    // zero padding blocks, as quantize_q8_1 writes them
                    for (int ib = ncols/QK8_1 + tid; ib < GGML_PAD(ncols, MATRIX_ROW_PADDING)/QK8_1; ib += block_size) {
                        block_q8_1 * b = q8c + ib;
#pragma unroll
                        for (int j = 0; j < QK8_1/4; ++j) {
                            ((int *) b->qs)[j] = 0;
                        }
                        b->ds = make_half2(0.0f, 0.0f);
                    }
                }
            } else {
                float tmp = 0.0f; // partial sum for thread in warp

                for (int col = tid; col < ncols; col += block_size) {
                    const float xi = ggml_cuda_cast<float>(xc[col]);
                    tmp += xi * xi;
                }

                // sum up partial sums
                tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

                const float mean = tmp / ncols;
                const float scale = rsqrtf(mean + eps);

                for (int col = tid; col < ncols; col += block_size) {
                    const float xi = ggml_cuda_cast<float>(xc[col]);
                    if constexpr (do_multiply && do_add) {
                        const int mul_col = fastmodulo(col, mul_ncols_packed);
                        const int add_col = fastmodulo(col, add_ncols_packed);
                        dstc[col]         = ggml_cuda_cast<T>(scale * xi * mulc[mul_col] + ggml_cuda_cast<float>(addc[add_col]));
                    } else if constexpr (do_multiply) {
                        const int mul_col = fastmodulo(col, mul_ncols_packed);
                        dstc[col]         = ggml_cuda_cast<T>(scale * xi * mulc[mul_col]);
                    } else if constexpr (do_scale) {
                        dstc[col] = ggml_cuda_cast<T>(scale_out * (scale * xi));
                    } else {
                        dstc[col] = ggml_cuda_cast<T>(scale * xi);
                    }
                }
            }

            if constexpr (block_size > WARP_SIZE) {
                // sync is needed as we reuse s_sum across block_reduce invocations, see #26385
                __syncthreads();
            }
        }
    }
}

// GGML_CUDA_ARN_PRE: add_rms_norm_f32 with every load of the row issued before the first store (at most MAXI columns
// per thread). The column order of the sum of squares, the reduction and the output expression are the same, so the
// results are bit-identical; the loop of the original kernel waits for each load because the store may alias it.
template <int block_size, int MAXI>
static __global__ void add_rms_norm_pre_f32(
        const float * a, const float * b, const float * weight, float * sum, float * dst,
        const int ncols, const float eps) {
    const int64_t row = (int64_t) blockIdx.z*gridDim.y*gridDim.x +
                        (int64_t) blockIdx.y*gridDim.x + blockIdx.x;
    const int tid = threadIdx.x;
    a   += row*ncols;
    b   += row*ncols;
    sum += row*ncols;
    dst += row*ncols;

    float xa[MAXI], xb[MAXI], w[MAXI];
#pragma unroll
    for (int i = 0; i < MAXI; ++i) {
        const int col = tid + i*block_size;
        if (col < ncols) {
            xa[i] = a[col];
            xb[i] = b[col];
            w[i]  = weight[col];
        }
    }
    float tmp = 0.0f;
    float xs[MAXI];
#pragma unroll
    for (int i = 0; i < MAXI; ++i) {
        const int col = tid + i*block_size;
        if (col < ncols) {
            const float xi = __fadd_rn(xa[i], xb[i]);
            xs[i] = xi;
            sum[col] = xi;
            tmp += xi*xi;
        }
    }

    extern __shared__ float s_sum[];
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
    const float scale = rsqrtf(tmp/ncols + eps);

#pragma unroll
    for (int i = 0; i < MAXI; ++i) {
        const int col = tid + i*block_size;
        if (col < ncols) {
            dst[col] = scale*xs[i]*w[i];
        }
    }
}

template <int block_size>
static __global__ void add_rms_norm_f32(
        const float * a, const float * b, const float * weight, float * sum, float * dst,
        const int ncols, const float eps) {
    const int64_t row = (int64_t) blockIdx.z*gridDim.y*gridDim.x +
                        (int64_t) blockIdx.y*gridDim.x + blockIdx.x;
    const int tid = threadIdx.x;
    a   += row*ncols;
    b   += row*ncols;
    sum += row*ncols;
    dst += row*ncols;

    float tmp = 0.0f;
    for (int col = tid; col < ncols; col += block_size) {
        const float xi = __fadd_rn(a[col], b[col]);
        sum[col] = xi;
        tmp += xi*xi;
    }

    extern __shared__ float s_sum[];
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
    const float scale = rsqrtf(tmp/ncols + eps);

    for (int col = tid; col < ncols; col += block_size) {
        dst[col] = scale*sum[col]*weight[col];
    }
}

template <int block_size>
static __global__ void add_rms_norm_scale_f32(
        const float * a, const float * b, float * sum, float * row_scale,
        const int ncols, const float eps) {
    const int64_t row = (int64_t) blockIdx.z*gridDim.y*gridDim.x +
                        (int64_t) blockIdx.y*gridDim.x + blockIdx.x;
    const int tid = threadIdx.x;
    a   += row*ncols;
    b   += row*ncols;
    sum += row*ncols;

    float tmp = 0.0f;
    for (int col = tid; col < ncols; col += block_size) {
        const float xi = __fadd_rn(a[col], b[col]);
        sum[col] = xi;
        tmp += xi*xi;
    }

    extern __shared__ float s_sum[];
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
    if (tid == 0) {
        row_scale[row] = rsqrtf(tmp/ncols + eps);
    }
}

template <int block_size>
static __global__ void rms_norm_back_f32(
        const float * grad, const float * xf, float * dst, const int ncols, const float eps) {
    const int row = blockIdx.x*blockDim.y + threadIdx.y;
    const int tid = threadIdx.x;

    grad += int64_t(row)*ncols;
    xf   += int64_t(row)*ncols;
    dst  += int64_t(row)*ncols;

    float sum_xx = 0.0f; // sum for squares of x, equivalent to forward pass
    float sum_xg = 0.0f; // sum for x * gradient, needed because RMS norm mixes inputs

    ggml_cuda_pdl_sync();
    for (int col = tid; col < ncols; col += block_size) {
        const float xfi = xf[col];
        sum_xx += xfi * xfi;
        sum_xg += xfi * grad[col];
    }

    // sum up partial sums
    sum_xx = warp_reduce_sum<WARP_SIZE, (block_size > WARP_SIZE)>(sum_xx);
    sum_xg = warp_reduce_sum<WARP_SIZE, (block_size > WARP_SIZE)>(sum_xg);
    if constexpr (block_size > WARP_SIZE) {
        static_assert(block_size == 1024, "unexpected block_size");
        __shared__ float s_sum_xx[32];
        __shared__ float s_sum_xg[32];
        const int warp_id = threadIdx.x / WARP_SIZE;
        const int lane_id = threadIdx.x % WARP_SIZE;
        if (lane_id == 0) {
            s_sum_xx[warp_id] = sum_xx;
            s_sum_xg[warp_id] = sum_xg;
        }
        __syncthreads();

        sum_xx = s_sum_xx[lane_id];
        sum_xx = warp_reduce_sum(sum_xx);

        sum_xg = s_sum_xg[lane_id];
        sum_xg = warp_reduce_sum(sum_xg);
    }

    const float mean_eps = sum_xx / ncols + eps;
    const float sum_eps  = sum_xx + ncols*eps;

    const float scale_grad = rsqrtf(mean_eps);
    const float scale_x    = -scale_grad * sum_xg/sum_eps;

    for (int col = tid; col < ncols; col += block_size) {
        dst[col] = scale_grad*grad[col] + scale_x*xf[col];
    }
}

// template <int block_size>
// static __global__ void l2_norm_f32(const float * x, float * dst, const int ncols, const float eps) {
//     const int row = blockIdx.x*blockDim.y + threadIdx.y;
//     const int tid = threadIdx.x;

//     float tmp = 0.0f; // partial sum for thread in warp

//     for (int col = tid; col < ncols; col += block_size) {
//         const float xi = x[row*ncols + col];
//         tmp += xi * xi;
//     }

//     // sum up partial sums
//     tmp = warp_reduce_sum(tmp);
//     if (block_size > WARP_SIZE) {
//         __shared__ float s_sum[32];
//         int warp_id = threadIdx.x / WARP_SIZE;
//         int lane_id = threadIdx.x % WARP_SIZE;
//         if (lane_id == 0) {
//             s_sum[warp_id] = tmp;
//         }
//         __syncthreads();
//         tmp = s_sum[lane_id];
//         tmp = warp_reduce_sum(tmp);
//     }

//     // from https://pytorch.org/docs/stable/generated/torch.nn.functional.normalize.html
//     const float scale = rsqrtf(fmaxf(tmp, eps * eps));

//     for (int col = tid; col < ncols; col += block_size) {
//         dst[row*ncols + col] = scale * x[row*ncols + col];
//     }
// }

template <int block_size>
static __global__ void l2_norm_f32(
        const float * x, float * dst, const int ncols, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps) {
    const int nrows = gridDim.x;
    const int row   = blockIdx.x;
    const int tid   = threadIdx.x;

    extern __shared__ float s_sum[];

    ggml_cuda_pdl_sync();

    // grid.y and grid.z are clamped to the CUDA limit, iterate over the excess channels/samples
    for (int sample = blockIdx.z; sample < nsamples; sample += gridDim.z) {
        for (int channel = blockIdx.y; channel < nchannels; channel += gridDim.y) {
            const float * xc   = x   + sample*stride_sample + channel*stride_channel + row*stride_row;
            float       * dstc = dst + ((sample*nchannels + channel)*nrows + row)*ncols;

            float tmp = 0.0f; // partial sum for thread in warp

            for (int col = tid; col < ncols; col += block_size) {
                const float xi = xc[col];
                tmp += xi * xi;
            }

            // sum up partial sums
            tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

            // from https://pytorch.org/docs/stable/generated/torch.nn.functional.normalize.html
            const float scale = rsqrtf(fmaxf(tmp, eps * eps));

            for (int col = tid; col < ncols; col += block_size) {
                dstc[col] = scale * xc[col];
            }

            if constexpr (block_size > WARP_SIZE) {
                // sync is needed as we reuse s_sum across block_reduce invocations, see #26385
                __syncthreads();
            }
        }
    }
}

// l2_norm with an optional per-column weight before it and SCALE (+ an optional MUL by a per-channel/sample factor) after it,
// with the reduction of l2_norm_f32
template <int block_size, bool has_w, bool has_f>
static __global__ void l2_clip_f32(
        const float * x, const float * w, const float * f, float * dst, const int ncols, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample,
        const int64_t w_stride_row, const int64_t w_stride_channel, const int64_t w_stride_sample,
        const int64_t f_stride_channel, const int64_t f_stride_sample, const float eps, const float scale, const float bias) {
    ggml_cuda_pdl_lc();
    const int nrows = gridDim.x;
    const int row   = blockIdx.x;
    const int tid   = threadIdx.x;

    extern __shared__ float s_sum[];

    ggml_cuda_pdl_sync();

    for (int sample = blockIdx.z; sample < nsamples; sample += gridDim.z) {
        for (int channel = blockIdx.y; channel < nchannels; channel += gridDim.y) {
            const float * xc   = x   + sample*stride_sample + channel*stride_channel + row*stride_row;
            const float * wc   = has_w ? w + sample*w_stride_sample + channel*w_stride_channel + row*w_stride_row : nullptr;
            float       * dstc = dst + ((sample*nchannels + channel)*nrows + row)*ncols;

            float tmp = 0.0f;

            for (int col = tid; col < ncols; col += block_size) {
                const float xi = has_w ? xc[col]*wc[col] : xc[col];
                tmp += xi * xi;
            }

            tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

            const float l2 = rsqrtf(fmaxf(tmp, eps * eps));
            const float fc = has_f ? f[sample*f_stride_sample + channel*f_stride_channel] : 1.0f;

            for (int col = tid; col < ncols; col += block_size) {
                const float xi = has_w ? xc[col]*wc[col] : xc[col];
                const float yi = scale*(l2*xi) + bias;
                dstc[col] = has_f ? yi*fc : yi;
            }

            if constexpr (block_size > WARP_SIZE) {
                __syncthreads();
            }
        }
    }
}

template <bool do_multiply = false, bool do_add = false>
static void norm_f32_cuda(const float * x,
                          float *       dst,
                          const int     ncols,
                          const int     nrows,
                          const int     nchannels,
                          const int     nsamples,
                          const int64_t stride_row,
                          const int64_t stride_channel,
                          const int64_t stride_sample,
                          const float   eps,
                          cudaStream_t  stream,
                          const float * mul = nullptr,
                          const float * add = nullptr) {
    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));
    if (do_multiply && ncols <= 2048) {
        const dim3 block_dims(256, 1, 1);
        norm_f32<256, do_multiply, do_add><<<blocks_num, block_dims, 32 * sizeof(float2), stream>>>(
            x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, mul, add);
    } else if (!do_multiply && ncols < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        norm_f32<WARP_SIZE, do_multiply, do_add><<<blocks_num, block_dims, 0, stream>>>(
            x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, mul, add);
    } else {
        const dim3 block_dims(1024, 1, 1);
        norm_f32<1024, do_multiply, do_add><<<blocks_num, block_dims, 32 * sizeof(float2), stream>>>(
            x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, mul, add);
    }
}

static void group_norm_f32_cuda(
        const float * x, float * dst, const int num_groups, const float eps, const int group_size, const int ne_elements, cudaStream_t stream) {
    if (group_size < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        group_norm_f32<WARP_SIZE><<<num_groups, block_dims, 0, stream>>>(x, dst, group_size, ne_elements, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        group_norm_f32<1024><<<num_groups, block_dims, block_dims.x > WARP_SIZE ? 2 * 32 * sizeof(float): 0, stream>>>(x, dst, group_size, ne_elements, eps);
    }
}

#define RMS_NORM_LAUNCH(BLOCK_SIZE, VPT, VEC) \
    do { \
        const dim3 block_dims(BLOCK_SIZE, 1, 1); \
        const ggml_cuda_kernel_launch_params launch_params{ blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float) : 0, stream }; \
        ggml_cuda_kernel_launch(rms_norm_f32<T, BLOCK_SIZE, VPT, VEC, do_multiply, do_add, do_scale, T_add, T_convert>, launch_params, \
            x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, \
            mul, mul_stride_row, mul_stride_channel, mul_stride_sample, \
            mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed, \
            add, add_stride_row, add_stride_channel, add_stride_sample, \
            add_ncols_packed, add_nrows_packed, add_nchannels_packed, add_nsamples_packed, scale_out, convert); \
    } while (0)

// returns false (and launches nothing) only with T_convert when the row does not take the vec path
template <bool do_multiply, bool do_add, bool do_scale, typename T_add = float, typename T_convert = void, typename T>
static bool rms_norm_f32_dispatch(
        const dim3     blocks_num,
        const ggml_tensor * x_t,   T * dst,       const int ncols, const int nchannels, const int nsamples,
        const int64_t  stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps,
        const ggml_tensor * mul_t, const int64_t mul_stride_row, const int64_t mul_stride_channel, const int64_t mul_stride_sample,
        const uint3    mul_ncols_packed, const uint3 mul_nrows_packed, const uint3 mul_nchannels_packed, const uint3 mul_nsamples_packed,
        const ggml_tensor * add_t, const int64_t add_stride_row, const int64_t add_stride_channel, const int64_t add_stride_sample,
        const uint3    add_ncols_packed, const uint3 add_nrows_packed, const uint3 add_nchannels_packed, const uint3 add_nsamples_packed,
        cudaStream_t   stream, const float scale_out = 1.0f, const rms_norm_convert_dst<T_convert> convert = {}) {
    static_assert(!do_add || do_multiply, "fusing add is not supported without multiplying");
    static_assert(!do_scale || !do_multiply, "fusing scale is not supported with multiplying");

    const T     * x   = (const T *) x_t->data;
    const float * mul = mul_t ? (const float *) mul_t->data : nullptr;
    const T_add * add = add_t ? (const T_add *) add_t->data : nullptr;

    // dst is written at row * ncols, i.e. always at a multiple of ncols, so only its base needs checking here
    bool vec = rms_norm_vector_enabled() && ncols % 4 == 0 && ncols > 0 && ((uintptr_t) dst % (4*sizeof(T))) == 0;
    vec = vec && ggml_cuda_is_aligned(x_t, 4*sizeof(T));
    if constexpr (do_multiply) {
        vec = vec && mul_ncols_packed.z == (uint32_t) ncols
            && ggml_cuda_is_aligned(mul_t, 16);
    }
    if constexpr (do_add) {
        vec = vec && add_ncols_packed.z == (uint32_t) ncols
            && ggml_cuda_is_aligned(add_t, 4*sizeof(T_add));
    }

    static const bool rms128_enabled = [] {
        const char * env = getenv("GGML_CUDA_GB10_RMS128");
        return !env || std::atoi(env) != 0;
    }();
    if constexpr (std::is_void_v<T_convert>) {
        if (!do_add && !do_scale && rms128_enabled && ncols <= 128 &&
                ggml_cuda_info().devices[ggml_cuda_get_device()].cc == GGML_CUDA_CC_GB10) {
            RMS_NORM_LAUNCH(128, 1, false);
            return true;
        }
    }
    const int n4 = ncols / 4;
    if constexpr (!std::is_void_v<T_convert>) {
        if (!vec || ncols % QK8_1 != 0 || n4 > 4096) {
            return false;
        }
        if (n4 <= 32) {
            RMS_NORM_LAUNCH(32,   1, true);
        } else if (n4 <= 128) {
            RMS_NORM_LAUNCH(128,  1, true);
        } else if (n4 <= 256) {
            RMS_NORM_LAUNCH(256,  1, true);
        } else if (n4 <= 512) {
            RMS_NORM_LAUNCH(512,  1, true);
        } else if (n4 <= 1024) {
            RMS_NORM_LAUNCH(1024, 1, true);
        } else {
            RMS_NORM_LAUNCH(1024, 4, true);
        }
        return true;
    } else if (vec) {
        if (n4 <= 32) {
            RMS_NORM_LAUNCH(32,   1, true);
        } else if (n4 <= 128) {
            RMS_NORM_LAUNCH(128,  1, true);
        } else if (n4 <= 256) {
            RMS_NORM_LAUNCH(256,  1, true);
        } else if (n4 <= 512) {
            RMS_NORM_LAUNCH(512,  1, true);
        } else if (n4 <= 1024) {
            if constexpr (std::is_same_v<T, nv_bfloat16>) {
                // an SM with 1536 threads holds only one 1024-thread block, too few BF16 loads in flight
                RMS_NORM_LAUNCH(512,  2, true);
            } else {
                RMS_NORM_LAUNCH(1024, 1, true);
            }
        } else if (n4 <= 4096) {
            RMS_NORM_LAUNCH(1024, 4, true);
        } else {
            RMS_NORM_LAUNCH(1024, 1, false);
        }
    } else if (ncols < 1024) {
        RMS_NORM_LAUNCH(256,  1, false);
    } else {
        RMS_NORM_LAUNCH(1024, 1, false);
    }
    return true;
}
#undef RMS_NORM_LAUNCH

template <bool do_scale = false, typename T>
static void rms_norm_f32_cuda(
        const ggml_tensor * x_t, T * dst, const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps, cudaStream_t stream,
        const float scale_out = 1.0f) {
    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));
    rms_norm_f32_dispatch</*do_multiply*/false, /*do_add*/false, do_scale>(
        blocks_num, x_t, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps,
        nullptr, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0),
        nullptr, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0),
        stream, scale_out);
}

// with convert.data set: launches only if the q8_1 rows can be written too, returns whether it launched
template <typename T>
static bool rms_norm_mul_f32_cuda(const ggml_tensor * x_t,
                                  const ggml_tensor * mul_t,
                                  const ggml_tensor * add_t,
                                  T                 * dst,
                                  const int      ncols,
                                  const int      nrows,
                                  const int      nchannels,
                                  const int      nsamples,
                                  const int64_t  stride_row,
                                  const int64_t  stride_channel,
                                  const int64_t  stride_sample,
                                  const int64_t  mul_stride_row,
                                  const int64_t  mul_stride_channel,
                                  const int64_t  mul_stride_sample,
                                  const uint32_t mul_ncols,
                                  const uint32_t mul_nrows,
                                  const uint32_t mul_nchannels,
                                  const uint32_t mul_nsamples,
                                  const int64_t  add_stride_row,
                                  const int64_t  add_stride_channel,
                                  const int64_t  add_stride_sample,
                                  const uint32_t add_ncols,
                                  const uint32_t add_nrows,
                                  const uint32_t add_nchannels,
                                  const uint32_t add_nsamples,
                                  const float    eps,
                                  cudaStream_t   stream,
                                  const rms_norm_convert_dst<block_q8_1> & convert = {}) {
    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));
    if (mul_t == nullptr) {
        GGML_ASSERT(convert.data == nullptr);
        rms_norm_f32_cuda(x_t, dst, ncols, nrows, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, stream);
        return true;
    }
    const uint3 mul_ncols_packed     = init_fastdiv_values(mul_ncols);
    const uint3 mul_nrows_packed     = init_fastdiv_values(mul_nrows);
    const uint3 mul_nchannels_packed = init_fastdiv_values(mul_nchannels);
    const uint3 mul_nsamples_packed  = init_fastdiv_values(mul_nsamples);
    const uint3 zero_packed          = make_uint3(0, 0, 0);

    if (convert.data != nullptr) {
        GGML_ASSERT(add_t == nullptr);
        return rms_norm_f32_dispatch</*do_multiply*/true, /*do_add*/false, /*do_scale*/false, float, block_q8_1>(
            blocks_num, x_t, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps,
            mul_t, mul_stride_row, mul_stride_channel, mul_stride_sample,
            mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
            nullptr, 0, 0, 0, zero_packed, zero_packed, zero_packed, zero_packed, stream, 1.0f, convert);
    }

    if (add_t == nullptr) {
        rms_norm_f32_dispatch</*do_multiply*/true, /*do_add*/false, /*do_scale*/false>(
            blocks_num, x_t, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps,
            mul_t, mul_stride_row, mul_stride_channel, mul_stride_sample,
            mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
            nullptr, 0, 0, 0, zero_packed, zero_packed, zero_packed, zero_packed, stream);
    } else {
        const uint3 add_ncols_packed     = init_fastdiv_values(add_ncols);
        const uint3 add_nrows_packed     = init_fastdiv_values(add_nrows);
        const uint3 add_nchannels_packed = init_fastdiv_values(add_nchannels);
        const uint3 add_nsamples_packed  = init_fastdiv_values(add_nsamples);
        // the add operand is F32 or has the type of x (e.g. a BF16 residual)
        if (add_t->type == GGML_TYPE_F32) {
            rms_norm_f32_dispatch</*do_multiply*/true, /*do_add*/true, /*do_scale*/false, float>(
                blocks_num, x_t, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps,
                mul_t, mul_stride_row, mul_stride_channel, mul_stride_sample,
                mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
                add_t, add_stride_row, add_stride_channel, add_stride_sample,
                add_ncols_packed, add_nrows_packed, add_nchannels_packed, add_nsamples_packed, stream);
        } else {
            rms_norm_f32_dispatch</*do_multiply*/true, /*do_add*/true, /*do_scale*/false, T>(
                blocks_num, x_t, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps,
                mul_t, mul_stride_row, mul_stride_channel, mul_stride_sample,
                mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
                add_t, add_stride_row, add_stride_channel, add_stride_sample,
                add_ncols_packed, add_nrows_packed, add_nchannels_packed, add_nsamples_packed, stream);
        }
    }
    return true;
}

// calls launch with the data of dst as float * or nv_bfloat16 *, the output types of the RMS_NORM kernels
template <typename F>
static void rms_norm_launch_typed(ggml_tensor * dst, const F & launch) {
    if (dst->type == GGML_TYPE_BF16) {
        launch((nv_bfloat16 *) dst->data);
    } else {
        launch((float *) dst->data);
    }
}

static void rms_norm_back_f32_cuda(const float * grad, const float * xf, float * dst, const int ncols, const int nrows, const float eps, cudaStream_t stream) {
    if (ncols < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        rms_norm_back_f32<WARP_SIZE><<<nrows, block_dims, 0, stream>>>(grad, xf, dst, ncols, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        rms_norm_back_f32<1024><<<nrows, block_dims, 0, stream>>>(grad, xf, dst, ncols, eps);
    }
}

static void l2_norm_f32_cuda(
        const float * x, float * dst, const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps, cudaStream_t stream) {
    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));
    if (ncols < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, 0, stream};
        ggml_cuda_kernel_launch(l2_norm_f32<WARP_SIZE>, launch_params, x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream};
        ggml_cuda_kernel_launch(l2_norm_f32<1024>, launch_params, x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps);
    }
}

template <bool has_w, bool has_f>
static void l2_clip_f32_cuda(
        const float * x, const float * w, const float * f, float * dst, const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample,
        const int64_t w_stride_row, const int64_t w_stride_channel, const int64_t w_stride_sample,
        const int64_t f_stride_channel, const int64_t f_stride_sample, const float eps, const float scale, const float bias, cudaStream_t stream) {
    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));
    if (ncols < 1024) {
        const ggml_cuda_kernel_launch_params params(blocks_num, dim3(WARP_SIZE, 1, 1), 0, stream);
        ggml_cuda_kernel_launch(l2_clip_f32<WARP_SIZE, has_w, has_f>, params, x, w, f, dst, ncols, nchannels, nsamples,
                stride_row, stride_channel, stride_sample, w_stride_row, w_stride_channel, w_stride_sample,
                f_stride_channel, f_stride_sample, eps, scale, bias);
    } else {
        const ggml_cuda_kernel_launch_params params(blocks_num, dim3(1024, 1, 1), 32 * sizeof(float), stream);
        ggml_cuda_kernel_launch(l2_clip_f32<1024, has_w, has_f>, params, x, w, f, dst, ncols, nchannels, nsamples,
                stride_row, stride_channel, stride_sample, w_stride_row, w_stride_channel, w_stride_sample,
                f_stride_channel, f_stride_sample, eps, scale, bias);
    }
}

void ggml_cuda_op_l2_clip(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * w, const ggml_tensor * l2_norm,
        const ggml_tensor * scale, const ggml_tensor * f, ggml_tensor * dst) {
    GGML_ASSERT(x->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 && x->nb[0] == sizeof(float));
    GGML_ASSERT(ggml_is_contiguous(dst) && ggml_are_same_shape(x, dst));

    GGML_TENSOR_LOCALS(int64_t, ne0, x, ne);
    GGML_TENSOR_LOCALS(size_t,  nb0, x, nb);

    // broadcast dimensions of w and f have a stride of 0
    auto bcast_stride = [](const ggml_tensor * t, int dim) -> int64_t {
        return t->ne[dim] == 1 ? 0 : (int64_t) (t->nb[dim]/sizeof(float));
    };

    const int64_t ws1 = w ? bcast_stride(w, 1) : 0;
    const int64_t ws2 = w ? bcast_stride(w, 2) : 0;
    const int64_t ws3 = w ? bcast_stride(w, 3) : 0;
    const int64_t fs2 = f ? bcast_stride(f, 2) : 0;
    const int64_t fs3 = f ? bcast_stride(f, 3) : 0;

    const float * x_d = (const float *) x->data;
    const float * w_d = w ? (const float *) w->data : nullptr;
    const float * f_d = f ? (const float *) f->data : nullptr;
    float       * d_d = (float *) dst->data;

    const float eps = ggml_get_op_params_f32(l2_norm, 0);
    const float s   = ggml_get_op_params_f32(scale, 0);
    const float b   = ggml_get_op_params_f32(scale, 1);

    const int64_t s01 = nb01/sizeof(float);
    const int64_t s02 = nb02/sizeof(float);
    const int64_t s03 = nb03/sizeof(float);

    cudaStream_t stream = ctx.stream();

    if (w && f) {
        l2_clip_f32_cuda<true,  true >(x_d, w_d, f_d, d_d, ne00, ne01, ne02, ne03, s01, s02, s03, ws1, ws2, ws3, fs2, fs3, eps, s, b, stream);
    } else if (w) {
        l2_clip_f32_cuda<true,  false>(x_d, w_d, f_d, d_d, ne00, ne01, ne02, ne03, s01, s02, s03, ws1, ws2, ws3, fs2, fs3, eps, s, b, stream);
    } else if (f) {
        l2_clip_f32_cuda<false, true >(x_d, w_d, f_d, d_d, ne00, ne01, ne02, ne03, s01, s02, s03, ws1, ws2, ws3, fs2, fs3, eps, s, b, stream);
    } else {
        l2_clip_f32_cuda<false, false>(x_d, w_d, f_d, d_d, ne00, ne01, ne02, ne03, s01, s02, s03, ws1, ws2, ws3, fs2, fs3, eps, s, b, stream);
    }
}

void ggml_cuda_op_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * mul, ggml_tensor * add) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *) src0->data;
    float *             dst_d  = (float *) (add ? add : mul ? mul : dst)->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_UNARY_OP_LOCALS;

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const size_t ts0 = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == ts0);
    const int64_t s01 = nb01 / ts0;
    const int64_t s02 = nb02 / ts0;
    const int64_t s03 = nb03 / ts0;

    if (mul) {
        const ggml_tensor * weight   = mul->src[0] == dst ? mul->src[1] : mul->src[0];
        const float *       weight_d = (const float *) weight->data;
        if (add) {
            const ggml_tensor * bias = add->src[0] == mul ? add->src[1] : add->src[0];
            norm_f32_cuda<true, true>(src0_d, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream, weight_d,
                                      (const float *) bias->data);
        } else {
            norm_f32_cuda<true, false>(src0_d, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream, weight_d);
        }
    } else {
        norm_f32_cuda(src0_d, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream);
    }
}

void ggml_cuda_op_group_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *)src0->data;
    float * dst_d = (float *)dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    int num_groups = dst->op_params[0];

    float eps;
    memcpy(&eps, dst->op_params + 1, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    int group_size = src0->ne[0] * src0->ne[1] * ((src0->ne[2] + num_groups - 1) / num_groups);
    group_norm_f32_cuda(src0_d, dst_d, num_groups * src0->ne[3], eps, group_size, ggml_nelements(src0), stream);
}

void ggml_cuda_op_rms_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_BF16);
    GGML_ASSERT( dst->type == src0->type);

    GGML_TENSOR_UNARY_OP_LOCALS;

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const size_t ts0 = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == ts0);
    const int64_t s01 = nb01 / ts0;
    const int64_t s02 = nb02 / ts0;
    const int64_t s03 = nb03 / ts0;

    rms_norm_launch_typed(dst, [&](auto * dst_d) {
        rms_norm_f32_cuda(src0, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream);
    });
}

void ggml_cuda_op_add_rms_norm_fused(
        ggml_backend_cuda_context & ctx, ggml_tensor * add, ggml_tensor * rms_norm, ggml_tensor * mul) {
    const ggml_tensor * a = add->src[0];
    const ggml_tensor * b = add->src[1];
    GGML_ASSERT(a && b && rms_norm->src[0] == add && mul);
    const ggml_tensor * weight = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];
    GGML_ASSERT(mul->src[0] == rms_norm || mul->src[1] == rms_norm);
    GGML_ASSERT(a->type == GGML_TYPE_F32 && b->type == GGML_TYPE_F32 &&
                add->type == GGML_TYPE_F32 && rms_norm->type == GGML_TYPE_F32 &&
                weight->type == GGML_TYPE_F32 && mul->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_are_same_shape(a, b) && ggml_are_same_shape(a, add) &&
                ggml_are_same_shape(add, rms_norm) && ggml_are_same_shape(rms_norm, mul));
    GGML_ASSERT(ggml_is_contiguous(a) && ggml_is_contiguous(b) &&
                ggml_is_contiguous(add) && ggml_is_contiguous(rms_norm) &&
                ggml_is_contiguous(weight) && ggml_is_contiguous(mul));
    GGML_ASSERT(weight->ne[0] == add->ne[0] && ggml_nrows(weight) == 1);

    float eps;
    memcpy(&eps, rms_norm->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const int ncols = add->ne[0];
    const dim3 grid(add->ne[1], add->ne[2], add->ne[3]);
    cudaStream_t stream = ctx.stream();
    static const bool arn_pre = getenv("GGML_CUDA_ARN_PRE") != nullptr && atoi(getenv("GGML_CUDA_ARN_PRE")) != 0;
    if (arn_pre && ncols >= 1024 && ncols <= 8*1024) {
        add_rms_norm_pre_f32<1024, 8><<<grid, 1024, 32*sizeof(float), stream>>>(
            (const float *) a->data, (const float *) b->data, (const float *) weight->data,
            (float *) add->data, (float *) mul->data, ncols, eps);
        return;
    }
    if (ncols < 1024) {
        add_rms_norm_f32<256><<<grid, 256, 32*sizeof(float), stream>>>(
            (const float *) a->data, (const float *) b->data, (const float *) weight->data,
            (float *) add->data, (float *) mul->data, ncols, eps);
    } else {
        add_rms_norm_f32<1024><<<grid, 1024, 32*sizeof(float), stream>>>(
            (const float *) a->data, (const float *) b->data, (const float *) weight->data,
            (float *) add->data, (float *) mul->data, ncols, eps);
    }
}

// [Residual ADD +] RMS_NORM + MUL(weight) + Hadamard sign flip + FWHT, one row per block (the FFN input of
// every Bonsai 2 layer, and any other norm whose only consumer is a rotated matmul). Same arithmetic in the
// same order as add_rms_norm_f32<1024> (or rms_norm_f32<1024> with the multiply) followed by fwht_cuda_block with
// signs, so the result is bit-identical. The normalized row is also stored when other nodes read it:
// thread tid holds elements tid + i*1024 for both the norm loop and the butterfly, and the butterfly stages
// run in ascending stride order whatever the block width (ggml_cuda_fwht_block_butterfly).
//
// With q8 the transformed row is not stored in F32 but quantized to q8_1 straight away, in the layout the consuming
// mat-vecs expect (AOS: 1 column; PQ2: the PQ2_0 multi-column path), with the same per-32 arithmetic and stores as
// quantize_q8_1<layout>, so the q8_1 rows are bit-identical to quantizing the F32 result. dst then holds the q8_1 rows
// (N/32 block_q8_1 per row, the row width needs no padding). ggml_cuda_norm_fwht_q8_prepare lets a single-row q8_1
// output overlap a and b because every load of a and b happens before the first block_reduce: keep it that way.
template <int N, int B, bool has_add, bool q8, ggml_cuda_q8_1_layout layout>
static __global__ void __launch_bounds__(1024, 1) add_rms_norm_fwht_f32(
        const float * a, const float * b, const float * weight, const float * signs,
        float * sum, float * normed, void * dst_ptr, const float eps, const float fwht_scale) {
    constexpr int NT = 1024;
    constexpr int NE = N / NT;
    static_assert(N % NT == 0, "transform width must be a multiple of the block");

    __shared__ float s_sum[32];
    __shared__ float s_fwht[N];

    if constexpr (N == 5120) {
        ggml_cuda_pdl_lc();
    }

    const int64_t row = blockIdx.x;
    const int tid  = threadIdx.x;
    const int lane = tid % ggml_cuda_get_physical_warp_size();
    a   += row*N;
    if constexpr (has_add) {
        b   += row*N;
        sum += row*N;
    }
    if (normed) {
        normed += row*N;
    }

    if constexpr (N == 5120) {
        ggml_cuda_pdl_sync();
    }

    float x[NE];
    float tmp = 0.0f;
#pragma unroll
    for (int i = 0; i < NE; ++i) {
        const int col = i*NT + tid;
        float xi;
        if constexpr (has_add) {
            xi = __fadd_rn(a[col], b[col]);
            sum[col] = xi;
        } else {
            xi = a[col];
        }
        x[i] = xi;
        tmp += xi*xi;
    }

    tmp = block_reduce<block_reduce_method::SUM, NT>(tmp, s_sum);
    const float scale = rsqrtf(tmp/N + eps);

    float reg[NE];
#pragma unroll
    for (int i = 0; i < NE; ++i) {
        const int col = i*NT + tid;
        reg[i]  = scale*x[i]*weight[col];
        if (normed) {
            normed[col] = reg[i];
        }
        reg[i]  = reg[i]*fwht_scale;
        reg[i] *= signs[col];
    }

    ggml_cuda_fwht_block_butterfly<N, NT, B>(reg, s_fwht, tid, lane);

    if constexpr (!q8) {
        float * dst = (float *) dst_ptr + row*N;
#pragma unroll
        for (int i = 0; i < NE; ++i) {
            dst[i*NT + tid] = reg[i];
        }
    } else {
        static_assert(layout == GGML_CUDA_Q8_1_AOS || layout == GGML_CUDA_Q8_1_PQ2, "unsupported q8_1 layout");
        char * ycol = (char *) dst_ptr + row*(N/QK8_1)*sizeof(block_q8_1);
        const int iqs = lane % QK8_1;
#pragma unroll
        for (int i = 0; i < NE; ++i) {
            const float xi = reg[i];
            const int   kb = (i*NT + tid) / QK8_1;

            float amax = fabsf(xi);
            float bsum = xi;
            amax = warp_reduce_max<QK8_1>(amax);
            bsum = warp_reduce_sum<QK8_1>(bsum);

            const float  d = amax / 127.0f;
            const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);

            if constexpr (layout == GGML_CUDA_Q8_1_PQ2) {
                const int e = iqs;
                ((int8_t *) ycol)[kb*QK8_1 + (e / 16)*16 + (e % 4)*4 + (e % 16)/4] = q;
                int isum = q;
                isum = warp_reduce_sum<QK8_1>(isum);
                if (iqs == 0) {
                    ((half2 *) (ycol + N))[kb] = make_half2(__float2half(d), __short_as_half((short) isum));
                }
            } else {
                block_q8_1 * y = (block_q8_1 *) ycol + kb;
                y->qs[iqs] = q;
                if (iqs == 0) {
                    y->ds = make_half2(d, bsum);
                }
            }
        }
    }
}

// ncols: the row width; blk: the Hadamard block width (the transform matrix is blk x blk, applied to each blk-element
// segment of the row; blk == ncols for a full-row transform)
bool ggml_cuda_add_rms_norm_fwht_supported(const int ncols, const int blk) {
    return (ncols == 1024 || ncols == 2048 || ncols == 4096 || ncols == 5120) &&
           (blk == 512 || blk == 1024 || blk == 2048 || blk == 4096) && ncols % blk == 0;
}

void ggml_cuda_op_add_rms_norm_fwht_fused(
        ggml_backend_cuda_context & ctx, const ggml_tensor * add, const ggml_tensor * rms_norm,
        const ggml_tensor * weight, const ggml_tensor * signs, ggml_tensor * normed, ggml_tensor * dst,
        void * q8, ggml_cuda_q8_1_layout q8_layout) {
    // without an ADD the norm reads its own source
    const ggml_tensor * x = add ? add : rms_norm->src[0];
    const ggml_tensor * a = add ? add->src[0] : x;
    const ggml_tensor * b = add ? add->src[1] : nullptr;
    const int ncols = (int) x->ne[0];
    const int blk   = (int) dst->src[0]->ne[0];
    GGML_ASSERT(ggml_cuda_add_rms_norm_fwht_supported(ncols, blk));
    GGML_ASSERT(ggml_nelements(dst) == ggml_nelements(x));

    float eps;
    memcpy(&eps, rms_norm->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    // fwht_dispatch: scale = 1 / sqrtf(n), n the transform width
    const float fwht_scale = 1 / sqrtf(blk);
    const int64_t nrows = ggml_nrows(x);
    cudaStream_t stream = ctx.stream();
    float * normed_d = normed ? (float *) normed->data : nullptr;
    void * out = q8 ? q8 : dst->data;
#define ARF_ARGS(ADD)                                                                               \
    (const float *) a->data, ADD ? (const float *) b->data : nullptr, (const float *) weight->data, \
        (const float *) signs->data, ADD ? (float *) add->data : nullptr, normed_d, out, eps, fwht_scale
#define ARF_LAUNCH(NN, BB, ADD, Q8, L)                                                                       \
    do {                                                                                                     \
        if constexpr (NN == 5120) {                                                                          \
            const ggml_cuda_kernel_launch_params lp(dim3((unsigned) nrows), dim3(1024), 0, stream);          \
            ggml_cuda_kernel_launch(add_rms_norm_fwht_f32<NN, BB, ADD, Q8, L>, lp, ARF_ARGS(ADD));           \
        } else {                                                                                             \
            add_rms_norm_fwht_f32<NN, BB, ADD, Q8, L><<<(unsigned) nrows, 1024, 0, stream>>>(ARF_ARGS(ADD)); \
        }                                                                                                    \
    } while (0)
#define ARF_CASE_ADD(NN, BB, ADD) \
    if (!q8) { \
        ARF_LAUNCH(NN, BB, ADD, false, GGML_CUDA_Q8_1_AOS); \
    } else if (q8_layout == GGML_CUDA_Q8_1_PQ2) { \
        ARF_LAUNCH(NN, BB, ADD, true, GGML_CUDA_Q8_1_PQ2); \
    } else { \
        GGML_ASSERT(q8_layout == GGML_CUDA_Q8_1_AOS); \
        ARF_LAUNCH(NN, BB, ADD, true, GGML_CUDA_Q8_1_AOS); \
    }
#define ARF_CASE_B(NN, BB) \
    if (blk == BB) { \
        if (add) { \
            ARF_CASE_ADD(NN, BB, true) \
        } else { \
            ARF_CASE_ADD(NN, BB, false) \
        } \
        return; \
    }
    switch (ncols) {
        case 1024: ARF_CASE_B(1024, 512) ARF_CASE_B(1024, 1024) break;
        case 2048: ARF_CASE_B(2048, 512) ARF_CASE_B(2048, 1024) ARF_CASE_B(2048, 2048) break;
        case 4096: ARF_CASE_B(4096, 512) ARF_CASE_B(4096, 1024) ARF_CASE_B(4096, 2048) ARF_CASE_B(4096, 4096) break;
        case 5120:
            ARF_CASE_B(5120, 512) ARF_CASE_B(5120, 1024) break;
        default: break;
    }
    GGML_ABORT("unsupported width %d / block %d", ncols, blk);
#undef ARF_CASE_B
#undef ARF_CASE_ADD
#undef ARF_LAUNCH
#undef ARF_ARGS
}

void ggml_cuda_op_add_rms_norm_scale_fused(
        ggml_backend_cuda_context & ctx, ggml_tensor * add, ggml_tensor * rms_norm, float * row_scale) {
    const ggml_tensor * a = add->src[0];
    const ggml_tensor * b = add->src[1];
    GGML_ASSERT(a && b && rms_norm->src[0] == add && row_scale);
    GGML_ASSERT(a->type == GGML_TYPE_F32 && b->type == GGML_TYPE_F32 &&
                add->type == GGML_TYPE_F32 && rms_norm->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_are_same_shape(a, b) && ggml_are_same_shape(a, add) &&
                ggml_are_same_shape(add, rms_norm));
    GGML_ASSERT(ggml_is_contiguous(a) && ggml_is_contiguous(b) &&
                ggml_is_contiguous(add));

    float eps;
    memcpy(&eps, rms_norm->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const int ncols = add->ne[0];
    const dim3 grid(add->ne[1], add->ne[2], add->ne[3]);
    cudaStream_t stream = ctx.stream();
    if (ncols < 1024) {
        add_rms_norm_scale_f32<256><<<grid, 256, 32*sizeof(float), stream>>>(
            (const float *) a->data, (const float *) b->data, (float *) add->data,
            row_scale, ncols, eps);
    } else {
        add_rms_norm_scale_f32<1024><<<grid, 1024, 32*sizeof(float), stream>>>(
            (const float *) a->data, (const float *) b->data, (float *) add->data,
            row_scale, ncols, eps);
    }
}

// RMS_NORM -> SCALE -> MUL(weight): same reduction and expression order as the rms_norm_f32 kernel the unfused RMS_NORM takes
// (the scalar path, or with vec the float4 path with one float4 per thread), followed by the elementwise scale and multiply,
// so the result is bit-identical to the three separate nodes.
template <bool vec>
static __global__ void rms_norm_scale_mul_f32(const float * x, const float * w, float * dst, const int ncols,
                                              const int64_t stride_row, const float eps, const float scale_out) {
    ggml_cuda_pdl_lc();
    extern __shared__ float s_sum[];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    ggml_cuda_pdl_sync();
    const float * xc   = x + row*stride_row;
    float *       dstc = dst + (int64_t) row*ncols;
    if constexpr (vec) {
        const int n4 = ncols / 4;
        float4 xv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float  tmp = 0.0f;
        if (tid < n4) {
            xv  = ((const float4 *) xc)[tid];
            tmp = __fadd_rn(tmp, rms_norm_sumsq4(xv));
        }
        tmp = block_reduce<block_reduce_method::SUM, 1024>(tmp, s_sum);
        const float scale = rms_norm_row_scale(tmp, ncols, eps);
        if (tid < n4) {
            const float4 wv = ((const float4 *) w)[tid];
            float4 r;
            r.x = __fmul_rn(__fmul_rn(scale_out, __fmul_rn(scale, xv.x)), wv.x);
            r.y = __fmul_rn(__fmul_rn(scale_out, __fmul_rn(scale, xv.y)), wv.y);
            r.z = __fmul_rn(__fmul_rn(scale_out, __fmul_rn(scale, xv.z)), wv.z);
            r.w = __fmul_rn(__fmul_rn(scale_out, __fmul_rn(scale, xv.w)), wv.w);
            ((float4 *) dstc)[tid] = r;
        }
    } else {
        float tmp = 0.0f;
        for (int col = tid; col < ncols; col += 1024) {
            const float xi = xc[col];
            tmp += xi * xi;
        }
        tmp = block_reduce<block_reduce_method::SUM, 1024>(tmp, s_sum);
        const float mean  = tmp / ncols;
        const float scale = rsqrtf(mean + eps);
        for (int col = tid; col < ncols; col += 1024) {
            dstc[col] = (scale_out * (scale * xc[col])) * w[col];
        }
    }
}

bool ggml_cuda_op_rms_norm_scale_mul_fused(ggml_backend_cuda_context & ctx, ggml_tensor * rms, ggml_tensor * scale_t, ggml_tensor * mul_t, float * verify_scratch) {
    const ggml_tensor * src0 = rms->src[0];
    const ggml_tensor * w    = mul_t->src[0] == scale_t ? mul_t->src[1] : mul_t->src[0];
    if (src0->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 || mul_t->type != GGML_TYPE_F32 || scale_t->type != GGML_TYPE_F32 ||
            src0->ne[0] < 1024 || src0->ne[2] != 1 || src0->ne[3] != 1 || src0->nb[0] != sizeof(float) ||
            !ggml_is_contiguous(w) || ggml_nelements(w) != src0->ne[0] || !ggml_is_contiguous(mul_t) ||
            !ggml_are_same_shape(mul_t, src0)) {
        return false;
    }
    float eps, scale;
    memcpy(&eps, rms->op_params, sizeof(float));
    memcpy(&scale, (const float *) scale_t->op_params + 0, sizeof(float));
    if (!(eps >= 0.0f) || ((const float *) scale_t->op_params)[1] != 0.0f) {
        return false;
    }
    // The unfused RMS_NORM takes the float4 path when its operands are 16-byte aligned and ncols/4 <= 1024 fits one float4
    // per thread; wider rows use a different float4 geometry that this kernel does not reproduce, so they are not fused.
    const int  ncols = (int) src0->ne[0];
    const bool vec = rms_norm_vector_enabled() && ncols % 4 == 0 && ggml_cuda_is_aligned(src0, 16) &&
                     ((uintptr_t) rms->data & 15) == 0;
    if (vec && ncols / 4 > 1024) {
        return false;
    }
    if (vec && (!ggml_cuda_is_aligned(w, 16) || ((uintptr_t) scale_t->data & 15) != 0 || ((uintptr_t) mul_t->data & 15) != 0)) {
        return false;
    }
    const ggml_cuda_kernel_launch_params lp{ dim3(src0->ne[1], 1, 1), dim3(1024, 1, 1), 32 * sizeof(float), ctx.stream() };
    ggml_cuda_kernel_launch(vec ? rms_norm_scale_mul_f32<true> : rms_norm_scale_mul_f32<false>, lp, (const float *) src0->data, (const float *) w->data, verify_scratch ? verify_scratch : (float *) mul_t->data,
                            (int) src0->ne[0], (int64_t) (src0->nb[1] / sizeof(float)), eps, scale);
    return true;
}

void ggml_cuda_op_rms_norm_scale_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * scale_tensor) {
    const ggml_tensor * src0   = dst->src[0];
    float *             dst_d  = (float *) scale_tensor->data;
    cudaStream_t        stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(scale_tensor->type == GGML_TYPE_F32);

    GGML_TENSOR_UNARY_OP_LOCALS;

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    float scale;
    memcpy(&scale, (const float *) scale_tensor->op_params + 0, sizeof(float));

    const size_t ts0 = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == ts0);
    const int64_t s01 = nb01 / ts0;
    const int64_t s02 = nb02 / ts0;
    const int64_t s03 = nb03 / ts0;

    rms_norm_f32_cuda<true>(src0, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream, scale);
}

void ggml_cuda_op_rms_norm_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * mul_tensor) {
    const ggml_tensor * rms_norm_src = (ggml_tensor *) dst->src[0];
    float eps = 0.0f;

    memcpy(&eps, dst->op_params, sizeof(float));

    const ggml_tensor * mul_src = nullptr;

    if (mul_tensor->src[0] == dst) {
        mul_src = mul_tensor->src[1];
    } else if(mul_tensor->src[1] == dst) {
        mul_src = mul_tensor->src[0];
    } else {
        GGML_ASSERT(false);
    }

    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(rms_norm_src->type == GGML_TYPE_F32 || rms_norm_src->type == GGML_TYPE_BF16);
    GGML_ASSERT(dst->type == rms_norm_src->type);
    GGML_ASSERT(mul_tensor->type == rms_norm_src->type);
    GGML_ASSERT(mul_src->type == GGML_TYPE_F32);
    GGML_ASSERT(eps >= 0.0f);

    const int64_t ne00 = rms_norm_src->ne[0];
    const int64_t ne01 = rms_norm_src->ne[1];
    const int64_t ne02 = rms_norm_src->ne[2];
    const int64_t ne03 = rms_norm_src->ne[3];

    const size_t ts0 = ggml_type_size(rms_norm_src->type);
    GGML_ASSERT(rms_norm_src->nb[0] == ts0);
    const int64_t s01 = rms_norm_src->nb[1] / ts0;
    const int64_t s02 = rms_norm_src->nb[2] / ts0;
    const int64_t s03 = rms_norm_src->nb[3] / ts0;

    const size_t ts_mul = ggml_type_size(mul_src->type);
    GGML_ASSERT(mul_src->nb[0] == ts_mul);
    const int64_t mul_s01 = mul_src->nb[1] / ts_mul;
    const int64_t mul_s02 = mul_src->nb[2] / ts_mul;
    const int64_t mul_s03 = mul_src->nb[3] / ts_mul;

    const int mul_ncols     = mul_src->ne[0];
    const int mul_nrows     = mul_src->ne[1];
    const int mul_nchannels = mul_src->ne[2];
    const int mul_nsamples  = mul_src->ne[3];

    // [TAG_CONVERT_SCRATCH] also write the q8_1 rows for the matmuls linked by graph_optimize
    ggml_tensor * scratch = ggml_cuda_convert_scratch(mul_tensor);
    if (scratch != nullptr && ctx.curr_stream_no == 0) {
        const int64_t nrows = ne01*ne02*ne03;

        rms_norm_convert_dst<block_q8_1> convert;
        convert.data           = (block_q8_1 *) scratch->data;
        convert.stride_row     = GGML_PAD(ne00, MATRIX_ROW_PADDING)/QK8_1;
        convert.stride_channel = convert.stride_row*ne01;
        convert.stride_sample  = convert.stride_channel*ne02;

        if (nrows*convert.stride_row*(int64_t) sizeof(block_q8_1) <= (int64_t) ggml_nbytes(scratch) &&
                ggml_is_contiguous(mul_tensor) && ggml_are_same_shape(mul_tensor, rms_norm_src)) {
            bool written = false;
            rms_norm_launch_typed(mul_tensor, [&](auto * dst_d) {
                written = rms_norm_mul_f32_cuda(rms_norm_src, mul_src, nullptr, dst_d,
                                      ne00, ne01, ne02, ne03,
                                      /*s00*/ s01, s02, s03,
                                      /*mul_s00*/ mul_s01, mul_s02, mul_s03,
                                      mul_ncols, mul_nrows, mul_nchannels, mul_nsamples,
                                      /*add_s00*/ 0, 0, 0,
                                      0, 0, 0, 0,
                                      eps, stream, convert);
            });
            if (written) {
                ctx.convert_scratch_set(scratch, nrows, GGML_TYPE_Q8_1);
                return;
            }
        }
    }

    rms_norm_launch_typed(mul_tensor, [&](auto * dst_d) {
        rms_norm_mul_f32_cuda(rms_norm_src, mul_src, nullptr, dst_d,
                              ne00, ne01, ne02, ne03,
                              /*s00*/ s01, s02, s03,
                              /*mul_s00*/ mul_s01, mul_s02, mul_s03,
                              mul_ncols, mul_nrows, mul_nchannels, mul_nsamples,
                              /*add_s00*/ 0, 0, 0,
                              0, 0, 0, 0,
                              eps, stream);
    });
}

void ggml_cuda_op_rms_norm_fused_add(ggml_backend_cuda_context & ctx,
                                     ggml_tensor *               dst,
                                     ggml_tensor *               mul_tensor,
                                     ggml_tensor *               add_tensor) {
    const ggml_tensor * rms_norm_src = (ggml_tensor *) dst->src[0];
    float               eps          = 0.0f;

    memcpy(&eps, dst->op_params, sizeof(float));

    const ggml_tensor * mul_src = nullptr;

    if (mul_tensor->src[0] == dst) {
        mul_src = mul_tensor->src[1];
    } else if (mul_tensor->src[1] == dst) {
        mul_src = mul_tensor->src[0];
    } else {
        GGML_ASSERT(false);
    }

    const ggml_tensor * add_src = nullptr;

    if (add_tensor->src[0] == mul_tensor) {
        add_src = add_tensor->src[1];
    } else if (add_tensor->src[1] == mul_tensor) {
        add_src = add_tensor->src[0];
    } else {
        GGML_ASSERT(false);
    }

    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(rms_norm_src->type == GGML_TYPE_F32 || rms_norm_src->type == GGML_TYPE_BF16);
    GGML_ASSERT(dst->type == rms_norm_src->type);
    GGML_ASSERT(mul_tensor->type == rms_norm_src->type);
    GGML_ASSERT(add_tensor->type == rms_norm_src->type);
    GGML_ASSERT(mul_src->type == GGML_TYPE_F32);
    GGML_ASSERT(add_src->type == GGML_TYPE_F32 || add_src->type == rms_norm_src->type);
    GGML_ASSERT(eps >= 0.0f);

    const int64_t ne00 = rms_norm_src->ne[0];
    const int64_t ne01 = rms_norm_src->ne[1];
    const int64_t ne02 = rms_norm_src->ne[2];
    const int64_t ne03 = rms_norm_src->ne[3];

    const size_t ts0 = ggml_type_size(rms_norm_src->type);
    GGML_ASSERT(rms_norm_src->nb[0] == ts0);
    const int64_t s01 = rms_norm_src->nb[1] / ts0;
    const int64_t s02 = rms_norm_src->nb[2] / ts0;
    const int64_t s03 = rms_norm_src->nb[3] / ts0;

    const size_t ts_mul = ggml_type_size(mul_src->type);
    GGML_ASSERT(mul_src->nb[0] == ts_mul);
    const int64_t mul_s01 = mul_src->nb[1] / ts_mul;
    const int64_t mul_s02 = mul_src->nb[2] / ts_mul;
    const int64_t mul_s03 = mul_src->nb[3] / ts_mul;

    const int mul_ncols     = mul_src->ne[0];
    const int mul_nrows     = mul_src->ne[1];
    const int mul_nchannels = mul_src->ne[2];
    const int mul_nsamples  = mul_src->ne[3];

    const size_t ts_add = ggml_type_size(add_src->type);
    GGML_ASSERT(add_src->nb[0] == ts_add);
    const int64_t add_s01 = add_src->nb[1] / ts_add;
    const int64_t add_s02 = add_src->nb[2] / ts_add;
    const int64_t add_s03 = add_src->nb[3] / ts_add;

    const int add_ncols     = add_src->ne[0];
    const int add_nrows     = add_src->ne[1];
    const int add_nchannels = add_src->ne[2];
    const int add_nsamples  = add_src->ne[3];

    rms_norm_launch_typed(add_tensor, [&](auto * dst_d) {
        rms_norm_mul_f32_cuda(rms_norm_src, mul_src, add_src, dst_d,
                              ne00, ne01, ne02, ne03,
                              /*s00*/ s01, s02, s03,
                              /*mul_s00*/ mul_s01, mul_s02, mul_s03,
                              mul_ncols, mul_nrows, mul_nchannels, mul_nsamples,
                              /*add_s00*/ add_s01, add_s02, add_s03,
                              add_ncols, add_nrows, add_nchannels, add_nsamples,
                              eps, stream);
    });
}

void ggml_cuda_op_rms_norm_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * grad  = dst->src[0]; // gradients
    const ggml_tensor * src0f = dst->src[1]; // src0 from forward pass

    const float * grad_d  = (const float *) grad->data;
    const float * src0f_d = (const float *) src0f->data;
    float       * dst_d   = (float       *) dst->data;

    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(ggml_is_contiguous(grad));

    GGML_ASSERT( grad->type == GGML_TYPE_F32);
    GGML_ASSERT(src0f->type == GGML_TYPE_F32);
    GGML_ASSERT(  dst->type == GGML_TYPE_F32);

    const int64_t ne00 = src0f->ne[0];
    const int64_t nrows = ggml_nrows(src0f);

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    rms_norm_back_f32_cuda(grad_d, src0f_d, dst_d, ne00, nrows, eps, stream);
}

void ggml_cuda_op_l2_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *) src0->data;
    float * dst_d = (float *) dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_UNARY_OP_LOCALS;

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const size_t ts0 = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == ts0);
    const int64_t s01 = nb01 / ts0;
    const int64_t s02 = nb02 / ts0;
    const int64_t s03 = nb03 / ts0;

    l2_norm_f32_cuda(src0_d, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream);
}

// Gemma 4 MoE layer tail in one launch (one block per row, ncols <= 3*1024):
//   mlp = rms_norm(x1)*w1 ; comb = rms_norm(x2)*w2 + mlp ; res = rms_norm(comb)*w3 + resid ; dst = res * layer_scalar
// Same per-thread partial sums, same warp/block reduction (float2 reduce is component-wise identical) and same
// expression forms (fused multiply-add where the unfused rms_norm+mul+add kernel contracts) as the 4 unfused kernels.
// vec: the unfused norms take the float4 path of rms_norm_f32 (1024 threads, one float4 per thread, 512 < ncols/4 <= 1024),
// so each thread owns 4 consecutive columns and sums their squares in that kernel's expression order.
template <int block_size, bool next_norm, bool quant, bool vec>
static __global__ void __launch_bounds__(block_size) tail_fused_f32(
        const float * x1, const float * w1, const float * x2, const float * w2, const float * w3,
        const float * resid, const float * lscale, float * dst, const float * w4, float * dst4, block_q8_1 * q8, const int ne0_pad,
        const int ncols, const int64_t x1_stride, const int64_t x2_stride, const int64_t resid_stride, const float eps) {
    ggml_cuda_pdl_lc();
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ float2 s_sum2[32];
    __shared__ float  s_sum1[32];
    __shared__ float  s_sum4[32];

    ggml_cuda_pdl_sync();

    const float * x1r = x1 + row*x1_stride;
    const float * x2r = x2 + row*x2_stride;
    const float * rr  = resid + row*resid_stride;
    float *       dr  = dst + (int64_t) row*ncols;

    if constexpr (vec) {
        static_assert(block_size == 1024, "the float4 rms_norm path uses 1024 threads for 512 < ncols/4 <= 1024");
        const int  n4 = ncols / 4;
        const bool on = tid < n4;
        float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 b = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float t1 = 0.0f, t2 = 0.0f;
        if (on) {
            a = ((const float4 *) x1r)[tid];
            b = ((const float4 *) x2r)[tid];
            t1 = rms_norm_sumsq4(a);
            t2 = rms_norm_sumsq4(b);
        }
        const float2 r12 = block_reduce<block_reduce_method::SUM, block_size>(make_float2(t1, t2), s_sum2);
        const float scale1 = rms_norm_row_scale(r12.x, ncols, eps);
        const float scale2 = rms_norm_row_scale(r12.y, ncols, eps);

        float4 c = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float t3 = 0.0f;
        if (on) {
            const float4 v1 = ((const float4 *) w1)[tid];
            const float4 v2 = ((const float4 *) w2)[tid];
            c.x = __fmaf_rn(__fmul_rn(scale2, b.x), v2.x, __fmul_rn(__fmul_rn(scale1, a.x), v1.x));
            c.y = __fmaf_rn(__fmul_rn(scale2, b.y), v2.y, __fmul_rn(__fmul_rn(scale1, a.y), v1.y));
            c.z = __fmaf_rn(__fmul_rn(scale2, b.z), v2.z, __fmul_rn(__fmul_rn(scale1, a.z), v1.z));
            c.w = __fmaf_rn(__fmul_rn(scale2, b.w), v2.w, __fmul_rn(__fmul_rn(scale1, a.w), v1.w));
            t3 = rms_norm_sumsq4(c);
        }
        const float r3 = block_reduce<block_reduce_method::SUM, block_size>(t3, s_sum1);
        const float scale3 = rms_norm_row_scale(r3, ncols, eps);
        const float ls = lscale[0];
        float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float t4 = 0.0f;
        if (on) {
            const float4 v3 = ((const float4 *) w3)[tid];
            const float4 rv = ((const float4 *) rr)[tid];
            o.x = __fmul_rn(__fmaf_rn(__fmul_rn(scale3, c.x), v3.x, rv.x), ls);
            o.y = __fmul_rn(__fmaf_rn(__fmul_rn(scale3, c.y), v3.y, rv.y), ls);
            o.z = __fmul_rn(__fmaf_rn(__fmul_rn(scale3, c.z), v3.z, rv.z), ls);
            o.w = __fmul_rn(__fmaf_rn(__fmul_rn(scale3, c.w), v3.w, rv.w), ls);
            ((float4 *) dr)[tid] = o;
            if constexpr (next_norm) {
                t4 = rms_norm_sumsq4(o);
            }
        }
        if constexpr (next_norm) {
            const float r4 = block_reduce<block_reduce_method::SUM, block_size>(t4, s_sum4);
            const float scale4 = rms_norm_row_scale(r4, ncols, eps);
            float * d4 = dst4 + (int64_t) row*ncols;
            if (on) {
                const float4 v4 = ((const float4 *) w4)[tid];
                float4 y;
                y.x = __fmul_rn(__fmul_rn(scale4, o.x), v4.x);
                y.y = __fmul_rn(__fmul_rn(scale4, o.y), v4.y);
                y.z = __fmul_rn(__fmul_rn(scale4, o.z), v4.z);
                y.w = __fmul_rn(__fmul_rn(scale4, o.w), v4.w);
                ((float4 *) d4)[tid] = y;
            }
            if constexpr (quant) {
                // same q8_1 quantize as the scalar layout below; the row is read back from d4, written by this block
                __syncthreads();
#pragma unroll
                for (int k = 0; k < 3; ++k) {
                    const int col = tid + k*block_size;
                    if (col < ne0_pad) {
                        const float xi = col < ncols ? d4[col] : 0.0f;
                        float amax = fabsf(xi);
                        float sum  = xi;
                        amax = warp_reduce_max<QK8_1>(amax);
                        sum  = warp_reduce_sum<QK8_1>(sum);
                        const float  d = amax / 127.0f;
                        const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
                        const int64_t i_cont = (int64_t) row*ne0_pad + col;
                        const int64_t ib  = i_cont / QK8_1;
                        const int     iqs = i_cont % QK8_1;
                        q8[ib].qs[iqs] = q;
                        if (iqs == 0) {
                            q8[ib].ds = make_half2(d, sum);
                        }
                    }
                }
            }
        }
        return;
    }

    float a[3], b[3];
    float t1 = 0.0f, t2 = 0.0f;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int col = tid + k*block_size;
        if (col < ncols) {
            a[k] = x1r[col];
            b[k] = x2r[col];
            t1 += a[k] * a[k];
            t2 += b[k] * b[k];
        }
    }
    const float2 r12 = block_reduce<block_reduce_method::SUM, block_size>(make_float2(t1, t2), s_sum2);
    const float scale1 = rsqrtf(r12.x / ncols + eps);
    const float scale2 = rsqrtf(r12.y / ncols + eps);

    float c[3];
    float o[3];
    [[maybe_unused]] float y4[3];
    float t3 = 0.0f;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int col = tid + k*block_size;
        if (col < ncols) {
            const float mlp = __fmul_rn(__fmul_rn(scale1, a[k]), w1[col]);
            c[k] = __fmaf_rn(__fmul_rn(scale2, b[k]), w2[col], mlp);
            t3 += c[k] * c[k];
        }
    }
    const float r3 = block_reduce<block_reduce_method::SUM, block_size>(t3, s_sum1);
    const float scale3 = rsqrtf(r3 / ncols + eps);
    const float ls = lscale[0];
    float t4 = 0.0f;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int col = tid + k*block_size;
        if (col < ncols) {
            const float res = __fmaf_rn(__fmul_rn(scale3, c[k]), w3[col], rr[col]);
            o[k] = __fmul_rn(res, ls);
            dr[col] = o[k];
            if constexpr (next_norm) {
                t4 += o[k] * o[k];
            }
        }
    }
    if constexpr (next_norm) {
        // the next layer's attn_norm: rms_norm(l_out) * w4
        const float r4 = block_reduce<block_reduce_method::SUM, block_size>(t4, s_sum4);
        const float scale4 = rsqrtf(r4 / ncols + eps);
        float * d4 = dst4 + (int64_t) row*ncols;
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            const int col = tid + k*block_size;
            if (col < ncols) {
                y4[k] = __fmul_rn(__fmul_rn(scale4, o[k]), w4[col]);
                d4[col] = y4[k];
            }
        }
        if constexpr (quant) {
            // the q8_1 activation quantize of the normalized row (ggml_cuda_mul_mat_vec_q's quantize_q8_1<AOS>,
            // same expressions), padded to ne0_pad with zero blocks; one warp holds one 32-block (ncols % 32 == 0)
#pragma unroll
            for (int k = 0; k < 3; ++k) {
                const int col = tid + k*block_size;
                if (col < ne0_pad) {
                    const float xi = col < ncols ? y4[k] : 0.0f;
                    float amax = fabsf(xi);
                    float sum  = xi;
                    amax = warp_reduce_max<QK8_1>(amax);
                    sum  = warp_reduce_sum<QK8_1>(sum);
                    const float  d = amax / 127.0f;
                    const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
                    const int64_t i_cont = (int64_t) row*ne0_pad + col;
                    const int64_t ib  = i_cont / QK8_1;
                    const int     iqs = i_cont % QK8_1;
                    q8[ib].qs[iqs] = q;
                    if (iqs == 0) {
                        q8[ib].ds = make_half2(d, sum);
                    }
                }
            }
        }
    }
}

static __global__ void tail_verify_cmp_f32(const float * a, const float * b, const int64_t n, const int tag) {
    for (int64_t i = blockIdx.x*(int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x*blockDim.x) {
        if (__float_as_uint(a[i]) != __float_as_uint(b[i])) {
            printf("TAILVERIFY MISMATCH tag=%d i=%lld ref=%.9g fused=%.9g\n", tag, (long long) i, a[i], b[i]);
        }
    }
}

// whether rms_norm_f32_dispatch takes the float4 path for norm(x)*mul(+add) written to dst (same conditions as there)
static bool tail_norm_takes_vec(const ggml_tensor * x, const ggml_tensor * mul, const ggml_tensor * add, const ggml_tensor * dst) {
    const int64_t ncols = x->ne[0];
    bool vec = rms_norm_vector_enabled() && ncols % 4 == 0 && ncols > 0 && ((uintptr_t) dst->data & 15) == 0 &&
               ggml_cuda_is_aligned(x, 16) && mul->ne[0] == ncols && ggml_cuda_is_aligned(mul, 16);
    if (add) {
        vec = vec && add->ne[0] == ncols && ggml_cuda_is_aligned(add, 16);
    }
    return vec;
}

// The reduction order the unfused norms of this tail use: 1 = float4 path, 0 = scalar path, -1 = a mix or a block size
// the fused kernel does not reproduce (then it must not be fused, or it would not be bit-identical).
static int tail_fused_mode(ggml_tensor * const * nodes, int n_fused) {
    auto other = [](const ggml_tensor * t, const ggml_tensor * s) { return t->src[0] == s ? t->src[1] : t->src[0]; };
    const int64_t nc = nodes[0]->src[0]->ne[0];
    bool v[4];
    int  nv = 3;
    v[0] = tail_norm_takes_vec(nodes[0]->src[0], other(nodes[1], nodes[0]), nullptr, nodes[1]);
    v[1] = tail_norm_takes_vec(nodes[2]->src[0], other(nodes[3], nodes[2]), other(nodes[4], nodes[3]), nodes[4]);
    v[2] = tail_norm_takes_vec(nodes[5]->src[0], other(nodes[6], nodes[5]), other(nodes[7], nodes[6]), nodes[7]);
    if (n_fused == 11) {
        v[3] = tail_norm_takes_vec(nodes[9]->src[0], other(nodes[10], nodes[9]), nullptr, nodes[10]);
        nv = 4;
    }
    bool all = true, none = true;
    for (int k = 0; k < nv; ++k) {
        all  = all  &&  v[k];
        none = none && !v[k];
    }
    if (all) {
        return nc/4 > 512 && nc/4 <= 1024 ? 1 : -1;
    }
    if (none) {
        return nc >= 1024 && nc <= 3*1024 ? 0 : -1;
    }
    return -1;
}

// nodes: rms1, mul1, rms2, mul2, add2, rms3, mul3, add3, lscale_mul[, rms4, mul4 (next layer attn_norm) when n_fused == 11].
// verify_scratch != nullptr: write there (verify_scratch2 for the attn_norm output) instead of the graph tensors.
void ggml_cuda_op_tail_fused(ggml_backend_cuda_context & ctx, ggml_tensor * const * nodes, int n_fused,
                             float * verify_scratch, float * verify_scratch2, block_q8_1 * q8, int ne0_pad) {
    const ggml_tensor * rms1 = nodes[0]; const ggml_tensor * mul1 = nodes[1];
    const ggml_tensor * rms2 = nodes[2]; const ggml_tensor * mul2 = nodes[3];
    const ggml_tensor * rms3 = nodes[5]; const ggml_tensor * mul3 = nodes[6]; const ggml_tensor * add3 = nodes[7];
    ggml_tensor * out = nodes[8];
    const float * w1 = (const float *) (mul1->src[0] == rms1 ? mul1->src[1] : mul1->src[0])->data;
    const float * w2 = (const float *) (mul2->src[0] == rms2 ? mul2->src[1] : mul2->src[0])->data;
    const float * w3 = (const float *) (mul3->src[0] == rms3 ? mul3->src[1] : mul3->src[0])->data;
    const ggml_tensor * resid_t = add3->src[0] == mul3 ? add3->src[1] : add3->src[0];
    const ggml_tensor * ls_t    = out->src[0] == nodes[7] ? out->src[1] : out->src[0];
    const float * w4 = nullptr;
    float * dst4 = nullptr;
    if (n_fused == 11) {
        const ggml_tensor * mul4 = nodes[10];
        w4   = (const float *) (mul4->src[0] == nodes[9] ? mul4->src[1] : mul4->src[0])->data;
        dst4 = verify_scratch2 ? verify_scratch2 : (float *) mul4->data;
    }
    float eps;
    memcpy(&eps, rms1->op_params, sizeof(float));
    const int ncols = rms1->src[0]->ne[0];
    const int nrows = rms1->src[0]->ne[1];
    const dim3 blocks_num(nrows, 1, 1);
    const dim3 block_dims(1024, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params{ blocks_num, block_dims, 0, ctx.stream() };
    float * dst = verify_scratch ? verify_scratch : (float *) out->data;
    const int64_t s1 = rms1->src[0]->nb[1] / sizeof(float);
    const int64_t s2 = rms2->src[0]->nb[1] / sizeof(float);
    const int64_t sr = resid_t->nb[1] / sizeof(float);
    const int mode = tail_fused_mode(nodes, n_fused);
    GGML_ASSERT(mode >= 0);
#define TAIL_FUSED_LAUNCH(NEXT, QUANT, VEC) \
        ggml_cuda_kernel_launch(tail_fused_f32<1024, NEXT, QUANT, VEC>, launch_params, \
            (const float *) rms1->src[0]->data, w1, (const float *) rms2->src[0]->data, w2, w3, \
            (const float *) resid_t->data, (const float *) ls_t->data, dst, w4, dst4, q8, ne0_pad, ncols, s1, s2, sr, eps)
    if (n_fused == 11 && q8) {
        if (mode == 1) { TAIL_FUSED_LAUNCH(true, true, true); } else { TAIL_FUSED_LAUNCH(true, true, false); }
    } else if (n_fused == 11) {
        if (mode == 1) { TAIL_FUSED_LAUNCH(true, false, true); } else { TAIL_FUSED_LAUNCH(true, false, false); }
    } else {
        if (mode == 1) { TAIL_FUSED_LAUNCH(false, false, true); } else { TAIL_FUSED_LAUNCH(false, false, false); }
    }
#undef TAIL_FUSED_LAUNCH
}

bool ggml_cuda_tail_fused_exact(ggml_tensor * const * nodes, int n_fused) {
    return tail_fused_mode(nodes, n_fused) >= 0;
}

void ggml_cuda_op_tail_verify_cmp(ggml_backend_cuda_context & ctx, const ggml_tensor * out, const float * scratch, int tag) {
    tail_verify_cmp_f32<<<8, 256, 0, ctx.stream()>>>((const float *) out->data, scratch, ggml_nelements(out), tag);
}

static __global__ void tail_verify_cmp_words(const int * a, const int * b, const int64_t n, const int tag) {
    for (int64_t i = blockIdx.x*(int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x*blockDim.x) {
        if (a[i] != b[i]) {
            printf("TAILVERIFY MISMATCH q8 tag=%d word=%lld ref=%08x fused=%08x\n", tag, (long long) i, (unsigned) a[i], (unsigned) b[i]);
        }
    }
}

void ggml_cuda_op_tail_verify_cmp_q8(ggml_backend_cuda_context & ctx, const void * ref, const void * fused, size_t nbytes, int tag) {
    tail_verify_cmp_words<<<8, 256, 0, ctx.stream()>>>((const int *) ref, (const int *) fused, (int64_t) (nbytes/4), tag);
}

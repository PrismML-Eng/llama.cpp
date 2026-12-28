// PTQ1_G mat-vec on Prism's planar-transposed (PT) Q8_1 activation layout (see mmvq-ptq1_0.cuh).
// Plane t (0..7) is chunk t (16 consecutive weights), so each plane multiplies by one gain value.
#pragma once

#include "mmvq-ptq1_0.cuh"

static __device__ __forceinline__ int ptq1_g_sum_int4(const int4 & v) {
    int s = ggml_cuda_dp4a(0x01010101, v.x, 0);
    s     = ggml_cuda_dp4a(0x01010101, v.y, s);
    s     = ggml_cuda_dp4a(0x01010101, v.z, s);
    return  ggml_cuda_dp4a(0x01010101, v.w, s);
}

template <int ncols, int nrows>
static __device__ __forceinline__ void ptq1_g_pt_block_dot(
        const block_ptq1_g * const (&bq)[nrows],
        const char * const (&ycol)[ncols],
        const int kbx, const int nblk,
        float (&result)[ncols][nrows]) {
    int4 dsraw[ncols];
#pragma unroll
    for (int j = 0; j < ncols; ++j) {
        dsraw[j] = *((const int4 *) ycol[j] + 8*nblk + kbx);
    }

    uint32_t g16[nrows];
    float    dscale[nrows];

#pragma unroll
    for (int i = 0; i < nrows; ++i) {
        g16[i]    = (uint32_t) bq[i]->g[0] | ((uint32_t) bq[i]->g[1] << 8);
        dscale[i] = ptq1_g_scale_ldg(bq[i]->s);
    }

    float acc[ncols][nrows];
    float sub_acc[ncols][nrows];
#pragma unroll
    for (int j = 0; j < ncols; ++j) {
#pragma unroll
        for (int i = 0; i < nrows; ++i) {
            acc[j][i]     = 0.0f;
            sub_acc[j][i] = 0.0f;
        }
    }

    auto fold_chunk = [&](const int c, const int (&sumq)[ncols][nrows], const int (&suma)[ncols]) {
#pragma unroll
        for (int i = 0; i < nrows; ++i) {
            const float gain = ptq1_g_gain_sel((g16[i] >> (2*c)) & 3u);
#pragma unroll
            for (int j = 0; j < ncols; ++j) {
                sub_acc[j][i] = __fmaf_rn(gain, (float) (sumq[j][i] - suma[j]), sub_acc[j][i]);
            }
        }
    };

    auto fold_sub = [&](const int k) {
#pragma unroll
        for (int j = 0; j < ncols; ++j) {
            const half2 ds = ((const half2 *) &dsraw[j])[k];
            const float d8 = __low2float(ds);
#pragma unroll
            for (int i = 0; i < nrows; ++i) {
                acc[j][i]     = __fmaf_rn(d8, sub_acc[j][i], acc[j][i]);
                sub_acc[j][i] = 0.0f;
            }
        }
    };

    // Chunks 0..4: qs[0..15] digits t = 0..4 -> planes 0..4 (scoped to keep register live range small)
    {
        uint32_t vlo[nrows][4];
        uint32_t vhi[nrows][4];
#pragma unroll
        for (int i = 0; i < nrows; ++i) {
            const uintptr_t addr  = (uintptr_t) bq[i];
            const uint32_t  shift = (uint32_t) (addr & 3u) * 8u;
            const uint32_t * a    = (const uint32_t *) (addr & ~(uintptr_t) 3u);
            const uint32_t a0 = a[0], a1 = a[1], a2 = a[2], a3 = a[3], a4 = a[4];
            const uint32_t w0 = __funnelshift_r(a0, a1, shift);
            const uint32_t w1 = __funnelshift_r(a1, a2, shift);
            const uint32_t w2 = __funnelshift_r(a2, a3, shift);
            const uint32_t w3 = __funnelshift_r(a3, a4, shift);
            vlo[i][0] = __byte_perm(w0, 0, 0x4140); vhi[i][0] = __byte_perm(w0, 0, 0x4342);
            vlo[i][1] = __byte_perm(w1, 0, 0x4140); vhi[i][1] = __byte_perm(w1, 0, 0x4342);
            vlo[i][2] = __byte_perm(w2, 0, 0x4140); vhi[i][2] = __byte_perm(w2, 0, 0x4342);
            vlo[i][3] = __byte_perm(w3, 0, 0x4140); vhi[i][3] = __byte_perm(w3, 0, 0x4342);
        }
#pragma unroll
        for (int t = 0; t < 5; ++t) {
            int4 u[ncols];
            int  suma[ncols];
            int  sumq[ncols][nrows];
#pragma unroll
            for (int j = 0; j < ncols; ++j) {
                u[j]    = *((const int4 *) ycol[j] + t*nblk + kbx);
                suma[j] = ptq1_g_sum_int4(u[j]);
#pragma unroll
                for (int i = 0; i < nrows; ++i) {
                    sumq[j][i] = 0;
                }
            }
#pragma unroll
            for (int i = 0; i < nrows; ++i) {
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const uint32_t q = ptq1_0_trit_step(vlo[i][g], vhi[i][g]);
#pragma unroll
                    for (int j = 0; j < ncols; ++j) {
                        sumq[j][i] = ggml_cuda_dp4a_us(q, int4_at(u[j], g), sumq[j][i]);
                    }
                }
            }
            fold_chunk(t, sumq, suma);
            if (t == 1) {
                fold_sub(0); // chunks 0, 1 done (elems 0..31)
            }
            if (t == 3) {
                fold_sub(1); // chunks 2, 3 done (elems 32..63)
            }
        }
    }

    // Chunks 5..7: qs[16..23] digits t = 0..4 (planes 5, 6, low half of 7) + qh (high half of 7)
    uint32_t vlo2[nrows][2];
    uint32_t vhi2[nrows][2];
#pragma unroll
    for (int i = 0; i < nrows; ++i) {
        const uintptr_t addr  = (uintptr_t) bq[i];
        const uint32_t  shift = (uint32_t) (addr & 3u) * 8u;
        const uint32_t * a    = (const uint32_t *) (addr & ~(uintptr_t) 3u);
        const uint32_t a4 = a[4], a5 = a[5], a6 = a[6];
        const uint32_t w4 = __funnelshift_r(a4, a5, shift);
        const uint32_t w5 = __funnelshift_r(a5, a6, shift);
        vlo2[i][0] = __byte_perm(w4, 0, 0x4140); vhi2[i][0] = __byte_perm(w4, 0, 0x4342);
        vlo2[i][1] = __byte_perm(w5, 0, 0x4140); vhi2[i][1] = __byte_perm(w5, 0, 0x4342);
    }

    int4 u2[ncols];
    int  suma2[ncols];
    int  sumq2[ncols][nrows];
#pragma unroll
    for (int j = 0; j < ncols; ++j) {
#pragma unroll
        for (int i = 0; i < nrows; ++i) {
            sumq2[j][i] = 0;
        }
    }
#pragma unroll
    for (int t = 0; t < 5; ++t) {
        if (t % 2 == 0) {
#pragma unroll
            for (int j = 0; j < ncols; ++j) {
                u2[j]    = *((const int4 *) ycol[j] + (5 + t/2)*nblk + kbx);
                suma2[j] = ptq1_g_sum_int4(u2[j]);
#pragma unroll
                for (int i = 0; i < nrows; ++i) {
                    sumq2[j][i] = 0;
                }
            }
        }
#pragma unroll
        for (int i = 0; i < nrows; ++i) {
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                const uint32_t q = ptq1_0_trit_step(vlo2[i][g], vhi2[i][g]);
                const int w      = 20 + 2*t + g;
#pragma unroll
                for (int j = 0; j < ncols; ++j) {
                    sumq2[j][i] = ggml_cuda_dp4a_us(q, int4_at(u2[j], w & 3), sumq2[j][i]);
                }
            }
        }
        if (t == 1) {
            fold_chunk(5, sumq2, suma2);
            fold_sub(2); // chunks 4, 5 done (elems 64..95)
        }
        if (t == 3) {
            fold_chunk(6, sumq2, suma2); // chunk 6 done (elems 96..111)
        }
    }

#pragma unroll
    for (int i = 0; i < nrows; ++i) {
        uint32_t v = (uint32_t) bq[i]->qh[0] | ((uint32_t) bq[i]->qh[1] << 16);
#pragma unroll
        for (int t = 0; t < 4; t += 2) {
            const uint32_t w0 = v * 3;
            v                 = w0 & 0x00FF00FF;
            const uint32_t w1 = v * 3;
            v                 = w1 & 0x00FF00FF;
            const uint32_t q  = __byte_perm(w0, w1, 0x7531);
#pragma unroll
            for (int j = 0; j < ncols; ++j) {
                sumq2[j][i] = ggml_cuda_dp4a_us(q, int4_at(u2[j], 2 + t/2), sumq2[j][i]);
            }
        }
    }
    fold_chunk(7, sumq2, suma2);
    fold_sub(3); // chunks 6, 7 done (elems 96..127)

#pragma unroll
    for (int j = 0; j < ncols; ++j) {
#pragma unroll
        for (int i = 0; i < nrows; ++i) {
            result[j][i] = __fmul_rn(dscale[i], acc[j][i]);
        }
    }
}

template <int ncols, int ROWS>
__launch_bounds__(PTQ1_0_PT_THREADS, (ncols <= 2 ? 4 : (ncols <= 4 ? PTQ1_0_PT_MINB_34 : 2)))
static __global__ void mul_mat_vec_ptq1_g_pt(
        const void * vx_, const void * vy_, float * dst_, const float * out_scale_,
        const int ncols_x, const int nrows_x, const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int rows_per_cta, const uint3 bpr_fd, const uint3 rpc_fd) {
    const void * GGML_CUDA_RESTRICT vx  = vx_;
    const void * GGML_CUDA_RESTRICT vy  = vy_;
    float      * GGML_CUDA_RESTRICT dst = dst_;
    ggml_cuda_pdl_sync();

    extern __shared__ float partials[]; // [ncols][rows_per_cta][bpr + 1]
    const int bpr  = ncols_x / QK_PTQ1_G;
    const int bprp = bpr + 1;
    const int nblk = ptq1_0_pt_nblk(ncols_x);
    const int row0 = rows_per_cta * blockIdx.x;
    const int tid  = threadIdx.x;
    const int n_rows_cta = min(rows_per_cta, nrows_x - row0);

    const char * ycol[ncols];
#pragma unroll
    for (int j = 0; j < ncols; ++j) {
        ycol[j] = (const char *) ((const block_q8_1 *) vy + j*stride_col_y);
    }

    const int n_items = (rows_per_cta / ROWS) * bpr;
    for (int idx = tid; idx < n_items; idx += PTQ1_0_PT_THREADS) {
        const int rg  = fastdiv((uint32_t) idx, bpr_fd);
        const int kbx = idx - rg*bpr;

        const block_ptq1_g * bq[ROWS];
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            int r = rg*ROWS + i;
            r = r < n_rows_cta ? r : n_rows_cta - 1;
            bq[i] = (const block_ptq1_g *) vx + (int64_t) (row0 + r)*stride_row_x + kbx;
        }
        float dots[ncols][ROWS];
        ptq1_g_pt_block_dot<ncols, ROWS>(bq, ycol, kbx, nblk, dots);
#pragma unroll
        for (int j = 0; j < ncols; ++j) {
#pragma unroll
            for (int i = 0; i < ROWS; ++i) {
                partials[(j*rows_per_cta + rg*ROWS + i)*bprp + kbx] = dots[j][i];
            }
        }
    }

    __syncthreads();

    for (int p = tid; p < rows_per_cta*ncols; p += PTQ1_0_PT_THREADS) {
        const int j   = fastdiv((uint32_t) p, rpc_fd);
        const int r   = p - j*rows_per_cta;
        const int row = row0 + r;
        const float * src = partials + (j*rows_per_cta + r)*bprp;

        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        int kbx = 0;
        for (; kbx + 4 <= bpr; kbx += 4) {
            s0 += src[kbx + 0]; s1 += src[kbx + 1]; s2 += src[kbx + 2]; s3 += src[kbx + 3];
        }
        for (; kbx < bpr; ++kbx) {
            s0 += src[kbx];
        }
        if (row < nrows_x) {
            float val = (s0 + s1) + (s2 + s3);
            if (out_scale_ != nullptr) {
                val *= out_scale_[row];
            }
            dst[j*stride_col_dst + row] = val;
        }
    }
}

template <int ncols, int ROWS = ptq1_0_pt_rows_per_item(ncols)>
static void mul_mat_vec_ptq1_g_pt_launch(
        const void * vx, const void * vy, float * dst,
        const int ncols_x, const int nrows_x, const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        cudaStream_t stream) {
    const int bpr = ncols_x / QK_PTQ1_G;
    const int rows_per_cta = ptq1_0_pt_rows_per_cta(bpr, ncols, nrows_x, ROWS);
    const uint3 bpr_fd = init_fastdiv_values((uint32_t) bpr);
    const uint3 rpc_fd = init_fastdiv_values((uint32_t) rows_per_cta);
    const dim3 block_nums((nrows_x + rows_per_cta - 1) / rows_per_cta, 1, 1);
    const dim3 block_dims(PTQ1_0_PT_THREADS, 1, 1);
    const size_t smem = ptq1_0_pt_smem_bytes(bpr, ncols, nrows_x, ROWS, false);
    const ggml_cuda_kernel_launch_params lp = ggml_cuda_kernel_launch_params(block_nums, block_dims, smem, stream);
    ggml_cuda_kernel_launch(mul_mat_vec_ptq1_g_pt<ncols, ROWS>, lp,
        vx, vy, dst, g_ggml_cuda_ptq1_g_out_scale, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst, rows_per_cta, bpr_fd, rpc_fd);
}

static bool mul_mat_vec_ptq1_g_pt_switch(
        const void * vx, const void * vy, float * dst,
        const int ncols_x, const int nrows_x, const int ncols_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_dst, const int nsamples_dst, cudaStream_t stream) {
    if (!ptq1_0_pt_enabled() || nchannels_dst != 1 || nsamples_dst != 1 || ncols_x % QK_PTQ1_G != 0 ||
        ncols_dst < 1 || ncols_dst > PTQ1_0_PT_MAX_COLS) {
        return false;
    }
    const int device = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[device].cc;
    const int rows_per_item = ptq1_0_pt_rows_per_item_for_cc(ncols_dst, cc, false);
    const size_t smem = ptq1_0_pt_smem_bytes(ncols_x / QK_PTQ1_G, ncols_dst, nrows_x, rows_per_item, false);
    if (smem > ggml_cuda_info().devices[device].smpb) {
        return false;
    }
    switch (ncols_dst) {
        case 1:
            if (rows_per_item == PTQ1_0_PT_ROWS_1) {
                mul_mat_vec_ptq1_g_pt_launch<1, PTQ1_0_PT_ROWS_1>(vx, vy, dst, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst, stream);
            } else {
                mul_mat_vec_ptq1_g_pt_launch<1, 4>(vx, vy, dst, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst, stream);
            }
            break;
        case 2: mul_mat_vec_ptq1_g_pt_launch<2>(vx, vy, dst, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst, stream); break;
        case 3: mul_mat_vec_ptq1_g_pt_launch<3>(vx, vy, dst, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst, stream); break;
        case 4: mul_mat_vec_ptq1_g_pt_launch<4>(vx, vy, dst, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst, stream); break;
        case 5: mul_mat_vec_ptq1_g_pt_launch<5>(vx, vy, dst, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst, stream); break;
        case 6: mul_mat_vec_ptq1_g_pt_launch<6>(vx, vy, dst, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst, stream); break;
        case 7: mul_mat_vec_ptq1_g_pt_launch<7>(vx, vy, dst, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst, stream); break;
        case 8: mul_mat_vec_ptq1_g_pt_launch<8>(vx, vy, dst, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst, stream); break;
        default: return false;
    }
    return true;
}

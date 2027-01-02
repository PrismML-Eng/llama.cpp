#pragma once

#include "ggml-common.h"
#include "convert.cuh"

static __device__ __forceinline__ int best_index_int8(int n, const int8_t * val, float x) {
    if (x <= val[0]) return 0;
    if (x >= val[n-1]) return n-1;
    int ml = 0, mu = n-1;
    while (mu-ml > 1) {
        int mav = (ml+mu)/2;
        if (x < val[mav]) mu = mav; else ml = mav;
    }
    return x - val[mu-1] < val[mu] - x ? mu-1 : mu;
}

static __device__ void quantize_f32_q4_0_block(const float * __restrict__ x, block_q4_0 * __restrict__ y, const float p_lo, const float p_hi) {
    (void)p_lo; (void)p_hi;
    float amax = 0.0f;
    float vmax = 0.0f;

    for (int j = 0; j < QK4_0; ++j) {
        const float v = x[j];
        if (amax < fabsf(v)) {
            amax = fabsf(v);
            vmax = v;
        }
    }

    const float d  = vmax / -8;
    const float id = d ? 1.0f/d : 0.0f;

    y->d = d;

    for (int j = 0; j < QK4_0/2; ++j) {
        const float x0 = x[0       + j]*id;
        const float x1 = x[QK4_0/2 + j]*id;

        const uint8_t xi0 = min(15, (int8_t)(x0 + 8.5f));
        const uint8_t xi1 = min(15, (int8_t)(x1 + 8.5f));

        y->qs[j]  = xi0;
        y->qs[j] |= xi1 << 4;
    }
}

static __device__ void quantize_f32_q4_1_block(const float * __restrict__ x, block_q4_1 * __restrict__ y, const float p_lo, const float p_hi) {
    (void)p_lo; (void)p_hi;
    float vmin = FLT_MAX;
    float vmax = -FLT_MAX;

    for (int j = 0; j < QK4_1; ++j) {
        const float v = x[j];
        if (v < vmin) vmin = v;
        if (v > vmax) vmax = v;
    }

    const float d  = (vmax - vmin) / ((1 << 4) - 1);
    const float id = d ? 1.0f/d : 0.0f;

    y->dm.x = d;
    y->dm.y = vmin;

    for (int j = 0; j < QK4_1/2; ++j) {
        const float x0 = (x[0       + j] - vmin)*id;
        const float x1 = (x[QK4_1/2 + j] - vmin)*id;

        const uint8_t xi0 = min(15, (int8_t)(x0 + 0.5f));
        const uint8_t xi1 = min(15, (int8_t)(x1 + 0.5f));

        y->qs[j]  = xi0;
        y->qs[j] |= xi1 << 4;
    }
}

static __device__ void quantize_f32_q5_0_block(const float * __restrict__ x, block_q5_0 * __restrict__ y, const float p_lo, const float p_hi) {
    (void)p_lo; (void)p_hi;
    float amax = 0.0f;
    float vmax = 0.0f;

    for (int j = 0; j < QK5_0; ++j) {
        const float v = x[j];
        if (amax < fabsf(v)) {
            amax = fabsf(v);
            vmax = v;
        }
    }

    const float d  = vmax / -16;
    const float id = d ? 1.0f/d : 0.0f;

    y->d = d;

    uint32_t qh = 0;
    for (int j = 0; j < QK5_0/2; ++j) {
        const float x0 = x[0       + j]*id;
        const float x1 = x[QK5_0/2 + j]*id;

        const uint8_t xi0 = min(31, (int8_t)(x0 + 16.5f));
        const uint8_t xi1 = min(31, (int8_t)(x1 + 16.5f));

        y->qs[j]  = (xi0 & 0xf) | ((xi1 & 0xf) << 4);
        qh |= ((xi0 & 0x10u) >> 4) << (j + 0);
        qh |= ((xi1 & 0x10u) >> 4) << (j + QK5_0/2);
    }
    memcpy(y->qh, &qh, sizeof(qh));
}

static __device__ void quantize_f32_q5_1_block(const float * __restrict__ x, block_q5_1 * __restrict__ y, const float p_lo, const float p_hi) {
    (void)p_lo; (void)p_hi;
    float min = x[0];
    float max = x[0];

    for (int j = 1; j < QK5_1; ++j) {
        const float v = x[j];
        min = v < min ? v : min;
        max = v > max ? v : max;
    }

    const float d  = (max - min) / 31;
    const float id = d ? 1.0f/d : 0.0f;

    y->dm.x = d;
    y->dm.y = min;

    uint32_t qh = 0;
    for (int j = 0; j < QK5_1/2; ++j) {
        const float x0 = (x[0       + j] - min)*id;
        const float x1 = (x[QK5_1/2 + j] - min)*id;

        const uint8_t xi0 = (uint8_t)(x0 + 0.5f);
        const uint8_t xi1 = (uint8_t)(x1 + 0.5f);

        y->qs[j]  = (xi0 & 0xf) | ((xi1 & 0xf) << 4);
        qh |= ((xi0 & 0x10u) >> 4) << (j + 0);
        qh |= ((xi1 & 0x10u) >> 4) << (j + QK5_1/2);
    }
    memcpy(y->qh, &qh, sizeof(qh));
}

static __device__ void quantize_f32_q8_0_block(const float * __restrict__ x, block_q8_0 * __restrict__ y, const float p_lo, const float p_hi) {
    (void)p_lo; (void)p_hi;
    float amax = 0.0f; // absolute max

    for (int j = 0; j < QK8_0; j++) {
        const float v = x[j];
        amax = fmaxf(amax, fabsf(v));
    }

    const float d = amax / ((1 << 7) - 1);
    const float id = d ? 1.0f/d : 0.0f;

    y->d = d;

    for (int j = 0; j < QK8_0; ++j) {
        const float x0 = x[j]*id;
        y->qs[j] = roundf(x0);
    }
}

static __device__ void quantize_f32_iq4_nl_block(const float * __restrict__ x, block_iq4_nl * __restrict__ y, const float p_lo, const float p_hi) {
    (void)p_lo; (void)p_hi;
    float amax = 0.0f;
    float vmax = 0.0f;

    for (int j = 0; j < QK4_NL; ++j) {
        const float v = x[j];
        if (amax < fabsf(v)) {
            amax = fabsf(v);
            vmax = v;
        }
    }

    float d = vmax / kvalues_iq4nl[0];
    const float id = d ? 1.0f/d : 0.0f;

    float sumqx = 0, sumq2 = 0;
    for (int j = 0; j < QK4_NL/2; ++j) {
        const float x0 = x[0        + j]*id;
        const float x1 = x[QK4_NL/2 + j]*id;
        const uint8_t xi0 = best_index_int8(16, kvalues_iq4nl, x0);
        const uint8_t xi1 = best_index_int8(16, kvalues_iq4nl, x1);
        y->qs[j] = xi0 | (xi1 << 4);
        const float v0 = kvalues_iq4nl[xi0];
        const float v1 = kvalues_iq4nl[xi1];
        const float w0 = x[0        + j]*x[0        + j];
        const float w1 = x[QK4_NL/2 + j]*x[QK4_NL/2 + j];
        sumqx += w0*v0*x[j] + w1*v1*x[QK4_NL/2 + j];
        sumq2 += w0*v0*v0 + w1*v1*v1;
    }

    y->d = sumq2 > 0 ? sumqx/sumq2 : d;
}

// PQ2_0M: outlier-aware (robust) range quantization, matching the CPU reference
// (quantize_row_pq2_0m_ref) and the Vulkan kernel: the block range [vmin, vmax]
// is taken from the percentiles [p_lo, p_hi] (default p2/p98; the KV-cache path
// passes the range via the dst op params, set from --kv-pq2-lo/--kv-pq2-hi)
// instead of the full min/max, so extreme
// values do not dominate the scale d. Values outside [p_lo, p_hi] are clipped
// to the block boundaries. Dequantization is unchanged: y = m + q * d, with
// levels {p_lo, p_lo + d, p_lo + 2d, p_hi}.
//
// Only the (lo_idx + 1) smallest and (QK_PQ2_0 - hi_idx) largest values are
// needed as order statistics, so stream the block once, keeping the top K
// smallest and largest in small fixed buffers: O(N) single pass, no sort.
// K = 8 covers percentiles up to p6.25/p93.75; beyond that the buffers are
// clamped (nobody wants to clip more than 6.25% of a 2-bit block). The common
// p2/p98 case (lo_k = hi_k = 3) uses a register-only 3-element fast path.
static __device__ void quantize_f32_pq2_0m_block(const float * __restrict__ x, block_pq2_0m * __restrict__ y, const float p_lo, const float p_hi) {
    const int qk = QK_PQ2_0;

    const int lo_idx = (int)ceilf(p_lo * (float)qk) - 1;
    const int hi_idx = (int)ceilf(p_hi * (float)qk) - 1;
    const int lo_idx_c = lo_idx < 0 ? 0 : (lo_idx >= qk ? qk - 1 : lo_idx);
    const int hi_idx_c = hi_idx >= qk ? qk - 1 : (hi_idx < 0 ? 0 : hi_idx);

    const int K = 8; // buffer size: covers percentiles up to p6.25 / p93.75
    const int lo_k = lo_idx_c + 1 < K ? lo_idx_c + 1 : K;
    const int hi_k = qk - hi_idx_c < K ? qk - hi_idx_c : K;

    float vmin, vmax;
    if (lo_idx_c == 0 && hi_idx_c == qk - 1) {
        // degenerate (p_lo == 0, p_hi == 1): full range -> single min/max pass
        vmin = 1.0f / 0.0f;
        vmax = -vmin;
        for (int j = 0; j < qk; ++j) {
            const float v = x[j];
            if (v < vmin) vmin = v;
            if (v > vmax) vmax = v;
        }
    } else if (lo_k <= 3 && hi_k <= 3) {
        // register-only 3-element fast path (default p2/p98 -> lo_k = hi_k = 3):
        // track the 3 smallest (ascending) and 3 largest (descending) in scalar
        // variables -- no dynamic array indexing.
        float lo0 = 1.0f / 0.0f, lo1 = 1.0f / 0.0f, lo2 = 1.0f / 0.0f;
        float hi0 = -1.0f / 0.0f, hi1 = -1.0f / 0.0f, hi2 = -1.0f / 0.0f;
        for (int j = 0; j < qk; ++j) {
            const float v = x[j];
            // track 3 smallest: lo0 <= lo1 <= lo2
            if (v < lo2) {
                if (v < lo1) {
                    if (v < lo0) { lo2 = lo1; lo1 = lo0; lo0 = v; }
                    else         { lo2 = lo1; lo1 = v; }
                } else {
                    lo2 = v;
                }
            }
            // track 3 largest: hi0 >= hi1 >= hi2
            if (v > hi2) {
                if (v > hi1) {
                    if (v > hi0) { hi2 = hi1; hi1 = hi0; hi0 = v; }
                    else         { hi2 = hi1; hi1 = v; }
                } else {
                    hi2 = v;
                }
            }
        }
        vmin = (lo_k == 1) ? lo0 : (lo_k == 2) ? lo1 : lo2;
        vmax = (hi_k == 1) ? hi0 : (hi_k == 2) ? hi1 : hi2;
    } else {
        // streaming top-K: lo_buf holds the K smallest (ascending),
        // hi_buf holds the K largest (descending)
        float lo_buf[K];
        float hi_buf[K];
        for (int j = 0; j < K; ++j) {
            lo_buf[j] = 1.0f / 0.0f;
            hi_buf[j] = -1.0f / 0.0f;
        }
        for (int j = 0; j < qk; ++j) {
            const float v = x[j];
            // lo_buf (ascending): insert v if it is among the K smallest,
            // dropping the largest (lo_buf[K-1])
            if (v < lo_buf[K - 1]) {
                int pos = K - 1;
                while (pos > 0 && lo_buf[pos - 1] > v) {
                    lo_buf[pos] = lo_buf[pos - 1];
                    --pos;
                }
                lo_buf[pos] = v;
            }
            // hi_buf (descending): insert v if it is among the K largest,
            // dropping the smallest (hi_buf[K-1])
            if (v > hi_buf[K - 1]) {
                int pos = K - 1;
                while (pos > 0 && hi_buf[pos - 1] < v) {
                    hi_buf[pos] = hi_buf[pos - 1];
                    --pos;
                }
                hi_buf[pos] = v;
            }
        }
        vmin = lo_buf[lo_k - 1];
        vmax = hi_buf[hi_k - 1];
    }

    const float d = (vmax - vmin) / 3.0f;
    const float id = d > 0.0f ? 1.0f / d : 0.0f;
    y->d = d;
    y->m = vmin;
    for (int j = 0; j < QK_PQ2_0 / 4; ++j) {
        uint8_t byte = 0;
        for (int k = 0; k < 4; ++k) {
            const float xv = (x[j * 4 + k] - vmin) * id;
            int q = (int)roundf(xv);
            if (q < 0) q = 0;
            if (q > 3) q = 3;
            byte |= (uint8_t)q << (k * 2);
        }
        y->qs[j] = byte;
    }
}

// Wrapper functions for cpy.cu compatibility
static __device__ void cpy_blck_f32_q4_0(const char * cxi, char * cdsti) {
    quantize_f32_q4_0_block((const float *)cxi, (block_q4_0 *)cdsti, 0.0f, 0.0f);
}

static __device__ void cpy_blck_f32_q4_1(const char * cxi, char * cdsti) {
    quantize_f32_q4_1_block((const float *)cxi, (block_q4_1 *)cdsti, 0.0f, 0.0f);
}

static __device__ void cpy_blck_f32_q5_0(const char * cxi, char * cdsti) {
    quantize_f32_q5_0_block((const float *)cxi, (block_q5_0 *)cdsti, 0.0f, 0.0f);
}

static __device__ void cpy_blck_f32_q5_1(const char * cxi, char * cdsti) {
    quantize_f32_q5_1_block((const float *)cxi, (block_q5_1 *)cdsti, 0.0f, 0.0f);
}

static __device__ void cpy_blck_f32_q8_0(const char * cxi, char * cdsti) {
    quantize_f32_q8_0_block((const float *)cxi, (block_q8_0 *)cdsti, 0.0f, 0.0f);
}

static __device__ void cpy_blck_f32_iq4_nl(const char * cxi, char * cdsti) {
    quantize_f32_iq4_nl_block((const float *)cxi, (block_iq4_nl *)cdsti, 0.0f, 0.0f);
}

template<typename src_t, typename dst_t>
static __device__ void cpy_1_scalar(const char * cxi, char * cdsti) {
    *(dst_t *) cdsti = ggml_cuda_cast<dst_t>(*(const src_t *) cxi);
}

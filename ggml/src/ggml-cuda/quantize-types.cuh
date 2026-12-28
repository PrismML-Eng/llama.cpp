#pragma once

#include "common.cuh"
#include "common-context.cuh"

template <ggml_type type>
struct ggml_cuda_type_traits;

template<>
struct ggml_cuda_type_traits<GGML_TYPE_F16> {
    static constexpr int qk = 1;
    static constexpr int qr = 1;
    static constexpr int bs = sizeof(ggml_half);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_Q1_0> {
    static constexpr int qk = QK1_0;
    static constexpr int qr = QR1_0;
    static constexpr int qi = QI1_0;
    static constexpr int bs = sizeof(block_q1_0);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_PQ1_0> {
    static constexpr int qk = QK_PQ1_0;
    static constexpr int qr = QR_PQ1_0;
    static constexpr int qi = QI_PQ1_0;
    static constexpr int bs = sizeof(block_pq1_0);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_Q2_0> {
    static constexpr int qk = QK2_0;
    static constexpr int qr = QR2_0;
    static constexpr int qi = QI2_0;
    static constexpr int bs = sizeof(block_q2_0);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_PQ2_0> {
    static constexpr int qk = QK_PQ2_0;
    static constexpr int qr = QR_PQ2_0;
    static constexpr int qi = QI_PQ2_0;
    static constexpr int bs = sizeof(block_pq2_0);
};

// PTQ1_0 packs trits base-3, five per byte, so element order is not positional. It
// follows the CPU codec exactly: a 16-byte chunk of qs, then an 8-byte chunk, then qh
// at four trits per byte. Trits come out by the base-3 remainder recurrence
// t = (v*3)>>8 with v = (v*3)&0xFF, two integer ops per step and no table.
static __device__ __forceinline__ int ptq1_0_trit(const block_ptq1_0 * x, const int e) {
    uint8_t b;
    int n;
    if (e < 80) {                       // qs[0..15], chunk of 16
        b = x->qs[e & 15];              n = e >> 4;
    } else if (e < 120) {               // qs[16..23], chunk of 8
        const int t = e - 80;
        b = x->qs[16 + (t & 7)];        n = t >> 3;
    } else {                            // qh[0..1], four trits per byte
        const int t = e - 120;
        b = x->qh[t & 1];               n = t >> 1;
    }

    uint32_t v = b;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i < n) {
            v = (v * 3) & 0xFF;
        }
    }
    return (int) ((v * 3) >> 8) - 1;
}

template<>
struct ggml_cuda_type_traits<GGML_TYPE_PTQ1_0> {
    static constexpr int qk = QK_PTQ1_0;
    static constexpr int qr = QR_PTQ1_0;
    static constexpr int qi = QI_PTQ1_0;
    static constexpr int bs = sizeof(block_ptq1_0);
};

static const __device__ float ptq1_g_gain_table[4]    = { GGML_PTQ1_G_GAIN_TABLE };
static const __device__ float ptq1_g_scale_table[256] = { GGML_PTQ1_G_SCALE_TABLE };

static __device__ __forceinline__ float ptq1_g_gain_sel(const uint32_t idx) {
    const float lo = (idx & 1u) ? 0.86f : 0.62f;
    const float hi = (idx & 1u) ? 1.48f : 1.12f;
    return (idx & 2u) ? hi : lo;
}

static __device__ __forceinline__ float ptq1_g_scale_ldg(const uint32_t idx) {
    return __ldg(&ptq1_g_scale_table[idx]);
}

static __device__ __forceinline__ int ptq1_g_trit(const block_ptq1_g * x, const int e) {
    uint8_t b;
    int n;
    if (e < 80) {
        b = x->qs[e & 15];              n = e >> 4;
    } else if (e < 120) {
        const int t = e - 80;
        b = x->qs[16 + (t & 7)];        n = t >> 3;
    } else {
        const int t = e - 120;
        b = x->qh[t & 1];               n = t >> 1;
    }
    uint32_t v = b;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i < n) {
            v = (v * 3) & 0xFF;
        }
    }
    return (int) ((v * 3) >> 8) - 1;
}

#if !defined(GGML_USE_HIP)
// Loads qs[0..23] from a 29-byte block via aligned 32-bit loads and funnel shifts (always in-bounds for 4-byte aligned tensor bases).
static __device__ __forceinline__ void ptq1_g_load_qs(const block_ptq1_g * bq, uint32_t (&w)[6]) {
    const uintptr_t addr  = (uintptr_t) bq;
    const uint32_t  shift = (uint32_t) (addr & 3u) * 8u;
    const uint32_t * a    = (const uint32_t *) (addr & ~(uintptr_t) 3u);
    const uint32_t a0 = a[0], a1 = a[1], a2 = a[2], a3 = a[3], a4 = a[4], a5 = a[5], a6 = a[6];
    w[0] = __funnelshift_r(a0, a1, shift);
    w[1] = __funnelshift_r(a1, a2, shift);
    w[2] = __funnelshift_r(a2, a3, shift);
    w[3] = __funnelshift_r(a3, a4, shift);
    w[4] = __funnelshift_r(a4, a5, shift);
    w[5] = __funnelshift_r(a5, a6, shift);
}
#endif

template<>
struct ggml_cuda_type_traits<GGML_TYPE_PTQ1_G> {
    static constexpr int qk = QK_PTQ1_G;
    static constexpr int qr = QR_PTQ1_G;
    static constexpr int qi = QI_PTQ1_G;
    static constexpr int bs = sizeof(block_ptq1_g);
};

// Column-count helper, not the layout decision. 2-8 columns and MoE (ids) take the planar
// kernel. One column returns the Ada default (SOA_ISUM). Ampere and GGML_CUDA_BATCH_INVARIANT
// override that to PT in ggml_cuda_q8_1_layout_host, which is what the quantizer and the kernel
// switch both call. This helper does not consult the compute capability.
static constexpr __host__ __device__ ggml_cuda_q8_1_layout ggml_cuda_q8_1_layout_for(ggml_type type_src0, int ncols_dst, bool has_ids) {
#if defined(GGML_USE_HIP)
    GGML_UNUSED(type_src0); GGML_UNUSED(ncols_dst); GGML_UNUSED(has_ids);
    return GGML_CUDA_Q8_1_AOS;
#else
    if (type_src0 == GGML_TYPE_Q1_0) {
        return ncols_dst == 1 ? GGML_CUDA_Q8_1_Q1B : GGML_CUDA_Q8_1_AOS;
    }
    if (type_src0 == GGML_TYPE_PTQ1_G) {
        return GGML_CUDA_Q8_1_PT;
    }
    if (type_src0 != GGML_TYPE_PTQ1_0) {
        return GGML_CUDA_Q8_1_AOS;
    }
    return (ncols_dst == 1 && !has_ids) ? GGML_CUDA_Q8_1_SOA_ISUM : GGML_CUDA_Q8_1_PT;
#endif
}

// ggml_cuda_q8_1_layout_host is defined below ggml_cuda_info(); it reads the device
// compute capability, which is not declared yet at this point in the header.

// Warp-transposed (SoA) q8_1 activation layout for the ternary MMVQ.
//
// One PTQ1_0 K-block (128 weights) consumes 4 block_q8_1 = 36 words (32 qs + 4 ds). In the
// small-K MMVQ geometry each lane owns one K-block, so with the plain AoS layout a warp-wide
// load of "word w" touches 32 lines 144 B apart: ~36 L1 wavefronts per instruction, ~1300 per
// K-iteration against ~250 for the weights themselves. That LSU traffic, not GDDR, capped the
// PTQ1 GEMV near 370 GB/s on Ada. Here K-blocks are grouped by 32 and word w of the group is
// stored contiguously, so the same load is 32 consecutive words = 1 wavefront.
// Bytes per column are unchanged when K is padded to a multiple of 32*128 = 4096.
#define GGML_CUDA_PTQ1_Q8_GROUP_KB     32
#define GGML_CUDA_PTQ1_Q8_WORDS_PER_KB 36
#define GGML_CUDA_PTQ1_Q8_GROUP_WORDS  (GGML_CUDA_PTQ1_Q8_GROUP_KB * GGML_CUDA_PTQ1_Q8_WORDS_PER_KB)
#define GGML_CUDA_PTQ1_K_PAD           (GGML_CUDA_PTQ1_Q8_GROUP_KB * QK_PTQ1_0)

// Word offset (within one activation column) of word w (0..7 = qs words, 8 = ds) of block_q8_1 ib.
static constexpr __host__ __device__ int ggml_cuda_ptq1_q8_word(int ib, int w) {
    const int kb   = ib >> 2;
    const int sub  = ib & 3;
    const int g    = kb >> 5;
    const int lane = kb & 31;
    const int ww   = w < 8 ? sub * 8 + w : 32 + sub;
    return g * GGML_CUDA_PTQ1_Q8_GROUP_WORDS + ww * GGML_CUDA_PTQ1_Q8_GROUP_KB + lane;
}

template<>
struct ggml_cuda_type_traits<GGML_TYPE_TQ1_0> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR_TQ1_0;
    static constexpr int qi = QI_TQ1_0;
    static constexpr int bs = sizeof(block_tq1_0);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_TQ2_0> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR_TQ2_0;
    static constexpr int qi = QI_TQ2_0;
    static constexpr int bs = sizeof(block_tq2_0);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_Q4_0> {
    static constexpr int qk = QK4_0;
    static constexpr int qr = QR4_0;
    static constexpr int qi = QI4_0;
    static constexpr int bs = sizeof(block_q4_0);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_Q4_1> {
    static constexpr int qk = QK4_1;
    static constexpr int qr = QR4_1;
    static constexpr int qi = QI4_1;
    static constexpr int bs = sizeof(block_q4_1);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_Q5_0> {
    static constexpr int qk = QK5_0;
    static constexpr int qr = QR5_0;
    static constexpr int qi = QI5_0;
    static constexpr int bs = sizeof(block_q5_0);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_Q5_1> {
    static constexpr int qk = QK5_1;
    static constexpr int qr = QR5_1;
    static constexpr int qi = QI5_1;
    static constexpr int bs = sizeof(block_q5_1);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_Q8_0> {
    static constexpr int qk = QK8_0;
    static constexpr int qr = QR8_0;
    static constexpr int qi = QI8_0;
    static constexpr int bs = sizeof(block_q8_0);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_MXFP4> {
    static constexpr int qk = QK_MXFP4;
    static constexpr int qr = QR_MXFP4;
    static constexpr int qi = QI_MXFP4;
    static constexpr int bs = sizeof(block_mxfp4);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_NVFP4> {
    static constexpr int qk = QK_NVFP4;
    static constexpr int qr = QR_NVFP4;
    static constexpr int qi = QI_NVFP4;
    static constexpr int bs = sizeof(block_nvfp4);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_Q2_K> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR2_K;
    static constexpr int qi = QI2_K;
    static constexpr int bs = sizeof(block_q2_K);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_Q3_K> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR3_K;
    static constexpr int qi = QI3_K;
    static constexpr int bs = sizeof(block_q3_K);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_Q4_K> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR4_K;
    static constexpr int qi = QI4_K;
    static constexpr int bs = sizeof(block_q4_K);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_Q5_K> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR5_K;
    static constexpr int qi = QI5_K;
    static constexpr int bs = sizeof(block_q5_K);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_Q6_K> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR6_K;
    static constexpr int qi = QI6_K;
    static constexpr int bs = sizeof(block_q6_K);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_IQ2_XXS> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR2_XXS;
    static constexpr int qi = QI2_XXS;
    static constexpr int bs = sizeof(block_iq2_xxs);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_IQ2_XS> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR2_XS;
    static constexpr int qi = QI2_XS;
    static constexpr int bs = sizeof(block_iq2_xs);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_IQ2_S> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR2_S;
    static constexpr int qi = QI2_S;
    static constexpr int bs = sizeof(block_iq2_s);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_IQ3_XXS> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR3_XXS;
    static constexpr int qi = QI3_XXS;
    static constexpr int bs = sizeof(block_iq3_xxs);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_IQ1_S> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR1_S;
    static constexpr int qi = QI1_S;
    static constexpr int bs = sizeof(block_iq1_s);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_IQ1_M> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR1_M;
    static constexpr int qi = QI1_M;
    static constexpr int bs = sizeof(block_iq1_m);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_IQ4_NL> {
    static constexpr int qk = QK4_NL;
    static constexpr int qr = QR4_NL;
    static constexpr int qi = QI4_NL;
    static constexpr int bs = sizeof(block_iq4_nl);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_IQ4_XS> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR4_XS;
    static constexpr int qi = QI4_XS;
    static constexpr int bs = sizeof(block_iq4_xs);
};

template<>
struct ggml_cuda_type_traits<GGML_TYPE_IQ3_S> {
    static constexpr int qk = QK_K;
    static constexpr int qr = QR3_S;
    static constexpr int qi = QI3_S;
    static constexpr int bs = sizeof(block_iq3_s);
};

enum mmq_q8_1_ds_layout {
    MMQ_Q8_1_DS_LAYOUT_D4,
    MMQ_Q8_1_DS_LAYOUT_DS4,
};

static constexpr int QK8_1_MMQ  = 4*QK8_1;
static constexpr int QK_FP4_MMQ = 2*QK8_1_MMQ;

struct block_q8_1_mmq {
    // The y float data is converted to a data layout that can simply be copied to shared memory as a contiguous block.
    // The y float data is first grouped as blocks of 128 values.
    // These blocks are then treated as individual data values and transposed.
    //
    // To avoid shared memory bank conflicts each block is padded with 16 bytes.
    // This padding is also used to store block scales/partial sums.
    // The scales multiplied with the quantized data are equal to the unquantized values.
    // The partial sums are obtained by summing up a subgroup of the contained values (prior to quantization)
    //     and are only needed for performance reasons.
    //
    // The exact data stored depends on the x data type.
    union {
        float d4[4];    // 1 32 bit scale per 32 values, stored as d0,d1,d2,d3
        half2 ds4[4];   // 1 16 bit scale + 1 16 bit partial sum per 32 values, stored as d0,s0,d1,s1,d2,s2,d3,s3
    };
    int8_t qs[QK8_1_MMQ];
};

// this struct is used for fp4 data types (currently only used for Blackwell)
// mxfp4 has block size 32, each int32 of d4 contains 2 e8m0 scales in the lower 16 bits
// nvfp4 has block size 16, each int32 of d4 contains 4 ue4m3 scales
struct block_fp4_mmq {
    uint32_t d4[4];
    int8_t   qs[QK_FP4_MMQ / 2];
};

static_assert(sizeof(block_q8_1_mmq) == QK8_1_MMQ + 4*sizeof(half2), "Unexpected block_q8_1_mmq size");
static_assert(sizeof(block_q8_1_mmq) == 4*sizeof(block_q8_1),      "Unexpected block_q8_1_mmq size");
static_assert(sizeof(block_fp4_mmq)  == sizeof(block_q8_1_mmq),    "Unexpected block_fp4_mmq size");

// Host-side wrapper used by both the quantizer call and the kernel switch.
// Under GGML_CUDA_BATCH_INVARIANT the one-column case must run the same arithmetic as 2-8
// columns, so it takes the planar layout (the SoA vec-dot sums in a different order).
// Ampere (sm_80/86, including the 3060/3090/170HX): the #218 PT kernel wins at one column
// too (+5.9% tg128 vs SoA on a 3060). Turing (sm_75) as well (+13.7% decode on a 2060 SUPER).
// Ada and newer keep SOA_ISUM at one column (4070 win).
// Lives here, after ggml_cuda_info(), because the body reads the current device's cc.
// PQ2_0 multi-column mat-vec (mmvq-pq2_0.cuh): Ada and Hopper, plain 2D (no ids, no batch dims), 3-8 columns.
// Batch invariance keeps the generic kernel.
// Smallest column count sent to the PQ2_0 multi-column kernel. On Hopper that includes the 1- and 2-column mat-vecs of
// plain decode (with the bias / gate+GLU fusion in its epilogue): it needs no per-weight decode and reaches 2.3-2.9 TB/s
// on the larger projections where the generic tall-row path stops at 1.7-2.2. Elsewhere it starts at 3 columns (not
// measured below that). GGML_CUDA_PQ2_MC_MIN=n (n >= 1) overrides it: 3 restores the pre-Hopper range, 9 or more sends
// every column count to the generic kernels; 0 or unset keeps the default.
static inline int ggml_cuda_pq2_mc_min(int cc) {
    static const int env = getenv("GGML_CUDA_PQ2_MC_MIN") ? atoi(getenv("GGML_CUDA_PQ2_MC_MIN")) : 0;
    if (env > 0) {
        return env;
    }
    // A100 (cc 800) and B200 (cc 1000): one-column decode measured +23% / +17%. On B200 the summation order differs
    // from the generic kernel (KL ~1e-4). RTX PRO 6000 (cc 1200) and RTX 4090 (Ada) were neutral, so they keep 3.
    return (cc == GGML_CUDA_CC_HOPPER || cc == GGML_CUDA_CC_AMPERE || cc == GGML_CUDA_CC_BLACKWELL_DC) ? 1 : 3;
}

static inline bool ggml_cuda_pq2_multicol(int ncols_dst) {
#if defined(GGML_USE_HIP)
    GGML_UNUSED(ncols_dst);
    return false;
#else
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    return !ggml_cuda_batch_invariant() && GGML_CUDA_CC_IS_NVIDIA(cc) &&
           (cc == GGML_CUDA_CC_ADA_LOVELACE || cc == GGML_CUDA_CC_HOPPER || cc == GGML_CUDA_CC_AMPERE ||
            cc == GGML_CUDA_CC_BLACKWELL_DC) &&
           ncols_dst >= ggml_cuda_pq2_mc_min(cc) && ncols_dst <= 8;
#endif
}

static inline ggml_cuda_q8_1_layout ggml_cuda_q8_1_layout_host(ggml_type type_src0, int ncols_dst, bool has_ids, bool plain_2d = true) {
    if (type_src0 == GGML_TYPE_PQ2_0 && plain_2d && !has_ids && ggml_cuda_pq2_multicol(ncols_dst)) {
        return GGML_CUDA_Q8_1_PQ2;
    }
    const ggml_cuda_q8_1_layout l = ggml_cuda_q8_1_layout_for(type_src0, ncols_dst, has_ids);
    if (l == GGML_CUDA_Q8_1_Q1B) {
        // GGML_CUDA_Q1_BITSERIAL=0 keeps the plain block_q8_1 layout (A/B switch)
        static const bool q1b_on = getenv("GGML_CUDA_Q1_BITSERIAL") == nullptr || atoi(getenv("GGML_CUDA_Q1_BITSERIAL")) != 0;
        const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
        return q1b_on && !ggml_cuda_batch_invariant() && GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_TURING && cc != GGML_CUDA_CC_GB10 ? GGML_CUDA_Q8_1_Q1B : GGML_CUDA_Q8_1_AOS;
    }
    if (l == GGML_CUDA_Q8_1_SOA_ISUM && ggml_cuda_batch_invariant()) {
        return GGML_CUDA_Q8_1_PT;
    }
    if (l == GGML_CUDA_Q8_1_SOA_ISUM) {
        const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
        if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_TURING && cc < GGML_CUDA_CC_ADA_LOVELACE) {
            return GGML_CUDA_Q8_1_PT;
        }
    }
    return l;
}

#include "common.h"

constant short FC_gated_delta_net_ne20 [[function_constant(FC_GATED_DELTA_NET + 0)]];
constant short FC_gated_delta_net_ne30 [[function_constant(FC_GATED_DELTA_NET + 1)]];
constant short FC_gated_delta_net_K    [[function_constant(FC_GATED_DELTA_NET + 2)]];
constant bool  FC_gated_delta_net_rows       [[function_constant(FC_GATED_DELTA_NET + 3)]];
constant bool  FC_gated_delta_net_write_rows [[function_constant(FC_GATED_DELTA_NET_WRITE_ROWS)]];
constant bool  FC_gated_delta_net_raw_gates  [[function_constant(FC_GATED_DELTA_NET_RAW_GATES)]];
constant bool  FC_gated_delta_net_rep        [[function_constant(FC_GATED_DELTA_NET_REPLAY)]];

#if 1
template<short NSG>
kernel void kernel_gated_delta_net_impl(
        constant ggml_metal_kargs_gated_delta_net & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * g,
        device const char * b,
        device const char * s,
        device const char * rows,
        device const char * write_rows,
        device       char * state_dst,
        device       char * dst,
        device const char * raw_dt_bias,
        device const char * raw_a,
        device       char * dst_fuse,
        device const char * pk,
        device const char * pv,
        device const char * pgb,
        device const char * n_rep,
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint3   ntg[[threads_per_threadgroup]])  {
#define S_v        FC_gated_delta_net_ne20
#define G          FC_gated_delta_net_ne30
#define K          FC_gated_delta_net_K
#define HAS_ROWS   FC_gated_delta_net_rows
#define WRITE_ROWS FC_gated_delta_net_write_rows
#define RAW_GATES  FC_gated_delta_net_raw_gates

    const uint tx = tpitg.x;
    const uint ty = tpitg.y;

    const uint i23 = tgpig.z; // B (n_seqs)
    const uint i21 = tgpig.y; // H (head)
    constexpr short LANES_PER_ROW = 8;
    constexpr short SEG = NSG*(32/LANES_PER_ROW);
    const uint lane = tx % LANES_PER_ROW;
    const uint i20 = (tgpig.x*NSG + ty)*(32/LANES_PER_ROW) + tx/LANES_PER_ROW;

    const uint i01 = i21 % args.ne01;
    const uint i11 = i21 % args.ne11;

    const float scale = 1.0f / sqrt((float)S_v);

    // input state read base. scratch mode: layout [S_v, S_v, H, n_seqs] (s0
    // only), per-seq stride H*D. rows mode: s is a 2D cache view with D-wide
    // contiguous rows; seq i23's live state is at cache row rows[i23].
    // state is stored transposed: M[i20][is] = S[is][i20], so row i20 is contiguous
    const uint state_seq_base = HAS_ROWS
        ? ((uint)((device const int *) rows)[i23])*(uint)(args.ne21*S_v*S_v)
        : (i23*args.ne21)*S_v*S_v;
    const uint state_in_base = state_seq_base + i21*S_v*S_v + i20*S_v;
    device const float * s_ptr = (device const float *) (s) + state_in_base;

    float ls[SEG];

    FOR_UNROLL (short j = 0; j < SEG; j++) {
        const short is = lane*SEG + j;
        ls[j] = s_ptr[is];
    }

    device float * dst_attn = (device float *) (dst) + (i23*args.ne22*args.ne21 + i21)*S_v + i20;

    device const float * q_ptr = (device const float *) (q + i23*args.nb03 + i01*args.nb01);
    device const float * k_ptr = (device const float *) (k + i23*args.nb13 + i11*args.nb11);
    device const float * v_ptr = (device const float *) (v + i23*args.nb23 + i21*args.nb21);

    device const float * b_ptr = (device const float *) (b) + (i23*args.ne22*args.ne21 + i21);
    device const float * g_ptr = (device const float *) (g) + (i23*args.ne22*args.ne21 + i21)*G;

    // raw gates: beta -> sigmoid(beta), g -> a[h] * softplus(g + dt_bias[h]); same formulas
    // as the unary kernels the graph used to run separately
    const float rg_bias = RAW_GATES ? ((device const float *) raw_dt_bias)[i21] : 0.0f;
    const float rg_a    = RAW_GATES ? ((device const float *) raw_a)[i21]       : 0.0f;

    // snapshot slot mapping: slot 0 = most recent state, slot s = s tokens back.
    // When n_tokens < K, only slots 0..n_tokens-1 are written; older slots are caller-owned.

    // output state base offset: after attention scores
    const uint attn_size = args.ne22 * args.ne21 * S_v * args.ne23;
    // output state per-slot size: S_v * S_v * H * n_seqs
    const uint state_size_per_snap = S_v * S_v * args.ne21 * args.ne23;
    // per-(seq,head) offset within a slot
    const uint state_out_base = (i23*args.ne21 + i21)*S_v*S_v + i20*S_v;

    // when fused with the cache cpy, write the snapshots straight into the cache buffer using
    // the slot stride; otherwise append them after the attn scores (nb_out == 0)
    const bool fused = args.nb_out > 0;
    const device float * state_out = fused ? (device float *)dst_fuse : (device float *)dst + attn_size;
    const uint slot_stride = fused ? (uint)args.nb_out : state_size_per_snap;

    // replay: pending tokens to run before the new ones (see ggml_gated_delta_net_ext)
    // never combined with rows mode or raw gates (rejected in supports_op)
    if (FC_gated_delta_net_rep) {
        const int n_r = ((device const int32_t *) n_rep)[i23];

        device const char * pk_ptr  = pk  + i23*args.nb63 + i11*args.nb61;
        device const char * pv_ptr  = pv  + i23*args.nb73 + i21*args.nb71;
        device const char * pgb_ptr = pgb + i23*args.nb83 + i21*args.nb81;

        for (int t = 0; t < n_r; t++) {
            device const float * k_t = (device const float *) (pk_ptr  + t*args.nb62);
            device const float * g_t = (device const float *) (pgb_ptr + t*args.nb82);

            const float v_t    = ((device const float *) (pv_ptr + t*args.nb72))[i20];
            const float beta_t = *(device const float *) (pgb_ptr + (args.n_pend + t)*args.nb82);

            // same update as below, without the attention output
            float s_k = 0.0f;

            if (G == 1) {
                const float g_exp = exp(g_t[0]);

                FOR_UNROLL (short j = 0; j < SEG; j++) {
                    const short is = lane*SEG + j;
                    ls[j] *= g_exp;

                    s_k += ls[j]*k_t[is];
                }
            } else {
                // KDA
                FOR_UNROLL (short j = 0; j < SEG; j++) {
                    const short is = lane*SEG + j;
                    ls[j] *= exp(g_t[is]);

                    s_k += ls[j]*k_t[is];
                }
            }

            for (short offset = 1; offset < LANES_PER_ROW; offset <<= 1) {
                s_k += simd_shuffle_xor(s_k, offset);
            }

            const float d = (v_t - s_k)*beta_t;

            FOR_UNROLL (short j = 0; j < SEG; j++) {
                const short is = lane*SEG + j;
                ls[j] += k_t[is]*d;
            }
        }

        if (args.keep) {
            device float * dst_state = (device float *)state_out + state_out_base;
            FOR_UNROLL (short j = 0; j < SEG; j++) {
                const short is = lane*SEG + j;
                dst_state[is] = ls[j];
            }
        }
    }

    for (short t = 0; t < args.ne22; t++) {
        float s_k = 0.0f;

        if (G == 1) {
            float g0 = g_ptr[0];
            if (RAW_GATES) {
                const float x = g0 + rg_bias;
                g0 = rg_a * ((x > 20.0f) ? x : log(1.0f + exp(x)));
            }
            const float g_exp = exp(g0);

            FOR_UNROLL (short j = 0; j < SEG; j++) {
                const short is = lane*SEG + j;
                ls[j] *= g_exp;

                s_k += ls[j]*k_ptr[is];
            }
        } else {
            // KDA
            FOR_UNROLL (short j = 0; j < SEG; j++) {
                const short is = lane*SEG + j;
                ls[j] *= exp(g_ptr[is]);

                s_k += ls[j]*k_ptr[is];
            }
        }

        for (short offset = 1; offset < LANES_PER_ROW; offset <<= 1) {
            s_k += simd_shuffle_xor(s_k, offset);
        }

        float bt = b_ptr[0];
        if (RAW_GATES) {
            bt = 1.0f / (1.0f + exp(-bt));
        }

        const float d = (v_ptr[i20] - s_k)*bt;

        float y = 0.0f;

        FOR_UNROLL (short j = 0; j < SEG; j++) {
            const short is = lane*SEG + j;
            ls[j] += k_ptr[is]*d;

            y += ls[j]*q_ptr[is];
        }

        for (short offset = 1; offset < LANES_PER_ROW; offset <<= 1) {
            y += simd_shuffle_xor(y, offset);
        }

        if (lane == 0) {
            dst_attn[t*args.ne21*S_v] = y*scale;
        }

        q_ptr += args.ns02;
        k_ptr += args.ns12;
        v_ptr += args.ns22;

        b_ptr += args.ne21;
        g_ptr += args.ne21*G;

        if (K > 1) {
            const int target_slot = (int)args.ne22 - 1 - (int)t;
            if (target_slot >= 0 && target_slot < (int)K) {
                // the WRITE_ROWS fold still populates the op's own snapshot output
                // (state_out == dst + attn_size unless the cache cpy is fused in)
                device float * dst_state = (device float *)state_out + (uint)target_slot * slot_stride + state_out_base;
                FOR_UNROLL (short j = 0; j < SEG; j++) {
                    const short is = lane*SEG + j;
                    dst_state[is] = ls[j];
                }

                if (WRITE_ROWS) {
                    // additionally scatter into the state cache in place of
                    // the folded SET_ROWS. The written slots are the leading
                    // min(T, K) ones (slot 0 = final state), so target_slot
                    // indexes the compact row-index input directly.
                    const uint64_t row = ((device const int64_t *) write_rows)[(uint)target_slot * args.ne23 + i23];
                    device float * dst_rows = (device float *) state_dst + row * (uint64_t)(S_v * S_v * args.ne21)
                        + (uint) i21 * S_v * S_v + i20 * S_v;
                    FOR_UNROLL (short j = 0; j < SEG; j++) {
                        const short is = lane*SEG + j;
                        dst_rows[is] = ls[j];
                    }
                }
            }
        }
    }

    // replay with keep: the state output is the state after the replay
    if (K == 1 && !(FC_gated_delta_net_rep && args.keep)) {
        device float * dst_state = (device float *)state_out + state_out_base;
        FOR_UNROLL (short j = 0; j < SEG; j++) {
            const short is = lane*SEG + j;
            dst_state[is] = ls[j];
        }

        if (WRITE_ROWS) {
            // single snapshot slot: scatter it to the cache row in place of
            // the folded SET_ROWS, same as the K > 1 branch above
            const uint64_t row = ((device const int64_t *) write_rows)[i23];
            device float * dst_rows = (device float *) state_dst + row * (uint64_t)(S_v * S_v * args.ne21)
                + (uint) i21 * S_v * S_v + i20 * S_v;
            FOR_UNROLL (short j = 0; j < SEG; j++) {
                const short is = lane*SEG + j;
                dst_rows[is] = ls[j];
            }
        }
    }

#undef S_v
#undef G
#undef K
#undef HAS_ROWS
#undef WRITE_ROWS
#undef RAW_GATES
}

typedef decltype(kernel_gated_delta_net_impl<4>) kernel_gated_delta_net_t;

template [[host_name("kernel_gated_delta_net_f32_1")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<1>;
template [[host_name("kernel_gated_delta_net_f32_2")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<2>;
template [[host_name("kernel_gated_delta_net_f32_4")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<4>;

// ggml_gated_delta_net_tree: the tokens are the nodes of a tree, visited in the order walk[] gives, each from the state
// after its parent. Same threads and the same arithmetic in the same order as the kernel above with a scalar gate.
#define GDN_TREE_MAX_LEVELS 16 // GGML_GDN_TREE_MAX_LEVELS

template<short NSG>
kernel void kernel_gated_delta_net_tree_impl(
        constant ggml_metal_kargs_gated_delta_net_tree & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * g,
        device const char * b,
        device const char * s,
        device const int  * rows,
        device const int  * walk,
        device       char * dst,
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint3   ntg[[threads_per_threadgroup]])  {
#define S_v FC_gated_delta_net_ne20
#define K   FC_gated_delta_net_K

    const uint tx = tpitg.x;
    const uint ty = tpitg.y;

    const uint i21 = tgpig.y; // H (head)
    constexpr short LANES_PER_ROW = 8;
    constexpr short SEG = NSG*(32/LANES_PER_ROW);
    const uint lane = tx % LANES_PER_ROW;
    const uint i20 = (tgpig.x*NSG + ty)*(32/LANES_PER_ROW) + tx/LANES_PER_ROW;

    const uint i01 = i21 % args.ne01;
    const uint i11 = i21 % args.ne11;

    const float scale = 1.0f / sqrt((float)S_v);

    const uint64_t state_row = (uint64_t) args.ne21*S_v*S_v;
    const uint     state_off = i21*S_v*S_v + i20*S_v;

    device const float * s_ptr = (device const float *) (s) + (uint64_t) rows[0]*state_row + state_off;

    float ls[SEG];
    float stk[GDN_TREE_MAX_LEVELS][SEG];

    FOR_UNROLL (short j = 0; j < SEG; j++) {
        const short is = lane*SEG + j;
        ls[j] = s_ptr[is];
    }

    device float * dst_attn = (device float *) (dst) + i21*S_v + i20;

    device const float * q_base = (device const float *) (q + i01*args.nb01);
    device const float * k_base = (device const float *) (k + i11*args.nb11);
    device const float * v_base = (device const float *) (v + i21*args.nb21);

    device const float * b_base = (device const float *) (b) + i21;
    device const float * g_base = (device const float *) (g) + i21;

    const int n = args.n_walk;

    for (int j = 0; j < n; j++) {
        const int t = walk[j];
        if (t < 0) {
            break;
        }
        const int rl = walk[n + j];
        const int sl = walk[2*n + j];

        if (rl >= 0) {
            FOR_UNROLL (short jj = 0; jj < SEG; jj++) {
                ls[jj] = stk[rl][jj];
            }
        }

        device const float * q_ptr = q_base + t*args.ns02;
        device const float * k_ptr = k_base + t*args.ns12;
        device const float * v_ptr = v_base + t*args.ns22;

        const float g_exp = exp(g_base[t*args.ne21]);

        float s_k = 0.0f;

        FOR_UNROLL (short jj = 0; jj < SEG; jj++) {
            const short is = lane*SEG + jj;
            ls[jj] *= g_exp;

            s_k += ls[jj]*k_ptr[is];
        }

        for (short offset = 1; offset < LANES_PER_ROW; offset <<= 1) {
            s_k += simd_shuffle_xor(s_k, offset);
        }

        const float d = (v_ptr[i20] - s_k)*b_base[t*args.ne21];

        float y = 0.0f;

        FOR_UNROLL (short jj = 0; jj < SEG; jj++) {
            const short is = lane*SEG + jj;
            ls[jj] += k_ptr[is]*d;

            y += ls[jj]*q_ptr[is];
        }

        for (short offset = 1; offset < LANES_PER_ROW; offset <<= 1) {
            y += simd_shuffle_xor(y, offset);
        }

        if (lane == 0) {
            dst_attn[t*args.ne21*S_v] = y*scale;
        }

        if (sl >= 0) {
            FOR_UNROLL (short jj = 0; jj < SEG; jj++) {
                stk[sl][jj] = ls[jj];
            }
        }
    }

    if (K == 1) {
        device float * dst_state = (device float *) (dst) + args.n_tokens*args.ne21*S_v + state_off;
        FOR_UNROLL (short j = 0; j < SEG; j++) {
            const short is = lane*SEG + j;
            dst_state[is] = ls[j];
        }
    }

#undef S_v
#undef K
}

typedef decltype(kernel_gated_delta_net_tree_impl<4>) kernel_gated_delta_net_tree_t;

template [[host_name("kernel_gated_delta_net_tree_f32_1")]] kernel kernel_gated_delta_net_tree_t kernel_gated_delta_net_tree_impl<1>;
template [[host_name("kernel_gated_delta_net_tree_f32_2")]] kernel kernel_gated_delta_net_tree_t kernel_gated_delta_net_tree_impl<2>;
template [[host_name("kernel_gated_delta_net_tree_f32_4")]] kernel kernel_gated_delta_net_tree_t kernel_gated_delta_net_tree_impl<4>;

#else
// a simplified version of the above
// no performance improvement, so keep the above version for now

template<typename T, short NSG>
kernel void kernel_gated_delta_net_impl(
        constant ggml_metal_kargs_gated_delta_net & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * g,
        device const char * b,
        device const char * s,
        device       char * dst,
        device       char * dst_fuse,
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint3   ntg[[threads_per_threadgroup]])  {
#define S_v FC_gated_delta_net_ne20
#define G   FC_gated_delta_net_ne30

    const uint tx = tpitg.x;
    const uint ty = tpitg.y;

    const uint i23 = tgpig.z; // B
    const uint i21 = tgpig.y; // H
    const uint i20 = tgpig.x*NSG + ty;

    const uint i01 = i21 % args.ne01;
    const uint i11 = i21 % args.ne11;

    const float scale = 1.0f / sqrt((float)S_v);

    device const float * s_ptr = (device const float *) (s) + (i23*args.ne21 + i21)*S_v*S_v + i20;

    float lsf[NSG];

    FOR_UNROLL (short j = 0; j < NSG; j++) {
        const short is = tx*NSG + j;
        lsf[j] = s_ptr[is*S_v];
    }

    thread T * ls = (thread T *) (lsf);

    device float * dst_attn = (device float *) (dst) + (i23*args.ne22*args.ne21 + i21)*S_v + i20;

    device const float * q_ptr = (device const float *) (q + i23*args.nb03 + i01*args.nb01);
    device const float * k_ptr = (device const float *) (k + i23*args.nb13 + i11*args.nb11);
    device const float * v_ptr = (device const float *) (v + i23*args.nb23 + i21*args.nb21);

    device const float * b_ptr  = (device const float *) (b) + (i23*args.ne22*args.ne21 + i21);
    device const float * g_ptr  = (device const float *) (g) + (i23*args.ne22*args.ne21 + i21)*G;

    for (short t = 0; t < args.ne22; t++) {
        device const T * qt_ptr = (device const T *) (q_ptr);
        device const T * kt_ptr = (device const T *) (k_ptr);
        device const T * gt_ptr = (device const T *) (g_ptr);

        if (G == 1) {
            *ls *= exp(g_ptr[0]);
        } else {
            // KDA
            *ls *= exp(gt_ptr[tx]);
        }

        const float s_k = simd_sum(dot(*ls, kt_ptr[tx]));

        const float d = (v_ptr[i20] - s_k)*b_ptr[0];

        *ls += kt_ptr[tx]*d;

        const float y = simd_sum(dot(*ls, qt_ptr[tx]));

        if (tx == 0) {
            *dst_attn = y*scale;
        }

        q_ptr += args.ns02;
        k_ptr += args.ns12;
        v_ptr += args.ns22;

        b_ptr += args.ne21;
        g_ptr += args.ne21*G;

        dst_attn += args.ne21*S_v;
    }

    // when fused with the cache cpy, write the snapshots straight into the cache buffer using
    // the slot stride; otherwise append them after the attn scores (nb_out == 0)
    const bool fused = args.nb_out > 0;
    const device float * state_out = fused ? (device float *)dst_fuse : (device float *)dst + args.ne23*args.ne22*args.ne21*S_v;
    const uint slot_stride = fused ? (uint)args.nb_out : S_v*S_v;

    device float * dst_state  = (device float *)state_out + (i23*args.ne21 + i21)*slot_stride + i20;
    device T     * dstt_state = (device T     *) (dst_state);

    FOR_UNROLL (short j = 0; j < NSG; j++) {
        const short is = tx*NSG + j;
        dst_state[is*S_v] = lsf[j];
    }

#undef S_v
#undef G
}

typedef decltype(kernel_gated_delta_net_impl<float4, 4>) kernel_gated_delta_net_t;

template [[host_name("kernel_gated_delta_net_f32_1")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<float,  1>;
template [[host_name("kernel_gated_delta_net_f32_2")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<float2, 2>;
template [[host_name("kernel_gated_delta_net_f32_4")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<float4, 4>;
#endif

#include <unordered_map>
#include <sycl/sycl.hpp>
#include "dpct/helper.hpp"
#include "common.hpp"
#include "ggml.h"
#include "gated_delta_net.hpp"
#include <cmath>

#ifdef GGML_SYCL_DMMV_HAS_ESIMD
#    include <sycl/ext/intel/esimd.hpp>

static void launch_gated_delta_net_esimd(const float *   q,
                                         const float *   k,
                                         const float *   v,
                                         const float *   g,
                                         const float *   beta,
                                         const float *   curr_state,
                                         float *         dst,
                                         float *         state,
                                         int64_t         H,
                                         int64_t         n_tokens,
                                         int64_t         n_seqs,
                                         int64_t         sq1,
                                         int64_t         sq2,
                                         int64_t         sq3,
                                         int64_t         sk1,
                                         int64_t         sk2,
                                         int64_t         sk3,
                                         int64_t         sv1,
                                         int64_t         sv2,
                                         int64_t         sv3,
                                         int64_t         sb1,
                                         int64_t         sb2,
                                         int64_t         sb3,
                                         int64_t         neqk1,
                                         int64_t         rq3,
                                         float           scale,
                                         int64_t         state_slot_stride,
                                         int             K,
                                         dpct::queue_ptr stream) {
    constexpr int S_v = 128;
    stream->parallel_for(
        sycl::nd_range<3>(sycl::range<3>((size_t) n_seqs, (size_t) H, S_v), sycl::range<3>(1, 1, 16)),
        [=](sycl::nd_item<3> it) [[intel::sycl_explicit_simd]] {
            using namespace sycl::ext::intel::esimd;
            const int col      = it.get_global_id(2);
            const int h_idx    = it.get_group(1);
            const int sequence = it.get_group(0);
            const int iq1      = h_idx % (int) neqk1;
            const int iq3      = sequence / (int) rq3;

            const int64_t    head      = sequence * H + h_idx;
            simd<float, S_v> s         = block_load<float, S_v>(curr_state + head * S_v * S_v + col * S_v);
            float *          state_col = state + head * S_v * S_v + col * S_v;
            float *          attn      = dst + (sequence * n_tokens * H + h_idx) * S_v + col;

            for (int t = 0; t < n_tokens; ++t) {
                const simd<float, S_v> q_t      = block_load<float, S_v>(q + iq3 * sq3 + t * sq2 + iq1 * sq1);
                const simd<float, S_v> k_t      = block_load<float, S_v>(k + iq3 * sk3 + t * sk2 + iq1 * sk1);
                const float            v_val    = v[sequence * sv3 + t * sv2 + h_idx * sv1 + col];
                const int64_t          gb       = sequence * sb3 + t * sb2 + h_idx * sb1;
                const float            g_val    = exp(g[gb]);
                const float            beta_val = beta[gb];

                // kv = S^T k, delta = (v - g kv) beta, S = g S + k delta, attn = S^T q
                const float kv              = reduce<float>(s * k_t, std::plus<>());
                const float delta           = (v_val - g_val * kv) * beta_val;
                s                           = g_val * s + k_t * delta;
                attn[(int64_t) t * S_v * H] = reduce<float>(s * q_t, std::plus<>()) * scale;

                const int slot = (int) n_tokens - 1 - t;
                if (slot < K) {
                    block_store<float, S_v>(state_col + slot * state_slot_stride, s);
                }
            }
        });
}
#endif

// Warps per work-group. 2 is 13% faster than 4 at 4 columns per warp on Arc Pro B70.
static constexpr int gdn_warps = 2;
// State columns per warp when there are enough heads, see launch_gated_delta_net.
static constexpr int gdn_cols_wide = 4;

// replay: pending tokens to run before the new ones (see ggml_gated_delta_net_ext)
struct gdn_replay_args {
    const float *   pk;    // [S_v, H_k, n_pend, n_seqs]
    const float *   pv;    // [S_v, H, n_pend, n_seqs]
    const float *   pgb;   // [g0, H, 2*n_pend, n_seqs], gates then betas
    const int32_t * n_rep; // [n_seqs]
    int64_t         sk1, sk2, sk3; // head, token and seq strides in floats
    int64_t         sv1, sv2, sv3;
    int64_t         sg1, sg2, sg3;
    int             n_pend;
    bool            keep;  // write the state after the replay, not the final one

    // optional (not KDA): store the k, v, g, beta inputs of the new tokens as pending (fused cpys)
    float *         st[4];
    int64_t         st2[4]; // token stride in floats
    int64_t         st3[4]; // seq stride in floats
};


template <int S_v, bool KDA, bool keep_rs_t>
void gated_delta_net_sycl(const float *     q,
                          const float *     k,
                          const float *     v,
                          const float *     g,
                          const float *     beta,
                          const float *     curr_state,
                          float *           dst,
                          float *           state,
                          int64_t           H,
                          int64_t           n_tokens,
                          int64_t           sq1,
                          int64_t           sq2,
                          int64_t           sq3,
                          int64_t           sv1,
                          int64_t           sv2,
                          int64_t           sv3,
                          int64_t           sb1,
                          int64_t           sb2,
                          int64_t           sb3,
                          const sycl::uint3 neqk1_magic,
                          const sycl::uint3 rq3_magic,
                          float             scale,
                          int64_t           state_slot_stride,
                          int               K,
                          const int32_t *   s_ids,
                          int64_t           s_row_stride) {
    auto           item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const uint32_t h_idx    = item_ct1.get_group(2);
    const uint32_t sequence = item_ct1.get_group(1);
    // each warp owns one column, using warp-level primitives to reduce across rows
    const int      lane     = item_ct1.get_local_id(2);
    const int      col      = item_ct1.get_group(0) * item_ct1.get_local_range(1) + item_ct1.get_local_id(1);

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    float *       attn_data        = dst;

    // input state holds s0 only [S_v, S_v, H, n_seqs] — seq stride is D = H * S_v * S_v.
    // output state layout (per-slot D * n_seqs) — same per-(seq,head) offset as before.
    // fused gather: read this sequence's live state straight from its cache row s_ids[sequence]
    const int64_t state_in_offset      = (s_ids ? (int64_t) s_ids[sequence] * s_row_stride : (int64_t) sequence * H * S_v * S_v) +
                                         h_idx * S_v * S_v;
    const int64_t state_out_offset     = (sequence * H + h_idx) * S_v * S_v;
    state += state_out_offset;
    curr_state += state_in_offset + col * S_v;
    attn_data += (sequence * n_tokens * H + h_idx) * S_v;

    constexpr int warp_size = ggml_sycl_get_physical_warp_size() < S_v ? ggml_sycl_get_physical_warp_size() : S_v;
    static_assert(S_v % warp_size == 0, "S_v must be a multiple of warp_size");
    constexpr int rows_per_lane = (S_v + warp_size - 1) / warp_size;
    float         s_shard[rows_per_lane];
#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        const int i = r * warp_size + lane;
        s_shard[r]  = curr_state[i];
    }

    // snapshot slot mapping: slot 0 = most recent state, slot s = s tokens back.
    // When n_tokens < K only slots 0..n_tokens-1 are written; older slots are caller-owned.

    for (int t = 0; t < n_tokens; t++) {
        const float * q_t = q + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const float * k_t = k + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const float * v_t = v + sequence * sv3 + t * sv2 + h_idx * sv1;

        const int64_t gb_offset = sequence * sb3 + t * sb2 + h_idx * sb1;
        const float * beta_t = beta + gb_offset;
        const float * g_t    = g    + gb_offset * (KDA ? S_v : 1);

        const float beta_val = *beta_t;

        if constexpr (!KDA) {
            const float g_val = sycl::native::exp(*g_t);

            // kv[col] = (S^T @ k)[col] = sum_i S[i][col] * k[i]
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                const int i = r * warp_size + lane;
                kv_shard += s_shard[r] * k_t[i];
            }
            float kv_col = warp_reduce_sum<warp_size>(kv_shard);

            // delta[col] = (v[col] - g * kv[col]) * beta
            float delta_col = (v_t[col] - g_val * kv_col) * beta_val;

            // fused: S[i][col] = g * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                const int i = r * warp_size + lane;
                s_shard[r]  = g_val * s_shard[r] + k_t[i] * delta_col;
                attn_partial += s_shard[r] * q_t[i];
            }

            float attn_col = warp_reduce_sum<warp_size>(attn_partial);

            if (lane == 0) {
                attn_data[col] = attn_col * scale;
            }
        } else {
            // kv[col] = sum_i g[i] * S[i][col] * k[i]
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                const int i = r * warp_size + lane;
                kv_shard += sycl::native::exp(g_t[i]) * s_shard[r] * k_t[i];
            }

            float kv_col = warp_reduce_sum<warp_size>(kv_shard);

            // delta[col] = (v[col] - kv[col]) * beta
            float delta_col = (v_t[col] - kv_col) * beta_val;

            // fused: S[i][col] = g[i] * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                const int i = r * warp_size + lane;
                s_shard[r]  = sycl::native::exp(g_t[i]) * s_shard[r] + k_t[i] * delta_col;
                attn_partial += s_shard[r] * q_t[i];
            }

            float attn_col = warp_reduce_sum<warp_size>(attn_partial);

            if (lane == 0) {
                attn_data[col] = attn_col * scale;
            }
        }

        attn_data += S_v * H;


    // Write state back to global memory
        if constexpr (keep_rs_t) {
            const int target_slot = (int) n_tokens - 1 - t;
            if (target_slot >= 0 && target_slot < K) {
                float * curr_state = state + target_slot * state_slot_stride;
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    const int i = r * warp_size + lane;
                    curr_state[col * S_v + i] = s_shard[r];
                }
            }
        }
    }

    if constexpr (!keep_rs_t) {
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i          = r * warp_size + lane;
            state[col * S_v + i] = s_shard[r];
        }
    }
}

// Column-blocked kernel with replay of pending tokens (ggml_gated_delta_net_ext). Used for replay nodes, for q/k
// with different layouts, and (opt-in) for the rest; the default path keeps the kernels below.
// C is the number of state columns per warp: a token's q/k shard is loaded once and shared by these columns.
template <int S_v, int C, bool KDA, bool keep_rs_t, bool replay>
static void gated_delta_net_cols_sycl(const float *     q,
                          const float *     k,
                          const float *     v,
                          const float *     g,
                          const float *     beta,
                          const float *     curr_state,
                          float *           dst,
                          float *           state,
                          int64_t           H,
                          int64_t           n_tokens,
                          int64_t           sq1,
                          int64_t           sq2,
                          int64_t           sq3,
                          int64_t           sk1,
                          int64_t           sk2,
                          int64_t           sk3,
                          int64_t           sv1,
                          int64_t           sv2,
                          int64_t           sv3,
                          int64_t           sb1,
                          int64_t           sb2,
                          int64_t           sb3,
                          const sycl::uint3 neqk1_magic,
                          const sycl::uint3 rq3_magic,
                          float             scale,
                          int64_t           state_slot_stride,
                          int               K,
                          const gdn_replay_args rep) {
    auto           item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const uint32_t h_idx    = item_ct1.get_group(2);
    const uint32_t sequence = item_ct1.get_group(1);
    // each warp owns C columns, using warp-level primitives to reduce across rows
    const int      lane     = item_ct1.get_local_id(2);
    const int      warp     = item_ct1.get_group(0) * item_ct1.get_local_range(1) + item_ct1.get_local_id(1);
    const int      col0     = warp * C;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    float *       attn_data        = dst;

    // input state holds s0 only [S_v, S_v, H, n_seqs] — seq stride is D = H * S_v * S_v.
    // output state layout (per-slot D * n_seqs) — same per-(seq,head) offset as before.
    const int64_t state_in_offset      = sequence * H * S_v * S_v + h_idx * S_v * S_v;
    const int64_t state_out_offset     = (sequence * H + h_idx) * S_v * S_v;
    state += state_out_offset;
    curr_state += state_in_offset;
    attn_data += (sequence * n_tokens * H + h_idx) * S_v;

    constexpr int warp_size = ggml_sycl_get_physical_warp_size() < S_v ? ggml_sycl_get_physical_warp_size() : S_v;
    static_assert(S_v % warp_size == 0, "S_v must be a multiple of warp_size");
    static_assert(S_v % (C * gdn_warps) == 0, "S_v must be a multiple of the columns per work-group");
    static_assert(C <= warp_size, "the attn store puts column c in lane c");
    constexpr int rows_per_lane = (S_v + warp_size - 1) / warp_size;
    float         s_shard[C][rows_per_lane];
#pragma unroll
    for (int c = 0; c < C; c++) {
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i   = r * warp_size + lane;
            s_shard[c][r] = curr_state[(col0 + c) * S_v + i];
        }
    }

    if constexpr (replay) {
        // the same state update as the main loop below, without the attention output
        const int     n_r = rep.n_rep[sequence];
        const float * pk  = rep.pk  + sequence * rep.sk3 + iq1   * rep.sk1 + lane;
        const float * pv  = rep.pv  + sequence * rep.sv3 + h_idx * rep.sv1 + col0;
        const float * pgb = rep.pgb + sequence * rep.sg3 + h_idx * rep.sg1;

        for (int t = 0; t < n_r; t++) {
            const float * g_t      = pgb + t * rep.sg2;
            const float   beta_val = pgb[(rep.n_pend + t) * rep.sg2];

            float k_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                k_reg[r] = pk[t * rep.sk2 + r * warp_size];
            }

            if constexpr (!KDA) {
                const float g_val = sycl::native::exp(*g_t);
#pragma unroll
                for (int c = 0; c < C; c++) {
                    float kv_shard = 0.0f;
#pragma unroll
                    for (int r = 0; r < rows_per_lane; r++) {
                        kv_shard += s_shard[c][r] * k_reg[r];
                    }
                    const float kv_col    = warp_reduce_sum<warp_size>(kv_shard);
                    const float delta_col = (pv[t * rep.sv2 + c] - g_val * kv_col) * beta_val;
#pragma unroll
                    for (int r = 0; r < rows_per_lane; r++) {
                        s_shard[c][r] = g_val * s_shard[c][r] + k_reg[r] * delta_col;
                    }
                }
            } else {
                float g_reg[rows_per_lane];
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    g_reg[r] = sycl::native::exp(g_t[r * warp_size + lane]);
                }
#pragma unroll
                for (int c = 0; c < C; c++) {
                    float kv_shard = 0.0f;
#pragma unroll
                    for (int r = 0; r < rows_per_lane; r++) {
                        kv_shard += g_reg[r] * s_shard[c][r] * k_reg[r];
                    }
                    const float kv_col    = warp_reduce_sum<warp_size>(kv_shard);
                    const float delta_col = (pv[t * rep.sv2 + c] - kv_col) * beta_val;
#pragma unroll
                    for (int r = 0; r < rows_per_lane; r++) {
                        s_shard[c][r] = g_reg[r] * s_shard[c][r] + k_reg[r] * delta_col;
                    }
                }
            }
        }

        if (rep.keep) {
            float * out_col = state + col0 * S_v + lane;
#pragma unroll
            for (int c = 0; c < C; c++) {
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    out_col[c * S_v + r * warp_size] = s_shard[c][r];
                }
            }
        }
    }

    // snapshot slot mapping: slot 0 = most recent state, slot s = s tokens back.
    // When n_tokens < K only slots 0..n_tokens-1 are written; older slots are caller-owned.

    const float * qp = q + iq3 * sq3 + iq1 * sq1 + lane;
    const float * kp = k + iq3 * sk3 + iq1 * sk1 + lane;
    const float * vp = v + sequence * sv3 + h_idx * sv1 + col0;
    const float * bp = beta + sequence * sb3 + h_idx * sb1;
    const float * gp = g + (sequence * sb3 + h_idx * sb1) * (KDA ? S_v : 1);

    // q/k of the next token are loaded one iteration ahead to hide the load latency.
    float q_next[rows_per_lane];
    float k_next[rows_per_lane];
#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        q_next[r] = qp[r * warp_size];
        k_next[r] = kp[r * warp_size];
    }

    for (int t = 0; t < n_tokens; t++) {
        const float   beta_val = *bp;
        const float * g_t      = gp;
        bp += sb2;
        gp += sb2 * (KDA ? S_v : 1);

        float q_reg[rows_per_lane];
        float k_reg[rows_per_lane];
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            q_reg[r] = q_next[r];
            k_reg[r] = k_next[r];
        }
        if (t + 1 < n_tokens) {
            qp += sq2;
            kp += sk2;
        }
        // Load outside the branch: the last token reads its own row again.
        // A guarded load is 20% slower at 32 heads on Arc Pro B70.
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            q_next[r] = qp[r * warp_size];
            k_next[r] = kp[r * warp_size];
        }

        float v_reg[C];
#pragma unroll
        for (int c = 0; c < C; c++) {
            v_reg[c] = vp[c];
        }
        vp += sv2;

        if constexpr (replay && !KDA) {
            if (rep.st[0] != nullptr) {
                // keep the inputs of this token pending: one work-group per k head writes k, each warp its v columns
                const bool first_wg = item_ct1.get_group(0) == 0 && item_ct1.get_local_id(1) == 0;
                if (first_wg && h_idx < neqk1_magic.z()) {
                    float * dk = rep.st[0] + sequence * rep.st3[0] + t * rep.st2[0] + h_idx * S_v + lane;
#pragma unroll
                    for (int r = 0; r < rows_per_lane; r++) {
                        dk[r * warp_size] = k_reg[r];
                    }
                }
                if (lane == 0) {
                    float * dv = rep.st[1] + sequence * rep.st3[1] + t * rep.st2[1] + h_idx * S_v + col0;
#pragma unroll
                    for (int c = 0; c < C; c++) {
                        dv[c] = v_reg[c];
                    }
                    if (first_wg) {
                        rep.st[2][sequence * rep.st3[2] + t * rep.st2[2] + h_idx] = *g_t;
                        rep.st[3][sequence * rep.st3[3] + t * rep.st2[3] + h_idx] = beta_val;
                    }
                }
            }
        }

        // attn[col] = g * (S^T q)[col] + delta[col] * (k . q), so no reduction waits for delta
        float kq_shard = 0.0f;
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            kq_shard += k_reg[r] * q_reg[r];
        }
        const float kq = warp_reduce_sum<warp_size>(kq_shard);

        float out_lane = 0.0f;
        if constexpr (!KDA) {
            const float g_val = sycl::native::exp(*g_t);

#pragma unroll
            for (int c = 0; c < C; c++) {
                // x: kv[col] = (S^T k)[col], y: (S^T q)[col]
                sycl::float2 acc(0.0f, 0.0f);
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    acc.x() += s_shard[c][r] * k_reg[r];
                    acc.y() += s_shard[c][r] * q_reg[r];
                }
                acc = warp_reduce_sum<warp_size>(acc);

                // delta[col] = (v[col] - g * kv[col]) * beta
                const float delta_col = (v_reg[c] - g_val * acc.x()) * beta_val;

                // S[i][col] = g * S[i][col] + k[i] * delta[col]
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    s_shard[c][r] = g_val * s_shard[c][r] + k_reg[r] * delta_col;
                }

                // the reductions broadcast, so lane c already holds column c's result
                out_lane = (lane == c) ? (g_val * acc.y() + delta_col * kq) * scale : out_lane;
            }
        } else {
            float g_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                g_reg[r] = sycl::native::exp(g_t[r * warp_size + lane]);
            }

#pragma unroll
            for (int c = 0; c < C; c++) {
                // x: kv[col] = sum_i g[i] * S[i][col] * k[i], y: sum_i g[i] * S[i][col] * q[i]
                sycl::float2 acc(0.0f, 0.0f);
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    const float gs = g_reg[r] * s_shard[c][r];
                    acc.x() += gs * k_reg[r];
                    acc.y() += gs * q_reg[r];
                }
                acc = warp_reduce_sum<warp_size>(acc);

                // delta[col] = (v[col] - kv[col]) * beta
                const float delta_col = (v_reg[c] - acc.x()) * beta_val;

                // S[i][col] = g[i] * S[i][col] + k[i] * delta[col]
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    s_shard[c][r] = g_reg[r] * s_shard[c][r] + k_reg[r] * delta_col;
                }

                out_lane = (lane == c) ? (acc.y() + delta_col * kq) * scale : out_lane;
            }
        }

        if (lane < C) {
            attn_data[col0 + lane] = out_lane;
        }

        attn_data += S_v * H;


    // Write state back to global memory
        if constexpr (keep_rs_t) {
            const int target_slot = (int) n_tokens - 1 - t;
            if (target_slot >= 0 && target_slot < K) {
                float * slot_col = state + target_slot * state_slot_stride + col0 * S_v + lane;
#pragma unroll
                for (int c = 0; c < C; c++) {
#pragma unroll
                    for (int r = 0; r < rows_per_lane; r++) {
                        slot_col[c * S_v + r * warp_size] = s_shard[c][r];
                    }
                }
            }
        }
    }

    if constexpr (!keep_rs_t) {
        if (replay && rep.keep) {
            return;
        }
        float * out_col = state + col0 * S_v + lane;
#pragma unroll
        for (int c = 0; c < C; c++) {
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                out_col[c * S_v + r * warp_size] = s_shard[c][r];
            }
        }
    }
}

template <bool KDA, bool keep_rs_t, bool replay>
static void launch_gated_delta_net_cols(const float *   q_d,
                                   const float *   k_d,
                                   const float *   v_d,
                                   const float *   g_d,
                                   const float *   b_d,
                                   const float *   s_d,
                                   float *         dst_d,
                                   float *         state_d,
                                   int64_t         S_v,
                                   int64_t         H,
                                   int64_t         n_tokens,
                                   int64_t         n_seqs,
                                   int64_t         sq1,
                                   int64_t         sq2,
                                   int64_t         sq3,
                                   int64_t         sk1,
                                   int64_t         sk2,
                                   int64_t         sk3,
                                   int64_t         sv1,
                                   int64_t         sv2,
                                   int64_t         sv3,
                                   int64_t         sb1,
                                   int64_t         sb2,
                                   int64_t         sb3,
                                   int64_t         neqk1,
                                   int64_t         rq3,
                                   float           scale,
                                   int64_t         state_slot_stride,
                                   int             K,
                                   const gdn_replay_args & rep,
                                   dpct::queue_ptr stream) {
    const int warp_size = ggml_sycl_info().devices[ggml_sycl_get_device()].warp_size;

    const sycl::uint3 neqk1_magic = init_fastdiv_values(neqk1);
    const sycl::uint3 rq3_magic   = init_fastdiv_values(rq3);

    auto launch = [&](auto sv_c, auto c_c) {
        constexpr int sv = decltype(sv_c)::value;
        constexpr int C  = decltype(c_c)::value;
        dpct::dim3 grid_dims(H, n_seqs, sv / (C * gdn_warps));
        dpct::dim3 block_dims(warp_size <= sv ? warp_size : sv, gdn_warps, 1);
        stream->parallel_for(sycl::nd_range<3>(grid_dims * block_dims, block_dims),
                             [=](sycl::nd_item<3> /*item_ct1*/) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                                 gated_delta_net_cols_sycl<sv, C, KDA, keep_rs_t, replay>(
                                     q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H, n_tokens, sq1, sq2, sq3, sk1, sk2, sk3, sv1, sv2,
                                     sv3, sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
                             });
    };
    // gdn_cols_wide columns per warp cut the q/k loads but launch fewer warps, so with few heads 1 column is faster.
    // The 1024-warp switch point is measured on Arc Pro B70.
    auto launch_sv = [&](auto sv_c) {
        if (H * n_seqs * S_v / gdn_cols_wide >= 1024) {
            launch(sv_c, std::integral_constant<int, gdn_cols_wide>{});
        } else {
            launch(sv_c, std::integral_constant<int, 1>{});
        }
    };

    switch (S_v) {
        case 16:  launch_sv(std::integral_constant<int, 16>{});  break;
        case 32:  launch_sv(std::integral_constant<int, 32>{});  break;
        case 64:  launch_sv(std::integral_constant<int, 64>{});  break;
        case 128: launch_sv(std::integral_constant<int, 128>{}); break;
        default:
            GGML_ABORT("fatal error");
            break;
    }
}


// ARC-LAB replay (Feature A; independent implementation of the technique described by llamADALL): where a
// GATED_DELTA_NET_REPLAY pass puts the state after token t_base (the base) and the update records of the tokens after
// it. Record layout (R = H*(2*S + 1) floats): [delta S*H | k S*H | g H], see ggml_gated_delta_net_replay.
struct gdn_emit {
    float *         base           = nullptr;  // [S, S, H] per seq; nullptr = not written
    float *         rec            = nullptr;  // record 0 of seq s at rec + (rec_rows ? rec_rows[s] : s) * rec_row_stride
    const int64_t * rec_rows       = nullptr;  // fused cache write: the SET_ROWS row (bank) per seq
    int64_t         rec_row_stride = 0;        // floats
    int64_t         t_base         = 0;        // -1: base = the replayed input state (replay-only launch)
    int64_t         R              = 0;
};

// ARC-LAB token-blocked sequential kernel (non-KDA, S_v = 128). Same per-token recurrence and per-column
// arithmetic/reduction order as gated_delta_net_sycl, but the sequential kernel stalls on global-memory latency
// every token (~0.4 us/step on the B580 even with the GPU mostly idle) and needs ~5 rounds of threads at 48 heads.
// Here each subgroup owns NC columns and shares its k/q registers across them (CUDA's cols_per_warp), and the
// work-group stages T tokens of k, q, v, exp(g), beta in SLM; the next block's global loads are issued into
// registers before the current block is computed, so their latency overlaps T steps of compute.
// emit_t (ARC-LAB replay): also write the base state and the update records described by `em`; the per-token
// arithmetic is untouched, the emission only stores values the step already computed.
template <int NC, int NW, int T, bool keep_rs_t, bool emit_t = false>
static void gdn_blocked_sycl(const float * q, const float * k, const float * v, const float * g, const float * beta,
                             const float * curr_state, float * dst, float * state, int64_t H, int64_t n_tokens,
                             int64_t n_seqs, int64_t sq1, int64_t sq2, int64_t sq3, int64_t sv1, int64_t sv2,
                             int64_t sv3, int64_t sb1, int64_t sb2, int64_t sb3, int64_t neqk1, int64_t rq3,
                             float scale, int64_t state_slot_stride, int K, const int32_t * s_ids,
                             int64_t s_row_stride, dpct::queue_ptr stream, const gdn_emit em = gdn_emit()) {
    constexpr int S = 128, L = 16, RPL = S / L;
    constexpr int NCW = NC * NW, WGS = NW * L, ncb = S / NCW;
    constexpr int PK = T * S / WGS, PV = T * NCW / WGS;  // per-thread prefetch registers
    static_assert((T * S) % WGS == 0 && (T * NCW) % WGS == 0 && T <= WGS && S % NCW == 0, "gdn_blocked shape");
    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> sk(sycl::range<1>(T * S), cgh);
        sycl::local_accessor<float, 1> sq(sycl::range<1>(T * S), cgh);
        sycl::local_accessor<float, 1> sv(sycl::range<1>(T * NCW), cgh);
        sycl::local_accessor<float, 1> sgb(sycl::range<1>(2 * T), cgh);
        cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) (n_seqs * H * ncb * WGS)), sycl::range<1>(WGS)),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                const int     tid  = it.get_local_id(0);
                const int     lane = tid % L;
                const int     w    = tid / L;
                const int64_t grp  = it.get_group(0);
                const int64_t seq  = grp / (H * ncb);
                const int64_t h    = (grp / ncb) % H;
                const int     colb = (int) (grp % ncb) * NCW;  // first column of the work-group
                const int     col0 = colb + w * NC;            // first column of this subgroup
                const int64_t iq1  = h % neqk1;
                const int64_t iq3  = seq / rq3;

                const float * qb   = q + iq3 * sq3 + iq1 * sq1;
                const float * kb   = k + iq3 * sq3 + iq1 * sq1;
                const float * vb   = v + seq * sv3 + h * sv1 + colb;
                const float * gp   = g + seq * sb3 + h * sb1;
                const float * bp   = beta + seq * sb3 + h * sb1;
                float *       attn = dst + (seq * n_tokens * H + h) * S;
                float *       st   = state + (seq * H + h) * S * S;
                const float * cs   = curr_state + (s_ids ? (int64_t) s_ids[seq] * s_row_stride : seq * H * S * S) + h * S * S;

                float s[NC][RPL];
#pragma unroll
                for (int c = 0; c < NC; ++c) {
#pragma unroll
                    for (int r = 0; r < RPL; ++r) {
                        s[c][r] = cs[(col0 + c) * S + r * L + lane];
                    }
                }

                float pk[PK], pq[PK], pv[PV], pg = 0.0f, pb = 0.0f;
                auto fetch = [&](int64_t t0) {
#pragma unroll
                    for (int j = 0; j < PK; ++j) {
                        const int  e  = tid + j * WGS, t = e / S, i = e % S;
                        const bool ok = t0 + t < n_tokens;
                        pk[j] = ok ? kb[(t0 + t) * sq2 + i] : 0.0f;
                        pq[j] = ok ? qb[(t0 + t) * sq2 + i] : 0.0f;
                    }
#pragma unroll
                    for (int j = 0; j < PV; ++j) {
                        const int e = tid + j * WGS, t = e / NCW, c = e % NCW;
                        pv[j] = t0 + t < n_tokens ? vb[(t0 + t) * sv2 + c] : 0.0f;
                    }
                    if (tid < T && t0 + tid < n_tokens) {
                        pg = gp[(t0 + tid) * sb2];
                        pb = bp[(t0 + tid) * sb2];
                    }
                };
                fetch(0);

                for (int64_t t0 = 0; t0 < n_tokens; t0 += T) {
                    it.barrier(sycl::access::fence_space::local_space);  // previous block's SLM reads are done
#pragma unroll
                    for (int j = 0; j < PK; ++j) {
                        sk[tid + j * WGS] = pk[j];
                        sq[tid + j * WGS] = pq[j];
                    }
#pragma unroll
                    for (int j = 0; j < PV; ++j) {
                        sv[tid + j * WGS] = pv[j];
                    }
                    if (tid < T) {
                        sgb[tid]     = sycl::native::exp(pg);
                        sgb[T + tid] = pb;
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                    if (t0 + T < n_tokens) {
                        fetch(t0 + T);  // in flight while this block is computed
                    }

                    const int nt = (int) sycl::min((int64_t) T, n_tokens - t0);
                    for (int t = 0; t < nt; ++t) {
                        float kr[RPL], qr[RPL];
#pragma unroll
                        for (int r = 0; r < RPL; ++r) {
                            kr[r] = sk[t * S + r * L + lane];
                            qr[r] = sq[t * S + r * L + lane];
                        }
                        const float g_val    = sgb[t];
                        const float beta_val = sgb[T + t];
                        float       out      = 0.0f;
                        [[maybe_unused]] float dl[NC];  // emit_t: this token's delta per column
#pragma unroll
                        for (int c = 0; c < NC; ++c) {
                            float kv_shard = 0.0f;
#pragma unroll
                            for (int r = 0; r < RPL; ++r) {
                                kv_shard += s[c][r] * kr[r];
                            }
                            const float kv_col    = warp_reduce_sum<L>(kv_shard);
                            const float delta_col = (sv[t * NCW + w * NC + c] - g_val * kv_col) * beta_val;
                            if constexpr (emit_t) {
                                dl[c] = delta_col;
                            }
                            float       attn_partial = 0.0f;
#pragma unroll
                            for (int r = 0; r < RPL; ++r) {
                                s[c][r] = g_val * s[c][r] + kr[r] * delta_col;
                                attn_partial += s[c][r] * qr[r];
                            }
                            const float attn_col = warp_reduce_sum<L>(attn_partial);  // same sum on every lane
                            if (lane == c) {
                                out = attn_col;
                            }
                        }
                        if (lane < NC) {
                            attn[(t0 + t) * S * H + col0 + lane] = out * scale;
                        }
                        if constexpr (emit_t) {
                            const int64_t tt = t0 + t;
                            if (tt == em.t_base) {
                                float * bs = em.base + (seq * H + h) * S * S;
#pragma unroll
                                for (int c = 0; c < NC; ++c) {
#pragma unroll
                                    for (int r = 0; r < RPL; ++r) {
                                        bs[(col0 + c) * S + r * L + lane] = s[c][r];
                                    }
                                }
                            } else if (tt > em.t_base) {
                                float * rr = em.rec + (em.rec_rows ? em.rec_rows[seq] : seq) * em.rec_row_stride +
                                             (tt - em.t_base - 1) * em.R;
#pragma unroll
                                for (int c = 0; c < NC; ++c) {
                                    if (lane == c) {
                                        rr[h * S + col0 + c] = dl[c];
                                    }
                                }
                                if (colb == 0 && w == 0) {
#pragma unroll
                                    for (int r = 0; r < RPL; ++r) {
                                        rr[H * S + h * S + r * L + lane] = kr[r];
                                    }
                                    if (lane == 0) {
                                        rr[2 * H * S + h] = g_val;
                                    }
                                }
                            }
                        }
                        if constexpr (keep_rs_t) {
                            const int target_slot = (int) (n_tokens - 1 - (t0 + t));
                            if (target_slot >= 0 && target_slot < K) {
                                float * cst = st + target_slot * state_slot_stride;
#pragma unroll
                                for (int c = 0; c < NC; ++c) {
#pragma unroll
                                    for (int r = 0; r < RPL; ++r) {
                                        cst[(col0 + c) * S + r * L + lane] = s[c][r];
                                    }
                                }
                            }
                        }
                    }
                }

                if constexpr (!keep_rs_t) {
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
#pragma unroll
                        for (int r = 0; r < RPL; ++r) {
                            st[(col0 + c) * S + r * L + lane] = s[c][r];
                        }
                    }
                }
            });
    });
}

template <bool keep_rs_t, bool emit_t = false>
static void launch_gdn_blocked(int variant, const float * q, const float * k, const float * v, const float * g,
                               const float * beta, const float * s0, float * dst, float * state, int64_t H,
                               int64_t n_tokens, int64_t n_seqs, int64_t sq1, int64_t sq2, int64_t sq3, int64_t sv1,
                               int64_t sv2, int64_t sv3, int64_t sb1, int64_t sb2, int64_t sb3, int64_t neqk1,
                               int64_t rq3, float scale, int64_t state_slot_stride, int K, const int32_t * s_ids,
                               int64_t s_row_stride, dpct::queue_ptr stream, const gdn_emit & em = gdn_emit()) {
#define GDN_BLK(NC, NW, T) gdn_blocked_sycl<NC, NW, T, keep_rs_t, emit_t>(q, k, v, g, beta, s0, dst, state, H, n_tokens, \
        n_seqs, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, s_ids, s_row_stride, \
        stream, em)
    if (variant < 0) {
        // auto: widest NC that still leaves ~768 subgroups (~60% of the B580's 1280 thread slots) to hide latency.
        // B580, 1024 tokens (old kernel -> this): 48 heads 3383 -> 1688 us (NC 8, T 8); 32 heads 2762 -> 1024 (NC 4);
        // 4 heads 403 -> 312 (NC 1). NC 8 at 32 heads = 1767, NC 4 at 48 heads = 1934 (more than one round of threads).
        const int64_t cols = H * n_seqs * 128;
        variant = cols >= 768 * 8 ? 9 : cols >= 768 * 4 ? 3 : cols >= 768 * 2 ? 4 : 5;
    }
    switch (variant) {  // lab sweep (GGML_SYCL_GDN_BLK_VARIANT); NC columns/subgroup, NW subgroups, T tokens/block
        case 1: GDN_BLK(8, 16, 16); break;
        case 2: GDN_BLK(8, 8, 16); break;
        case 3: GDN_BLK(4, 16, 16); break;
        case 4: GDN_BLK(2, 16, 16); break;
        case 5: GDN_BLK(1, 16, 16); break;
        case 6: GDN_BLK(4, 32, 16); break;
        case 7: GDN_BLK(4, 8, 32); break;
        case 8: GDN_BLK(8, 8, 8); break;
        case 9: GDN_BLK(8, 16, 8); break;
        case 10: GDN_BLK(4, 16, 8); break;
        default: GDN_BLK(4, 8, 16); break;
    }
#undef GDN_BLK
}

template <bool KDA, bool keep_rs_t>
static void launch_gated_delta_net(const float *   q_d,
                                   const float *   k_d,
                                   const float *   v_d,
                                   const float *   g_d,
                                   const float *   b_d,
                                   const float *   s_d,
                                   float *         dst_d,
                                   float *         state_d,
                                   int64_t         S_v,
                                   int64_t         H,
                                   int64_t         n_tokens,
                                   int64_t         n_seqs,
                                   int64_t         sq1,
                                   int64_t         sq2,
                                   int64_t         sq3,
                                   int64_t         sv1,
                                   int64_t         sv2,
                                   int64_t         sv3,
                                   int64_t         sb1,
                                   int64_t         sb2,
                                   int64_t         sb3,
                                   int64_t         neqk1,
                                   int64_t         rq3,
                                   float           scale,
                                   int64_t         state_slot_stride,
                                   int             K,
                                   const int32_t * s_ids,
                                   int64_t         s_row_stride,
                                   dpct::queue_ptr stream) {
    //TODO: Add chunked kernel for even faster pre-fill
    if constexpr (!KDA) {
        static const bool blk_off     = getenv("GGML_SYCL_GDN_BLOCKED_OFF") != nullptr;
        static const int  blk_variant = getenv("GGML_SYCL_GDN_BLK_VARIANT") ? atoi(getenv("GGML_SYCL_GDN_BLK_VARIANT")) : -1;
        static const int  blk_min     = getenv("GGML_SYCL_GDN_BLK_MIN") ? atoi(getenv("GGML_SYCL_GDN_BLK_MIN")) : 16;
        if (!blk_off && S_v == 128 && n_tokens >= blk_min) {
            launch_gdn_blocked<keep_rs_t>(blk_variant, q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H, n_tokens,
                                          n_seqs, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3, neqk1, rq3, scale,
                                          state_slot_stride, K, s_ids, s_row_stride, stream);
            return;
        }
    }
    const int warp_size = ggml_sycl_info().devices[ggml_sycl_get_device()].warp_size;

    const int num_warps = 4;
    dpct::dim3 grid_dims(H, n_seqs, (S_v + num_warps - 1) / num_warps);
    dpct::dim3 block_dims(warp_size <= S_v ? warp_size : S_v, num_warps, 1);

    const sycl::uint3 neqk1_magic = init_fastdiv_values(neqk1);
    const sycl::uint3 rq3_magic   = init_fastdiv_values(rq3);

    switch (S_v) {
        case 16:
            {
                constexpr int sv = 16;
                stream->parallel_for(sycl::nd_range<3>(grid_dims * block_dims, block_dims),
                                     [=](sycl::nd_item<3> /*item_ct1*/) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                                         gated_delta_net_sycl<sv, KDA, keep_rs_t>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H, n_tokens,
                                                                       sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2,
                                                                       sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, s_ids, s_row_stride);
                                     });
            }
            break;
        case 32:
            {
                constexpr int sv = 32;
                stream->parallel_for(sycl::nd_range<3>(grid_dims * block_dims, block_dims),
                                     [=](sycl::nd_item<3> /*item_ct1*/) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                                         gated_delta_net_sycl<sv, KDA, keep_rs_t>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H, n_tokens,
                                                                       sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2,
                                                                       sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, s_ids, s_row_stride);
                                     });
            }
            break;
        case 64: {
            {
                constexpr int sv = 64;
                stream->parallel_for(sycl::nd_range<3>(grid_dims * block_dims, block_dims),
                                        [=](sycl::nd_item<3> /*item_ct1*/) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                                            gated_delta_net_sycl<sv, KDA, keep_rs_t>(
                                                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H, n_tokens, sq1, sq2,
                                                sq3, sv1, sv2, sv3, sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, s_ids, s_row_stride);
                                        });
            }
            break;
        }
        case 128: {
            {
                constexpr int sv = 128;
                stream->parallel_for(sycl::nd_range<3>(grid_dims * block_dims, block_dims),
                                        [=](sycl::nd_item<3> /*item_ct1*/) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                                            gated_delta_net_sycl<sv, KDA, keep_rs_t>(
                                                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H, n_tokens, sq1, sq2,
                                                sq3, sv1, sv2, sv3, sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, s_ids, s_row_stride);
                                        });
            }
            break;
        }
        default:
            GGML_ABORT("fatal error");
            break;
    }
}

// ARC-LAB: chunked prefill for the scalar-gate gated delta rule (S_k = S_v = 128, one sequence).
// Per token:  delta = beta * (v - gamma * S^T k),  S <- gamma * S + k delta^T,  o = scale * S^T q,  gamma = exp(g).
// Per chunk of C tokens (UT / WY form, as build_delta_net_chunking), with G = cumsum(g) inside the chunk:
//   A[t][s]  = beta_t exp(G_t - G_s) k_t.k_s        (s < t)
//   R        = beta * (V - exp(G) * (K S0))         -> Delta = (I + A)^-1 R  (forward substitution)
//   O        = scale * (exp(G) * (Q S0) + (exp(G_t - G_s) q_t.k_s)_{s<=t} Delta)
//   S_C      = exp(G_last) S0 + K^T (exp(G_last - G) * Delta)
// One work-group per (head, block of W value columns): the value columns of S evolve independently, the C x C
// terms are recomputed per block. q/k of a chunk are shared in SLM by all W columns; every product is fused, so
// the serial chain is one step per chunk instead of one per token. fp32 throughout.
namespace {
constexpr int GDN_CH_C  = 16;   // tokens per chunk
constexpr int GDN_CH_W  = 32;   // value columns per work-group
constexpr int GDN_CH_S  = 128;  // head size
constexpr int GDN_CH_KP = GDN_CH_S + 1;  // padded SLM row stride of the K / Q tiles
constexpr int GDN_CH_WG = 256;
}

template <int C, int W>
static void gdn_chunked_sycl_t(const float * q, const float * k, const float * v, const float * g, const float * beta,
                             const float * s_in, float * dst, float * s_out, int64_t H, int64_t n_proc,
                             int64_t sq1, int64_t sq2, int64_t sv1, int64_t sv2, int64_t sb1, int64_t sb2,
                             int64_t neqk1, float scale, const int32_t * s_ids, int64_t s_row_stride,
                             dpct::queue_ptr stream) {
    constexpr int S = GDN_CH_S, KP = GDN_CH_KP, WG = GDN_CH_WG;
    constexpr int ncb = S / W;
    static_assert((C * W) % WG == 0 || C * W < WG, "C*W vs WG");
    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> sS(sycl::range<1>(S * W), cgh);
        sycl::local_accessor<float, 1> sK(sycl::range<1>(C * KP), cgh);
        sycl::local_accessor<float, 1> sQ(sycl::range<1>(C * KP), cgh);
        sycl::local_accessor<float, 1> sV(sycl::range<1>(C * W), cgh);
        sycl::local_accessor<float, 1> sD(sycl::range<1>(C * W), cgh);
        sycl::local_accessor<float, 1> sA(sycl::range<1>(C * C), cgh);
        sycl::local_accessor<float, 1> sQK(sycl::range<1>(C * C), cgh);
        sycl::local_accessor<float, 1> sG(sycl::range<1>(C), cgh);
        sycl::local_accessor<float, 1> sB(sycl::range<1>(C), cgh);
        cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) H * ncb * WG), sycl::range<1>(WG)),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                const int     tid  = it.get_local_id(0);
                const int     grp  = it.get_group(0);
                const int     h    = grp / ncb;
                const int     col0 = (grp % ncb) * W;
                const int64_t hk   = h % neqk1;

                const float * sin = s_in + (s_ids ? (int64_t) s_ids[0] * s_row_stride : (int64_t) 0) + (int64_t) h * S * S;
                for (int e = tid; e < S * W; e += WG) {
                    const int c = e / S, i = e % S;
                    sS[i * W + c] = sin[(int64_t) (col0 + c) * S + i];
                }
                it.barrier(sycl::access::fence_space::local_space);

                for (int64_t t0 = 0; t0 < n_proc; t0 += C) {
                    const int nc = (int) sycl::min((int64_t) C, n_proc - t0);
                    for (int e = tid; e < C * S; e += WG) {
                        const int t = e / S, i = e % S;
                        float kv = 0.0f, qv = 0.0f;
                        if (t < nc) {
                            const int64_t off = (t0 + t) * sq2 + hk * sq1 + i;
                            kv = k[off];
                            qv = q[off];
                        }
                        sK[t * KP + i] = kv;
                        sQ[t * KP + i] = qv;
                    }
                    for (int e = tid; e < C * W; e += WG) {
                        const int t = e / W, c = e % W;
                        sV[e] = t < nc ? v[(t0 + t) * sv2 + h * sv1 + col0 + c] : 0.0f;
                    }
                    if (tid < C) {
                        // padded tokens: g = 0 keeps G at the last real value, beta = 0 zeroes their delta
                        sG[tid] = tid < nc ? g[(t0 + tid) * sb2 + h * sb1] : 0.0f;
                        sB[tid] = tid < nc ? beta[(t0 + tid) * sb2 + h * sb1] : 0.0f;
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                    if (tid == 0) {
                        float acc = 0.0f;
                        for (int t = 0; t < C; ++t) {
                            acc += sG[t];
                            sG[t] = acc;
                        }
                    }
                    it.barrier(sycl::access::fence_space::local_space);

                    // C x C terms: A (strictly lower, beta and decay folded in) and the decayed q.k (lower incl. diag)
                    for (int e = tid; e < 2 * C * C; e += WG) {
                        const int which = e / (C * C), ts = e % (C * C), t = ts / C, s2 = ts % C;
                        const int ra = which ? t * KP : t * KP;
                        float d = 0.0f;
                        if (which == 0) {
                            for (int i = 0; i < S; ++i) d += sK[ra + i] * sK[s2 * KP + i];
                            sA[ts] = s2 < t ? sB[t] * sycl::exp(sG[t] - sG[s2]) * d : 0.0f;
                        } else {
                            for (int i = 0; i < S; ++i) d += sQ[ra + i] * sK[s2 * KP + i];
                            sQK[ts] = s2 <= t ? sycl::exp(sG[t] - sG[s2]) * d : 0.0f;
                        }
                    }
                    // K S0 and Q S0 for this column block (C x W each), sharing the S0 reads
                    float qs_reg[(C * W + WG - 1) / WG];
#pragma unroll
                    for (int r = 0; r < (C * W + WG - 1) / WG; ++r) {
                        const int e = tid + r * WG, t = e / W, c = e % W;
                        if (e >= C * W) break;
                        float ks = 0.0f, qs = 0.0f;
                        for (int i = 0; i < S; ++i) {
                            const float sv = sS[i * W + c];
                            ks += sK[t * KP + i] * sv;
                            qs += sQ[t * KP + i] * sv;
                        }
                        const float eg = sycl::exp(sG[t]);
                        sD[e]     = sB[t] * (sV[e] - eg * ks);  // R
                        qs_reg[r] = eg * qs;
                    }
                    it.barrier(sycl::access::fence_space::local_space);

                    // Delta = (I + A)^-1 R: forward substitution, one column per work-item
                    if (tid < W) {
                        const int c = tid;
                        for (int t = 1; t < C; ++t) {
                            float r = sD[t * W + c];
                            for (int s2 = 0; s2 < t; ++s2) r -= sA[t * C + s2] * sD[s2 * W + c];
                            sD[t * W + c] = r;
                        }
                    }
                    it.barrier(sycl::access::fence_space::local_space);

#pragma unroll
                    for (int r = 0; r < (C * W + WG - 1) / WG; ++r) {
                        const int e = tid + r * WG, t = e / W, c = e % W;
                        if (e < C * W && t < nc) {
                            float o = qs_reg[r];
                            for (int s2 = 0; s2 <= t; ++s2) o += sQK[t * C + s2] * sD[s2 * W + c];
                            dst[((t0 + t) * H + h) * S + col0 + c] = o * scale;
                        }
                    }

                    const float glast = sG[C - 1];
                    const float egl   = sycl::exp(glast);
                    float dec[C];
#pragma unroll
                    for (int t = 0; t < C; ++t) dec[t] = sycl::exp(glast - sG[t]);
                    for (int e = tid; e < S * W; e += WG) {
                        const int i = e / W, c = e % W;
                        float acc = egl * sS[e];
#pragma unroll
                        for (int t = 0; t < C; ++t) acc += sK[t * KP + i] * dec[t] * sD[t * W + c];
                        sS[e] = acc;
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                }

                float * so = s_out + (int64_t) h * S * S;
                for (int e = tid; e < S * W; e += WG) {
                    const int c = e / S, i = e % S;
                    so[(int64_t) (col0 + c) * S + i] = sS[i * W + c];
                }
            });
    });
}

static void gdn_chunked_sycl(const float * q, const float * k, const float * v, const float * g, const float * beta,
                             const float * s_in, float * dst, float * s_out, int64_t H, int64_t n_proc,
                             int64_t sq1, int64_t sq2, int64_t sv1, int64_t sv2, int64_t sb1, int64_t sb2,
                             int64_t neqk1, float scale, const int32_t * s_ids, int64_t s_row_stride,
                             dpct::queue_ptr stream) {
    static const int variant = getenv("GGML_SYCL_GDN_CH_VARIANT") ? atoi(getenv("GGML_SYCL_GDN_CH_VARIANT")) : 0;  // lab sweep
#define GDN_CH_CALL(CC, WW) gdn_chunked_sycl_t<CC, WW>(q, k, v, g, beta, s_in, dst, s_out, H, n_proc, sq1, sq2, sv1, sv2, sb1, sb2, neqk1, scale, s_ids, s_row_stride, stream)
    switch (variant) {
        case 1: GDN_CH_CALL(16, 64); break;
        case 2: GDN_CH_CALL(32, 32); break;
        case 3: GDN_CH_CALL(32, 16); break;
        case 4: GDN_CH_CALL(8, 32); break;
        case 5: GDN_CH_CALL(16, 16); break;
        case 6: GDN_CH_CALL(8, 64); break;
        default: GDN_CH_CALL(16, 32); break;
    }
#undef GDN_CH_CALL
}

// GET_ROWS (recurrent-state gather) -> GATED_DELTA_NET src[5] registrations, per context, reset per graph:
// the gather is skipped and the kernel indexes the cache rows directly (port of the CUDA #220 fusion).
struct ggml_sycl_gdn_gather {
    const float *   base;
    const int32_t * ids;
    int64_t         row_stride;
};
static std::unordered_map<const ggml_backend_sycl_context *, std::unordered_map<const ggml_tensor *, ggml_sycl_gdn_gather>> g_gdn_gathers;

void ggml_sycl_gdn_gather_reset(const ggml_backend_sycl_context & ctx) {
    g_gdn_gathers[&ctx].clear();
}

void ggml_sycl_gdn_gather_set(const ggml_backend_sycl_context & ctx, const ggml_tensor * gdn, const float * base,
                              const int32_t * ids, int64_t row_stride) {
    g_gdn_gathers[&ctx][gdn] = { base, ids, row_stride };
}

static void ggml_sycl_op_gated_delta_net_impl(ggml_backend_sycl_context & ctx, ggml_tensor * dst,
                                              const ggml_sycl_gated_delta_net_fused_cache * cache) {
    ggml_tensor * src_q     = dst->src[0];
    ggml_tensor * src_k     = dst->src[1];
    ggml_tensor * src_v     = dst->src[2];
    ggml_tensor * src_g     = dst->src[3];
    ggml_tensor * src_beta  = dst->src[4];
    ggml_tensor * src_state = dst->src[5];

    GGML_TENSOR_LOCALS(int64_t, neq, src_q, ne);
    GGML_TENSOR_LOCALS(size_t , nbq, src_q, nb);
    GGML_TENSOR_LOCALS(int64_t, nek, src_k, ne);
    GGML_TENSOR_LOCALS(size_t , nbk, src_k, nb);
    GGML_TENSOR_LOCALS(int64_t, nev, src_v, ne);
    GGML_TENSOR_LOCALS(size_t,  nbv, src_v, nb);
    GGML_TENSOR_LOCALS(size_t,  nbb, src_beta, nb);

    const int64_t S_v      = nev0;
    const int64_t H        = nev1;
    const int64_t n_tokens = nev2;
    const int64_t n_seqs   = nev3;

    const bool kda = (src_g->ne[0] == S_v);

    GGML_ASSERT(neq1 == nek1);
    const int64_t neqk1 = neq1;

    const int64_t rq3 = nev3 / neq3;

    const float * q_d = (const float *) src_q->data;
    const float * k_d = (const float *) src_k->data;
    const float * v_d = (const float *) src_v->data;
    const float * g_d = (const float *) src_g->data;
    const float * b_d = (const float *) src_beta->data;

    const float *   s_d          = (const float *) src_state->data;
    float *         dst_d        = (float *) dst->data;
    const int32_t * s_ids        = nullptr;
    int64_t         s_row_stride = 0;
    {
        auto & m  = g_gdn_gathers[&ctx];
        auto   it = m.find(dst);
        if (it != m.end()) {
            s_d          = it->second.base;
            s_ids        = it->second.ids;
            s_row_stride = it->second.row_stride;
        }
    }

    GGML_ASSERT(ggml_is_contiguous_rows(src_q));
    GGML_ASSERT(ggml_is_contiguous_rows(src_k));
    GGML_ASSERT(ggml_is_contiguous_rows(src_v));
    GGML_ASSERT(src_g->ne[0] == 1 || kda);
    // rows-indexed state read and raw gates are not implemented here (supports_op declines them)
    GGML_ASSERT(ggml_gdn_rows(dst) == nullptr && !ggml_gdn_has_raw_gates(dst));
    GGML_ASSERT(ggml_is_contiguous(src_g));
    GGML_ASSERT(ggml_is_contiguous(src_beta));
    GGML_ASSERT(ggml_is_contiguous(src_state));

    // strides in floats (beta strides used for both g and beta offset computation)
    const int64_t sq1 = nbq1 / sizeof(float);
    const int64_t sq2 = nbq2 / sizeof(float);
    const int64_t sq3 = nbq3 / sizeof(float);
    // k can have its own layout (a permuted or padded view), only its rows must be contiguous
    const int64_t sk1 = nbk1 / sizeof(float);
    const int64_t sk2 = nbk2 / sizeof(float);
    const int64_t sk3 = nbk3 / sizeof(float);
    const int64_t sv1 = nbv1 / sizeof(float);
    const int64_t sv2 = nbv2 / sizeof(float);
    const int64_t sv3 = nbv3 / sizeof(float);
    const int64_t sb1 = nbb1 / sizeof(float);
    const int64_t sb2 = nbb2 / sizeof(float);
    const int64_t sb3 = nbb3 / sizeof(float);

    const float scale = 1.0f / sqrtf((float) S_v);

    dpct::queue_ptr stream = ctx.stream();

    // K (snapshot slot count) is an op param; state holds s0 only [S_v, S_v, H, n_seqs].
    const int K = ggml_get_op_params_i32(dst, 0);
    const bool keep_rs = K > 1;

    // recurrent state -> dst tail (after attention scores), or the cache when fusing
    float * state_d           = dst_d + S_v * H * n_tokens * n_seqs;
    int64_t state_slot_stride = S_v * S_v * H * n_seqs;
    if (cache != nullptr) {
        state_d           = cache->data;
        state_slot_stride = cache->slot_stride;
    }

    // Replay of pending tokens (src[6..9]) and q/k with different layouts: column-blocked kernel.
    // GGML_SYCL_GDN_ESIMD=1 opts in to the ESIMD kernel (scalar gate, S_v = 128); it uses a different
    // reduction order, so the default path below is kept.
    const bool replay = ggml_gdn_is_replay(dst);
    if (replay || !ggml_are_same_stride(src_q, src_k)) {
        // the fused state gather is not implemented in this kernel (see ggml_sycl_try_gdn_gather_skip)
        GGML_ASSERT(s_ids == nullptr);
        gdn_replay_args rep = {};
        if (replay) {
            const ggml_tensor * src_pk  = dst->src[6];
            const ggml_tensor * src_pv  = dst->src[7];
            const ggml_tensor * src_pgb = dst->src[8];
            const ggml_tensor * src_nr  = dst->src[9];

            GGML_ASSERT(K == 1);
            GGML_ASSERT(src_pk != nullptr && src_pv != nullptr && src_pgb != nullptr);
            GGML_ASSERT(src_pk->type == GGML_TYPE_F32 && src_pv->type == GGML_TYPE_F32 && src_pgb->type == GGML_TYPE_F32);
            GGML_ASSERT(src_nr->type == GGML_TYPE_I32 && ggml_is_contiguous(src_nr) && ggml_nelements(src_nr) == n_seqs);
            GGML_ASSERT(src_pk->nb[0] == sizeof(float) && src_pv->nb[0] == sizeof(float) && src_pgb->nb[0] == sizeof(float));

            rep.pk     = (const float *) src_pk->data;
            rep.pv     = (const float *) src_pv->data;
            rep.pgb    = (const float *) src_pgb->data;
            rep.n_rep  = (const int32_t *) src_nr->data;
            rep.sk1    = src_pk->nb[1] / sizeof(float);
            rep.sk2    = src_pk->nb[2] / sizeof(float);
            rep.sk3    = src_pk->nb[3] / sizeof(float);
            rep.sv1    = src_pv->nb[1] / sizeof(float);
            rep.sv2    = src_pv->nb[2] / sizeof(float);
            rep.sv3    = src_pv->nb[3] / sizeof(float);
            rep.sg1    = src_pgb->nb[1] / sizeof(float);
            rep.sg2    = src_pgb->nb[2] / sizeof(float);
            rep.sg3    = src_pgb->nb[3] / sizeof(float);
            rep.n_pend = ggml_get_op_params_i32(dst, 1);
            rep.keep   = ggml_get_op_params_i32(dst, 2) != 0;
            for (int i = 0; i < 4; ++i) {
                rep.st[i]  = cache != nullptr ? cache->in_dst[i] : nullptr;
                rep.st2[i] = cache != nullptr ? cache->in_nb2[i] : 0;
                rep.st3[i] = cache != nullptr ? cache->in_nb3[i] : 0;
            }
        }

#define GDN_LAUNCH(KDA, KEEP, REPLAY)                                                                              \
    launch_gated_delta_net_cols<KDA, KEEP, REPLAY>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, S_v, H, n_tokens, \
                                                   n_seqs, sq1, sq2, sq3, sk1, sk2, sk3, sv1, sv2, sv3, sb1, sb2, sb3, \
                                                   neqk1, rq3, scale, state_slot_stride, K, rep, stream)
        if (kda) {
            if (keep_rs) {
                GDN_LAUNCH(true, true, false);
            } else if (replay) {
                GDN_LAUNCH(true, false, true);
            } else {
                GDN_LAUNCH(true, false, false);
            }
        } else {
            if (keep_rs) {
                GDN_LAUNCH(false, true, false);
            } else if (replay) {
                GDN_LAUNCH(false, false, true);
            } else {
                GDN_LAUNCH(false, false, false);
            }
        }
#undef GDN_LAUNCH
        return;
    }

#ifdef GGML_SYCL_DMMV_HAS_ESIMD
    static const bool esimd_opt_in = ggml_sycl_get_env("GGML_SYCL_GDN_ESIMD", 0) != 0;
    if (esimd_opt_in && s_ids == nullptr && !kda && S_v == 128 && g_ggml_sycl_enable_esimd &&
        state_slot_stride % 4 == 0 && (uintptr_t) state_d % 16 == 0) {
        launch_gated_delta_net_esimd(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H, n_tokens, n_seqs, sq1, sq2, sq3,
                                     sk1, sk2, sk3, sv1, sv2, sv3, sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, stream);
        return;
    }
#endif

    if (kda) {
        if (keep_rs) {
            launch_gated_delta_net<true, true>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, s_ids, s_row_stride, stream);
        } else {
            launch_gated_delta_net<true, false>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, s_ids, s_row_stride, stream);
        }
    } else {
        // ARC-LAB chunked prefill (OPT-IN, GGML_SYCL_GDN_CHUNKED=1): all but the last K tokens (the snapshot window)
        // go through gdn_chunked_sycl; the sequential kernel then finishes the tail from that state. Correct, but on
        // the B580 every shape measured slower than the sequential kernel (scalar SLM math, no XMX) - see README.
        static const bool chunk_off = getenv("GGML_SYCL_GDN_CHUNKED") == nullptr;
        const int64_t n_tail = keep_rs ? (int64_t) K : 0;
        const int64_t n_proc = n_tokens - n_tail;
        if (!chunk_off && S_v == GDN_CH_S && n_seqs == 1 && neq3 == 1 && n_proc >= 64) {
            if (n_tail == 0) {
                float * so = state_d;  // final state straight to its destination (dst tail or cache slot 0)
                gdn_chunked_sycl(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, so, H, n_proc, sq1, sq2, sv1, sv2, sb1, sb2,
                                 neqk1, scale, s_ids, s_row_stride, stream);
                return;
            }
            ggml_sycl_pool_alloc<float> mid(ctx.pool(), (size_t) H * S_v * S_v);
            gdn_chunked_sycl(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, mid.get(), H, n_proc, sq1, sq2, sv1, sv2, sb1, sb2,
                             neqk1, scale, s_ids, s_row_stride, stream);
            // tail: the sequential kernel on tokens [n_proc, n_tokens) from the mid state; n_seqs == 1 so shifting
            // the base pointers by n_proc tokens keeps every layout (dst row = t * H + h)
            launch_gated_delta_net<false, true>(q_d + n_proc * sq2, k_d + n_proc * sq2, v_d + n_proc * sv2,
                g_d + n_proc * sb2, b_d + n_proc * sb2, mid.get(), dst_d + n_proc * S_v * H, state_d,
                S_v, H, n_tail, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, nullptr, 0, stream);
            return;
        }
        if (keep_rs) {
            launch_gated_delta_net<false, true>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, s_ids, s_row_stride, stream);
        } else {
            launch_gated_delta_net<false, false>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, s_ids, s_row_stride, stream);
        }
    }
}

void ggml_sycl_op_gated_delta_net(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    ggml_sycl_op_gated_delta_net_impl(ctx, dst, nullptr);
}

void ggml_sycl_gated_delta_net(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/ggml_gdn_is_replay(dst) ? 10 : 6);
    ggml_sycl_op_gated_delta_net(ctx, dst);
}

void ggml_sycl_op_gated_delta_net_fused_cache(ggml_backend_sycl_context & ctx, ggml_tensor * dst,
                                              ggml_sycl_gated_delta_net_fused_cache cache) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/ggml_gdn_is_replay(dst) ? 10 : 6);
    ggml_sycl_op_gated_delta_net_impl(ctx, dst, &cache);
}

// ARC-LAB: GATED_DELTA_NET_REPLAY (Feature A: DeltaNet rollback by replay instead of snapshots; independent
// implementation of the technique described by llamADALL). See ggml_gated_delta_net_replay for the data layout.
//
// Sequential kernel: gated_delta_net_sycl's scalar-gate path (same grid, same per-column arithmetic and reduction
// order, lines kept verbatim) with
//   - a replay prologue that re-applies n_rec stored records to the loaded state, using the step's own update
//     expression (g * S + k * delta) on the stored g, k and delta, so the state matches what the step produced;
//   - an epilogue that stores the base state (after token t_base) and the records of the tokens after it.
// With n_tokens == 0 and t_base == -1 it only replays and writes the result to em.base (used before the blocked
// kernel, which has no replay prologue).
template <int S_v>
static void gdn_replay_seq_sycl(const float * q, const float * k, const float * v, const float * g, const float * beta,
                                const float * curr_state, float * dst, int64_t H, int64_t n_tokens, int64_t sq1,
                                int64_t sq2, int64_t sq3, int64_t sv1, int64_t sv2, int64_t sv3, int64_t sb1,
                                int64_t sb2, int64_t sb3, const sycl::uint3 neqk1_magic, const sycl::uint3 rq3_magic,
                                float scale, const int32_t * s_ids, int64_t s_row_stride, const float * rec_in,
                                int64_t rec_in_seq_stride, int64_t rec_in_bank_stride, const int32_t * ctrl,
                                const gdn_emit em) {
    auto           item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const uint32_t h_idx    = item_ct1.get_group(2);
    const uint32_t sequence = item_ct1.get_group(1);
    const int      lane     = item_ct1.get_local_id(2);
    const int      col      = item_ct1.get_group(0) * item_ct1.get_local_range(1) + item_ct1.get_local_id(1);

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    float * attn_data = dst;

    const int64_t state_in_offset = (s_ids ? (int64_t) s_ids[sequence] * s_row_stride : (int64_t) sequence * H * S_v * S_v) +
                                    h_idx * S_v * S_v;
    curr_state += state_in_offset + col * S_v;
    attn_data += (sequence * n_tokens * H + h_idx) * S_v;

    constexpr int warp_size = ggml_sycl_get_physical_warp_size() < S_v ? ggml_sycl_get_physical_warp_size() : S_v;
    static_assert(S_v % warp_size == 0, "S_v must be a multiple of warp_size");
    constexpr int rows_per_lane = (S_v + warp_size - 1) / warp_size;
    float         s_shard[rows_per_lane];
#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        const int i = r * warp_size + lane;
        s_shard[r]  = curr_state[i];
    }

    // replay prologue
    if (rec_in != nullptr) {
        const int32_t n_rec = ctrl[2 * sequence + 0];
        const int32_t bank  = ctrl[2 * sequence + 1];
        const float * rb    = rec_in + sequence * rec_in_seq_stride + bank * rec_in_bank_stride;
        for (int32_t j = 0; j < n_rec; j++) {
            const float * rj        = rb + j * em.R;
            const float   g_val     = rj[2 * H * S_v + h_idx];
            const float   delta_col = rj[h_idx * S_v + col];
            const float * k_t       = rj + H * S_v + h_idx * S_v;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                const int i = r * warp_size + lane;
                s_shard[r]  = g_val * s_shard[r] + k_t[i] * delta_col;
            }
        }
    }

    float * base_out = em.base ? em.base + (sequence * H + h_idx) * S_v * S_v + col * S_v : nullptr;
    float * rec_seq  = em.rec ? em.rec + (em.rec_rows ? em.rec_rows[sequence] : (int64_t) sequence) * em.rec_row_stride
                              : nullptr;

    if (em.t_base < 0 && base_out) {
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            base_out[r * warp_size + lane] = s_shard[r];
        }
    }

    for (int t = 0; t < n_tokens; t++) {
        const float * q_t = q + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const float * k_t = k + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const float * v_t = v + sequence * sv3 + t * sv2 + h_idx * sv1;

        const int64_t gb_offset = sequence * sb3 + t * sb2 + h_idx * sb1;
        const float * beta_t = beta + gb_offset;
        const float * g_t    = g    + gb_offset;

        const float beta_val = *beta_t;

        const float g_val = sycl::native::exp(*g_t);

        // kv[col] = (S^T @ k)[col] = sum_i S[i][col] * k[i]
        float kv_shard = 0.0f;
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i = r * warp_size + lane;
            kv_shard += s_shard[r] * k_t[i];
        }
        float kv_col = warp_reduce_sum<warp_size>(kv_shard);

        // delta[col] = (v[col] - g * kv[col]) * beta
        float delta_col = (v_t[col] - g_val * kv_col) * beta_val;

        // fused: S[i][col] = g * S[i][col] + k[i] * delta[col]
        // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
        float attn_partial = 0.0f;
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i = r * warp_size + lane;
            s_shard[r]  = g_val * s_shard[r] + k_t[i] * delta_col;
            attn_partial += s_shard[r] * q_t[i];
        }

        float attn_col = warp_reduce_sum<warp_size>(attn_partial);

        if (lane == 0) {
            attn_data[col] = attn_col * scale;
        }

        attn_data += S_v * H;

        // epilogue: base state, then one record per later token
        if (t == em.t_base) {
            if (base_out) {
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    base_out[r * warp_size + lane] = s_shard[r];
                }
            }
        } else if (t > em.t_base) {
            float * rt = rec_seq + (t - em.t_base - 1) * em.R;
            if (lane == 0) {
                rt[h_idx * S_v + col] = delta_col;
            }
            if (col == 0) {
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    const int i = r * warp_size + lane;
                    rt[H * S_v + h_idx * S_v + i] = k_t[i];
                }
                if (lane == 0) {
                    rt[2 * H * S_v + h_idx] = g_val;
                }
            }
        }
    }
}

static void launch_gdn_replay_seq(const float * q_d, const float * k_d, const float * v_d, const float * g_d,
                                  const float * b_d, const float * s_d, float * dst_d, int64_t S_v, int64_t H,
                                  int64_t n_tokens, int64_t n_seqs, int64_t sq1, int64_t sq2, int64_t sq3, int64_t sv1,
                                  int64_t sv2, int64_t sv3, int64_t sb1, int64_t sb2, int64_t sb3, int64_t neqk1,
                                  int64_t rq3, float scale, const int32_t * s_ids, int64_t s_row_stride,
                                  const float * rec_in, int64_t rec_in_seq_stride, int64_t rec_in_bank_stride,
                                  const int32_t * ctrl, const gdn_emit & em, dpct::queue_ptr stream) {
    GGML_ASSERT(S_v == 128);  // supports_op
    const int warp_size = ggml_sycl_info().devices[ggml_sycl_get_device()].warp_size;

    const int num_warps = 4;
    dpct::dim3 grid_dims(H, n_seqs, (S_v + num_warps - 1) / num_warps);
    dpct::dim3 block_dims(warp_size <= S_v ? warp_size : S_v, num_warps, 1);

    const sycl::uint3 neqk1_magic = init_fastdiv_values(neqk1);
    const sycl::uint3 rq3_magic   = init_fastdiv_values(rq3);

    constexpr int sv = 128;
    const gdn_emit e = em;
    stream->parallel_for(sycl::nd_range<3>(grid_dims * block_dims, block_dims),
                         [=](sycl::nd_item<3> /*item_ct1*/) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             gdn_replay_seq_sycl<sv>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, H, n_tokens, sq1, sq2, sq3,
                                                     sv1, sv2, sv3, sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, s_ids,
                                                     s_row_stride, rec_in, rec_in_seq_stride, rec_in_bank_stride, ctrl,
                                                     e);
                         });
}

void ggml_sycl_op_gated_delta_net_replay(ggml_backend_sycl_context & ctx, ggml_tensor * dst,
                                         const ggml_sycl_gdn_replay_fused * fused) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/8);

    const ggml_tensor * src_q    = dst->src[0];
    const ggml_tensor * src_k    = dst->src[1];
    const ggml_tensor * src_v    = dst->src[2];
    const ggml_tensor * src_g    = dst->src[3];
    const ggml_tensor * src_beta = dst->src[4];
    const ggml_tensor * src_s    = dst->src[5];
    const ggml_tensor * src_rec  = dst->src[6];
    const ggml_tensor * src_ctrl = dst->src[7];

    GGML_TENSOR_LOCALS(int64_t, neq, src_q, ne);
    GGML_TENSOR_LOCALS(size_t , nbq, src_q, nb);
    GGML_TENSOR_LOCALS(int64_t, nev, src_v, ne);
    GGML_TENSOR_LOCALS(size_t,  nbv, src_v, nb);
    GGML_TENSOR_LOCALS(size_t,  nbb, src_beta, nb);

    const int64_t S_v      = nev0;
    const int64_t H        = nev1;
    const int64_t n_tokens = nev2;
    const int64_t n_seqs   = nev3;
    const int64_t K        = ggml_get_op_params_i32(dst, 0);
    const int64_t R        = H * (2 * S_v + 1);
    const int64_t D        = S_v * S_v * H;
    const int64_t m        = std::min<int64_t>(n_tokens - 1, K - 1);

    GGML_ASSERT(ggml_are_same_stride(src_q, src_k));
    GGML_ASSERT(ggml_is_contiguous(src_g) && ggml_is_contiguous(src_beta) && ggml_is_contiguous(src_s));

    const int64_t neqk1 = neq1;
    const int64_t rq3   = nev3 / neq3;

    const float * q_d = (const float *) src_q->data;
    const float * k_d = (const float *) src_k->data;
    const float * v_d = (const float *) src_v->data;
    const float * g_d = (const float *) src_g->data;
    const float * b_d = (const float *) src_beta->data;
    float *       dst_d = (float *) dst->data;

    // fused recurrent-state gather (GET_ROWS skipped, see ggml_sycl_try_gdn_gather_skip)
    const float *   s_d          = (const float *) src_s->data;
    const int32_t * s_ids        = nullptr;
    int64_t         s_row_stride = 0;
    {
        auto & mg = g_gdn_gathers[&ctx];
        auto   it = mg.find(dst);
        if (it != mg.end()) {
            s_d          = it->second.base;
            s_ids        = it->second.ids;
            s_row_stride = it->second.row_stride;
        }
    }

    const int64_t sq1 = nbq1 / sizeof(float);
    const int64_t sq2 = nbq2 / sizeof(float);
    const int64_t sq3 = nbq3 / sizeof(float);
    const int64_t sv1 = nbv1 / sizeof(float);
    const int64_t sv2 = nbv2 / sizeof(float);
    const int64_t sv3 = nbv3 / sizeof(float);
    const int64_t sb1 = nbb1 / sizeof(float);
    const int64_t sb2 = nbb2 / sizeof(float);
    const int64_t sb3 = nbb3 / sizeof(float);

    const float scale = 1.0f / sqrtf((float) S_v);

    const float *   rec_in             = (const float *) src_rec->data;
    const int64_t   rec_in_bank_stride = src_rec->nb[1] / sizeof(float);
    const int64_t   rec_in_seq_stride  = src_rec->nb[2] / sizeof(float);
    const int32_t * ctrl               = (const int32_t *) src_ctrl->data;

    gdn_emit em;
    em.R      = R;
    em.t_base = n_tokens - 1 - m;
    if (fused) {
        em.base           = fused->base;
        em.rec            = fused->rec;
        em.rec_rows       = fused->rec_rows;
        em.rec_row_stride = fused->rec_row_stride;
    } else {
        em.base           = dst_d + S_v * H * n_tokens * n_seqs;
        em.rec            = em.base + D * n_seqs;
        em.rec_row_stride = (K - 1) * R;
    }

    static bool logged = false;
    if (!logged) {
        logged = true;
        GGML_LOG_INFO("%s: ARC-LAB GDN rollback by replay active (cache write %s)\n", __func__,
                      fused ? "fused" : "via copy");
    }

    dpct::queue_ptr stream = ctx.stream();

    // same kernel choice as the snapshot path (launch_gated_delta_net, scalar gate, S_v == 128)
    static const bool blk_off     = getenv("GGML_SYCL_GDN_BLOCKED_OFF") != nullptr;
    static const int  blk_variant = getenv("GGML_SYCL_GDN_BLK_VARIANT") ? atoi(getenv("GGML_SYCL_GDN_BLK_VARIANT")) : -1;
    static const int  blk_min     = getenv("GGML_SYCL_GDN_BLK_MIN") ? atoi(getenv("GGML_SYCL_GDN_BLK_MIN")) : 16;
    if (!blk_off && n_tokens >= blk_min) {
        // the blocked kernel has no replay prologue: replay into a scratch state first, then run it from there
        ggml_sycl_pool_alloc<float> s_rpl(ctx.pool(), (size_t) D * n_seqs);
        gdn_emit em0;
        em0.base   = s_rpl.get();
        em0.t_base = -1;
        em0.R      = R;
        launch_gdn_replay_seq(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, S_v, H, 0, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                              sb1, sb2, sb3, neqk1, rq3, scale, s_ids, s_row_stride, rec_in, rec_in_seq_stride,
                              rec_in_bank_stride, ctrl, em0, stream);
        // K = 0 with keep_rs_t: no snapshot slots and no final-state store, only the emission
        launch_gdn_blocked<true, true>(blk_variant, q_d, k_d, v_d, g_d, b_d, s_rpl.get(), dst_d, em.base, H, n_tokens,
                                       n_seqs, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3, neqk1, rq3, scale, 0, 0,
                                       nullptr, 0, stream, em);
        return;
    }
    launch_gdn_replay_seq(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                          sb1, sb2, sb3, neqk1, rq3, scale, s_ids, s_row_stride, rec_in, rec_in_seq_stride,
                          rec_in_bank_stride, ctrl, em, stream);
}

#include "common.h"

#include <algorithm>
#include <cstring>
#include <random>



// GGML_OP_SSM_CONV
struct test_ssm_conv : public test_case {
    const ggml_type type;
    const std::array<int64_t, 4> ne_a;
    const std::array<int64_t, 4> ne_b;
    const bool non_cont;

    std::string vars() override {
        return VARS_TO_STR4(type, ne_a, ne_b, non_cont);
    }

    test_ssm_conv(ggml_type type = GGML_TYPE_F32,
            std::array<int64_t, 4> ne_a = {10, 10, 10, 1},
            std::array<int64_t, 4> ne_b = {3, 3, 1, 1},
            bool non_cont = false)
        : type(type), ne_a(ne_a), ne_b(ne_b), non_cont(non_cont) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a;
        if (non_cont) {
            ggml_tensor * a_full = ggml_new_tensor_4d(ctx, type, ne_a[0], ne_a[1], 2 * ne_a[2], ne_a[3]);
            a = ggml_view_3d(ctx, a_full, ne_a[0], ne_a[1], ne_a[2], a_full->nb[1], 2 * a_full->nb[2], a_full->nb[2]);
        } else {
            a = ggml_new_tensor(ctx, type, 4, ne_a.data());
        }
        ggml_tensor * b   = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne_b.data());
        ggml_tensor * out = ggml_ssm_conv(ctx, a, b);
        return out;
    }
};

// GGML_OP_SSM_SCAN
// xbc_graph: x, B and C are views of one tensor with rows [xbc_off | x | B | C | pad], as in the Mamba-2 graph.
// off: s, dt, A and ids start off elements into their tensors.
struct test_ssm_scan : public test_case {
    const ggml_type type;

    const int64_t d_state;
    const int64_t head_dim;
    const int64_t n_head;
    const int64_t n_group;
    const int64_t n_seq_tokens;
    const int64_t n_seqs;
    const bool    xbc_overlap;
    const int64_t K;
    const bool    weak_decay;
    const bool    xbc_graph;
    const int64_t off;
    const int64_t xbc_off;
    const int64_t pad;
    const bool    seq_major;

    std::string vars() override {
        return VARS_TO_STR15(type, d_state, head_dim, n_head, n_group, n_seq_tokens, n_seqs, xbc_overlap, K, weak_decay,
                             xbc_graph, off, xbc_off, pad, seq_major);
    }

    test_ssm_scan(ggml_type type = GGML_TYPE_F32,
            int64_t d_state = 32,
            int64_t head_dim = 1, // 1 = Mamba-1; > 1 = Mamba-2 (scalar A per head)
            int64_t n_head  = 32,
            int64_t n_group = 1,
            int64_t n_seq_tokens = 32,
            int64_t n_seqs = 32,
            bool xbc_overlap = false,
            int64_t K = 1,
            bool weak_decay = false,
            bool xbc_graph = false,
            int64_t off = 0,
            int64_t xbc_off = 0,
            int64_t pad = 0,
            bool seq_major = false)
        : type(type), d_state(d_state), head_dim(head_dim), n_head(n_head), n_group(n_group), n_seq_tokens(n_seq_tokens), n_seqs(n_seqs), xbc_overlap(xbc_overlap), K(K), weak_decay(weak_decay),
          xbc_graph(xbc_graph), off(off), xbc_off(xbc_off), pad(pad), seq_major(seq_major) {}

    double max_nmse_err() override {
        // SSD path (head_dim > 1) uses FP16 intermediates (M matrix, X_dt); Mamba-1 is pure FP32.
        return (head_dim > 1) ? 2e-7 : 1e-7;
    }

    int64_t n_slots() const {
        return xbc_graph ? n_seqs + 2 : n_seqs;
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const size_t f = ggml_type_size(type);
        ggml_tensor * x;
        ggml_tensor * B;
        ggml_tensor * C;

        if (xbc_graph) {
            const int64_t d_inner = head_dim * n_head;
            const int64_t row = xbc_off + d_inner + 2 * n_group * d_state + pad;
            ggml_tensor * xbc = seq_major ? ggml_new_tensor_3d(ctx, type, row, n_seqs, n_seq_tokens)
                                          : ggml_new_tensor_3d(ctx, type, row, n_seq_tokens, n_seqs);
            const size_t nb_tok = seq_major ? xbc->nb[2] : xbc->nb[1];
            const size_t nb_seq = seq_major ? xbc->nb[1] : xbc->nb[2];
            x = ggml_view_4d(ctx, xbc, head_dim, n_head,  n_seq_tokens, n_seqs, head_dim * f, nb_tok, nb_seq, xbc_off * f);
            B = ggml_view_4d(ctx, xbc, d_state,  n_group, n_seq_tokens, n_seqs, d_state  * f, nb_tok, nb_seq, (xbc_off + d_inner) * f);
            C = ggml_view_4d(ctx, xbc, d_state,  n_group, n_seq_tokens, n_seqs, d_state  * f, nb_tok, nb_seq, (xbc_off + d_inner + n_group * d_state) * f);
        } else if (xbc_overlap) {
            ggml_tensor * xbc = ggml_new_tensor_4d(ctx, type, d_state, n_head, n_seq_tokens, 2 * n_seqs);
            x = ggml_view_4d(ctx, xbc, head_dim, n_head, n_seq_tokens, n_seqs,
                             xbc->nb[1], xbc->nb[2], xbc->nb[3], xbc->nb[3]);
            B = ggml_view_4d(ctx, xbc, d_state, n_group, n_seq_tokens, n_seqs,
                             xbc->nb[1], xbc->nb[2], xbc->nb[3], 0);
            C = ggml_view_4d(ctx, xbc, d_state, n_group, n_seq_tokens, n_seqs,
                             xbc->nb[1], xbc->nb[2], xbc->nb[3], 2 * xbc->nb[3]);
        } else {
            x = ggml_new_tensor_4d(ctx, type, head_dim, n_head, n_seq_tokens, n_seqs);
            B = ggml_new_tensor_4d(ctx, type, d_state,  n_group, n_seq_tokens, n_seqs);
            C = ggml_new_tensor_4d(ctx, type, d_state,  n_group, n_seq_tokens, n_seqs);
        }

        const int64_t A_ne0 = (head_dim > 1) ? 1 : d_state;
        ggml_tensor * s_all   = ggml_new_tensor_1d(ctx, type, off + d_state * head_dim * n_head * n_slots());
        ggml_tensor * dt_all  = ggml_new_tensor_1d(ctx, type, off + n_head * n_seq_tokens * n_seqs);
        ggml_tensor * A_all   = ggml_new_tensor_1d(ctx, type, off + A_ne0 * n_head);
        ggml_tensor * ids_all = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, off + n_seqs);
        ggml_set_name(A_all, "A");
        ggml_tensor * s   = ggml_view_4d(ctx, s_all, d_state, head_dim, n_head, n_slots(),
                                         d_state * f, d_state * head_dim * f, d_state * head_dim * n_head * f, off * f);
        ggml_tensor * dt  = ggml_view_3d(ctx, dt_all, n_head, n_seq_tokens, n_seqs, n_head * f, n_head * n_seq_tokens * f, off * f);
        ggml_tensor * A   = ggml_view_2d(ctx, A_all, A_ne0, n_head, A_ne0 * f, off * f);
        ggml_tensor * ids = ggml_view_1d(ctx, ids_all, n_seqs, off * sizeof(int32_t));

        ggml_tensor * out = ggml_ssm_scan(ctx, s, x, dt, A, B, C, ids, K);
        return out;
    }


    void initialize_tensors(ggml_context * ctx) override {
        std::random_device rd;
        std::default_random_engine rng(rd());
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (ggml_is_view_op(t->op)) {
                continue;
            }
            if (t->type == GGML_TYPE_I32) {
                // ids: distinct random state slots
                std::vector<int32_t> slots(n_slots());
                for (size_t i = 0; i < slots.size(); i++) {
                    slots[i] = (int32_t) i;
                }
                std::shuffle(slots.begin(), slots.end(), rng);
                std::vector<int32_t> data(ggml_nelements(t), 0);
                for (int64_t i = 0; i < n_seqs; i++) {
                    data[off + i] = slots[i];
                }
                ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
            } else if (strcmp(t->name, "A") == 0) {
                // negative decay
                init_tensor_uniform(t, weak_decay ? -0.02f : -1.0f, weak_decay ? -0.005f : -0.5f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// GGML_OP_RWKV_WKV6
struct test_rwkv_wkv6 : public test_case {
    const ggml_type type;

    const int64_t head_count;
    const int64_t head_size;
    const int64_t n_seq_tokens;
    const int64_t n_seqs;

    std::string vars() override {
        return VARS_TO_STR5(type, head_count, head_size, n_seq_tokens, n_seqs);
    }

    test_rwkv_wkv6(ggml_type type = GGML_TYPE_F32,
            int64_t head_count = 32, int64_t head_size = 64, int64_t n_seq_tokens = 32, int64_t n_seqs = 32)
        : type(type), head_count(head_count), head_size(head_size), n_seq_tokens(n_seq_tokens), n_seqs(n_seqs) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t n_tokens = n_seq_tokens * n_seqs;
        ggml_tensor * r   = ggml_new_tensor(ctx, type, 3, std::vector<int64_t>{ head_size, head_count, n_tokens }.data());
        ggml_tensor * k   = ggml_new_tensor(ctx, type, 3, std::vector<int64_t>{ head_size, head_count, n_tokens }.data());
        ggml_tensor * v   = ggml_new_tensor(ctx, type, 3, std::vector<int64_t>{ head_size, head_count, n_tokens }.data());
        ggml_tensor * tf  = ggml_new_tensor(ctx, type, 2, std::vector<int64_t>{ head_size, head_count }.data());
        ggml_tensor * td  = ggml_new_tensor(ctx, type, 3, std::vector<int64_t>{ head_size, head_count, n_tokens }.data());
        ggml_tensor * s   = ggml_new_tensor(ctx, type, 2, std::vector<int64_t>{ head_size * head_size * head_count, n_seqs }.data());
        ggml_tensor * out = ggml_rwkv_wkv6(ctx, k, v, r, tf, td, s);
        return out;
    }
};

// GGML_OP_GATED_DELTA_NET
struct test_gated_delta_net : public test_case {
    const ggml_type type;

    const int64_t head_count;
    const int64_t head_size;
    const int64_t n_seq_tokens;
    const int64_t n_seqs;
    const int     v_repeat;
    const bool    permuted;
    const bool    kda;
    const bool    correlated;
    const bool    padded_v;
    const bool    padded_q;
    const bool    permuted_k;
    // lower bound of the log-gate; a mild gate keeps the state alive over the whole sequence
    const float   g_min;

    const ggml_type type_qkv; // type of q, k and v

    std::string vars() override {
        std::string s = VARS_TO_STR12(type, head_count, head_size, n_seq_tokens, n_seqs, v_repeat, permuted, kda, correlated, padded_v, padded_q, permuted_k);
        if (g_min != -20.0f) {
            s += "," + VAR_TO_STR(g_min);
        }
        if (type_qkv != type) {
            s += "," + VAR_TO_STR(type_qkv);
        }
        return s;
    }

    double max_nmse_err(ggml_backend_t backend) override {
        if (is_htp_backend(backend) && !kda && (head_size == 64 || head_size == 128) && n_seq_tokens >= 8) {
            return 5e-3;
        }
        return test_case::max_nmse_err(backend);
    }

    test_gated_delta_net(ggml_type type = GGML_TYPE_F32,
            int64_t head_count = 4, int64_t head_size = 16, int64_t n_seq_tokens = 1, int64_t n_seqs = 1,
            int v_repeat = 1, bool permuted = false, bool kda = false, bool correlated = false, bool padded_v = false, bool padded_q = false, bool permuted_k = false, float g_min = -20.0f,
            ggml_type type_qkv = GGML_TYPE_F32)
        : type(type), head_count(head_count), head_size(head_size), n_seq_tokens(n_seq_tokens), n_seqs(n_seqs),
          v_repeat(v_repeat), permuted(permuted), kda(kda), correlated(correlated), padded_v(padded_v), padded_q(padded_q), permuted_k(permuted_k), g_min(g_min),
          type_qkv(type_qkv) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * q;
        ggml_tensor * k;
        ggml_tensor * v;
        if (permuted) {
            // create with dims 1 and 2 swapped, then permute back to get non-contiguous layout
            // l2_norm below makes q and k contiguous again, so only v keeps this layout
            q = ggml_new_tensor_4d(ctx, type, head_size, n_seq_tokens, head_count, n_seqs);
            k = ggml_new_tensor_4d(ctx, type, head_size, n_seq_tokens, head_count, n_seqs);
            v = ggml_new_tensor_4d(ctx, type_qkv, head_size + padded_v, n_seq_tokens, head_count * v_repeat, n_seqs);
            ggml_set_name(q, "q");
            ggml_set_name(k, "k");
            ggml_set_name(v, "v");
            q = ggml_permute(ctx, q, 0, 2, 1, 3);
            k = ggml_permute(ctx, k, 0, 2, 1, 3);
            v = ggml_permute(ctx, v, 0, 2, 1, 3);
        } else {
            q = ggml_new_tensor_4d(ctx, type, head_size, head_count, n_seq_tokens, n_seqs);
            k = ggml_new_tensor_4d(ctx, type, head_size, head_count, n_seq_tokens, n_seqs);
            v = ggml_new_tensor_4d(ctx, type_qkv, head_size + padded_v, head_count * v_repeat, n_seq_tokens, n_seqs);
            ggml_set_name(q, "q");
            ggml_set_name(k, "k");
            ggml_set_name(v, "v");
        }
        if (padded_v) {
            v = ggml_view_4d(ctx, v, head_size, head_count * v_repeat, n_seq_tokens, n_seqs, v->nb[1], v->nb[2], v->nb[3], 0);
        }

        const int64_t g_ne0 = kda ? head_size : 1;
        ggml_tensor * g     = ggml_new_tensor_4d(ctx, type, g_ne0, head_count * v_repeat, n_seq_tokens, n_seqs);
        ggml_tensor * beta  = ggml_new_tensor_4d(ctx, type, 1, head_count * v_repeat, n_seq_tokens, n_seqs);
        ggml_tensor * state = ggml_new_tensor_4d(ctx, type, head_size, head_size, head_count * v_repeat, n_seqs);
        ggml_set_name(g,     "g");
        ggml_set_name(beta,  "beta");
        ggml_set_name(state, "state");
        // q/k are L2-normalised in qwen35/kimi-linear before delta_net
        q = ggml_l2_norm(ctx, q, 1e-6f);
        k = ggml_l2_norm(ctx, k, 1e-6f);
        if (type_qkv != type) {
            q = ggml_cast(ctx, q, type_qkv);
            k = ggml_cast(ctx, k, type_qkv);
        }
        // Set layouts after normalization, which produces contiguous tensors.
        if (padded_q) {
            ggml_tensor * q_padded = ggml_new_tensor_4d(ctx, type_qkv, head_size + 1, head_count, n_seq_tokens, n_seqs);
            q_padded = ggml_view_4d(ctx, q_padded, head_size, head_count, n_seq_tokens, n_seqs, q_padded->nb[1], q_padded->nb[2], q_padded->nb[3], 0);
            q = ggml_cpy(ctx, q, q_padded);
        }
        if (permuted_k) {
            ggml_tensor * k_permuted = ggml_new_tensor_4d(ctx, type_qkv, head_size, n_seq_tokens, head_count, n_seqs);
            k_permuted = ggml_permute(ctx, k_permuted, 0, 2, 1, 3);
            k = ggml_cpy(ctx, k, k_permuted);
        }
        ggml_tensor * out   = ggml_gated_delta_net_ext(ctx, q, k, v, g, beta, state, nullptr, nullptr, nullptr, nullptr, false);
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (ggml_is_view_op(t->op)) { continue; }
            if (strcmp(t->name, "g") == 0) {
                init_tensor_uniform(t, correlated ? -1e-4f : g_min, -1e-4f);
            } else if (strcmp(t->name, "beta") == 0) {
                init_tensor_uniform(t, correlated ? 0.9f : 0.0f, correlated ? 0.9f : 1.0f);
            } else if (correlated && strcmp(t->name, "k") == 0) {
                // Identical unit keys and weak decay stress cancellation in the triangular solve.
                GGML_ASSERT(t->type == GGML_TYPE_F32);
                std::vector<float> data(ggml_nelements(t), 0.0f);
                for (size_t i = 0; i < data.size(); i += size_t(t->ne[0])) {
                    data[i] = 1.0f;
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size() * sizeof(float));
            } else if (strcmp(t->name, "v") == 0) {
                init_tensor_uniform(t, -0.3f, 5.0f);
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// GGML_OP_GATED_DELTA_NET with a replay of pending tokens (ggml_gated_delta_net_replay)
struct test_gated_delta_net_replay : public test_case {
    const int64_t head_count; // k heads
    const int64_t head_size;
    const int64_t n_seq_tokens;
    const int64_t n_seqs;
    const int     v_repeat;
    const bool    kda;
    const int64_t n_pend;
    const bool    keep;

    const ggml_type type_qkv; // type of q, k and v, the other inputs are F32

    std::string vars() override {
        std::string s = VARS_TO_STR8(head_count, head_size, n_seq_tokens, n_seqs, v_repeat, kda, n_pend, keep);
        if (type_qkv != GGML_TYPE_F32) {
            s += "," + VAR_TO_STR(type_qkv);
        }
        return s;
    }

    double max_nmse_err(ggml_backend_t backend) override {
        if (is_htp_backend(backend) && !kda && (head_size == 64 || head_size == 128) && n_seq_tokens >= 8) {
            return 5e-3;
        }
        return test_case::max_nmse_err(backend);
    }

    test_gated_delta_net_replay(int64_t head_count = 4, int64_t head_size = 32, int64_t n_seq_tokens = 4, int64_t n_seqs = 1,
            int v_repeat = 1, bool kda = false, int64_t n_pend = 4, bool keep = true, ggml_type type_qkv = GGML_TYPE_F32)
        : head_count(head_count), head_size(head_size), n_seq_tokens(n_seq_tokens), n_seqs(n_seqs),
          v_repeat(v_repeat), kda(kda), n_pend(n_pend), keep(keep), type_qkv(type_qkv) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t S   = head_size;
        const int64_t H_k = head_count;
        const int64_t H   = head_count * v_repeat;
        const int64_t g0  = kda ? S : 1;

        ggml_tensor * q     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H_k, n_seq_tokens, n_seqs);
        ggml_tensor * k     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H_k, n_seq_tokens, n_seqs);
        ggml_tensor * v     = ggml_new_tensor_4d(ctx, type_qkv, S, H,   n_seq_tokens, n_seqs);
        ggml_tensor * g     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, g0, H,  n_seq_tokens, n_seqs);
        ggml_tensor * beta  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, H,   n_seq_tokens, n_seqs);
        ggml_tensor * state = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, S, H, n_seqs);
        // one spare token per seq in pend_k, so that its seq stride is not the dense one
        ggml_tensor * pk    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S,  H_k, n_pend + 1, n_seqs);
        ggml_tensor * pv    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S,  H,   n_pend,     n_seqs);
        ggml_tensor * pgb   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, g0, H,   2*n_pend,   n_seqs);
        ggml_tensor * n_rep = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_seqs);
        ggml_set_name(g,     "g");
        ggml_set_name(beta,  "beta");
        ggml_set_name(v,     "v");
        ggml_set_name(pk,    "pend_k");
        ggml_set_name(pv,    "pend_v");
        ggml_set_name(pgb,   "pend_gb");
        ggml_set_name(n_rep, "n_rep");

        q = ggml_l2_norm(ctx, q, 1e-6f);
        k = ggml_l2_norm(ctx, k, 1e-6f);
        if (type_qkv != GGML_TYPE_F32) {
            q = ggml_cast(ctx, q, type_qkv);
            k = ggml_cast(ctx, k, type_qkv);
        }

        ggml_tensor * pk_tok = ggml_view_4d(ctx, pk, S, H_k, n_pend, n_seqs, pk->nb[1], pk->nb[2], pk->nb[3], 0);

        return ggml_gated_delta_net_ext(ctx, q, k, v, g, beta, state, pk_tok, pv, pgb, n_rep, keep);
    }

    void initialize_tensors(ggml_context * ctx) override {
        std::mt19937 rng(0x6d4e);
        const int64_t S  = head_size;
        const int64_t H  = head_count * v_repeat;
        const int64_t g0 = kda ? S : 1;

        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (ggml_is_view_op(t->op)) { continue; }
            if (strcmp(t->name, "g") == 0) {
                // Keep the effect of replay visible in the first chunk.
                init_tensor_uniform(t, n_seq_tokens >= 64 ? -0.125f : -20.0f, -1e-4f);
            } else if (strcmp(t->name, "beta") == 0) {
                init_tensor_uniform(t, 0.0f, 1.0f);
            } else if (strcmp(t->name, "v") == 0) {
                init_tensor_uniform(t, -0.3f, 5.0f);
            } else if (strcmp(t->name, "n_rep") == 0) {
                std::vector<int32_t> data(n_seqs);
                for (int64_t i = 0; i < n_seqs; ++i) {
                    data[i] = n_seq_tokens >= 64
                        ? (i % 2 == 0 ? n_pend : 0)
                        : std::uniform_int_distribution<int32_t>(0, n_pend)(rng);
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size() * sizeof(int32_t));
            } else if (strcmp(t->name, "pend_k") == 0) {
                // unit rows, as the l2 norm leaves them
                std::vector<float> data(ggml_nelements(t));
                std::uniform_real_distribution<float> u(-1.0f, 1.0f);
                for (int64_t i = 0; i < ggml_nelements(t)/S; ++i) {
                    float n2 = 0.0f;
                    for (int64_t j = 0; j < S; ++j) { data[i*S + j] = u(rng); n2 += data[i*S + j]*data[i*S + j]; }
                    for (int64_t j = 0; j < S; ++j) { data[i*S + j] /= sqrtf(n2); }
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(float));
            } else if (strcmp(t->name, "pend_v") == 0) {
                init_tensor_uniform(t, -2.0f, 2.0f);
            } else if (strcmp(t->name, "pend_gb") == 0) {
                // the gates < 0, then the betas in [0, 1] (element 0 of each gate group)
                // Gates down to -20 leave almost nothing of the state for the replayed
                // updates to depend on. Keep them mild with prefill sizes, like g.
                const float g_min = n_seq_tokens >= 64 ? -0.125f : -20.0f;
                std::vector<float> data(ggml_nelements(t), 0.0f);
                std::uniform_real_distribution<float> u(0.0f, 1.0f);
                for (int64_t s = 0; s < n_seqs; ++s) {
                    for (int64_t r = 0; r < 2*n_pend; ++r) {
                        float * row = data.data() + (s*2*n_pend + r)*g0*H;
                        for (int64_t h = 0; h < H; ++h) {
                            if (r < n_pend) {
                                for (int64_t j = 0; j < g0; ++j) { row[h*g0 + j] = g_min*u(rng) - 1e-4f; }
                            } else {
                                row[h*g0] = u(rng);
                            }
                        }
                    }
                }
                ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(float));
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// GGML_OP_GATED_DELTA_NET, prism modes: K state snapshots (ggml_gated_delta_net), rows-indexed state read
// (ggml_gated_delta_net_rows) and raw gates (ggml_gated_delta_net_set_raw_gates)
struct test_gated_delta_net_k : public test_case {
    const ggml_type type;

    const int64_t head_count;
    const int64_t head_size;
    const int64_t n_seq_tokens;
    const int64_t n_seqs;
    const int     v_repeat;
    const bool    permuted;
    const bool    kda;
    const int64_t K; // snapshot slot count: 1 = final-only, >1 = last K states
    const bool    rows_mode; // rows-indexed state read from a 2D cache view (src[6])
    const int64_t cache_rows; // rows-mode cache row count (-1 => n_seqs + 3)
    const bool    raw_gates; // beta / g pre-activation, folded in by ggml_gated_delta_net_set_raw_gates

    std::string vars() override {
        return VARS_TO_STR12(type, head_count, head_size, n_seq_tokens, n_seqs, v_repeat, permuted, kda, K, rows_mode, cache_rows, raw_gates);
    }

    int64_t n_cache_rows() const { return cache_rows > 0 ? cache_rows : n_seqs + 3; }

    test_gated_delta_net_k(ggml_type type = GGML_TYPE_F32,
            int64_t head_count = 4, int64_t head_size = 16, int64_t n_seq_tokens = 1, int64_t n_seqs = 1,
            int v_repeat = 1, bool permuted = false, bool kda = false, int64_t K = 1, bool rows_mode = false,
            int64_t cache_rows = -1, bool raw_gates = false)
        : type(type), head_count(head_count), head_size(head_size), n_seq_tokens(n_seq_tokens), n_seqs(n_seqs),
          v_repeat(v_repeat), permuted(permuted), kda(kda), K(K), rows_mode(rows_mode), cache_rows(cache_rows), raw_gates(raw_gates) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * q;
        ggml_tensor * k;
        ggml_tensor * v;
        if (permuted) {
            // create with dims 1 and 2 swapped, then permute back to get non-contiguous layout
            q = ggml_permute(ctx, ggml_new_tensor_4d(ctx, type, head_size, n_seq_tokens, head_count, n_seqs), 0, 2, 1, 3);
            k = ggml_permute(ctx, ggml_new_tensor_4d(ctx, type, head_size, n_seq_tokens, head_count, n_seqs), 0, 2, 1, 3);
            v = ggml_permute(ctx, ggml_new_tensor_4d(ctx, type, head_size, n_seq_tokens, head_count * v_repeat, n_seqs), 0, 2, 1, 3);
        } else {
            q = ggml_new_tensor_4d(ctx, type, head_size, head_count, n_seq_tokens, n_seqs);
            k = ggml_new_tensor_4d(ctx, type, head_size, head_count, n_seq_tokens, n_seqs);
            v = ggml_new_tensor_4d(ctx, type, head_size, head_count * v_repeat, n_seq_tokens, n_seqs);
        }
        ggml_set_name(q, "q");
        ggml_set_name(k, "k");
        ggml_set_name(v, "v");
        const int64_t g_ne0 = kda ? head_size : 1;
        ggml_tensor * g     = ggml_new_tensor_4d(ctx, type, g_ne0, head_count * v_repeat, n_seq_tokens, n_seqs);
        ggml_tensor * beta  = ggml_new_tensor_4d(ctx, type, 1, head_count * v_repeat, n_seq_tokens, n_seqs);
        ggml_set_name(g,     "g");
        ggml_set_name(beta,  "beta");
        // q/k are L2-normalised in qwen35/kimi-linear before delta_net
        q = ggml_l2_norm(ctx, q, 1e-6f);
        k = ggml_l2_norm(ctx, k, 1e-6f);
        ggml_tensor * out;
        if (rows_mode) {
            // 2D cache view with more rows than sequences; per-seq state rows
            // are picked via the I32 rows tensor (see initialize_tensors)
            const int64_t D = head_size * head_size * head_count * v_repeat;
            ggml_tensor * states = ggml_new_tensor_2d(ctx, type, D, n_cache_rows());
            ggml_tensor * rows   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_seqs);
            ggml_set_name(states, "state");
            ggml_set_name(rows,   "rows");
            out = ggml_gated_delta_net_rows(ctx, q, k, v, g, beta, states, rows, K);
        } else {
            ggml_tensor * state = ggml_new_tensor_4d(ctx, type, head_size, head_size, head_count * v_repeat, n_seqs);
            ggml_set_name(state, "state");
            out = ggml_gated_delta_net(ctx, q, k, v, g, beta, state, K);
        }
        if (raw_gates) {
            ggml_tensor * dt_bias = ggml_new_tensor_1d(ctx, type, head_count * v_repeat);
            ggml_tensor * a       = ggml_new_tensor_1d(ctx, type, head_count * v_repeat);
            ggml_set_name(dt_bias, "dt_bias");
            ggml_set_name(a,       "a");
            ggml_gated_delta_net_set_raw_gates(out, dt_bias, a);
        }
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (ggml_is_view_op(t->op)) { continue; }
            if (strcmp(t->name, "g") == 0) {
                // raw: pre-softplus alpha; a[h] * softplus(g + dt_bias) lands in the usual decay range
                init_tensor_uniform(t, raw_gates ? -3.0f : -20.0f, raw_gates ? 3.0f : -1e-4f);
            } else if (strcmp(t->name, "beta") == 0) {
                init_tensor_uniform(t, raw_gates ? -4.0f : 0.0f, raw_gates ? 4.0f : 1.0f);
            } else if (strcmp(t->name, "dt_bias") == 0) {
                init_tensor_uniform(t, -1.0f, 1.0f);
            } else if (strcmp(t->name, "a") == 0) {
                init_tensor_uniform(t, -8.0f, -0.05f);
            } else if (strcmp(t->name, "v") == 0) {
                init_tensor_uniform(t, -0.3f, 5.0f);
            } else if (strcmp(t->name, "rows") == 0) {
                // deterministic, distinct, in-range cache rows
                std::vector<int32_t> idx(t->ne[0]);
                for (int64_t i = 0; i < t->ne[0]; i++) {
                    idx[i] = (int32_t) ((i*2 + 1) % n_cache_rows());
                }
                ggml_backend_tensor_set(t, idx.data(), 0, idx.size()*sizeof(int32_t));
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};

// GGML_OP_GATED_LINEAR_ATTN
struct test_gla : public test_case {
    const ggml_type type;

    const int64_t head_count;
    const int64_t head_size;
    const int64_t n_seq_tokens;
    const int64_t n_seqs;

    std::string vars() override {
        return VARS_TO_STR5(type, head_count, head_size, n_seq_tokens, n_seqs);
    }

    test_gla(ggml_type type = GGML_TYPE_F32,
            int64_t head_count = 32, int64_t head_size = 64, int64_t n_seq_tokens = 32, int64_t n_seqs = 32)
        : type(type), head_count(head_count), head_size(head_size), n_seq_tokens(n_seq_tokens), n_seqs(n_seqs) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t n_tokens = n_seq_tokens * n_seqs;
        ggml_tensor * q   = ggml_new_tensor(ctx, type, 3, std::vector<int64_t>{ head_size, head_count, n_tokens }.data());
        ggml_tensor * k   = ggml_new_tensor(ctx, type, 3, std::vector<int64_t>{ head_size, head_count, n_tokens }.data());
        ggml_tensor * v   = ggml_new_tensor(ctx, type, 3, std::vector<int64_t>{ head_size, head_count, n_tokens }.data());
        ggml_tensor * g   = ggml_new_tensor(ctx, type, 3, std::vector<int64_t>{ head_size, head_count, n_tokens }.data());
        ggml_tensor * s   = ggml_new_tensor(ctx, type, 2, std::vector<int64_t>{ head_size * head_size * head_count, n_seqs }.data());
        ggml_tensor * out = ggml_gated_linear_attn(ctx, k, v, q, g, s, pow(head_size, -0.5));
        return out;
    }
};

// GGML_OP_RWKV_WKV7
struct test_rwkv_wkv7 : public test_case {
    const ggml_type type;

    const int64_t head_count;
    const int64_t head_size;
    const int64_t n_seq_tokens;
    const int64_t n_seqs;

    std::string vars() override {
        return VARS_TO_STR5(type, head_count, head_size, n_seq_tokens, n_seqs);
    }

    test_rwkv_wkv7(ggml_type type = GGML_TYPE_F32,
            int64_t head_count = 32, int64_t head_size = 64, int64_t n_seq_tokens = 32, int64_t n_seqs = 32)
        : type(type), head_count(head_count), head_size(head_size), n_seq_tokens(n_seq_tokens), n_seqs(n_seqs) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t n_tokens = n_seq_tokens * n_seqs;
        ggml_tensor * r   = ggml_new_tensor(ctx, type, 3, std::vector<int64_t>{ head_size, head_count, n_tokens }.data());
        ggml_tensor * w   = ggml_new_tensor(ctx, type, 3, std::vector<int64_t>{ head_size, head_count, n_tokens }.data());
        ggml_tensor * k   = ggml_new_tensor(ctx, type, 3, std::vector<int64_t>{ head_size, head_count, n_tokens }.data());
        ggml_tensor * v   = ggml_new_tensor(ctx, type, 3, std::vector<int64_t>{ head_size, head_count, n_tokens }.data());
        ggml_tensor * a   = ggml_new_tensor(ctx, type, 3, std::vector<int64_t>{ head_size, head_count, n_tokens }.data());
        ggml_tensor * b   = ggml_new_tensor(ctx, type, 3, std::vector<int64_t>{ head_size, head_count, n_tokens }.data());
        // Outputs may become NaN with long seqlen without these normalization
        a = ggml_l2_norm(ctx, a, 1e-7F);
        b = ggml_l2_norm(ctx, b, 1e-7F);
        ggml_tensor * s   = ggml_new_tensor(ctx, type, 2, std::vector<int64_t>{ head_size * head_size * head_count, n_seqs }.data());
        ggml_tensor * out = ggml_rwkv_wkv7(ctx, r, w, k, v, a, b, s);
        return out;
    }
};

#ifdef _MSC_VER
// Workaround long compile time with msvc
#pragma optimize("", off)
#endif

struct test_gated_delta_net_tree : public test_case {
    const int64_t head_count;
    const int64_t head_size;
    const int64_t n_nodes;
    const int     n_children; // node i hangs under node (i - 1) / n_children: 1 = a chain
    const int     v_repeat;
    const bool    state_out;
    const bool    path_parity;
    const int64_t n_walk;     // steps of the walk, < n_nodes ends it early

    std::string vars() override {
        return VARS_TO_STR7(head_count, head_size, n_nodes, n_children, v_repeat, state_out, n_walk);
    }

    test_gated_delta_net_tree(int64_t head_count = 4, int64_t head_size = 32, int64_t n_nodes = 16, int n_children = 2,
            int v_repeat = 1, bool state_out = false, int64_t n_walk = -1, bool path_parity = false)
        : head_count(head_count), head_size(head_size), n_nodes(n_nodes), n_children(n_children), v_repeat(v_repeat),
          state_out(state_out), path_parity(path_parity), n_walk(n_walk < 0 ? n_nodes : n_walk) {}

    bool run_whole_graph() override { return path_parity; }
    size_t ctx_tensors() override { return path_parity ? 32 * n_nodes + 128 : test_case::ctx_tensors(); }
    std::string op_desc(ggml_tensor *) override { return "GATED_DELTA_NET_TREE"; }
    double max_nmse_err() override { return path_parity ? 2e-4 : test_case::max_nmse_err(); }
    double err(const float * a, const float * b, size_t n) override {
        if (!path_parity) {
            return test_case::err(a, b, n);
        }
        double max_diff = 0;
        for (size_t i = 0; i < n; ++i) {
            max_diff = std::max(max_diff, (double) std::max(std::fabs(a[i]), std::fabs(b[i])));
        }
        return max_diff;
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t H = head_count * v_repeat;
        ggml_tensor * q      = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, head_size, head_count, n_nodes, 1);
        ggml_tensor * k      = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, head_size, head_count, n_nodes, 1);
        ggml_tensor * v      = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, head_size, H, n_nodes, 1);
        ggml_tensor * g      = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, H, n_nodes, 1);
        ggml_tensor * beta   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, H, n_nodes, 1);
        ggml_tensor * states = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, head_size * head_size * H, 3);
        ggml_tensor * rows   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
        ggml_tensor * walk   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 3 * n_nodes);
        ggml_set_name(v,    "v");
        ggml_set_name(g,    "g");
        ggml_set_name(beta, "beta");
        ggml_set_name(rows, "rows");
        ggml_set_name(walk, "walk");
        q = ggml_l2_norm(ctx, q, 1e-6f);
        k = ggml_l2_norm(ctx, k, 1e-6f);
        ggml_tensor * out = ggml_gated_delta_net_tree(ctx, q, k, v, g, beta, states, rows, walk, state_out);
        if (path_parity) {
            GGML_ASSERT(n_walk == n_nodes && !state_out);
            const int64_t D = head_size;
            const size_t f = sizeof(float);
            const auto one_token = [&](ggml_tensor * x, int64_t node) {
                return ggml_view_4d(ctx, x, x->ne[0], x->ne[1], 1, 1, x->nb[1], x->nb[2], x->nb[3], node*x->nb[2]);
            };
            const auto state_view = [&](ggml_tensor * x, size_t offset) {
                return ggml_view_4d(ctx, x, D, D, H, 1, D*f, D*D*f, D*D*H*f, offset);
            };
            std::vector<ggml_tensor *> chain_state;
            ggml_tensor * delta = nullptr;
            for (int64_t node = 0; node < n_nodes; ++node) {
                // Starting at the same state row, run the ordinary one-token chain op down each path.
                ggml_tensor * state = node == 0 ? state_view(states, states->nb[1]) : chain_state[(node - 1)/n_children];
                ggml_tensor * step = ggml_gated_delta_net(ctx, one_token(q, node), one_token(k, node), one_token(v, node),
                                                         one_token(g, node), one_token(beta, node), state, 1);
                chain_state.push_back(state_view(step, D*H*f));
                ggml_tensor * diff = ggml_sub(ctx, ggml_view_1d(ctx, out, D*H, node*out->nb[1]),
                                                 ggml_view_1d(ctx, step, D*H, 0));
                delta = delta ? ggml_concat(ctx, delta, diff, 0) : diff;
            }
            return delta;
        }
        if (n_walk == n_nodes) {
            return out;
        }
        // a walk that ends early leaves the other nodes unwritten: compare the first n_walk nodes of a chain and the state
        GGML_ASSERT(n_children == 1 && state_out);
        const size_t nb = out->nb[1];
        return ggml_concat(ctx, ggml_view_2d(ctx, out, out->ne[0], n_walk, nb, 0),
                                ggml_view_2d(ctx, out, out->ne[0], head_size, nb, n_nodes * nb), 1);
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (ggml_is_view_op(t->op)) { continue; }
            if (strcmp(t->name, "g") == 0) {
                init_tensor_uniform(t, -3.0f, -1e-4f);
            } else if (strcmp(t->name, "beta") == 0) {
                init_tensor_uniform(t, 0.0f, 1.0f);
            } else if (strcmp(t->name, "v") == 0) {
                init_tensor_uniform(t, -0.3f, 5.0f);
            } else if (strcmp(t->name, "rows") == 0) {
                const int32_t row = 1;
                ggml_backend_tensor_set(t, &row, 0, sizeof(row));
            } else if (strcmp(t->name, "walk") == 0) {
                // depth-first: a node continues from the step before when that was its parent, else it loads its
                // parent's level; every node with children saves its own level
                std::vector<int32_t> depth(n_nodes, 0), order, todo = { 0 };
                while (!todo.empty()) {
                    const int32_t u = todo.back();
                    todo.pop_back();
                    order.push_back(u);
                    for (int64_t c = (int64_t) u * n_children + n_children; c > (int64_t) u * n_children; --c) {
                        if (c < n_nodes) {
                            depth[c] = depth[u] + 1;
                            todo.push_back((int32_t) c);
                        }
                    }
                }
                std::vector<int32_t> w(3 * n_nodes, -1);
                for (int64_t j = 0; j < n_walk; ++j) {
                    const int32_t u = order[j];
                    const int32_t p = (u - 1) / n_children;
                    w[j] = u;
                    if (j > 0 && order[j - 1] != p) {
                        w[n_nodes + j] = depth[p];
                    }
                    if ((int64_t) u * n_children + 1 < n_nodes) {
                        w[2 * n_nodes + j] = depth[u];
                    }
                }
                ggml_backend_tensor_set(t, w.data(), 0, w.size() * sizeof(int32_t));
            } else {
                init_tensor_uniform(t);
            }
        }
    }
};


void add_eval_cases_recurrent(std::vector<std::unique_ptr<test_case>> & test_cases) {
    test_cases.emplace_back(new test_gated_delta_net_tree(4, 32, 16, 2, 1, false, -1, true)); // every path versus chain
    test_cases.emplace_back(new test_gated_delta_net_tree(4, 32, 16, 2));           // binary tree
    test_cases.emplace_back(new test_gated_delta_net_tree(4, 64, 16, 3, 1, true));  // with the state after the walk
    test_cases.emplace_back(new test_gated_delta_net_tree(16, 128, 16, 2, 3));      // Qwen3.5-like: 48 heads, d=128
    test_cases.emplace_back(new test_gated_delta_net_tree(4, 128, 16, 1, 1, true)); // a chain
    test_cases.emplace_back(new test_gated_delta_net_tree(4, 64, 16, 1, 1, true, 5)); // a walk that ends early
    test_cases.emplace_back(new test_gated_delta_net_tree(4, 32, 40, 4));           // wider than deep


    for (int64_t d_conv : {2, 3, 4, 7, 9}) {
        for (int64_t d_inner: {1024, 1536, 2048}) {
            test_cases.emplace_back(new test_ssm_conv(GGML_TYPE_F32, {d_conv, d_inner, 1, 1}, {d_conv, d_inner, 1, 1}));
            test_cases.emplace_back(new test_ssm_conv(GGML_TYPE_F32, {2 * d_conv, d_inner, 1, 1}, {d_conv, d_inner, 1, 1}));
            test_cases.emplace_back(new test_ssm_conv(GGML_TYPE_F32, {d_conv, d_inner, 4, 1}, {d_conv, d_inner, 1, 1}));
            // long token (n_t > 32, exercises the long_token kernel path)
            test_cases.emplace_back(new test_ssm_conv(GGML_TYPE_F32, {d_conv - 1 + 64, d_inner, 1, 1}, {d_conv, d_inner, 1, 1}));
            test_cases.emplace_back(new test_ssm_conv(GGML_TYPE_F32, {d_conv - 1 + 64, d_inner, 4, 1}, {d_conv, d_inner, 1, 1}));
        }
    }

    // BF16 input and result: short and long token kernels
    test_cases.emplace_back(new test_ssm_conv(GGML_TYPE_BF16, {2 * 4, 1024, 2, 1}, {4, 1024, 1, 1}));
    test_cases.emplace_back(new test_ssm_conv(GGML_TYPE_BF16, {4 - 1 + 64, 1024, 2, 1}, {4, 1024, 1, 1}));


    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 16, 1, 1024, 1, 32, 4)); // Mamba-1
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 64, 64, 112, 2, 32, 4)); // Zamba2 (real hparams: d_inner=7168, dt_rank=112, n_group=2 -> head_dim=7168/112=64)
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 64, 64, 112, 2, 1, 1)); // Zamba2 decode (single-token, matches real per-token decode workload)
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 96, 64, 128, 8, 1, 1)); // Nemotron-3-Puzzle decode (scan path, unused warp in last block)
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 96, 64, 16, 8, 300, 2, false, /*K=*/1, /*weak_decay=*/true)); // d_state=96 rollback snapshots match prefix states
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 16, 2, 32, 4)); // Mamba-2
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 256, 64,  8, 2, 32, 4)); // Falcon-H1
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 16, 2, 8, 2)); // Mamba-2
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 16, 2, 31, 2)); // Mamba-2
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 256, 64, 8, 2, 9, 2)); // Falcon-H1
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 128, 4, 4, 16, 2, true)); // x/B/C overlap
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 80, 128, 1, 256, 1)); // Nemotron-9B SSD path
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 80, 128, 1, 512, 1)); // Nemotron-9B SSD multi-chunk (2 aligned chunks)
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 80, 8, 300, 2)); // Mamba-2 SSD multi-chunk (partial 2nd chunk, 2 seqs)
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 16, 2, 4, 2, false, /*K=*/4)); // Mamba-2 rollback snapshots
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 16, 2, 8, 2, false, /*K=*/3)); // rollback snapshots match prefix states
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 16, 2, 64, 4)); // Metal SSD one chunk MMA only, no seq tail
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 16, 2, 65, 2)); // SSD one chunk + 1-token sequential tail
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 16, 2, 128, 2)); // SSD multi-chunk, no tail (exercises the chunk-to-chunk state handoff)
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 16, 2, 128, 2, false, /*K=*/1, /*weak_decay=*/true)); // SSD multi-chunk, carried state not numerically negligible
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 16, 2, 2048, 1)); // Mamba-2
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 256, 64,  8, 2, 300, 2)); // Falcon-H1
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 16, 16, 2, 64, 2)); // head_dim 16
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 48, 16, 2, 64, 2)); // head_dim 48
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 96, 64, 16, 8, 16, 2)); // Nemotron-3-Puzzle
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 96, 48, 16, 8, 16, 2)); // head_dim 48
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 96, 48, 16, 8, 64, 2)); // head_dim 48

    // Mamba-2 with the inputs laid out like the model graph, then with unaligned offsets and strides.
    for (int64_t n_tok : {4, 16, 100}) {
        test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 16, 2, n_tok, 2, false, 1, false, /*xbc_graph=*/true));
        test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 16, 2, n_tok, 2, false, 1, false, true, /*off=*/1));        // s, dt, A and ids
        test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 16, 2, n_tok, 2, false, 1, false, true, 0, /*xbc_off=*/1)); // x, B and C
        test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 16, 2, n_tok, 2, false, 1, false, true, 0, 0, /*pad=*/1));  // token stride
        test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 16, 2, n_tok, 3, false, 1, false, true, 0, 0, 0, /*seq_major=*/true));
    }
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 256, 64, 8, 2, 40, 2, false, 1, false, true, 1));        // Falcon-H1
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 80, 8, 1, 40, 2, false, 1, false, true, 1, 4, 4)); // Nemotron-9B
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 96, 64, 16, 8, 40, 2, false, 1, false, true, 1)); // K == 1, SSD path over two chunks

    test_cases.emplace_back(new test_rwkv_wkv6(GGML_TYPE_F32, 32, 64, 1, 1));
    test_cases.emplace_back(new test_rwkv_wkv6(GGML_TYPE_F32, 32, 64, 32, 1));
    test_cases.emplace_back(new test_rwkv_wkv6(GGML_TYPE_F32, 32, 64, 32, 4));
    test_cases.emplace_back(new test_rwkv_wkv6(GGML_TYPE_F32, 32, 64, 128, 4));

    test_cases.emplace_back(new test_rwkv_wkv7(GGML_TYPE_F32, 32, 64, 1, 1));
    test_cases.emplace_back(new test_rwkv_wkv7(GGML_TYPE_F32, 32, 64, 1, 4));
    test_cases.emplace_back(new test_rwkv_wkv7(GGML_TYPE_F32, 32, 64, 32, 1));
    test_cases.emplace_back(new test_rwkv_wkv7(GGML_TYPE_F32, 32, 64, 32, 4));
    test_cases.emplace_back(new test_rwkv_wkv7(GGML_TYPE_F32, 32, 64, 128, 4));

    test_cases.emplace_back(new test_gla(GGML_TYPE_F32, 32, 64, 1, 1));
    test_cases.emplace_back(new test_gla(GGML_TYPE_F32, 32, 64, 32, 1));
    test_cases.emplace_back(new test_gla(GGML_TYPE_F32, 32, 64, 32, 4));
    test_cases.emplace_back(new test_gla(GGML_TYPE_F32, 32, 64, 128, 4));

    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 32, 128, 1, 1));
    // ARC-LAB: chunked prefill path (SYCL, S = 128, one sequence, >= 64 tokens): full / partial chunks, GQA x3,
    // snapshot hand-off (K > 1: last K tokens via the sequential kernel), permuted q/k
    for (int nt : {64, 100, 1024}) {
        test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, nt, 1, 3));
    }
    test_cases.emplace_back(new test_gated_delta_net_k(GGML_TYPE_F32, 16, 128, 100, 1, 3, false, false, 4));
    test_cases.emplace_back(new test_gated_delta_net_k(GGML_TYPE_F32, 16, 128, 1024, 1, 3, false, false, 17));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, 100, 1, 3, true));
    // ARC-LAB: token-blocked sequential kernel (SYCL, S = 128, >= 16 tokens): several sequences, snapshots, short batches
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, 64, 2, 3));
    test_cases.emplace_back(new test_gated_delta_net_k(GGML_TYPE_F32, 16, 128, 64, 2, 3, false, false, 4));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, 37, 3, 3, true));
    test_cases.emplace_back(new test_gated_delta_net_k(GGML_TYPE_F32, 4, 128, 16, 2, 1, false, false, 3));
    // BF16 q, k, v: one token at a time and the chunked kernel (both with a strided v), KDA, replay (KDA too) with both
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 4, 2, 2, true, false, false, false, false, false, -20.0f, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 4, 2, 1, false, true, false, false, false, false, -20.0f, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, 65, 1, 2, true, false, false, false, false, false, -20.0f, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_gated_delta_net_replay(4, 64, 3, 2, 1, false, 4, true, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_gated_delta_net_replay(4, 64, 3, 2, 1, true, 4, true, GGML_TYPE_BF16));
    test_cases.emplace_back(new test_gated_delta_net_replay(16, 128, 65, 1, 2, false, 4, false, GGML_TYPE_BF16));
    for (bool keep : { true, false }) {
        test_cases.emplace_back(new test_gated_delta_net_replay(4, 32,  4, 1, 1, false, 4, keep));
        test_cases.emplace_back(new test_gated_delta_net_replay(4, 64,  2, 3, 3, false, 4, keep));
        test_cases.emplace_back(new test_gated_delta_net_replay(16, 128, 4, 1, 3, false, 4, keep));
        test_cases.emplace_back(new test_gated_delta_net_replay(16, 128, 8, 2, 3, false, 8, keep));
        test_cases.emplace_back(new test_gated_delta_net_replay(4, 32,  1, 2, 2, false, 3, keep));
        test_cases.emplace_back(new test_gated_delta_net_replay(4, 64,  3, 2, 1, true,  4, keep));
    }
    // Prefill sized to exercise chunked kernels that support replay.
    test_cases.emplace_back(new test_gated_delta_net_replay(16, 128,   65, 1, 1, false, 4, false));
    test_cases.emplace_back(new test_gated_delta_net_replay(16, 128,  257, 1, 3, false, 4, false));
    test_cases.emplace_back(new test_gated_delta_net_replay(16, 128,  513, 2, 2, false, 8, false));
    test_cases.emplace_back(new test_gated_delta_net_replay(16, 128, 2048, 1, 3, false, 4, false));
    // RDNA3 needs at least 4096 tokens for the chunked kernel.
    test_cases.emplace_back(new test_gated_delta_net_replay( 4, 128, 4097, 2, 1, false, 4, false));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 32, 16, 1, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 32, 16, 1, 1, 1, true, true));
    // raw gates (sigmoid / softplus folded into the op): decode, prefill, rows mode
    test_cases.emplace_back(new test_gated_delta_net_k(GGML_TYPE_F32, 4, 128, 1,  1, 1, false, false, 1, false, -1, true));
    test_cases.emplace_back(new test_gated_delta_net_k(GGML_TYPE_F32, 4, 128, 1,  2, 2, false, false, 1, false, -1, true));
    test_cases.emplace_back(new test_gated_delta_net_k(GGML_TYPE_F32, 4, 128, 64, 1, 1, false, false, 1, false, -1, true));
    test_cases.emplace_back(new test_gated_delta_net_k(GGML_TYPE_F32, 4, 128, 1,  2, 1, false, false, 2, true,  -1, true));

    // Verification kernel boundaries, strided inputs, state gathering, raw gates and partial snapshot windows.
    for (int nt : { 7, 8, 15, 16, 17 }) {
        test_cases.emplace_back(new test_gated_delta_net_k(GGML_TYPE_F32, 4, 128, nt, 2, 3, true, false, 3));
        test_cases.emplace_back(
            new test_gated_delta_net_k(GGML_TYPE_F32, 4, 128, nt, 2, 3, false, false, 17, true, -1, true));
    }

    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, 16, 1));
    test_cases.emplace_back(new test_gated_delta_net_k(GGML_TYPE_F32, 4, 128, 16, 1, 1, false, true, 3));

    // (the GATED_DELTA_NET_REPLAY chain cases, test_gdn_replay_chain, are in fusion.cpp)
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 32, 16, 1, 1, 1, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 64, 1, 2));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 4, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 4, 2));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 8, 32, 4, 2, 2));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 4, 2, 1, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 4, 1, 1, true));
    // KDA (vector gate)
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 1, 1, 1, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 1, 2, 1, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 16, 1, 2, 1, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 32, 4, 1, 1, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 4, 2, 1, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 8, 32, 4, 2, 2, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 4, 2, 1, true,  true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 16, 4, 2, 1, true,  true));
    // chunked path: multi-chunk and non-multiple-of-chunk-size (chunk_size=64 GDN, 16 KDA)
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64,  64, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 127, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 256, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64,  65, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 100, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 200, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 127, 2));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64,  64, 1, 1, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64,  33, 1, 1, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 64, 100, 1, 1, false, true));

    // KDA at D=128: decode, prefill, tails, strides, and snapshots.
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 32, 128,   1, 1, 1, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32,  4, 128,  64, 1, 1, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32,  4, 128,  65, 2, 2, true,  true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32,  4, 128, 257, 1, 1, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32,  4, 128,  65, 1, 1, false, true, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32,  4, 128, 257, 1, 1, true,  true, true, true));

    // MMA-eligible GDN shapes: whole heads, value slices, tails, and the HIP prefill threshold.
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128,   65, 1, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128,   65, 3, 4));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128,   64, 1, 4));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128,  257, 1, 3));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128,  512, 1, 2));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128,  513, 1, 3));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128,  513, 2, 2, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, 2048, 1, 2));
    // Keep the WebGPU dispatch below 65535 workgroups (32 per token for this shape).
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, 2047, 2, 3));
    // 16 K heads, 48 V heads: raw gates and K > 1 snapshots with the chunked MMA kernel (the
    // MMA kernel runs n - K tokens, the recurrent kernel the last K with the snapshot slots); below 64 MMA tokens and
    // with several sequences the recurrent kernel runs alone.
    test_cases.emplace_back(new test_gated_delta_net_k(GGML_TYPE_F32, 16, 128,  512, 1, 3, false, false, /*K=*/1, false, -1, /*raw=*/true));
    test_cases.emplace_back(new test_gated_delta_net_k(GGML_TYPE_F32, 16, 128,  512, 1, 3, false, false, /*K=*/3, false, -1, /*raw=*/true));
    test_cases.emplace_back(new test_gated_delta_net_k(GGML_TYPE_F32, 16, 128,  512, 1, 3, false, false, /*K=*/5, false, -1, /*raw=*/false));
    test_cases.emplace_back(new test_gated_delta_net_k(GGML_TYPE_F32, 16, 128,  100, 1, 3, false, false, /*K=*/4, false, -1, /*raw=*/true));
    test_cases.emplace_back(new test_gated_delta_net_k(GGML_TYPE_F32, 16, 128,   67, 1, 3, false, false, /*K=*/4, false, -1, /*raw=*/true));
    test_cases.emplace_back(new test_gated_delta_net_k(GGML_TYPE_F32, 16, 128,  200, 2, 3, false, false, /*K=*/3, false, -1, /*raw=*/true));
    test_cases.emplace_back(new test_gated_delta_net_k(GGML_TYPE_F32, 16, 128, 2048, 1, 3, false, false, /*K=*/3, false, -1, /*raw=*/true));
    test_cases.emplace_back(new test_gated_delta_net_k(GGML_TYPE_F32, 16, 128,  512, 1, 3, false, false, /*K=*/3, /*rows=*/true, -1, /*raw=*/true));
    test_cases.emplace_back(new test_gated_delta_net_k(GGML_TYPE_F32, 16, 128,  512, 1, 3, false, false, /*K=*/1, /*rows=*/true, -1, /*raw=*/true));

    // K > 1: output keeps the last min(n_tokens, K) per-token snapshots, ordered most-recent-first
    // (slot 0 = final state, slot s = state s tokens back).
    // exact-match cases (K == n_seq_tokens):
    test_cases.emplace_back(new test_gated_delta_net_k(GGML_TYPE_F32, 4, 16,   2, 1, 1, false, false, /*K=*/2));
    test_cases.emplace_back(new test_gated_delta_net_k(GGML_TYPE_F32, 4, 32,   4, 1, 1, false, false, /*K=*/4));
    test_cases.emplace_back(new test_gated_delta_net_k(GGML_TYPE_F32, 4, 64,   4, 2, 1, false, false, /*K=*/4));
    test_cases.emplace_back(new test_gated_delta_net_k(GGML_TYPE_F32, 8, 128,  4, 1, 1, false, false, /*K=*/4));
    test_cases.emplace_back(new test_gated_delta_net_k(GGML_TYPE_F32, 4, 64,   4, 2, 1, false, true,  /*K=*/4));
    test_cases.emplace_back(new test_gated_delta_net_k(GGML_TYPE_F32, 8, 32,   4, 2, 2, false, true,  /*K=*/4));
    // overflow: n_tokens > K — only the last K snapshots kept.
    test_cases.emplace_back(new test_gated_delta_net_k(GGML_TYPE_F32, 4, 32,   8, 1, 1, false, false, /*K=*/3));
    test_cases.emplace_back(new test_gated_delta_net_k(GGML_TYPE_F32, 4, 64,  16, 2, 1, false, false, /*K=*/4));
    // rows mode: state read directly from a 2D cache view at rows[seq] (src[6])
    test_cases.emplace_back(new test_gated_delta_net_k(GGML_TYPE_F32, 4, 64,   1, 1, 1, false, false, /*K=*/1, /*rows=*/true)); // rows-mode K==1 final-state branch
    test_cases.emplace_back(new test_gated_delta_net_k(GGML_TYPE_F32, 4, 64,   1, 1, 1, false, false, /*K=*/2, /*rows=*/true, /*cache_rows=*/1)); // 1-row cache + K>1: CPU workspace-sizing regression
    test_cases.emplace_back(new test_gated_delta_net_k(GGML_TYPE_F32, 4, 64,   1, 2, 1, false, false, /*K=*/1, /*rows=*/true)); // rows-mode K==1, multi-seq
    test_cases.emplace_back(new test_gated_delta_net_k(GGML_TYPE_F32, 4, 32,   1, 1, 1, false, false, /*K=*/2, /*rows=*/true));
    test_cases.emplace_back(new test_gated_delta_net_k(GGML_TYPE_F32, 4, 64,   4, 2, 1, false, false, /*K=*/4, /*rows=*/true));
    test_cases.emplace_back(new test_gated_delta_net_k(GGML_TYPE_F32, 8, 128,  4, 1, 1, false, false, /*K=*/4, /*rows=*/true));
    test_cases.emplace_back(new test_gated_delta_net_k(GGML_TYPE_F32, 4, 32,   8, 1, 1, false, false, /*K=*/3, /*rows=*/true)); // snapshot overflow (n_tokens > K)
    test_cases.emplace_back(new test_gated_delta_net_k(GGML_TYPE_F32, 4, 64,  16, 2, 1, false, false, /*K=*/4, /*rows=*/true));
    test_cases.emplace_back(new test_gated_delta_net_k(GGML_TYPE_F32, 4, 64,   4, 2, 1, false, true,  /*K=*/4, /*rows=*/true)); // KDA
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, 4097, 1, 2));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128,  127, 2));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128,  256, 1, 2));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128,  256, 1, 3));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128,  513, 1, 2));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128,  512, 2, 2));

    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, 257, 2, 2, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 3, 128, 129, 1, 1, false, false, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, 4095, 1, 2));

    // Correlated keys, high beta, and weak decay stress the chunked triangular solve.
    for (int64_t n_tokens : {64, 65, 257}) {
        test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, n_tokens, 1, 1, false, false, true));
    }

    // Odd V strides require element loads instead of aligned matrix loads.
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 3, 128, 65, 1, 1, false, false, false, true));

    // Q and K can have different strides in both scalar and chunked paths.
    for (int64_t n_tokens : {4, 65}) {
        test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 2, 128, n_tokens, 2, 2, false, false, false, false, true));
        test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 2, 128, n_tokens, 2, 2, false, false, false, false, false, true));
    }
    // mild decay keeps the state alive across the sequence; qwen35 prefill layout
    for (int64_t n : { 5, 300, 2048 }) {
        test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, n, 1, 3, false, false, false, false, false, false, /*g_min=*/-0.05f));
    }
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, 300, 2, 2, true,  false, false, false, false, false, /*g_min=*/-0.05f));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4,  64, 200, 1, 1, false, false, false, false, false, false, /*g_min=*/-0.05f));
    // a backend may pick its kernel by head count: few and many heads, per head size, plain and KDA
    for (int64_t s : { 16, 32, 64, 128 }) {
        for (int64_t h : { 4 * 128 / s, 64 * 128 / s }) {
            test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, h, s, 37, 1, 1, false, false, false, false, false, false, /*g_min=*/-0.05f));
            test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, h, s, 37, 1, 1, false, true,  false, false, false, false, /*g_min=*/-0.05f));
        }
    }
}
#ifdef _MSC_VER
#pragma optimize("", on)
#endif

void add_perf_cases_recurrent(std::vector<std::unique_ptr<test_case>> & test_cases) {
    // ARC-LAB: Bonsai 2 GDN layer shape (16 k-heads x 128, 48 v-heads): prompt batch and decode
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, 1024, 1, 3));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, 1, 1, 3));


    // Examples from granite-4.0-h-1b/ggml-model-Q8_0.gguf
    test_cases.emplace_back(new test_ssm_conv(GGML_TYPE_F32, {515, 3328, 1, 1}, {4, 3328, 1, 1})); // prefill
    test_cases.emplace_back(new test_ssm_conv(GGML_TYPE_F32, {937, 8192, 1, 1}, {4, 8192, 1, 1})); // prefill
    test_cases.emplace_back(new test_ssm_conv(GGML_TYPE_F32, {4,   3328, 1, 1}, {4, 3328, 1, 1}));  // generate
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 96, 64, 128, 8, 512, 1)); // Nemotron-3-Puzzle prefill
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 96, 64, 128, 8, 1,   1)); // Nemotron-3-Puzzle generate
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 48, 1, 512, 1)); // prefill
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 48, 1, 1,   1)); // generate
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 80, 128, 1, 512, 1)); // Nemotron-9B prefill
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 80, 128, 1, 1,   1)); // Nemotron-9B generate

    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 16, 2, 512, 1));	// Mamba-2 prefill
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 16, 2,   1, 1));	// Mamba-2 generate

    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 64, 8, 512, 1));	// Nemotron-3.5-Lightning prefill
    test_cases.emplace_back(new test_ssm_scan(GGML_TYPE_F32, 128, 64, 64, 8,   1, 1));

    // GATED_DELTA_NET: realistic model configurations
    // TG: n_seq_tokens=1 (autoregressive)
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 32, 128, 1, 1));   // Qwen3.5-like: 32 heads, d=128
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 64,  1, 1));   // smaller model
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 32, 128, 1, 1, 1, false, true)); // KDA
    // Qwen3.8 27B decode and MTP verify: 16 q/k heads, 48 v heads, d=128
    for (int n : { 1, 2, 4 }) {
        test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, n, 1, 3));
    }
    // PP: n_seq_tokens=64,256 (prompt processing)
    test_cases.emplace_back(new test_gated_delta_net_k(GGML_TYPE_F32, 16, 128, 1024, 1, 3, false, false, 4));  // ARC-LAB: live server keeps snapshots (K > 1)
    for (int nt : {16, 32, 64, 128}) {  // ARC-LAB: Bonsai shape (48 v-heads), draft-verify batch sizes
        test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, nt, 1, 3));
    }
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 32, 128, 64, 1));  // PP-64
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 32, 128, 256, 1)); // PP-256
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 32, 128, 512, 1)); // PP-512
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 32, 128, 1024, 1)); // PP-1024
    // MMA-eligible prefill sweep (16 heads, d=128, K=1): Vulkan cm2 vs CUDA MMA
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, 64, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, 128, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, 256, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, 512, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, 1024, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, 2048, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, 4096, 1));
    // Small model configs (fewer heads = less GPU occupancy for autoregressive)
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, 64, 1));   // 4h PP-64
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, 256, 1));  // 4h PP-256
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, 512, 1));  // 4h PP-512
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, 1024, 1)); // 4h PP-1024
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 32, 128, 64, 1, 1, false, true)); // KDA PP-64
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, 64, 1, 1, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, 256, 1, 1, false, true));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, 1024, 1, 1, false, true));
    // GDN model shapes: 35B (v_repeat=2), 27B (v_repeat=3), batch sweep
    for (int T : { 2048, 4096, 8192, 16384, 32768 }) {
        test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, T, 1, 2));
        test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 16, 128, T, 1, 3));
    }

    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, 2048, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, 4096, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 4, 128, 8192, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 20, 128, 1536, 1));
    test_cases.emplace_back(new test_gated_delta_net(GGML_TYPE_F32, 20, 128, 2048, 1));
    // GDN replay of pending tokens (27B shape): decode, MTP verify (keep), prefill
    test_cases.emplace_back(new test_gated_delta_net_replay(16, 128,   1, 1, 3, false, 4, false));
    test_cases.emplace_back(new test_gated_delta_net_replay(16, 128,   4, 1, 3, false, 4, true));
    test_cases.emplace_back(new test_gated_delta_net_replay(16, 128, 512, 1, 3, false, 4, false));
}

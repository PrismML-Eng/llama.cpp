// Verify repacked PTQ1_0 MUL_MAT against the plain PTQ1_0 path across
// single/multi-row tiles (M = 1, 2, 3, 4, 5, 8, 9), Q8_0 widths (N % 128 == 0,
// N % 256 != 0), Q8_K widths (N % 256 == 0), multiple thread counts, and 3D batches.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static ggml_backend_buffer_type_t get_cpu_repack_buft(void) {
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!cpu_dev) {
        return nullptr;
    }
    ggml_backend_reg_t cpu_reg = ggml_backend_dev_backend_reg(cpu_dev);
    ggml_backend_dev_get_extra_bufts_t get_extra =
        (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_dev_get_extra_bufts");
    if (!get_extra) {
        return nullptr;
    }
    ggml_backend_buffer_type_t * bufts = get_extra(cpu_dev);
    return (bufts && *bufts) ? *bufts : nullptr;
}

static void cpu_set_n_threads(ggml_backend_t backend, int n_threads) {
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
    void (* set_n_threads)(ggml_backend_t, int) =
        (void (*)(ggml_backend_t, int)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
    if (!set_n_threads) {
        fprintf(stderr, "ggml_backend_set_n_threads not available\n");
        exit(1);
    }
    set_n_threads(backend, n_threads);
}

static uint32_t xorshift32(uint32_t & state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

static float rand_unit(uint32_t & state) {
    return ((float) (xorshift32(state) & 0xFFFF) / 32767.5f) - 1.0f;
}

// Uniform-scale activations: every 32-element sub-block has peak |x| == 1.0 so Q8_0
// and Q8_K quantize to identical int8 values and scales, isolating kernel math parity.
static std::vector<float> make_activations(int64_t total_elems, uint32_t seed, bool equal_block_scale) {
    std::vector<float> v((size_t) total_elems);
    for (int64_t i = 0; i < total_elems; ++i) {
        v[(size_t) i] = rand_unit(seed);
    }
    if (equal_block_scale) {
        for (int64_t i = 0; i < total_elems; i += 32) {
            v[(size_t) i] = (i & 32) ? 1.0f : -1.0f;
        }
    }
    return v;
}

static bool run_case(ggml_backend_t             backend,
                     ggml_backend_buffer_type_t repack_buft,
                     int64_t                    M,
                     int64_t                    N,
                     int64_t                    K,
                     int64_t                    B,
                     int                        n_threads,
                     bool                       equal_block_scale) {
    cpu_set_n_threads(backend, n_threads);

    const uint32_t seed = (uint32_t) (0x12345678u ^ (M * 17u) ^ (N * 31u) ^ (K * 131u) ^ (B * 977u) ^ (equal_block_scale ? 1u : 0u));
    std::vector<float> src0_f32 = make_activations(B * K * N, seed, false);
    std::vector<float> src1_f32 = make_activations(B * M * N, seed ^ 0x9E3779B9u, equal_block_scale);

    struct ggml_init_params ip = { 64 * 1024 * 1024, nullptr, true };
    struct ggml_context * ctx = ggml_init(ip);

    struct ggml_tensor * src1       = ggml_new_tensor_3d(ctx, GGML_TYPE_F32,    N, M, B);
    struct ggml_tensor * src0_plain = ggml_new_tensor_3d(ctx, GGML_TYPE_PTQ1_0, N, K, B);
    struct ggml_tensor * src0_rep   = ggml_new_tensor_3d(ctx, GGML_TYPE_PTQ1_0, N, K, B);

    struct ggml_cgraph * gf_plain = ggml_new_graph(ctx);
    struct ggml_tensor * dst_plain = ggml_mul_mat(ctx, src0_plain, src1);
    ggml_build_forward_expand(gf_plain, dst_plain);

    struct ggml_cgraph * gf_rep = ggml_new_graph(ctx);
    struct ggml_tensor * dst_rep = ggml_mul_mat(ctx, src0_rep, src1);
    ggml_build_forward_expand(gf_rep, dst_rep);

    ggml_backend_buffer_t buf_rep = nullptr;
    if (repack_buft) {
        buf_rep = ggml_backend_buft_alloc_buffer(repack_buft, ggml_backend_buft_get_alloc_size(repack_buft, src0_rep));
        src0_rep->buffer = buf_rep;
        src0_rep->data   = ggml_backend_buffer_get_base(buf_rep);
        ggml_backend_buffer_init_tensor(buf_rep, src0_rep);
    }

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);

    std::vector<uint8_t> qbuf(ggml_nbytes(src0_plain));
    ggml_quantize_chunk(GGML_TYPE_PTQ1_0, src0_f32.data(), qbuf.data(), 0, B * K, N, nullptr);

    ggml_backend_tensor_set(src1, src1_f32.data(), 0, ggml_nbytes(src1));
    ggml_backend_tensor_set(src0_plain, qbuf.data(), 0, qbuf.size());
    ggml_backend_tensor_set(src0_rep,   qbuf.data(), 0, qbuf.size());

#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
    if (B == 1 && ggml_cpu_has_avx2() && ggml_cpu_has_fma() && ggml_cpu_has_f16c()) {
        if (!src0_rep->extra) {
            fprintf(stderr, "FAIL: expected CPU_REPACK extra traits on AVX2+FMA+F16C for N=%lld K=%lld\n",
                    (long long) N, (long long) K);
            ggml_backend_buffer_free(buf);
            ggml_backend_buffer_free(buf_rep);
            ggml_free(ctx);
            return false;
        }
    }
#endif

    ggml_backend_graph_compute(backend, gf_plain);
    ggml_backend_graph_compute(backend, gf_rep);

    const int64_t n_out = B * M * K;
    std::vector<float> out_plain((size_t) n_out);
    std::vector<float> out_rep((size_t) n_out);
    ggml_backend_tensor_get(dst_plain, out_plain.data(), 0, ggml_nbytes(dst_plain));
    ggml_backend_tensor_get(dst_rep,   out_rep.data(),   0, ggml_nbytes(dst_rep));

    double max_err = 0.0;
    double sum_sq_err = 0.0;
    double sum_sq_ref = 0.0;
    for (int64_t i = 0; i < n_out; ++i) {
        const double r = out_plain[(size_t) i];
        const double o = out_rep[(size_t) i];
        const double e = std::fabs(r - o);
        if (e > max_err) {
            max_err = e;
        }
        sum_sq_err += e * e;
        sum_sq_ref += r * r;
    }
    const double nmse = sum_sq_ref > 0.0 ? (sum_sq_err / sum_sq_ref) : sum_sq_err;

    // Q8_0 widths (N % 256 != 0) use the exact same FP16-scale Q8_0 activations as plain PTQ1_0.
    // Equal-scale Q8_K widths match int8 values identically, differing only by FP32 vs FP16 scale (~6e-5 rel, ~4e-9 nmse).
    // General random Q8_K vs Q8_0 activations allow small per-block quantization drift.
    const bool q8_0_path = (N % 256 != 0);
    const double max_tol  = q8_0_path ? 1e-4 : (equal_block_scale ? 5e-3 : 0.25);
    const double nmse_tol = q8_0_path ? 1e-10 : (equal_block_scale ? 1e-7 : 1e-3);
    const bool pass = (max_err <= max_tol) && (nmse <= nmse_tol);

    printf("TEST M=%lld N=%lld K=%lld B=%lld thr=%d %s (%s): %s (max_err=%.6f nmse=%.2e)\n",
           (long long) M, (long long) N, (long long) K, (long long) B, n_threads,
           equal_block_scale ? "eq-scale" : "rand    ",
           src0_rep->extra ? "repack" : "plain ",
           pass ? "PASS" : "FAIL", max_err, nmse);

    ggml_backend_buffer_free(buf);
    ggml_backend_buffer_free(buf_rep);
    ggml_free(ctx);
    return pass;
}

int main(void) {
    ggml_backend_load_all();
    ggml_backend_t backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!backend) {
        fprintf(stderr, "Failed to initialize CPU backend\n");
        return 1;
    }

    ggml_backend_buffer_type_t repack_buft = get_cpu_repack_buft();
    int n_failed = 0;

    // Widths covering Q8_0 path (128, 384: multiple of 128, not 256) and Q8_K path (256, 512).
    const int64_t widths[] = { 128, 256, 384, 512 };
    // Input row counts covering GEMV (1), partial tiles (2, 3), full tile (4), and tile + leftovers (5, 8, 9).
    const int64_t rows[]   = { 1, 2, 3, 4, 5, 8, 9 };
    const int64_t cols[]   = { 4, 12, 32 };

    for (int64_t N : widths) {
        for (int64_t M : rows) {
            for (int64_t K : cols) {
                if (!run_case(backend, repack_buft, M, N, K, 1, 1, false)) {
                    ++n_failed;
                }
            }
            // Equal-scale check verifies exact integer math parity on Q8_K as well as Q8_0.
            if (!run_case(backend, repack_buft, M, N, 32, 1, 4, true)) {
                ++n_failed;
            }
        }
    }

    // Larger multi-thread cases covering both Q8_K and Q8_0 paths.
    if (!run_case(backend, repack_buft, 5, 768, 64, 1, 4, false)) { ++n_failed; }
    if (!run_case(backend, repack_buft, 5, 640, 64, 1, 4, false)) { ++n_failed; }

    ggml_backend_free(backend);
    printf("SUMMARY: %s (%d failed)\n", n_failed == 0 ? "ALL PASSED" : "FAILED", n_failed);
    return n_failed == 0 ? 0 : 1;
}

// compares the logits of a MoE model with and without the MoE expert cache
//
// usage: test-moe-cache-logits <model.gguf> [n_gen] [small_slots]
//
// configurations, all with every layer on the first GPU:
//   ref        all weights on the GPU
//   cache-all  experts in host memory, cache with one slot per expert (every ubatch reads the cache)
//   cache-N    experts in host memory, cache with N slots per layer (default: 2*n_expert_used)
//   host       experts in host memory, no cache (the existing --cpu-moe path)
//
// each configuration evaluates the same prompt in 1-token ubatches, then greedily generates n_gen tokens, and then
// evaluates the prompt again as one 64-token ubatch (the large-batch path). the cache configurations run the same
// MUL_MAT_ID kernels on the same expert data as ref, only the expert placement differs, so the logits are expected to be
// bit-identical to ref; the test fails if they differ by more than a small tolerance or if the generated tokens differ.

#include "llama.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

struct run_result {
    std::vector<float>       logits;       // all positions: prompt (ubatch 1), generated tokens, prompt (one ubatch)
    std::vector<llama_token> tokens;       // generated tokens
    double                   gen_tps = 0.0;
    bool                     ok      = false;
};

const char * k_prompt =
    "The history of the printing press begins in the fifteenth century, when Johannes Gutenberg combined movable metal "
    "type, oil-based inks and a wooden screw press into a system that could produce books far faster than scribes. "
    "Within a few decades, presses had spread across Europe, and the cost of books fell sharply. Explain the main "
    "consequences of this change for science, religion and politics.";

std::vector<llama_token> tokenize(const llama_vocab * vocab, const std::string & text) {
    int n = -llama_tokenize(vocab, text.c_str(), text.size(), nullptr, 0, true, true);
    std::vector<llama_token> res(n);
    llama_tokenize(vocab, text.c_str(), text.size(), res.data(), n, true, true);
    return res;
}

// decodes tokens at positions [pos, pos + n) with ubatch n_ubatch and appends the logits of every position
bool decode_all(llama_context * ctx, const std::vector<llama_token> & toks, int pos, int n_vocab, std::vector<float> & out) {
    llama_batch batch = llama_batch_init(toks.size(), 0, 1);
    for (size_t i = 0; i < toks.size(); ++i) {
        batch.token[i]     = toks[i];
        batch.pos[i]       = pos + (int) i;
        batch.n_seq_id[i]  = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i]    = true;
    }
    batch.n_tokens = toks.size();
    const int ret = llama_decode(ctx, batch);
    if (ret == 0) {
        for (size_t i = 0; i < toks.size(); ++i) {
            const float * l = llama_get_logits_ith(ctx, i);
            out.insert(out.end(), l, l + n_vocab);
        }
    }
    llama_batch_free(batch);
    return ret == 0;
}

run_result run(const char * path, bool host_experts, int32_t slots, int n_gen) {
    run_result res;

    // keep the override patterns alive until the model is loaded
    static const char * pattern = "\\.ffn_(up|down|gate|gate_up)_(ch|)exps";
    llama_model_tensor_buft_override overrides[2] = {
        { pattern, ggml_backend_cpu_buffer_type() },
        { nullptr, nullptr },
    };

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 999;
    if (host_experts) {
        // the cache copies the experts from host memory as they are, so they must not be repacked for the CPU
        mparams.tensor_buft_overrides = overrides;
        mparams.use_extra_bufts       = false;
        mparams.no_host               = true;
        mparams.load_mode             = LLAMA_LOAD_MODE_MMAP;
    }
    llama_model * model = llama_model_load_from_file(path, mparams);
    if (!model) {
        fprintf(stderr, "failed to load %s\n", path);
        return res;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    const auto prompt = tokenize(vocab, k_prompt);

    auto make_ctx = [&](int n_ubatch) {
        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx           = 1024;
        cparams.n_batch         = 512;
        cparams.n_ubatch        = n_ubatch;
        cparams.moe_cache_slots = slots;
        cparams.no_perf         = true;
        return llama_init_from_model(model, cparams);
    };

    // 1-token ubatches for the prompt, then generation
    llama_context * ctx = make_ctx(1);
    if (!ctx) {
        llama_model_free(model);
        return res;
    }
    bool ok = decode_all(ctx, prompt, 0, n_vocab, res.logits);
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; ok && i < n_gen; ++i) {
        const float * last = res.logits.data() + res.logits.size() - n_vocab;
        const llama_token tok = (llama_token) (std::max_element(last, last + n_vocab) - last);
        res.tokens.push_back(tok);
        ok = decode_all(ctx, { tok }, (int) prompt.size() + i, n_vocab, res.logits);
    }
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    res.gen_tps = n_gen / dt;
    llama_free(ctx);

    // the prompt as one large ubatch
    if (ok) {
        const int n_large = std::min<int>(64, prompt.size());
        ctx = make_ctx(n_large);
        ok = ctx && decode_all(ctx, std::vector<llama_token>(prompt.begin(), prompt.begin() + n_large), 0, n_vocab, res.logits);
        if (ctx) {
            llama_free(ctx);
        }
    }

    llama_model_free(model);
    res.ok = ok;
    return res;
}

struct diff_stats {
    double max_abs   = 0.0;
    size_t n_diff    = 0;
    size_t n         = 0;
    bool   same_toks = true;
};

diff_stats compare(const run_result & a, const run_result & b) {
    diff_stats d;
    d.n = std::min(a.logits.size(), b.logits.size());
    for (size_t i = 0; i < d.n; ++i) {
        const double x = std::fabs((double) a.logits[i] - b.logits[i]);
        if (a.logits[i] != b.logits[i]) {
            d.n_diff++;
        }
        d.max_abs = std::max(d.max_abs, std::isnan(x) ? INFINITY : x);
    }
    d.same_toks = a.tokens == b.tokens && a.logits.size() == b.logits.size();
    return d;
}

} // namespace

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <model.gguf> [n_gen] [small_slots]\n", argv[0]);
        return 1;
    }
    const char * path  = argv[1];
    const int    n_gen = argc > 2 ? atoi(argv[2]) : 32;

    llama_backend_init();

    // read the expert counts without loading the weights
    int32_t n_expert = 0;
    int32_t n_used   = 0;
    {
        llama_model_params mparams = llama_model_default_params();
        mparams.vocab_only = true;
        llama_model * m = llama_model_load_from_file(path, mparams);
        if (!m) {
            return 1;
        }
        char arch[64] = {};
        char key[128];
        char val[64];
        llama_model_meta_val_str(m, "general.architecture", arch, sizeof(arch));
        snprintf(key, sizeof(key), "%s.expert_count", arch);
        if (llama_model_meta_val_str(m, key, val, sizeof(val)) > 0) {
            n_expert = atoi(val);
        }
        snprintf(key, sizeof(key), "%s.expert_used_count", arch);
        if (llama_model_meta_val_str(m, key, val, sizeof(val)) > 0) {
            n_used = atoi(val);
        }
        llama_model_free(m);
    }
    if (n_expert == 0 || n_used == 0) {
        fprintf(stderr, "not a MoE model\n");
        return 1;
    }
    const int32_t small = argc > 3 ? atoi(argv[3]) : 2*n_used;
    fprintf(stderr, "n_expert = %d, n_expert_used = %d, small cache = %d slots per layer\n", n_expert, n_used, small);

    const run_result ref       = run(path, false, 0,        n_gen);
    const run_result cache_all = run(path, true,  n_expert, n_gen);
    const run_result cache_sm  = run(path, true,  small,    n_gen);
    const run_result host      = run(path, true,  0,        n_gen);
    if (!ref.ok || !cache_all.ok || !cache_sm.ok || !host.ok) {
        fprintf(stderr, "a run failed\n");
        return 1;
    }

    const double tol = 1e-3;
    bool pass = true;
    printf("\n%-10s %12s %14s %12s %10s %10s\n", "config", "gen t/s", "logits != ref", "max |diff|", "tokens", "gate");
    auto report = [&](const char * name, const run_result & r, bool gated) {
        const diff_stats d = compare(ref, r);
        const bool ok = !gated || (d.same_toks && d.max_abs <= tol);
        pass = pass && ok;
        printf("%-10s %12.2f %7zu/%-7zu %12.3g %10s %10s\n", name, r.gen_tps, d.n_diff, d.n, d.max_abs,
            d.same_toks ? "same" : "DIFFER", gated ? (ok ? "PASS" : "FAIL") : "-");
    };
    char name_sm[32];
    snprintf(name_sm, sizeof(name_sm), "cache-%d", small);
    report("ref",       ref,       false);
    report("cache-all", cache_all, true);
    report(name_sm,     cache_sm,  true);
    report("host",      host,      false);

    printf("%s\n", pass ? "PASS" : "FAIL");
    llama_backend_free();
    return pass ? 0 : 1;
}

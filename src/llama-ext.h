#pragma once

// this is a staging header for new llama.cpp API
// breaking changes and C++ are allowed. everything here should be considered WIP
// try as much as possible to not include this header in the rest of the codebase

#include "llama.h"
#include "llama-arch.h"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

//
// llama architecture queries
//

// all the LLM architectures known to the library
LLAMA_API std::vector<llm_arch> llama_arch_all();

// the canonical name of an architecture (e.g. "llama"), or "unknown"
LLAMA_API const char * llama_arch_name(llm_arch arch);

// the architecture with the given canonical name, or LLM_ARCH_UNKNOWN
LLAMA_API llm_arch llama_arch_from_string(const std::string & name);

// the arch-resolved GGUF key of a KV id, e.g. LLM_KV_CONTEXT_LENGTH -> "llama.context_length"
LLAMA_API std::string llama_arch_kv_name(llm_arch arch, llm_kv key);

LLAMA_API bool llama_arch_supports_sm_tensor(llm_arch arch);

LLAMA_API bool llama_arch_supports_mixed_batch(llm_arch arch);

// TODO: remove this soon when mtmd moves into libllama
// copy n_tokens rows from a contiguous F32 tensor [n_embd, n_rows], starting at offset
// src must be ready to read and can be freed on return. Set positions separately
// returns the first batch index, a llama_batch_ext_add() error code or -4 (allocation failed)
LLAMA_API int32_t llama_batch_ext_add_embd_tensor(
        llama_batch_ext * batch,
        llama_seq_id seq_id,
        const ggml_tensor * src,
        int32_t offset,
        int32_t n_tokens);

// FIXME temporary function for better error messages
LLAMA_API bool llama_arch_supports_save(llm_arch arch);

LLAMA_API bool llama_uses_kv_rows(const struct llama_context * ctx);

// Make the layer inputs enabled with llama_set_embeddings_layer_inp() read the input of the layer's attention
// instead of the layer input. Returns false if the model has no such tap (only hyper-connection models do).
LLAMA_API bool llama_set_embeddings_layer_inp_attn(struct llama_context * ctx, bool value);

// Reserve a new compute graph. It is valid until the next call to llama_graph_reserve.
LLAMA_API struct ggml_cgraph * llama_graph_reserve(
        struct llama_context * ctx,
        uint32_t n_tokens,
        uint32_t n_seqs,
        uint32_t n_outputs);

// Get the default ggml_type for a given ftype.
LLAMA_API ggml_type llama_ftype_get_default_type(llama_ftype ftype);

struct quantize_state_impl;

LLAMA_API quantize_state_impl * llama_quant_init(
        const llama_model * model,
        const llama_model_quantize_params * params);

LLAMA_API void llama_quant_free(const quantize_state_impl * qs);

// Descriptor for constructing a mock model for quantization testing.
struct llama_quant_model_desc {
    const char * architecture;
    uint32_t n_embd;
    uint32_t n_ff;
    uint32_t n_layer;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t n_expert;
    uint32_t n_embd_head_k;
    uint32_t n_embd_head_v;
};

// Create a mock model from a metadata descriptor (for testing).
// The returned model must be freed with llama_model_free().
LLAMA_API llama_model * llama_quant_model_from_metadata(const llama_quant_model_desc * desc);

// Returns true if this tensor should be quantized (based on name, dims, params).
LLAMA_API bool llama_quant_tensor_allows_quantization(
        const quantize_state_impl * qs,
        const ggml_tensor * tensor);

// The type that target_bpw_type() uses for this tensor
// It will be removed as part of the quantization refactor (https://github.com/ggml-org/llama.cpp/issues/34801)
LLAMA_API ggml_type llama_quant_get_fallback_type(const ggml_tensor * tensor, ggml_type type);

// Compute quantization type assignments for a list of tensors.
// All tensors should be quantizable (use llama_quant_tensor_allows_quantization to filter).
// result_types: caller-allocated array of n_tensors elements, filled with assigned types.
LLAMA_API void llama_quant_compute_types(
        quantize_state_impl * qs,
        llama_ftype ftype,
        ggml_tensor ** tensors,
        ggml_type * result_types,
        size_t n_tensors);

//
// device memory querying
//

// "memory" as in physical memory for a buffer type, in bytes
struct llama_memory_breakdown_data {
    size_t model   = 0; // memory allocated for the model
    size_t context = 0; // memory allocated for the context
    size_t compute = 0; // memory allocated for temporary compute buffers

    size_t total() const {
        return model + context + compute;
    }
};

struct llama_device_memory_data {
    int64_t total;
    int64_t free;
    llama_memory_breakdown_data mb;
    size_t model_lazy = 0; // part of mb.model that is read on demand from the mapped file and not loaded (host only)
    uint32_t moe_borrow_n_tokens = 0; // see llama_model_moe_cache_borrow_n_tokens (devices only)
    size_t moe_borrow = 0; // see llama_get_moe_cache_borrow_size (devices only)
    bool compute_shareable = false; // see llama_get_compute_shareable
};

// TODO: convert to C-style data structure
using llama_memory_breakdown = std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data>;

LLAMA_API int32_t llama_model_n_expert (const struct llama_model * model);
LLAMA_API int32_t llama_model_n_devices(const struct llama_model * model);

// bytes of the host tensors that are read on demand from the mapped file (--lazy-mode), whatever the load mode
LLAMA_API size_t llama_model_lazy_size(const struct llama_model * model);

LLAMA_API ggml_backend_dev_t llama_model_get_device(const struct llama_model * model, int i);

LLAMA_API llama_memory_breakdown llama_get_memory_breakdown(const struct llama_context * ctx);

// RAM that the system can give without swapping: MemAvailable, or less under a cgroup memory limit, 0 if unknown
LLAMA_API size_t llama_get_memory_available();

// the ubatches of up to this many tokens leave the compute buffer of dev to the MoE cache of the model, which keeps experts in it until a larger ubatch runs
// 0 if dev does not lend its compute buffer
LLAMA_API uint32_t llama_model_moe_cache_borrow_n_tokens(const struct llama_model * model, ggml_backend_dev_t dev);

// size of the experts that the MoE cache of the context keeps in the compute buffer of dev while only small ubatches run, 0 if none
// for a model that is loaded without allocations: of those that it would keep there
LLAMA_API size_t llama_get_moe_cache_borrow_size(const struct llama_context * ctx, ggml_backend_dev_t dev);

// whether the context and one that is paired with it (llama_context_params::ctx_other) on the same devices use the same compute buffers
// e.g. a draft context and its target, false if the MoE cache keeps experts in them
LLAMA_API bool llama_get_compute_shareable(const struct llama_context * ctx);

// the MoE cache layers that a device keeps in its compute buffer while only small ubatches run
// Useful for testing purposes.
struct llama_test_moe_cache_borrow_info {
    int32_t  n_layers; // 0 if none
    uint32_t n_tokens; // the ubatches of up to this many tokens keep them
    int64_t  n_fill;   // times they were filled
};

LLAMA_API llama_test_moe_cache_borrow_info llama_test_get_moe_cache_borrow_info(const struct llama_context * ctx, ggml_backend_dev_t dev);

LLAMA_API std::vector<ggml_tensor *> llama_memory_get_tensors(const llama_memory_t mem);

// the backend buffers that a state write of this memory would touch - empty caches report none
LLAMA_API std::vector<ggml_backend_buffer_t> llama_memory_get_buffers(const llama_memory_t mem);

// sequence state layout and RoPE settings, independent of the tokens in the context
// callers must also check the model weights and adapters
LLAMA_API uint64_t llama_state_seq_compat_id(const llama_context * ctx);

// Turn the KV cache attention rotation on or off for the contexts created from this model.
// Useful for testing purposes.
LLAMA_API void llama_model_set_attn_rot(struct llama_model * model, bool value);

// span id of an entry, 0 (default) = no span
// a span is one run of entries in one sequence, a batch with spans must fit in one ubatch
// with mean, cls or last pooling, each span is pooled instead of each sequence
// note: spans cannot overlap
// to pool overlapping or disjoint ranges, cut them into spans, then join the results:
//   mean       = sum(n_tokens(span) * mean(span)) / sum(n_tokens(span)), before normalization
//   cls / last = result of the first / last span
LLAMA_API bool llama_batch_ext_set_pool_span(struct llama_batch_ext * batch, int32_t idx, int32_t span);

// ARC-LAB: chained MTP drafts (single NextN head, qwen35). llama_mtp_chain_support: 0 = not available on this context,
// bit 0 = available, bit 1 = the head has a trimmed draft vocabulary (in-graph token lookups can stay on the device).
// llama_set_mtp_chain(ctx, n): the next llama_decode on this MTP context drafts n tokens in one graph. Its batch must be
// one ubatch: catch-up rows (no output), the anchor row (id_last at n_past, output), then n-1 rows at n_past+1.. whose
// token and embd are placeholders (the graph writes their K/V). Reset with n = 0 after the decode.
// llama_get_mtp_chain_ids: after that decode, the n greedy draft tokens (synchronizes), or nullptr.
LLAMA_API int32_t             llama_mtp_chain_support(const struct llama_context * ctx);
LLAMA_API void                llama_set_mtp_chain    (struct llama_context * ctx, int32_t n_steps);
LLAMA_API const llama_token * llama_get_mtp_chain_ids(struct llama_context * ctx);

// role of a span, read by a decision head (clef, vllm-decision2)
// See https://github.com/ggml-org/llama.cpp/pull/29831 for details
// An option belongs to the last question before it
enum llama_pool_span_type {
    LLAMA_POOL_SPAN_TYPE_DEFAULT                  = 0, // pooled with the context pooling type
    LLAMA_POOL_SPAN_TYPE_DECISION_QUESTION_NOUL   = 1, // text of a question
    LLAMA_POOL_SPAN_TYPE_DECISION_QUESTION_CHOICE = 2,
    LLAMA_POOL_SPAN_TYPE_DECISION_QUESTION_SCORE  = 3,
    LLAMA_POOL_SPAN_TYPE_DECISION_OPTION          = 4, // text of an option
};
LLAMA_API bool llama_batch_ext_set_pool_span_type(struct llama_batch_ext * batch, int32_t span, enum llama_pool_span_type type);

// result of a span of the last batch, nullptr if none
// n_embd_out pooled values, or 1 score for an option span of a decision head
LLAMA_API float * llama_get_embeddings_pool_span(struct llama_context * ctx, int32_t span);

// max spans accepted in one ubatch: 64 when pooling, 1024 for decision heads
LLAMA_API uint32_t llama_n_spans_max(const struct llama_context * ctx);

// entries packed after a shared prefix in one sequence, contexts without memory only
// 0 (default) is seen by all, scope k > 0 is hidden from other scopes in full attn layers
LLAMA_API bool llama_batch_ext_set_attn_scope(struct llama_batch_ext * batch, int32_t idx, int32_t scope);

// Label of option i of a decision model ("<arch>.decision.labels"), nullptr past the last one
LLAMA_API const char * llama_model_decision_label(const struct llama_model * model, uint32_t i);

// LLAMA_MTP_PREFILL_LEAN=1 (default off): unmasked nextn rows alternate between two host buffers.
// gen counts the decodes that produced them; gen_data returns the rows of decode `gen` while they are still held
// (the current decode: waits for it; the previous one: waits only for its own copies), nullptr otherwise.
LLAMA_API int64_t       llama_get_embeddings_nextn_gen     (struct llama_context * ctx);
LLAMA_API const float * llama_get_embeddings_nextn_gen_data(struct llama_context * ctx, int64_t gen);

// Calibration table of a decision model ("<arch>.decision.calibration.<name>"): raw, calibrated, raw, calibrated, ...; empty if none
LLAMA_API std::vector<float> llama_model_decision_calibration(const struct llama_model * model, const char * name);

//
// tree check: one decode verifies a tree of draft tokens instead of a chain (see llama-tree.h)
//

// true for a hybrid (attention + gated delta net) model with a single sequence
LLAMA_API bool llama_tree_supported(const struct llama_context * ctx);

// The next llama_decode carries the n nodes of a tree, all of one sequence and all with outputs. Node 0 is the root,
// parent[0] = -1 and parent[i] < i, in breadth-first order. Node i sits at the position of the root + its depth.
// That decode leaves the recurrent state as it was.
LLAMA_API bool llama_set_tree(struct llama_context * ctx, const int32_t * parent, int32_t n);

// After that decode: keep the nodes of path (from the root down, n_path >= 1) as if they alone had been decoded, and
// drop the other nodes.
LLAMA_API bool llama_tree_commit(struct llama_context * ctx, llama_seq_id seq_id, const int32_t * path, int32_t n_path);
LLAMA_API void llama_tree_cancel(struct llama_context * ctx);

//
// model/context data extraction
//

// returns true if the draft model carries a DSpark Markov head
LLAMA_API bool llama_model_has_dspark_markov_head(const struct llama_model * model);

// retrieves the whole token embedding matrix in F32 format (n_embd * n_vocab)
// returns total number of elements or 0 on error
// if out is nullptr, returns the number of tokens without writing to out
// caller must allocate enough memory for out before calling
LLAMA_API uint32_t llama_model_get_tok_embd(const struct llama_model * model, float * out);

//
// multi-layer hidden-state tap (EAGLE3 / dspark target-feature reuse)
//
// Register an ordered set of intermediate decoder layers to capture. After a
// decode, the per-layer outputs are concatenated per position into a row of
// width [n_capture_layers * n_embd], laid out [layer0 | layer1 | ...] in the
// same order as layer_ids. Pass n_layers == 0 to disable.
//
// This is the shared primitive both EAGLE3-proper and dspark consume: where the
// pre-norm path above exposes one final-layer hidden vector, this exposes an
// arbitrary set of intermediate layers in one concatenated row.
LLAMA_API void llama_set_capture_layers(struct llama_context * ctx, const int32_t * layer_ids, size_t n_layers);

LLAMA_API uint32_t llama_get_n_capture(struct llama_context * ctx);

// mirrors llama_get_embeddings_pre_norm / _ith
LLAMA_API float * llama_get_embeddings_capture(struct llama_context * ctx);
LLAMA_API float * llama_get_embeddings_capture_ith(struct llama_context * ctx, int32_t i);

//
// dspark drafter: target-tap context window staging
//
// The dspark speculative-decoding drafter (EAGLE-style, block-diffusion) attends
// to a small, growing window of the TARGET model's captured multi-layer tap
// features (see llama_set_capture_layers above) as well as its own draft-block
// tokens. The context window doesn't fit llama_batch.token/embd: it has a
// different width (n_embd_cap = n_capture_layers * n_embd, i.e. RAW pre-fc tap
// concatenation) and a different row count than the draft block, so it is
// staged out of band, consumed by the drafter's graph on its next decode() call.
//
// feat is [n_ctx_rows * n_embd_cap] row-major (row i = position pos[i]'s
// concatenated tap feature). pos may be null, in which case rows are assumed
// to be contiguous positions starting at 0 (only useful for one-shot testing;
// real multi-round callers should always pass explicit positions). Pass
// n_ctx_rows <= 0 or feat == nullptr to clear the staged context.
LLAMA_API void llama_set_dspark_ctx(struct llama_context * ctx,
                                    const float *          feat,
                                    int64_t                n_ctx_rows,
                                    int64_t                n_embd_cap,
                                    const int32_t *        pos);

//
// dspark drafter: model-level metadata + auxiliary-head weights
//
// The Phase 2 block-draft loop (common/speculative.cpp) needs a handful of
// dspark hparams that aren't reachable through the public llama.h surface:
//   - n_capture (target_layer_ids count): dspark ships no tokenizer of its own
//     (converter calls _set_vocab_none()), so the real vocab width and the
//     target-tap layer count both live outside the normal vocab/hparams path
//     that other archs expose generically. See src/models/dspark.cpp's
//     load_arch_tensors for the mirror-image loader-side fix.
//   - the Markov head's raw weights: the resample that applies them
//     (base_logits[step] + markov_w2(markov_w1(prev_token))) runs host-side,
//     strictly sequentially -- one step at a time, chaining the ACTUALLY
//     sampled token into the next step's lookup, never batched across the
//     block. At low rank this is cheap enough
//     as a plain host embedding-lookup + dot-product loop, so it doesn't need
//     a graph -- it just needs the weights as host floats.
struct llama_dspark_meta {
    int64_t n_embd          = 0;
    int64_t n_vocab         = 0;  // from token_embd.weight's own shape, not the (empty) vocab
    int64_t n_capture       = 0;  // target_layer_ids count
    int64_t n_embd_cap      = 0;  // n_capture * n_embd (raw pre-fc tap width)
    int32_t block_size      = 0;
    int32_t mask_token_id   = 0;
    int64_t markov_rank     = 0;      // 0 if the checkpoint has no markov head
    bool    graph_corrected = false;  // greedy predecessor chain already applied on device
};

// Returns false if `model` is not a loaded dspark model (block_size == 0).
LLAMA_API bool llama_model_dspark_get_meta(const struct llama_model * model, llama_dspark_meta * out);

// Only the "vanilla" markov head (a plain low-rank embedding + linear pair,
// VanillaMarkov in the DeepSpec reference) is supported here: it's the only
// variant present in shipped GGUFs today -- gated/rnn markov heads carry
// extra gate_proj/joint_proj tensors that dspark's GGUF converter and
// load_arch_tensors() don't currently map (see src/models/dspark.cpp).
//
// w1 and w2 are both returned as [n_vocab * n_rank] row-major (rank
// fastest-varying), matching their GGUF storage (ne = [n_rank, n_vocab]):
//   w1[token_id * n_rank + r] == markov_w1.weight[token_id][r]  (embedding row)
//   w2[token_id * n_rank + r] == markov_w2.weight[token_id][r]  (mul_mat weight row)
// Returns false (leaving w1/w2 untouched) if the model has no markov head.
LLAMA_API bool llama_model_dspark_get_markov(const struct llama_model * model,
                                             std::vector<float> &       w1,
                                             std::vector<float> &       w2);
// same as above, but only the rows of the given tokens, in order (n_tokens * n_embd elements)
// returns the number of elements written or 0 on error
LLAMA_API uint32_t llama_model_get_tok_embd_rows(const struct llama_model * model, const llama_token * tokens, uint32_t n_tokens, float * out);

// weights of the loaded model with this name, writing to them changes the model
// can be more than one, e.g. tied embeddings loaded in 2 buffers
// It will be removed as part of the quantization refactor (https://github.com/ggml-org/llama.cpp/issues/34801)
LLAMA_API std::vector<ggml_tensor *> llama_quant_get_tensors(const llama_model * model, const char * name);

// realtime models: number of tokens the output lags behind the audio input, used by mtmd; 0 if not applicable
LLAMA_API uint32_t llama_model_n_tokens_delay(const struct llama_model * model);

// each sequence is paired with an unconditional one at n_seq_max / 2 + seq_id, in a unified KV cache
LLAMA_API bool llama_model_classifier_free_guidance(const struct llama_model * model);

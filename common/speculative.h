#pragma once

#include "llama.h"
#include "common.h"

struct common_speculative;

// comma separated list the provided types
std::string common_speculative_type_name_str(const std::vector<enum common_speculative_type> & types);

// comma separated list of all types
const char * common_speculative_all_types_str();

// parse user provided types
std::vector<enum common_speculative_type> common_speculative_types_from_names(const std::vector<std::string> & names);

// infer the spec types from the GGUF metadata of a draft model; empty if unknown
std::vector<enum common_speculative_type> common_speculative_types_from_gguf(const std::string & path);

// convert string to type
enum common_speculative_type common_speculative_type_from_name(const std::string & name);

// convert type to string
std::string common_speculative_type_to_str(enum common_speculative_type type);

// return the max number of draft tokens based on the speculative parameters
int32_t common_speculative_n_max(const common_params_speculative * spec);

// return the max number of draft tokens from the initialized implementations
int32_t common_speculative_n_max(const common_speculative * spec);

// validate and resolve the unconditional synthetic acceptance rates
std::vector<double> common_speculative_synth_rates_resolve(const common_params_speculative * spec, int32_t n_max);

// return the conditional synthetic acceptance probabilities
const std::vector<double> & common_speculative_get_synth_probs(const common_speculative * spec);

common_params common_base_params_to_speculative(const common_params & params);

struct common_speculative_output_limits {
    int32_t total;
    int32_t per_seq;
};

// return the output limits needed for speculative decoding
common_speculative_output_limits common_speculative_get_output_limits(
        int32_t n_batch, int32_t n_parallel, int32_t n_draft);

// True if deferred catch-up rows plus one first-draft anchor per sequence fit in one llama_decode.
// Used by draft-mtp so a full-prefill stash (n_tokens == n_batch) does not add a 33rd row.
bool common_speculative_mtp_first_decode_fits(int32_t n_batch, int32_t catchup_rows, int32_t n_anchors);
// return true if the target and draft models have compatible vocabs
bool common_speculative_are_compatible(const llama_model * model_tgt, const llama_model * model_dft);

common_speculative * common_speculative_init(common_params_speculative & params, uint32_t n_seq);

void common_speculative_free(common_speculative * spec);

struct common_speculative_draft_params {
    // this flag is used to chain the drafts through all the available implementations
    // after the first successful draft from an implementation, we set it
    //   to false to prevent further drafts for that sequence
    // at the end of the draft() call, all drafting flags will be reset to false
    bool drafting = false;

    // overrides individual configurations (-1 disabled)
    // can be used to constraint the max draft based on the remaining context size
    int32_t n_max = -1;

    llama_pos   pos0;
    llama_token id_last;

    // TODO: remove in the future by keeping track of the prompt from the _begin() call and the consecutive accept calls
    const llama_tokens * prompt;

    // the generated draft from the last _draft() call
    llama_tokens * result;

    // candidate distribution per drafted token; set it to make draft-simple, draft-mtp and draft-dflash (DFlash2 only) sample
    std::vector<std::vector<llama_token_data>> * result_q = nullptr;

    // the target's temp and seed, read only when the drafter samples probabilistically
    float    temp = 1.0f;
    uint32_t seed = LLAMA_DEFAULT_SEED;
};

common_speculative_draft_params & common_speculative_get_draft_params(common_speculative * spec, llama_seq_id seq_id);

// optionally call once at the beginning of a new generation
void common_speculative_begin(common_speculative * spec, llama_seq_id seq_id, const llama_tokens & prompt);

// process the batch and update the internal state of the speculative context
bool common_speculative_process(common_speculative * spec, const common_batch & batch);

// LLAMA_MTP_PREFILL_LEAN=1: call right after launching the target decode of `batch`, before waiting for it
bool common_speculative_flush_lean(common_speculative * spec, const common_batch & batch);

// true if any implementation requires the target's multi-layer tap capture
// (see llama_set_capture_layers / llama_get_embeddings_capture_ith) -- used by
// dspark, which conditions on several intermediate target layers concatenated
// per position rather than a single pre/post-norm embedding.
bool common_speculative_need_embd_capture(common_speculative * spec);

// generate drafts for the sequences specified with `common_speculative_get_draft_params`
void common_speculative_draft(common_speculative * spec);

// informs the speculative context that n_accepted tokens were accepted by the target model
void common_speculative_accept(common_speculative * spec, llama_seq_id, uint16_t n_accepted);

// tree check (LLAMA_SPEC_TREE=<rows>, draft-dflash on a hybrid target): the last draft of seq_id is a tree of guesses.
// parent[0] = -1 is the last sampled token, parent[j] the node draft token j - 1 hangs under (breadth-first order).
// Returns false when the last draft is a plain chain.
bool common_speculative_tree_get(common_speculative * spec, llama_seq_id seq_id, std::vector<int32_t> & parent);
// feed the drafter the target's rows of the accepted path only (batch rows, in path order, at pos0, pos0 + 1, ...)
bool common_speculative_tree_process(common_speculative * spec, llama_seq_id seq_id, const std::vector<int32_t> & rows, llama_pos pos0);
// rows of a tree check (0 = off)
int32_t common_speculative_tree_rows();

// (optional) get/set internal state
bool common_speculative_get_state(common_speculative * spec, llama_seq_id seq_id, std::vector<uint8_t> & data);
void common_speculative_set_state(common_speculative * spec, llama_seq_id seq_id, const std::vector<uint8_t> & data);

// print statistics about the speculative decoding
void common_speculative_print_stats(const common_speculative * spec);

// types of the implementations that were actually initialized, in priority order
std::vector<enum common_speculative_type> common_speculative_get_types(const common_speculative * spec);

// TEST/DEBUG ONLY: directly stage target-tap context rows for the dspark
// implementation (if registered), bypassing the normal process()-driven
// capture path, which requires a real target context with
// llama_set_capture_layers engaged and logits requested on every row. Used by
// the Phase 2 synthetic-target harness (tests/test-dspark-loop.cpp) to drive
// the block-draft loop deterministically without a target model.
// `feat` is [n_rows * n_embd_cap] row-major, `pos` is [n_rows] absolute
// positions, both appended to the sequence's pending context buffer exactly
// as process() would have. Returns false if no dspark implementation is
// registered.
bool common_speculative_dspark_stage_ctx_test(common_speculative * spec,
                                              llama_seq_id         seq_id,
                                              const float *        feat,
                                              int64_t              n_rows,
                                              int64_t              n_embd_cap,
                                              const int32_t *      pos);

struct common_speculative_deleter {
    void operator()(common_speculative * s) { common_speculative_free(s); }
};

typedef std::unique_ptr<common_speculative, common_speculative_deleter> common_speculative_ptr;

struct common_speculative_init_result {
    common_speculative_init_result(common_params & params, llama_model * model_tgt, llama_context * ctx_tgt);
    ~common_speculative_init_result();

    llama_model   * model();
    llama_context * context();

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

using common_speculative_init_result_ptr = std::unique_ptr<common_speculative_init_result>;

common_speculative_init_result_ptr common_speculative_init_from_params(common_params & params, llama_model * model_tgt, llama_context * ctx_tgt);

#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "llama-vocab.h"

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

struct llama_model;
struct llama_model_params;
struct llama_hparams;
struct llama_ubatch;

struct llama_loop_lora_pair {
    ggml_tensor * a     = nullptr; // [in_dim, rank]
    ggml_tensor * b_eff = nullptr; // [rank, out_dim], pre-folded with alpha/rank and pass/rem gates
};

using llama_loop_lora_map = std::unordered_map<const ggml_tensor *, llama_loop_lora_pair>;

struct llama_loop_workspace_entry {
    ggml_tensor * norm_s_w = nullptr; // [n_embd] F32
    ggml_tensor * norm_a_w = nullptr; // [n_embd] F32
    ggml_tensor * entry_a  = nullptr; // [2*n_embd, entry_rank] F32
    ggml_tensor * entry_b  = nullptr; // [entry_rank, n_embd] F32
    ggml_tensor * gs_eff   = nullptr; // [n_embd] F32, tanh(g_state_eff)
    ggml_tensor * gm_eff   = nullptr; // [n_embd] F32
};

struct llama_loop_cross_pass_mixer {
    ggml_tensor * norm_w = nullptr; // [n_embd] F32
    ggml_tensor * mix_a  = nullptr; // [n_embd, mixer_rank] F32
    ggml_tensor * mix_b  = nullptr; // [mixer_rank, n_embd] F32
    ggml_tensor * g_eff  = nullptr; // [n_embd] F32
    ggml_tensor * dk_eff = nullptr; // [n_embd] F32
};

struct llama_loop_pass_data {
    llama_loop_workspace_entry              workspace;
    std::vector<llama_loop_cross_pass_mixer> mixers; // size = core_end - core_start
    llama_loop_lora_map                     loras;
};

// Per-context tracking for LoopCD-Hidden <think>...</think> token gating.
// Stores the latest token position where <think> and </think> were seen per sequence,
// automatically invalidating on prompt reset or KV/MTP rollback (pos <= recorded_pos).
struct llama_loop_cd_state {
    std::vector<int32_t> last_think_start_pos;
    std::vector<int32_t> last_think_end_pos;

    void reset(uint32_t n_seq_max);
    void compute_omega_mask(
        const llama_ubatch & ubatch,
        int32_t think_start_id,
        int32_t think_end_id,
        float   omega,
        bool    thinking_gate,
        float * out_mask);
};

struct llama_looped_adapter {
    std::string sidecar_path;

    uint32_t core_start            = 24;
    uint32_t core_end              = 40;
    uint32_t coda_lora_layers      = 12;
    uint32_t t_max                 = 4;
    uint32_t num_passes            = 3;
    float    lora_alpha            = 32.0f;
    bool     per_pass_conditioning = true;

    float    cd_omega       = 0.15f;
    int32_t  cd_ref         = 0;     // 0 = prev (m_{T-2}), 1 = first (m_0)
    bool     cd_thinking    = true;
    int32_t  think_start_id = -1;
    int32_t  think_end_id   = -1;

    ggml_tensor * eps_1e6 = nullptr; // [1] F32 = 1e-6f for rms_match

    std::vector<llama_loop_pass_data> passes; // size = max(0, num_passes - 1)
    llama_loop_lora_map               coda_loras;

    // Owned ggml contexts and device buffers (kept alive for lifetime of llama_model)
    std::vector<std::pair<ggml_context_ptr, std::vector<ggml_backend_buffer_ptr>>> ctxs_bufs;

    // Temporary CPU staging from sidecar GGUF between load_meta() and init_device_tensors()
    struct cpu_staging;
    std::unique_ptr<cpu_staging> staging;

    llama_looped_adapter();
    ~llama_looped_adapter();

    bool load_meta(
        const std::string & path,
        const llama_model_params & params,
        llama_hparams & hparams,
        const llama_vocab & vocab);

    bool init_device_tensors(
        const llama_model & model,
        bool no_alloc);
};

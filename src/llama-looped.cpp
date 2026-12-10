#include "llama-looped.h"

#include "gguf.h"
#include "llama-batch.h"
#include "llama-hparams.h"
#include "llama-impl.h"
#include "llama-model.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <stdexcept>

struct llama_looped_adapter::cpu_staging {
    ggml_context_ptr ctx;
    std::unordered_map<std::string, ggml_tensor *> tensors;
    std::vector<uint8_t> raw_data; // contiguous tensor payload read from GGUF
    size_t data_offset = 0;
    gguf_context_ptr gguf_ctx;
};

llama_looped_adapter::llama_looped_adapter() = default;
llama_looped_adapter::~llama_looped_adapter() = default;

static int32_t clamp_slot(int32_t idx, int32_t n_slots, int32_t max_slot) {
    int32_t cap = n_slots - 1;
    if (max_slot >= 0) {
        cap = std::min(cap, max_slot);
    }
    return std::max<int32_t>(0, std::min<int32_t>(idx, cap));
}

static const float * tensor_row_f32(
    const ggml_tensor * t,
    int32_t row,
    std::vector<float> & scratch) {
    GGML_ASSERT(t != nullptr);
    const int64_t n_cols = t->ne[0];
    if (t->type == GGML_TYPE_F32) {
        return (const float *) ((const uint8_t *) t->data + (size_t) row * t->nb[1]);
    }
    if (t->type == GGML_TYPE_F16) {
        scratch.resize((size_t) n_cols);
        const ggml_fp16_t * src = (const ggml_fp16_t *) ((const uint8_t *) t->data + (size_t) row * t->nb[1]);
        ggml_fp16_to_fp32_row(src, scratch.data(), n_cols);
        return scratch.data();
    }
    throw std::runtime_error(format("looped_qwen35: unsupported tensor type %s for '%s'",
        ggml_type_name(t->type), t->name));
}

static void tensor_to_f32(const ggml_tensor * t, std::vector<float> & out) {
    GGML_ASSERT(t != nullptr);
    const int64_t n_elem = ggml_nelements(t);
    out.resize((size_t) n_elem);
    if (t->type == GGML_TYPE_F32) {
        std::memcpy(out.data(), t->data, (size_t) n_elem * sizeof(float));
    } else if (t->type == GGML_TYPE_F16) {
        ggml_fp16_to_fp32_row((const ggml_fp16_t *) t->data, out.data(), n_elem);
    } else {
        throw std::runtime_error(format("looped_qwen35: unsupported tensor type %s for '%s'",
            ggml_type_name(t->type), t->name));
    }
}

static ggml_tensor * require_staging_tensor(
    const std::unordered_map<std::string, ggml_tensor *> & map,
    const std::string & name) {
    auto it = map.find(name);
    if (it == map.end()) {
        throw std::runtime_error(format("looped_qwen35: missing required tensor '%s' in sidecar", name.c_str()));
    }
    return it->second;
}

static ggml_tensor * find_staging_tensor(
    const std::unordered_map<std::string, ggml_tensor *> & map,
    const std::string & name) {
    auto it = map.find(name);
    return it == map.end() ? nullptr : it->second;
}

static int32_t find_vocab_special_token(const llama_vocab & vocab, const char * text) {
    const uint32_t n = vocab.n_tokens();
    for (uint32_t id = 0; id < n; ++id) {
        const auto & td = vocab.get_token_data(id);
        if (td.text == text) {
            return (int32_t) id;
        }
    }
    return -1;
}

void llama_loop_cd_state::reset(uint32_t n_seq_max) {
    last_think_start_pos.assign(n_seq_max, -1);
    last_think_end_pos.assign(n_seq_max, -1);
}

void llama_loop_cd_state::compute_omega_mask(
    const llama_ubatch & ubatch,
    int32_t think_start_id,
    int32_t think_end_id,
    float   omega,
    bool    thinking_gate,
    float * out_mask) {
    const int64_t n_tokens = ubatch.n_tokens;
    if (!thinking_gate || omega == 0.0f || think_start_id < 0 || think_end_id < 0 || ubatch.token == nullptr) {
        const float v = (omega != 0.0f && !thinking_gate) ? omega : 0.0f;
        for (int64_t i = 0; i < n_tokens; ++i) {
            out_mask[i] = v;
        }
        return;
    }

    for (int64_t i = 0; i < n_tokens; ++i) {
        const llama_seq_id sid = (ubatch.seq_id && ubatch.n_seq_id && ubatch.n_seq_id[i] > 0)
            ? ubatch.seq_id[i][0]
            : 0;
        if (sid < 0 || (size_t) sid >= last_think_start_pos.size()) {
            out_mask[i] = 0.0f;
            continue;
        }

        const int32_t pos = ubatch.pos ? (int32_t) ubatch.pos[i] : (int32_t) i;
        if (pos == 0) {
            last_think_start_pos[sid] = -1;
            last_think_end_pos[sid]   = -1;
        } else {
            // Invalidate stale markers if KV/MTP rolled back to an earlier position
            if (last_think_start_pos[sid] >= pos) {
                last_think_start_pos[sid] = -1;
            }
            if (last_think_end_pos[sid] >= pos) {
                last_think_end_pos[sid] = -1;
            }
        }

        const llama_token tok = ubatch.token[i];
        if (tok == think_start_id) {
            last_think_start_pos[sid] = pos;
        } else if (tok == think_end_id) {
            last_think_end_pos[sid] = pos;
        }

        // Matches compute_thinking_token_mask(..., include_end_token=False):
        // active from <think> (inclusive) up to </think> (exclusive).
        const bool active = last_think_start_pos[sid] >= 0 &&
                            last_think_start_pos[sid] > last_think_end_pos[sid];
        out_mask[i] = active ? omega : 0.0f;
    }
}

bool llama_looped_adapter::load_meta(
    const std::string & path,
    const llama_model_params & params,
    llama_hparams & hparams,
    const llama_vocab & vocab) {
    sidecar_path = path;
    staging = std::make_unique<cpu_staging>();

    ggml_context * ctx_raw = nullptr;
    gguf_init_params gparams = {
        /*.no_alloc =*/ false,
        /*.ctx      =*/ &ctx_raw,
    };
    staging->gguf_ctx.reset(gguf_init_from_file(path.c_str(), gparams));
    if (!staging->gguf_ctx) {
        throw std::runtime_error(format("looped_qwen35: failed to open sidecar GGUF '%s'", path.c_str()));
    }
    staging->ctx.reset(ctx_raw);

    const gguf_context * gctx = staging->gguf_ctx.get();
    auto get_str = [&](const char * k, const std::string & def = "") -> std::string {
        int id = gguf_find_key(gctx, k);
        return id < 0 ? def : std::string(gguf_get_val_str(gctx, id));
    };
    auto get_u32 = [&](const char * k, uint32_t def) -> uint32_t {
        int id = gguf_find_key(gctx, k);
        return id < 0 ? def : gguf_get_val_u32(gctx, id);
    };
    auto get_f32 = [&](const char * k, float def) -> float {
        int id = gguf_find_key(gctx, k);
        return id < 0 ? def : gguf_get_val_f32(gctx, id);
    };
    auto get_bool = [&](const char * k, bool def) -> bool {
        int id = gguf_find_key(gctx, k);
        return id < 0 ? def : gguf_get_val_bool(gctx, id);
    };

    const std::string gen_type = get_str("general.type");
    const std::string adp_type = get_str("adapter.type");
    if (gen_type != "adapter" || adp_type != "looped_qwen35") {
        throw std::runtime_error(format(
            "looped_qwen35: invalid sidecar GGUF '%s' (general.type='%s', adapter.type='%s')",
            path.c_str(), gen_type.c_str(), adp_type.c_str()));
    }

    core_start            = get_u32("looped_qwen.core_start", 24);
    core_end              = get_u32("looped_qwen.core_end", 40);
    coda_lora_layers      = get_u32("looped_qwen.coda_lora_layers", 12);
    lora_alpha            = get_f32("looped_qwen.lora_alpha", 32.0f);
    t_max                 = get_u32("looped_qwen.t_max", 4);
    per_pass_conditioning = get_bool("looped_qwen.per_pass_conditioning", true);

    if (core_start >= core_end || core_end > hparams.n_layer()) {
        throw std::runtime_error(format(
            "looped_qwen35: core range [%u, %u) invalid for base model n_layer=%u",
            core_start, core_end, hparams.n_layer()));
    }

    num_passes = params.loop_passes > 0 ? (uint32_t) params.loop_passes : 3u;
    if (num_passes > 8u) {
        throw std::runtime_error(format("looped_qwen35: loop_passes=%u exceeds max 8", num_passes));
    }

    if (std::isnan(params.loop_cd_omega)) {
        cd_omega = (num_passes >= 3) ? 0.15f : (num_passes == 2 ? 0.25f : 0.0f);
    } else {
        cd_omega = params.loop_cd_omega;
    }
    cd_ref = params.loop_cd_ref;
    if (params.loop_cd_ref < 0) {
        // auto: "first" at T=2, "prev" at T>=3 (matches V31_AND_LOOPCD_REVIEW)
        cd_ref = (num_passes == 2) ? 1 : 0;
    }
    cd_thinking = params.loop_cd_thinking != 0;

    think_start_id = params.loop_think_start_id >= 0
        ? params.loop_think_start_id
        : find_vocab_special_token(vocab, "<think>");
    think_end_id = params.loop_think_end_id >= 0
        ? params.loop_think_end_id
        : find_vocab_special_token(vocab, "</think>");

    if (cd_thinking && cd_omega != 0.0f && (think_start_id < 0 || think_end_id < 0)) {
        LLAMA_LOG_WARN("%s: <think>/<\\/think> tokens not found in vocab (start=%d, end=%d); LoopCD thinking gate disabled\n",
            __func__, think_start_id, think_end_id);
        cd_thinking = false;
    }

    // Index all tensors in the sidecar context
    for (ggml_tensor * cur = ggml_get_first_tensor(staging->ctx.get()); cur; cur = ggml_get_next_tensor(staging->ctx.get(), cur)) {
        staging->tensors.emplace(cur->name, cur);
    }

    // Extend virtual cache layers on hparams so llama_memory_hybrid allocates
    // independent KV + GatedDeltaNet state per extra pass (0 extra base weight VRAM)
    const uint32_t core_len = core_end - core_start;
    const uint32_t extra_layers = (num_passes > 1) ? (num_passes - 1) * core_len : 0u;
    if (hparams.n_layer_all + extra_layers > LLAMA_MAX_LAYERS) {
        throw std::runtime_error("looped_qwen35: virtual layer count exceeds LLAMA_MAX_LAYERS");
    }

    hparams.loop_core_start    = core_start;
    hparams.loop_core_end      = core_end;
    hparams.n_layer_loop_extra = extra_layers;

    for (uint32_t v = 0; v < extra_layers; ++v) {
        const uint32_t c_il   = hparams.n_layer_all + v;
        const uint32_t src_il = core_start + (v % core_len);
        hparams.is_recr_impl[c_il] = hparams.is_recr_impl[src_il];
        hparams.is_swa_impl[c_il]  = hparams.is_swa_impl[src_il];
        hparams.rope_pattern[c_il] = hparams.rope_pattern[src_il];
        hparams.n_head_arr[c_il]   = hparams.n_head_arr[src_il];
        hparams.n_head_kv_arr[c_il] = hparams.n_head_kv_arr[src_il];
        hparams.n_ff_arr[c_il]     = hparams.n_ff_arr[src_il];
    }

    LLAMA_LOG_INFO("%s: Looped Qwen3.8 sidecar '%s': T=%u, core=[%u,%u), extra_cache_layers=%u, cd_omega=%.3f (ref=%s, think_gate=%s, ids=%d/%d)\n",
        __func__, path.c_str(), num_passes, core_start, core_end, extra_layers,
        cd_omega, cd_ref == 1 ? "first" : "prev", cd_thinking ? "on" : "off",
        think_start_id, think_end_id);

    return true;
}

bool llama_looped_adapter::init_device_tensors(const llama_model & model, bool no_alloc) {
    if (num_passes <= 1 || !staging) {
        staging.reset();
        return true;
    }

    const uint32_t core_len = core_end - core_start;
    const uint32_t n_extra_passes = num_passes - 1;
    const int32_t max_slot = (t_max >= 2) ? (int32_t) (t_max - 2) : -1;

    // Group tensor creation by device buffer type (matching each layer's dev_layer)
    struct buft_group {
        ggml_context_ptr ctx;
        std::vector<std::pair<ggml_tensor *, std::vector<uint8_t>>> uploads;
    };
    struct buft_cmp {
        bool operator()(ggml_backend_buffer_type_t a, ggml_backend_buffer_type_t b) const {
            return strcmp(ggml_backend_buft_name(a), ggml_backend_buft_name(b)) < 0;
        }
    };
    std::map<ggml_backend_buffer_type_t, buft_group, buft_cmp> groups;

    const auto & st_map = staging->tensors;
    const size_t max_tensors = st_map.size() * n_extra_passes + 16;

    auto get_group = [&](ggml_backend_buffer_type_t buft) -> buft_group & {
        auto it = groups.find(buft);
        if (it == groups.end()) {
            ggml_init_params gip = {
                /*.mem_size   =*/ max_tensors * ggml_tensor_overhead(),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            ggml_context_ptr ctx { ggml_init(gip) };
            if (!ctx) {
                throw std::runtime_error("looped_qwen35: failed to allocate ggml context");
            }
            it = groups.emplace(buft, buft_group{ std::move(ctx), {} }).first;
        }
        return it->second;
    };

    auto resolve_layer_buft = [&](uint32_t il) -> ggml_backend_buffer_type_t {
        ggml_backend_dev_t dev = model.dev_layer((int) il);
        if (dev) {
            return ggml_backend_dev_buffer_type(dev);
        }
        return ggml_backend_cpu_buffer_type();
    };

    auto stage_tensor_f32 = [&](ggml_backend_buffer_type_t buft, const char * name, int64_t ne0, int64_t ne1, std::vector<float> && data) -> ggml_tensor * {
        auto & grp = get_group(buft);
        ggml_tensor * t = (ne1 > 0)
            ? ggml_new_tensor_2d(grp.ctx.get(), GGML_TYPE_F32, ne0, ne1)
            : ggml_new_tensor_1d(grp.ctx.get(), GGML_TYPE_F32, ne0);
        ggml_set_name(t, name);
        if (!no_alloc) {
            std::vector<uint8_t> bytes(data.size() * sizeof(float));
            std::memcpy(bytes.data(), data.data(), bytes.size());
            grp.uploads.emplace_back(t, std::move(bytes));
        }
        return t;
    };

    auto stage_tensor_typed = [&](ggml_backend_buffer_type_t buft, ggml_type dtype, const char * name, int64_t ne0, int64_t ne1, const std::vector<float> & data_f32) -> ggml_tensor * {
        auto & grp = get_group(buft);
        ggml_tensor * t = (ne1 > 0)
            ? ggml_new_tensor_2d(grp.ctx.get(), dtype, ne0, ne1)
            : ggml_new_tensor_1d(grp.ctx.get(), dtype, ne0);
        ggml_set_name(t, name);
        if (!no_alloc) {
            if (dtype == GGML_TYPE_F32) {
                std::vector<uint8_t> bytes(data_f32.size() * sizeof(float));
                std::memcpy(bytes.data(), data_f32.data(), bytes.size());
                grp.uploads.emplace_back(t, std::move(bytes));
            } else if (dtype == GGML_TYPE_F16) {
                std::vector<uint8_t> bytes(data_f32.size() * sizeof(ggml_fp16_t));
                ggml_fp32_to_fp16_row(data_f32.data(), (ggml_fp16_t *) bytes.data(), (int64_t) data_f32.size());
                grp.uploads.emplace_back(t, std::move(bytes));
            } else {
                throw std::runtime_error("looped_qwen35: unsupported target dtype");
            }
        }
        return t;
    };

    auto stage_lora_pair = [&](
        ggml_backend_buffer_type_t buft,
        const std::string & key_pfx,
        int32_t p_idx,
        int32_t rem_idx,
        bool use_per_pass,
        const char * debug_tag) -> llama_loop_lora_pair {
        ggml_tensor * ta = find_staging_tensor(st_map, key_pfx + ".lora_a");
        ggml_tensor * tb = find_staging_tensor(st_map, key_pfx + ".lora_b");
        if (!ta || !tb) {
            return {};
        }

        const int64_t rank    = ta->ne[1];
        const int64_t in_dim  = ta->ne[0];
        const int64_t out_dim = tb->ne[1];
        GGML_ASSERT(tb->ne[0] == rank);

        const float scale = (lora_alpha > 0.0f && rank > 0)
            ? (lora_alpha / (float) rank)
            : (rank > 0 ? 1.0f : 0.0f);

        std::vector<float> gate((size_t) rank, 1.0f);
        if (use_per_pass) {
            ggml_tensor * tp = find_staging_tensor(st_map, key_pfx + ".pass_delta");
            ggml_tensor * tr = find_staging_tensor(st_map, key_pfx + ".rem_delta");
            if (tp && tr) {
                const int32_t n_slots = (int32_t) tp->ne[1];
                const int32_t pi = clamp_slot(p_idx, n_slots, max_slot);
                const int32_t ri = clamp_slot(rem_idx, n_slots, max_slot);
                std::vector<float> s_p, s_r;
                const float * pd = tensor_row_f32(tp, pi, s_p);
                const float * rd = tensor_row_f32(tr, ri, s_r);
                for (int64_t r = 0; r < rank; ++r) {
                    gate[(size_t) r] += pd[r] + rd[r];
                }
            }
        }

        std::vector<float> a_f32, b_f32;
        tensor_to_f32(ta, a_f32);
        tensor_to_f32(tb, b_f32);

        for (int64_t o = 0; o < out_dim; ++o) {
            for (int64_t r = 0; r < rank; ++r) {
                b_f32[(size_t) (o * rank + r)] *= gate[(size_t) r] * scale;
            }
        }

        // Preserve GGUF storage dtype (F16 or F32) for LoRA matrices
        const ggml_type tgt_type = (ta->type == GGML_TYPE_F16 || tb->type == GGML_TYPE_F16)
            ? GGML_TYPE_F16
            : GGML_TYPE_F32;

        std::string name_a = std::string(debug_tag) + ".a";
        std::string name_b = std::string(debug_tag) + ".b";
        llama_loop_lora_pair res;
        res.a     = stage_tensor_typed(buft, tgt_type, name_a.c_str(), in_dim, rank, a_f32);
        res.b_eff = stage_tensor_typed(buft, tgt_type, name_b.c_str(), rank, out_dim, b_f32);
        return res;
    };

    const ggml_backend_buffer_type_t core_entry_buft = resolve_layer_buft(core_start);
    eps_1e6 = stage_tensor_f32(core_entry_buft, "looped.eps_1e6", 1, 0, { 1e-6f });

    passes.resize(n_extra_passes);
    for (uint32_t p = 1; p < num_passes; ++p) {
        const int32_t p_idx   = (int32_t) (p - 1);
        const int32_t rem_idx = (int32_t) (num_passes - 1 - p);
        auto & pd = passes[p - 1];

        // 1. PreFoldedWorkspaceEntry
        {
            ggml_tensor * t_ns = require_staging_tensor(st_map, "workspace_entry.norm_s.weight");
            ggml_tensor * t_na = require_staging_tensor(st_map, "workspace_entry.norm_a.weight");
            ggml_tensor * t_ea = require_staging_tensor(st_map, "workspace_entry.entry_a");
            ggml_tensor * t_eb = require_staging_tensor(st_map, "workspace_entry.entry_b");
            ggml_tensor * t_gs = require_staging_tensor(st_map, "workspace_entry.g_state_base");
            ggml_tensor * t_gm = require_staging_tensor(st_map, "workspace_entry.g_mix_base");

            std::vector<float> gs, gm, ns_w, na_w, ea, eb;
            tensor_to_f32(t_gs, gs);
            tensor_to_f32(t_gm, gm);
            tensor_to_f32(t_ns, ns_w);
            tensor_to_f32(t_na, na_w);
            tensor_to_f32(t_ea, ea);
            tensor_to_f32(t_eb, eb);

            if (per_pass_conditioning) {
                ggml_tensor * t_gsp = find_staging_tensor(st_map, "workspace_entry.g_state_pass");
                ggml_tensor * t_gsr = find_staging_tensor(st_map, "workspace_entry.g_state_rem");
                ggml_tensor * t_gmp = find_staging_tensor(st_map, "workspace_entry.g_mix_pass");
                ggml_tensor * t_gmr = find_staging_tensor(st_map, "workspace_entry.g_mix_rem");
                if (t_gsp && t_gsr && t_gmp && t_gmr) {
                    const int32_t n_slots = (int32_t) t_gsp->ne[1];
                    const int32_t pi = clamp_slot(p_idx, n_slots, max_slot);
                    const int32_t ri = clamp_slot(rem_idx, n_slots, max_slot);
                    std::vector<float> s0, s1;
                    const float * gsp = tensor_row_f32(t_gsp, pi, s0);
                    const float * gsr = tensor_row_f32(t_gsr, ri, s1);
                    for (size_t k = 0; k < gs.size(); ++k) {
                        gs[k] += gsp[k] + gsr[k];
                    }
                    const float * gmp = tensor_row_f32(t_gmp, pi, s0);
                    const float * gmr = tensor_row_f32(t_gmr, ri, s1);
                    for (size_t k = 0; k < gm.size(); ++k) {
                        gm[k] += gmp[k] + gmr[k];
                    }
                }
            }
            for (float & v : gs) {
                v = std::tanh(v);
            }

            char buf[96];
            snprintf(buf, sizeof(buf), "loop.p%u.we.norm_s", p);
            pd.workspace.norm_s_w = stage_tensor_f32(core_entry_buft, buf, t_ns->ne[0], 0, std::move(ns_w));
            snprintf(buf, sizeof(buf), "loop.p%u.we.norm_a", p);
            pd.workspace.norm_a_w = stage_tensor_f32(core_entry_buft, buf, t_na->ne[0], 0, std::move(na_w));
            snprintf(buf, sizeof(buf), "loop.p%u.we.entry_a", p);
            pd.workspace.entry_a  = stage_tensor_f32(core_entry_buft, buf, t_ea->ne[0], t_ea->ne[1], std::move(ea));
            snprintf(buf, sizeof(buf), "loop.p%u.we.entry_b", p);
            pd.workspace.entry_b  = stage_tensor_f32(core_entry_buft, buf, t_eb->ne[0], t_eb->ne[1], std::move(eb));
            snprintf(buf, sizeof(buf), "loop.p%u.we.gs_eff", p);
            pd.workspace.gs_eff   = stage_tensor_f32(core_entry_buft, buf, (int64_t) gs.size(), 0, std::move(gs));
            snprintf(buf, sizeof(buf), "loop.p%u.we.gm_eff", p);
            pd.workspace.gm_eff   = stage_tensor_f32(core_entry_buft, buf, (int64_t) gm.size(), 0, std::move(gm));
        }

        // 2. Per-layer CrossPassMixer + Pre-folded LoRAs
        pd.mixers.resize(core_len);
        for (uint32_t i = 0; i < core_len; ++i) {
            const uint32_t src_il = core_start + i;
            const auto buft = resolve_layer_buft(src_il);
            const auto & layer = model.layers[src_il];

            // Mixer
            {
                const std::string pfx = format("core_steps.%u.mixer.", i);
                ggml_tensor * t_nw = require_staging_tensor(st_map, pfx + "norm.weight");
                ggml_tensor * t_ma = require_staging_tensor(st_map, pfx + "mix_a");
                ggml_tensor * t_mb = require_staging_tensor(st_map, pfx + "mix_b");
                ggml_tensor * t_g  = require_staging_tensor(st_map, pfx + "gamma");
                ggml_tensor * t_dk = require_staging_tensor(st_map, pfx + "delta_kappa");

                std::vector<float> nw, ma, mb, g, dk;
                tensor_to_f32(t_nw, nw);
                tensor_to_f32(t_ma, ma);
                tensor_to_f32(t_mb, mb);
                tensor_to_f32(t_g,  g);
                tensor_to_f32(t_dk, dk);

                if (per_pass_conditioning) {
                    ggml_tensor * t_gp  = find_staging_tensor(st_map, pfx + "gamma_pass");
                    ggml_tensor * t_gr  = find_staging_tensor(st_map, pfx + "gamma_rem");
                    ggml_tensor * t_dkp = find_staging_tensor(st_map, pfx + "dkappa_pass");
                    ggml_tensor * t_dkr = find_staging_tensor(st_map, pfx + "dkappa_rem");
                    if (t_gp && t_gr && t_dkp && t_dkr) {
                        const int32_t n_slots = (int32_t) t_gp->ne[1];
                        const int32_t pi = clamp_slot(p_idx, n_slots, max_slot);
                        const int32_t ri = clamp_slot(rem_idx, n_slots, max_slot);
                        std::vector<float> s0, s1;
                        const float * gp = tensor_row_f32(t_gp, pi, s0);
                        const float * gr = tensor_row_f32(t_gr, ri, s1);
                        for (size_t k = 0; k < g.size(); ++k) {
                            g[k] += gp[k] + gr[k];
                        }
                        const float * dkp = tensor_row_f32(t_dkp, pi, s0);
                        const float * dkr = tensor_row_f32(t_dkr, ri, s1);
                        for (size_t k = 0; k < dk.size(); ++k) {
                            dk[k] += dkp[k] + dkr[k];
                        }
                    }
                }

                auto & mx = pd.mixers[i];
                char buf[96];
                snprintf(buf, sizeof(buf), "loop.p%u.l%u.mx.norm", p, i);
                mx.norm_w = stage_tensor_f32(buft, buf, t_nw->ne[0], 0, std::move(nw));
                snprintf(buf, sizeof(buf), "loop.p%u.l%u.mx.a", p, i);
                mx.mix_a  = stage_tensor_f32(buft, buf, t_ma->ne[0], t_ma->ne[1], std::move(ma));
                snprintf(buf, sizeof(buf), "loop.p%u.l%u.mx.b", p, i);
                mx.mix_b  = stage_tensor_f32(buft, buf, t_mb->ne[0], t_mb->ne[1], std::move(mb));
                snprintf(buf, sizeof(buf), "loop.p%u.l%u.mx.g", p, i);
                mx.g_eff  = stage_tensor_f32(buft, buf, (int64_t) g.size(), 0, std::move(g));
                snprintf(buf, sizeof(buf), "loop.p%u.l%u.mx.dk", p, i);
                mx.dk_eff = stage_tensor_f32(buft, buf, (int64_t) dk.size(), 0, std::move(dk));
            }

            // Core Layer LoRAs
            const std::string lpfx = format("core_steps.%u.layer.", i);
            auto add_core_lora = [&](const ggml_tensor * target_w, const char * subkey) {
                if (!target_w) {
                    return;
                }
                std::string tag = format("loop.p%u.l%u.%s", p, i, subkey);
                auto pair = stage_lora_pair(buft, lpfx + subkey, p_idx, rem_idx, per_pass_conditioning, tag.c_str());
                if (pair.a && pair.b_eff) {
                    pd.loras.emplace(target_w, pair);
                }
            };

            if (model.hparams.is_recr(src_il)) {
                add_core_lora(layer.wqkv,      "linear_attn.in_proj_qkv");
                add_core_lora(layer.ssm_beta,  "linear_attn.in_proj_b");
                add_core_lora(layer.ssm_alpha, "linear_attn.in_proj_a");
                add_core_lora(layer.ssm_out,   "linear_attn.out_proj");
            } else {
                add_core_lora(layer.wq, "self_attn.q_proj");
                add_core_lora(layer.wk, "self_attn.k_proj");
                add_core_lora(layer.wv, "self_attn.v_proj");
                add_core_lora(layer.wo, "self_attn.o_proj");
            }
            add_core_lora(layer.ffn_up,   "mlp.up_proj");
            add_core_lora(layer.ffn_down, "mlp.down_proj");
        }
    }

    // 3. Coda LoRAs (layers core_end .. core_end + coda_lora_layers - 1)
    const uint32_t n_coda = std::min(coda_lora_layers, model.hparams.n_layer() - core_end);
    for (uint32_t j = 0; j < n_coda; ++j) {
        const uint32_t src_il = core_end + j;
        const auto buft = resolve_layer_buft(src_il);
        const auto & layer = model.layers[src_il];
        const std::string cpfx = format("coda.%u.", j);

        auto add_coda_lora = [&](const ggml_tensor * target_w, const char * subkey) {
            if (!target_w) {
                return;
            }
            std::string tag = format("loop.coda%u.%s", j, subkey);
            auto pair = stage_lora_pair(buft, cpfx + subkey, 0, 0, false, tag.c_str());
            if (pair.a && pair.b_eff) {
                coda_loras.emplace(target_w, pair);
            }
        };

        if (model.hparams.is_recr(src_il)) {
            add_coda_lora(layer.wqkv,      "linear_attn.in_proj_qkv");
            add_coda_lora(layer.ssm_beta,  "linear_attn.in_proj_b");
            add_coda_lora(layer.ssm_alpha, "linear_attn.in_proj_a");
            add_coda_lora(layer.ssm_out,   "linear_attn.out_proj");
        } else {
            add_coda_lora(layer.wq, "self_attn.q_proj");
            add_coda_lora(layer.wk, "self_attn.k_proj");
            add_coda_lora(layer.wv, "self_attn.v_proj");
            add_coda_lora(layer.wo, "self_attn.o_proj");
        }
        add_coda_lora(layer.ffn_up,   "mlp.up_proj");
        add_coda_lora(layer.ffn_down, "mlp.down_proj");
    }

    // Allocate device buffers and upload staged tensors
    for (auto & [buft, grp] : groups) {
        std::vector<ggml_backend_buffer_ptr> bufs;
        if (no_alloc) {
            bufs.emplace_back(ggml_backend_buft_alloc_buffer(buft, 0));
        } else {
            ggml_backend_buffer_ptr buf { ggml_backend_alloc_ctx_tensors_from_buft(grp.ctx.get(), buft) };
            if (!buf) {
                throw std::runtime_error(format("looped_qwen35: failed to allocate %s buffer", ggml_backend_buft_name(buft)));
            }
            ggml_backend_buffer_set_usage(buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            for (const auto & [tensor, bytes] : grp.uploads) {
                ggml_backend_tensor_set(tensor, bytes.data(), 0, bytes.size());
            }
            LLAMA_LOG_INFO("%s: %12s looped sidecar buffer size = %8.2f MiB\n",
                __func__, ggml_backend_buffer_name(buf.get()),
                ggml_backend_buffer_get_size(buf.get()) / 1024.0 / 1024.0);
            bufs.emplace_back(std::move(buf));
        }
        ctxs_bufs.emplace_back(std::move(grp.ctx), std::move(bufs));
    }

    // Free CPU staging once uploaded (keep staging only if no_alloc for debugging? no, release it)
    staging.reset();
    return true;
}

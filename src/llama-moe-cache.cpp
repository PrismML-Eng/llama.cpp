#include "llama-moe-cache.h"

#include "ggml-cpp.h"
#include "llama-impl.h"
#include "llama-model.h"
#include "llama-moe-cache-slru.h"

#include <algorithm>
#include <atomic>
#include <cinttypes>
#include <cstdlib>
#include <stdexcept>
#include <thread>
#include <unordered_map>

#if defined(_WIN32)
#    ifndef WIN32_LEAN_AND_MEAN
#        define WIN32_LEAN_AND_MEAN
#    endif
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#else
#    include <sys/mman.h>
#    include <unistd.h>
#endif

// Drop the memory-mapped file pages of experts that were just copied to a cache slot from the process working set.
// The mapping is read-only and file backed, so the pages are simply read again on the next miss. Without this, every
// expert ever copied stays resident and on unified-memory devices the working set grows to the whole model.
static void moe_cache_release_pages(const void * ptr, size_t size) {
    if (ptr == nullptr || size == 0) {
        return;
    }
#if defined(_WIN32)
    static const size_t page = [] {
        SYSTEM_INFO si;
        GetSystemInfo(&si);
        return (size_t) si.dwPageSize;
    }();
#else
    static const size_t page = (size_t) sysconf(_SC_PAGESIZE);
#endif
    const uintptr_t begin = (uintptr_t) ptr & ~(uintptr_t) (page - 1);
    const uintptr_t end   = ((uintptr_t) ptr + size + page - 1) & ~(uintptr_t) (page - 1);
#if defined(_WIN32)
    // on pages that are not locked, VirtualUnlock removes them from the working set (it reports ERROR_NOT_LOCKED)
    VirtualUnlock((LPVOID) begin, (SIZE_T) (end - begin));
#else
    madvise((void *) begin, end - begin, MADV_DONTNEED);
#endif
}
// Ask the OS to read the memory-mapped file pages of the experts that are about to be copied to cache slots, all at
// once, so that the copies do not fault them in one page at a time.
struct moe_cache_range {
    const void * ptr;
    size_t       size;
};

static void moe_cache_prefetch_pages(const std::vector<moe_cache_range> & ranges) {
    if (ranges.empty()) {
        return;
    }
#if defined(_WIN32)
    std::vector<WIN32_MEMORY_RANGE_ENTRY> entries;
    entries.reserve(ranges.size());
    for (const auto & r : ranges) {
        entries.push_back({ (PVOID) r.ptr, (SIZE_T) r.size });
    }
    // PrefetchVirtualMemory is available from Windows 8; look it up so that the binary still loads without it
    using prefetch_fn = BOOL(WINAPI *)(HANDLE, ULONG_PTR, PWIN32_MEMORY_RANGE_ENTRY, ULONG);
    static const prefetch_fn prefetch =
        (prefetch_fn) (void *) GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "PrefetchVirtualMemory");
    if (prefetch != nullptr) {
        prefetch(GetCurrentProcess(), (ULONG_PTR) entries.size(), entries.data(), 0);
    }
#else
    static const size_t page = (size_t) sysconf(_SC_PAGESIZE);
    for (const auto & r : ranges) {
        const uintptr_t begin = (uintptr_t) r.ptr & ~(uintptr_t) (page - 1);
        const uintptr_t end   = ((uintptr_t) r.ptr + r.size + page - 1) & ~(uintptr_t) (page - 1);
        madvise((void *) begin, end - begin, MADV_WILLNEED);
    }
#endif
}

// Read the pages of the ranges from several threads, so that the page faults are served in parallel.
static void moe_cache_touch_pages(const std::vector<moe_cache_range> & ranges, int n_threads) {
    if (ranges.empty() || n_threads <= 0) {
        return;
    }
    const size_t        step = 4096;
    std::atomic<size_t> sink{ 0 };
    auto                work = [&](int ith) {
        size_t acc = 0;
        size_t k   = 0;
        for (const auto & r : ranges) {
            const auto * p = (const volatile uint8_t *) r.ptr;
            for (size_t o = 0; o < r.size; o += step, ++k) {
                if ((int) (k % n_threads) == ith) {
                    acc += p[o];
                }
            }
        }
        sink += acc;
    };
    std::vector<std::thread> threads;
    threads.reserve(n_threads - 1);
    for (int i = 1; i < n_threads; ++i) {
        threads.emplace_back(work, i);
    }
    work(0);
    for (auto & t : threads) {
        t.join();
    }
}

#include <vector>

namespace {

// gate, up, down or gate_up, down
static std::vector<ggml_tensor *> llama_moe_cache_layer_experts(const llama_layer & layer) {
    std::vector<ggml_tensor *> res;
    for (ggml_tensor * t : { layer.ffn_gate_up_exps, layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps }) {
        if (t != nullptr) {
            res.push_back(t);
        }
    }
    return res;
}

static bool llama_moe_cache_same_layout(const std::vector<ggml_tensor *> & a, const std::vector<ggml_tensor *> & b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i]->type != b[i]->type || !ggml_are_same_shape(a[i], b[i]) || a[i]->nb[2] != b[i]->nb[2]) {
            return false;
        }
    }
    return true;
}

static bool llama_moe_cache_is_host_weight(const ggml_tensor * t) {
    return t->buffer != nullptr &&
        ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        ggml_backend_buffer_is_host(t->buffer);
}

}

struct llama_moe_cache::impl {
    // a GPU with its own budget and banks, it caches the layers assigned to it
    struct device {
        ggml_backend_t backend;
        ggml_backend_buffer_type_t buft;
        size_t host_bytes = 0; // host experts of the layers it caches
        double split = 0.0;    // share of the budget

        // banks and their views
        ggml_context_ptr ctx;
        std::vector<ggml_backend_buffer_ptr> bufs; // one per bank, so each fits in one device buffer
        size_t buf_size = 0;
    };

    // layers of the same device with the same expert tensor layout share the banks and the LRU of a group
    struct group {
        int32_t id;                       // device
        std::vector<ggml_tensor *> ref;   // expert tensors of the first layer
        std::vector<int32_t> layers;
        std::vector<ggml_tensor *> banks; // device storage of all slots, one per expert tensor
        size_t host_bytes = 0;
        int32_t n_slots = 0;
        moe_cache_slru slru;
    };

    struct layer {
        int32_t ig = -1;                    // -1 if the layer is not cached
        ggml_tensor * slot_map = nullptr;   // I32 [1, n_expert] in host memory
        std::vector<ggml_tensor *> experts; // host expert tensors, in the order of the banks
    };

    struct binding {
        int32_t il;
        int32_t ip;           // index of the bank
        ggml_tensor * cached; // view of the bank used in place of the host experts
    };

    struct stats {
        size_t hits   = 0;
        size_t misses = 0;
        size_t bytes  = 0;
    };

    static constexpr int64_t max_batch = 32;

    int32_t n_expert_used;

    stats stats_small; // up to 8 tokens per ubatch
    stats stats_large;
    stats stats_copy;  // experts copied from the cache for large batches

    std::vector<device> devices;
    std::vector<group> groups;
    std::vector<layer> layers;
    std::unordered_map<const ggml_tensor *, binding> bindings; // host experts -> cached experts
    std::unordered_map<const ggml_tensor *, int32_t> layer_of; // slot map -> layer

    std::vector<int32_t> ids;
    std::vector<moe_cache_slru::fill> fills;
    // host ranges copied to slots by the previous lookup; released once the backend has finished reading them
    std::vector<std::pair<const void *, size_t>> pending_release;
    bool                                         release_pages = getenv("LLAMA_MOE_CACHE_KEEP_PAGES") == nullptr;
    // misses of one lookup are read from the file together; LLAMA_MOE_CACHE_NO_PREFETCH=1 turns this off
    std::vector<moe_cache_range>                 prefetch_ranges;
    bool                                         prefetch_pages = getenv("LLAMA_MOE_CACHE_NO_PREFETCH") == nullptr;
    // LLAMA_MOE_CACHE_TOUCH_THREADS=N also reads the missing pages from N threads before the copies (experimental)
    int touch_threads = getenv("LLAMA_MOE_CACHE_TOUCH_THREADS") ? atoi(getenv("LLAMA_MOE_CACHE_TOUCH_THREADS")) : 0;

    // slot maps in host memory
    ggml_context_ptr ctx_host;
    ggml_backend_buffer_ptr buf_host;
    size_t buf_host_size = 0;

    // views used by copy_experts
    ggml_context_ptr ctx_views;

    impl(const llama_model & model, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, int32_t slots_per_layer) :
            n_expert_used(model.hparams.n_expert_used_max()), layers(model.layers.size()) {
        for (size_t i = 0; i < backends.size(); ++i) {
            const auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backends[i]));
            if (dev_type == GGML_BACKEND_DEVICE_TYPE_GPU || dev_type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                auto & d = devices.emplace_back();
                d.backend = backends[i];
                d.buft    = bufts[i];
            }
        }
        if (devices.empty()) {
            throw std::runtime_error("MoE cache requires a GPU backend");
        }
        if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
            throw std::runtime_error("MoE cache does not support tensor parallelism");
        }
        if (model.hparams.n_expert == 0 || n_expert_used == 0) {
            throw std::runtime_error("MoE cache requires a MoE model");
        }

        // only cache layers that keep all of their experts in host memory, on the device the layer is assigned to
        for (size_t il = 0; il < model.layers.size(); ++il) {
            auto experts = llama_moe_cache_layer_experts(model.layers[il]);
            if (experts.empty() || !std::all_of(experts.begin(), experts.end(), llama_moe_cache_is_host_weight)) {
                continue;
            }
            const auto it_dev = std::find_if(devices.begin(), devices.end(), [&](const device & d) { return ggml_backend_get_device(d.backend) == model.dev_layer(il); });
            if (it_dev == devices.end()) {
                continue;
            }
            const int32_t id = (int32_t) (it_dev - devices.begin());
            auto it = std::find_if(groups.begin(), groups.end(), [&](const group & g) { return g.id == id && llama_moe_cache_same_layout(g.ref, experts); });
            if (it == groups.end()) {
                groups.emplace_back();
                it = groups.end() - 1;
                it->id  = id;
                it->ref = experts;
            }
            it->layers.push_back(il);
            for (const ggml_tensor * t : experts) {
                it->host_bytes         += ggml_nbytes(t);
                devices[id].host_bytes += ggml_nbytes(t);
            }
        }
        if (groups.empty()) {
            bool repacked = false;
            for (const auto & l : model.layers) {
                for (const ggml_tensor * t : llama_moe_cache_layer_experts(l)) {
                    repacked = repacked || (t->buffer != nullptr && !ggml_backend_buffer_is_host(t->buffer) &&
                        ggml_backend_buft_get_device(ggml_backend_buffer_get_type(t->buffer)) == ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU));
                }
            }
            LLAMA_LOG_WARN("%s: no layer has all of its experts in host memory, MoE cache is disabled%s\n", __func__,
                repacked ? " (the experts are repacked for the CPU, load the model without repacking: --no-repack)" : "");
            return;
        }

        // one extra slot at the end, CUDA MMQ can read past the last expert
        auto alloc_size = [&](const group & g, int32_t n_slots) {
            const size_t alignment = ggml_backend_buft_get_alignment(devices[g.id].buft);
            size_t res = 0;
            for (const ggml_tensor * t : g.ref) {
                res += GGML_PAD(t->nb[2]*(n_slots + 1), alignment);
            }
            return res;
        };

        // the budget is split among the devices with host experts like the layers, by the tensor split or by default by free memory
        const float * tensor_split = model.tensor_split();
        const bool split_by_free = tensor_split == nullptr ||
            std::all_of(tensor_split, tensor_split + model.n_devices(), [](float x) { return x == 0.0f; });
        double split_sum = 0.0;
        for (device & d : devices) {
            if (d.host_bytes == 0) {
                continue;
            }
            ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
            if (split_by_free) {
                size_t free;
                size_t total;
                ggml_backend_dev_memory(dev, &free, &total);
                d.split = (double) free;
            } else {
                const auto it = std::find_if(model.devices.begin(), model.devices.end(), [&](const llama_device & ld) { return ld.dev == dev; });
                GGML_ASSERT(it != model.devices.end());
                d.split = (double) tensor_split[it - model.devices.begin()];
            }
            split_sum += d.split;
        }
        if (split_sum == 0.0) {
            // the devices do not report their free memory
            for (device & d : devices) {
                d.split    = d.host_bytes > 0 ? 1.0 : 0.0;
                split_sum += d.split;
            }
        }

        // within a device the budget is split by the size of the experts, so each group caches the same fraction of its experts
        for (group & g : groups) {
            const device & d = devices[g.id];
            const int32_t n_expert  = g.ref[0]->ne[2];
            const size_t  budget    = (size_t) ((double) size*d.split/split_sum*g.host_bytes/d.host_bytes);
            const int32_t max_slots = g.layers.size()*n_expert;
            if (slots_per_layer > 0) {
                // sized by slots: the layers of the group share a pool of slots_per_layer slots per layer
                g.n_slots = std::min<int64_t>((int64_t) slots_per_layer*g.layers.size(), max_slots);
            } else {
                while (g.n_slots < max_slots && alloc_size(g, g.n_slots + 1) <= budget) {
                    g.n_slots++;
                }
            }
        }

        // the cache must fit in the free memory of the device, on integrated GPUs it shares the memory with the host
        for (size_t id = 0; id < devices.size(); ++id) {
            size_t need = 0;
            for (const group & g : groups) {
                if (g.id == (int32_t) id && g.n_slots > 0) {
                    need += alloc_size(g, g.n_slots);
                }
            }
            if (need == 0) {
                continue;
            }
            size_t free = 0;
            size_t total = 0;
            ggml_backend_dev_memory(ggml_backend_get_device(devices[id].backend), &free, &total);
            const size_t avail = (size_t) (0.9*free);
            if (free > 0 && need > avail) {
                const double scale = (double) avail/need;
                LLAMA_LOG_WARN("%s: %s: the MoE cache needs %.2f MiB but the device reports %.2f MiB free, reducing the slots to %.0f%%\n",
                    __func__, ggml_backend_buft_name(devices[id].buft), need/1024.0/1024.0, free/1024.0/1024.0, 100.0*scale);
                for (group & g : groups) {
                    if (g.id == (int32_t) id) {
                        g.n_slots = (int32_t) (g.n_slots*scale);
                    }
                }
            }
        }

        // a bank is one tensor, so it must fit in one buffer of the device: groups whose banks would be larger than the
        // maximum buffer size are split into groups of fewer layers, each with its own banks and slot pool
        {
            std::vector<group> split_groups;
            for (group & g : groups) {
                size_t max_nb2 = 0;
                for (const ggml_tensor * t : g.ref) {
                    max_nb2 = std::max(max_nb2, (size_t) t->nb[2]);
                }
                size_t max_size = ggml_backend_buft_get_max_size(devices[g.id].buft);
                if (const char * env = getenv("LLAMA_MOE_CACHE_MAX_BANK_MIB")) {
                    // for testing the split on devices with large buffers
                    max_size = std::min(max_size, (size_t) atoll(env)*1024*1024);
                }
                const int64_t max_bank  = std::max<int64_t>(1, (int64_t) (max_size/max_nb2) - 1); // one padding slot
                const int64_t n_layer_g = g.layers.size();
                if (g.n_slots <= max_bank) {
                    split_groups.push_back(std::move(g));
                    continue;
                }
                const double  per_layer = (double) g.n_slots/n_layer_g;
                int64_t       chunk     = std::max<int64_t>(1, (int64_t) (max_bank/per_layer));
                if (per_layer > max_bank) {
                    LLAMA_LOG_WARN("%s: %.1f slots per layer do not fit in a buffer of %.2f MiB, using %" PRId64 " slots per layer\n",
                        __func__, per_layer, max_size/1024.0/1024.0, max_bank);
                }
                for (int64_t i0 = 0; i0 < n_layer_g; i0 += chunk) {
                    group sg;
                    sg.id  = g.id;
                    sg.ref = g.ref;
                    for (int64_t i = i0; i < std::min(n_layer_g, i0 + chunk); ++i) {
                        sg.layers.push_back(g.layers[i]);
                        for (const ggml_tensor * t : llama_moe_cache_layer_experts(model.layers[g.layers[i]])) {
                            sg.host_bytes += ggml_nbytes(t);
                        }
                    }
                    sg.n_slots = (int32_t) std::min<int64_t>(max_bank, (int64_t) (per_layer*sg.layers.size()));
                    split_groups.push_back(std::move(sg));
                }
            }
            groups = std::move(split_groups);
        }

        std::vector<size_t> n_tensors(devices.size(), 0);
        size_t n_tensors_host = 0;
        for (group & g : groups) {
            const int32_t n_expert = g.ref[0]->ne[2];
            if (g.n_slots < n_expert_used) {
                LLAMA_LOG_WARN("%s: MoE cache budget is too small for %zu layers, they are not cached\n", __func__, g.layers.size());
                g.n_slots = 0;
                continue;
            }
            g.slru.init(model.layers.size(), n_expert, g.n_slots);
            n_tensors[g.id] += g.ref.size()*(1 + g.layers.size());
            n_tensors_host  += g.layers.size();
        }
        if (n_tensors_host == 0) {
            throw std::runtime_error("MoE cache is too small to hold the experts of one token");
        }

        auto init_ctx = [](size_t n_tensors) {
            ggml_init_params params = {
                /*.mem_size   =*/ n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            ggml_context_ptr res(ggml_init(params));
            if (!res) {
                throw std::runtime_error("failed to create the MoE cache context");
            }
            return res;
        };
        for (size_t id = 0; id < devices.size(); ++id) {
            if (n_tensors[id] > 0) {
                devices[id].ctx = init_ctx(n_tensors[id]);
            }
        }
        ctx_host  = init_ctx(n_tensors_host);
        ctx_views = init_ctx(2);

        ggml_backend_buffer_type_t buft_host = ggml_backend_cpu_buffer_type();
        const size_t alignment_host = ggml_backend_buft_get_alignment(buft_host);

        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (g.n_slots == 0) {
                continue;
            }
            ggml_context * ctx = devices[g.id].ctx.get();
            for (const ggml_tensor * t : g.ref) {
                ggml_tensor * bank = ggml_new_tensor_3d(ctx, t->type, t->ne[0], t->ne[1], g.n_slots + 1);
                GGML_ASSERT(bank->nb[2] == t->nb[2]);
                ggml_format_name(bank, "moe_cache.%zu.%s", ig, t->name);
                g.banks.push_back(bank);
            }
            for (int32_t il : g.layers) {
                layer & l = layers[il];
                l.ig      = (int32_t) ig;
                l.experts = llama_moe_cache_layer_experts(model.layers[il]);
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    ggml_tensor * bank   = g.banks[ip];
                    ggml_tensor * cached = ggml_view_3d(ctx, bank, bank->ne[0], bank->ne[1], g.n_slots, bank->nb[1], bank->nb[2], 0);
                    ggml_format_name(cached, "moe_cache.%s", l.experts[ip]->name);
                    bindings[l.experts[ip]] = { il, (int32_t) ip, cached };
                }
                l.slot_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                ggml_format_name(l.slot_map, "moe_cache.slot_map-%d", il);
                layer_of[l.slot_map] = il;
                buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map), alignment_host);
            }
            devices[g.id].buf_size += alloc_size(g, g.n_slots);
        }

        if (model.hparams.no_alloc) {
            // only used to measure the memory use, see llama_context::memory_breakdown
            for (device & d : devices) {
                if (!d.ctx) {
                    continue;
                }
                d.bufs.emplace_back(ggml_backend_buft_alloc_buffer(d.buft, 0));
                for (ggml_tensor * t = ggml_get_first_tensor(d.ctx.get()); t != nullptr; t = ggml_get_next_tensor(d.ctx.get(), t)) {
                    t->buffer = d.bufs.back().get();
                }
            }
            buf_host.reset(ggml_backend_buft_alloc_buffer(buft_host, 0));
            for (ggml_tensor * t = ggml_get_first_tensor(ctx_host.get()); t != nullptr; t = ggml_get_next_tensor(ctx_host.get(), t)) {
                t->buffer = buf_host.get();
            }
        } else {
            // one buffer per bank: a bank is at most the maximum buffer size of the device (see the group split above)
            for (size_t ig = 0; ig < groups.size(); ++ig) {
                const group & g = groups[ig];
                device & d = devices[g.id];
                for (ggml_tensor * bank : g.banks) {
                    const size_t bank_size = ggml_backend_buft_get_alloc_size(d.buft, bank);
                    LLAMA_LOG_INFO("%s: %10s MoE cache: allocating %8.2f MiB for %s\n", __func__,
                        ggml_backend_buft_name(d.buft), bank_size/1024.0/1024.0, bank->name);
                    ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(d.buft, bank_size);
                    if (buf == nullptr) {
                        throw std::runtime_error(format("failed to allocate %.2f MiB for the MoE cache bank %s", bank_size/1024.0/1024.0, bank->name));
                    }
                    d.bufs.emplace_back(buf);
                    if (ggml_backend_tensor_alloc(buf, bank, ggml_backend_buffer_get_base(buf)) != GGML_STATUS_SUCCESS) {
                        throw std::runtime_error("failed to allocate the MoE cache buffers");
                    }
                    ggml_backend_buffer_clear(buf, 0);
                }
            }
            for (device & d : devices) {
                if (!d.ctx) {
                    continue;
                }
                d.buf_size = 0;
                for (const auto & buf : d.bufs) {
                    d.buf_size += ggml_backend_buffer_get_size(buf.get());
                }
                // the views of the banks used by the layers
                for (ggml_tensor * t = ggml_get_first_tensor(d.ctx.get()); t != nullptr; t = ggml_get_next_tensor(d.ctx.get(), t)) {
                    if (t->view_src != nullptr && t->buffer == nullptr) {
                        ggml_backend_view_init(t);
                    }
                }
            }
            buf_host.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_host.get(), buft_host));
            if (!buf_host) {
                throw std::runtime_error("failed to allocate the MoE cache buffers");
            }
            ggml_backend_buffer_clear(buf_host.get(), 0xff); // all slots are -1
            buf_host_size = ggml_backend_buffer_get_size(buf_host.get());

            for (group & g : groups) {
                for (int32_t il : g.layers) {
                    if (layers[il].slot_map != nullptr) {
                        g.slru.slot_map[il] = (int32_t *) layers[il].slot_map->data;
                    }
                }
            }
        }

        // as weights, the ops that read the banks run on the device and the slot maps are copied with the copy callback
        for (device & d : devices) {
            for (const auto & buf : d.bufs) {
                ggml_backend_buffer_set_usage(buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            }
        }
        ggml_backend_buffer_set_usage(buf_host.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        for (size_t id = 0; id < devices.size(); ++id) {
            const device & d = devices[id];
            if (d.host_bytes == 0) {
                continue;
            }
            LLAMA_LOG_INFO("%s: %10s MoE cache size = %8.2f MiB for %.2f MiB of host experts\n", __func__,
                ggml_backend_buft_name(d.buft), d.buf_size/1024.0/1024.0, d.host_bytes/1024.0/1024.0);
            for (const group & g : groups) {
                if (g.id == (int32_t) id && g.n_slots > 0) {
                    LLAMA_LOG_INFO("%s: %2zu layers, %s: %5d slots (%.1f per layer, %.1f%%), banks:", __func__,
                        g.layers.size(), ggml_type_name(g.ref.back()->type), g.n_slots, (double) g.n_slots/g.layers.size(),
                        100.0*g.n_slots/(g.layers.size()*g.ref[0]->ne[2]));
                    for (const ggml_tensor * bank : g.banks) {
                        LLAMA_LOG_CONT(" %.2f", ggml_nbytes(bank)/1024.0/1024.0);
                    }
                    LLAMA_LOG_CONT(" MiB\n");
                }
            }
            size_t n_banks = 0;
            for (const group & g : groups) {
                n_banks += g.id == (int32_t) id ? g.banks.size() : 0;
            }
            LLAMA_LOG_INFO("%s: %10s MoE cache: %zu bank buffer(s), device maximum buffer size %.2f MiB, total %.2f MiB\n", __func__,
                ggml_backend_buft_name(d.buft), n_banks, ggml_backend_buft_get_max_size(d.buft)/1024.0/1024.0, d.buf_size/1024.0/1024.0);
        }
    }

    ggml_backend_t backend(int32_t il) const {
        return devices[groups[layers[il].ig].id].backend;
    }

    ~impl() {
        log_stats();
    }

    ggml_tensor * get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0) {
            return nullptr;
        }
        const layer & l = layers[il];

        // large batches use most experts of a layer, so they gain little from the cache and would evict the experts used in generation
        if (n_tokens == 0 || n_tokens > max_batch || std::min(n_tokens*n_expert_used, l.slot_map->ne[1]) > groups[l.ig].n_slots) {
            return nullptr;
        }
        return l.slot_map;
    }

    ggml_tensor * get_experts(const ggml_tensor * w) const {
        const auto it = bindings.find(w);
        return it != bindings.end() ? it->second.cached : nullptr;
    }

    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
        const auto it = bindings.find(w);
        if (it == bindings.end()) {
            return 0;
        }
        const binding & b = it->second;
        const group & g = groups[layers[b.il].ig];
        if (backend != devices[g.id].backend) {
            return 0;
        }

        // large batches only read the cache, so the experts used in generation stay in it
        const int32_t * slots = g.slru.slot_map[b.il];
        if (slots == nullptr || slots[e] < 0) {
            return 0;
        }
        int64_t n = 1;
        while (e + n <= last && slots[e + n] == slots[e] + n) {
            n++;
        }

        ggml_tensor * bank = g.banks[b.ip];
        ggml_reset(ctx_views.get());
        ggml_tensor * src_view = ggml_view_3d(ctx_views.get(), bank, bank->ne[0], bank->ne[1], n, bank->nb[1], bank->nb[2], slots[e]*bank->nb[2]);
        ggml_tensor * dst_view = ggml_view_3d(ctx_views.get(), dst,  dst->ne[0],  dst->ne[1],  n, dst->nb[1],  dst->nb[2],  e*dst->nb[2]);
        ggml_backend_view_init(src_view);
        ggml_backend_view_init(dst_view);
        ggml_backend_tensor_copy_async(backend, backend, src_view, dst_view);

        stats_copy.hits  += n;
        stats_copy.bytes += ggml_nbytes(src_view);

        return n;
    }

    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
        const auto it = layer_of.find(src);
        if (it == layer_of.end()) {
            return false;
        }
        const int32_t il = it->second;
        const layer & l = layers[il];
        group & g = groups[l.ig];

        GGML_ASSERT(backend == devices[g.id].backend);

        // the get_rows that looks up the slots of the selected experts
        const int n_nodes = ggml_graph_n_nodes(graph);
        const ggml_tensor * lookup = nullptr;
        for (int i = 0; i < n_nodes && lookup == nullptr; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_GET_ROWS && node->src[0] == dst) {
                lookup = node;
            }
        }
        GGML_ASSERT(lookup != nullptr);

        // the selected experts must be computed in an earlier split
        // the scheduler starts a new split at the lookup because it reads a host weight, but only if the split already has inputs
        const ggml_tensor * sel = lookup->src[1];
        for (int i = 0; i < n_nodes; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node == sel || node == sel->view_src) {
                GGML_ABORT("the experts of layer %d are selected in the same split as their MoE cache lookup", il);
            }
        }
        GGML_ASSERT(ggml_is_contiguous(sel));

        ids.resize(ggml_nelements(sel));
        ggml_backend_tensor_get_async(backend, sel, ids.data(), 0, ggml_nbytes(sel));
        ggml_backend_synchronize(backend);

        // the synchronize above also finished the uploads of the previous lookup on this backend
        for (const auto & r : pending_release) {
            moe_cache_release_pages(r.first, r.second);
        }
        pending_release.clear();

        size_t n_hit = 0;
        if (!g.slru.plan(il, ids.data(), ids.size(), fills, n_hit)) {
            GGML_ABORT("the MoE cache is too small for the experts selected in layer %d", il);
        }

        // start reading all missing experts from the file before the first copy waits for one of them
        if (prefetch_pages) {
            prefetch_ranges.clear();
            for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                const ggml_tensor * w = l.experts[ip];
                if (w->buffer == nullptr || !ggml_backend_buffer_is_host(w->buffer)) {
                    continue;
                }
                const size_t expert_size = w->nb[2];
                for (const auto & f : fills) {
                    prefetch_ranges.push_back({ (const uint8_t *) w->data + f.expert * expert_size, expert_size });
                }
            }
            moe_cache_prefetch_pages(prefetch_ranges);
            moe_cache_touch_pages(prefetch_ranges, touch_threads);
        }

        // upload the missing experts, consecutive experts going to consecutive slots are uploaded together
        size_t bytes = 0;
        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
            const ggml_tensor * w    = l.experts[ip];
            ggml_tensor       * bank = g.banks[ip];
            const size_t expert_size = w->nb[2];
            for (size_t i = 0; i < fills.size();) {
                size_t n = 1;
                while (i + n < fills.size() && fills[i + n].expert == fills[i].expert + (int32_t) n && fills[i + n].slot == fills[i].slot + (int32_t) n) {
                    n++;
                }
                ggml_backend_tensor_set_async(backend, bank, (const uint8_t *) w->data + fills[i].expert*expert_size, fills[i].slot*expert_size, n*expert_size);
                if (release_pages && w->buffer && ggml_backend_buffer_is_host(w->buffer)) {
                    pending_release.emplace_back((const uint8_t *) w->data + fills[i].expert * expert_size,
                                                 n * expert_size);
                }
                bytes += n*expert_size;
                i += n;
            }
        }

        stats & st = ids.size() <= (size_t) 8*n_expert_used ? stats_small : stats_large;
        st.hits   += n_hit;
        st.misses += fills.size();
        st.bytes  += bytes;

        // the next copy synchronizes the backend before it changes the slot map again
        ggml_backend_tensor_set_async(backend, dst, src->data, 0, ggml_nbytes(src));

        return true;
    }

    void log_stats() const {
        auto log = [](const char * name, const stats & st) {
            const size_t n = st.hits + st.misses;
            if (n == 0) {
                return;
            }
            LLAMA_LOG_INFO("llama_moe_cache: %s: hits = %zu, misses = %zu, hit rate = %.2f%%, uploaded = %.2f MiB\n",
                name, st.hits, st.misses, 100.0*st.hits/n, st.bytes/1024.0/1024.0);
        };
        log("ubatch <= 8", stats_small);
        log("ubatch  > 8", stats_large);
        if (stats_copy.hits > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: large batches: %zu experts copied from the cache, %.2f MiB\n", stats_copy.hits, stats_copy.bytes/1024.0/1024.0);
        }
    }
};

llama_moe_cache::llama_moe_cache(const llama_model & model, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, int32_t slots_per_layer) :
    pimpl(new impl(model, backends, bufts, size, slots_per_layer)) {
}

llama_moe_cache::~llama_moe_cache() = default;

ggml_backend_t llama_moe_cache::backend(int32_t il) const {
    return pimpl->backend(il);
}

ggml_tensor * llama_moe_cache::get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used) const {
    return pimpl->get_slot_map(il, n_tokens, n_expert_used);
}

ggml_tensor * llama_moe_cache::get_experts(const ggml_tensor * w) const {
    return pimpl->get_experts(w);
}

bool llama_moe_cache::copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
    return pimpl->copy(backend, src, dst, graph);
}

int64_t llama_moe_cache::copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
    return pimpl->copy_experts(backend, w, dst, e, last);
}

std::map<ggml_backend_buffer_type_t, size_t> llama_moe_cache::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> res;
    for (const auto & d : pimpl->devices) {
        if (!d.bufs.empty()) {
            res[ggml_backend_buffer_get_type(d.bufs.front().get())] += d.buf_size;
        }
    }
    if (pimpl->buf_host) {
        res[ggml_backend_buffer_get_type(pimpl->buf_host.get())] += pimpl->buf_host_size;
    }
    return res;
}

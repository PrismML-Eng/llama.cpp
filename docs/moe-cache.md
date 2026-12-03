# MoE expert cache

The MoE expert cache runs mixture-of-experts models whose routed experts do not fit in GPU memory. The experts stay in
host memory (usually the memory map of the GGUF file), and the GPU keeps a fixed pool of expert slots. Each token
only uploads the experts that it selects and that are not in the pool yet. The rest of the model runs on the GPU as
usual. This is for devices with limited GPU memory, including integrated GPUs that share memory with the CPU.

The cache is model-agnostic: it works for any model that computes its experts with `MUL_MAT_ID` through
`build_moe_ffn` (separate gate/up/down experts or merged gate_up experts). It does not use backend-specific kernels,
so it works on every GPU backend that supports `GET_ROWS` on I32 data (CUDA, Metal, Vulkan, SYCL and others).

## Usage

Keep the experts in host memory with `--cpu-moe` (or `--n-cpu-moe N`, or `-ot exps=CPU`), offload the rest with
`-ngl 99`, and set the cache size in slots or in MiB:

```sh
llama-completion -m model.gguf -ngl 99 --cpu-moe --moe-cache-slots 192 -p "..."
llama-bench      -m model.gguf -ngl 99 -ncmoe 99 -mcs 0,128,192 -p 512 -n 128
```

| flag | llama-bench | env | meaning |
| --- | --- | --- | --- |
| `--moe-cache-slots N` | `-mcs N` | `LLAMA_ARG_MOE_CACHE_SLOTS` | N expert slots per cached layer. Overrides `--moe-cache-mib`. |
| `--moe-cache-mib N` | `-mcm N` | `LLAMA_ARG_MOE_CACHE_MIB` | cache size in MiB, split among the GPUs like the layers |

One slot holds one expert of a layer: its gate, up and down matrices (or gate_up and down). At load time the log
shows the size of the pool, for example `MoE cache size = 9000.00 MiB for 60000.00 MiB of host experts` and
`40 layers, q4_0: 7680 slots (192.0 per layer, 75.0%)`. When the context is freed, the log shows the hit rate and the
number of bytes uploaded.

## Memory

The backing store of the experts is the memory map of the GGUF file: read-only file pages that the OS can evict.
The experts are never copied into allocated memory, so the memory used by the process is about the GPU weights +
the slots (`n_slots * expert size`) + the KV cache and compute buffers, not the file size. For this, when the cache
is enabled, the common tools and llama-bench:

- load the model with `--load-mode mmap` if the load mode is `auto`. Some backends (for example Vulkan on integrated
  GPUs) turn mmap off by default, and then every weight, including the host experts, is read into allocated memory.
- keep the experts in the plain CPU buffer type (as `--no-repack --no-host`): repacked experts cannot be copied to
  the device as they are, and a pinned host buffer would hold a full copy of the experts.

File pages read for a cache miss stay in the process working set until the OS trims them, and on some systems (for
example Windows with an integrated GPU) they are not counted as available memory. After the copies of a lookup are
complete, the cache releases those pages (`madvise(MADV_DONTNEED)` on POSIX, `VirtualUnlock` on Windows), so the
working set does not grow toward the size of the file. Set `LLAMA_MOE_CACHE_KEEP_PAGES=1` to keep them.

Before the copies of a lookup, the cache asks the OS to read all of its missing experts at once
(`PrefetchVirtualMemory` on Windows, `madvise(MADV_WILLNEED)` on POSIX), so the copies do not fault the pages in one
at a time. On a 64 GB integrated GPU running a model larger than memory, this doubled the decode speed (cache misses
are read from the file, so their read rate sets the speed). Set `LLAMA_MOE_CACHE_NO_PREFETCH=1` to turn it off.
`LLAMA_MOE_CACHE_TOUCH_THREADS=N` (off by default) also reads the pages of the missing experts from N threads before
the copies; on the same machine, 8 threads gave another 9% (3.41 to 3.71 tokens/s).

Peak memory footprint of `llama-completion -n 64` with a 32-expert model (734 MiB file, 651 MiB of experts, Metal):

| configuration | peak footprint |
| --- | ---: |
| all weights on the GPU (mmap) | 235 MiB |
| experts in host memory, `--load-mode none` (experts read into allocated memory) | 1052 MiB |
| cache, 8 slots per layer | 417 MiB |
| cache, 16 slots per layer | 579 MiB |
| cache, 32 slots per layer (every expert) | 902 MiB |
| cache, 16 slots per layer, `--load-mode none` | 1395 MiB |

On Metal the GPU weights are also used from the memory map, so the base is small; on backends that copy the GPU
weights to device memory, add their size.

## Design

- Layers whose experts are all in host memory are grouped by device and expert layout (type, shape). Each group has
  one device bank per expert tensor with `n_slots` slots. The layers of a group share the slots, so
  `--moe-cache-slots N` gives a pool of `N * n_layers` slots that the layers use as needed.
- A bank is one tensor, so it must fit in one device buffer. Groups whose banks would be larger than the maximum
  buffer size of the device (`ggml_backend_buft_get_max_size`, for example 4 GiB on some Vulkan drivers) are split
  into groups of fewer layers, each with its own banks and slots. Each bank gets its own buffer, and the log shows
  every allocation and the total. The size of the cache is also capped at 90% of the free memory that the device
  reports, so that on integrated GPUs it cannot take the memory the host needs.
- Each cached layer has a slot map in host memory, an I32 tensor `[n_expert]` with the slot of each expert or -1.
  The graph looks up the slots of the selected experts with `GET_ROWS(slot_map, selected_experts)` on the GPU and runs
  the unchanged `MUL_MAT_ID` kernels on the bank with the slot ids instead of the expert ids.
- The slot map is a host weight, so the scheduler copies it to the GPU at the start of a split. The copy callback
  reads the selected experts from the GPU, plans the slots, uploads the missing experts from host memory into their
  slots (consecutive experts in consecutive slots are uploaded together), and then uploads the slot map.
- Replacement is a segmented LRU (`src/llama-moe-cache-slru.h`): new experts enter a probation segment, experts hit
  again move to a protected segment of at most half of the slots, and victims are taken from probation first. An
  expert selected by the current ubatch is never evicted.
- Prefill and other large ubatches: the cache is used only for ubatches of at most 32 tokens whose experts can fit
  (`min(n_tokens * n_expert_used, n_expert) <= n_slots`). Larger ubatches use the existing path for host experts: the
  GPU computes the layer and the scheduler copies only the experts that the ubatch selects, taking the ones already in
  the cache from GPU memory. Large ubatches only read the cache, so prefill does not evict the experts used in
  generation. A larger `-ub` reduces the number of expert copies during prefill.

## Correctness

The cached path runs the same kernels on the same expert data as the uncached path; only the position of the
experts in memory differs. `tests/test-moe-cache-logits.cpp` checks this on a real model: it evaluates a prompt in
1-token ubatches, generates greedily, and evaluates the prompt as one 64-token ubatch, with all weights on the GPU,
with a cache that holds every expert, and with a small cache. Both cache configurations must give the same tokens
and logits within 1e-3 (on Metal they are bit-identical). `tests/test-moe-cache.cpp` tests the slot planning and the
remapping of the expert ids.

## Limits

- One synchronization per cached layer and token: the selected experts are read on the host before the layer runs.
  This costs about 0.3 ms per MoE layer per token on an Apple M-series GPU, which is small for large models but
  large for small ones.
- Tensor parallelism (`-sm tensor`) and pipeline parallelism are not supported. With several GPUs, each GPU caches
  the layers assigned to it.
- The cache state belongs to the context. Experts of layers that are not fully in host memory, and experts in
  repacked CPU buffers, are not cached.
- A ubatch that selects more distinct experts than the slots of a group aborts. This cannot happen with the size
  rule above, which falls back to the uncached path.

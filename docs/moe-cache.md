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

When the cache is enabled, the common tools and llama-bench load the experts in the plain CPU buffer type: CPU
repacking is disabled (the cache copies the expert bytes as they are) and host (pinned) buffers are not used, so
the experts are read from the memory map and are not copied into pinned memory.

## Design

- Layers whose experts are all in host memory are grouped by device and expert layout (type, shape). Each group has
  one device bank per expert tensor with `n_slots` slots. The layers of a group share the slots, so
  `--moe-cache-slots N` gives a pool of `N * n_layers` slots that the layers use as needed.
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

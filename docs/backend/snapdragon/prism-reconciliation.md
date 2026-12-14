# Prism Hexagon upstream reconciliation

This integration starts from public Prism commit `d22d403288e4fce2e8b3f344b98e5c8e71575d6e`. The upstream inventory is pinned to `f7c9e791ea1695e3c3ae5912e387d707d37284d3`. PR #513 was already merged at that base; its earlier imports are not new work in this batch.

## Included changes

| Upstream change | Scope |
|---|---|
| [Hexagon 2.0](https://github.com/ggml-org/llama.cpp/commit/e0f884d4058d7acc117eb768a0a1c5290d0a8b94) | Integer HMX, automatic F32-to-F16 lowering, DMA pipelines and matching host/DSP interfaces. |
| [HMX scaling accuracy](https://github.com/ggml-org/llama.cpp/commit/ca123ba76311290ec6ab041dd2058fed8d9f03d2) | Correct activation and weight scaling; remove the W8A8/F16 hybrid mode. |
| [Depthwise 5x5](https://github.com/ggml-org/llama.cpp/commit/9a811bab3c4242226acfcdff4b75e64d590a1e0f) | Dedicated DMA/HVX kernel and regression cases. |
| [Depthwise source split](https://github.com/ggml-org/llama.cpp/commit/59b716523f1ba73be12a9f0f51eb4c072b7fa523) | Separate depthwise kernels and mixed F16/F32 support. |
| [qf32 copy compiler fix](https://github.com/ggml-org/llama.cpp/commit/aa16847d7c49c1094d076dc8e1cdd2413b485a98) | Avoid a qf32 PHI miscompilation in F32-to-F16 copy. |

The backend capability field from `62d6c8cb3` is included for compatibility. Its scheduler optimization is excluded. This branch preserves Prism quantization formats, existing GDN snapshot/cache-chain test cases, and nonconflicting wide-address arithmetic fixes. Depthwise parameters retain explicit `cwhn`, `is_f16` and `n` fields, with matching host and DSP definitions. Build and deploy those components together; do not mix a skeleton from another revision.

The Hexagon 2.0 upstream changes to `tests/test-backend-ops.cpp` were excluded to retain Prism's test inventory. The depthwise commit adds its targeted regression cases separately. Source preservation alone is not test execution.

## Deferred changes

The later IQ2 gather optimization depends on the matmul-internal refactor. That refactor depends on generic quantization-scale changes spanning core and many other backends. They require a separate compatibility review before integration. The Conv2D/3D channel-chunking and cost solver also remains deferred because its parameter representation needs reconciliation.

## Qualification

Android host and DSP skeleton builds must both pass. A successful CPU build does not execute Hexagon kernels. Operator tests must exercise HTP dispatch, followed by fresh model/state controls and output-quality checks before selecting defaults.

For matched performance comparisons:

1. Pin public baseline, upstream, candidate and model hashes.
2. Use identical model bytes supported by every arm. Common Q2_0 is suitable; a Prism-only PQ2_0 artifact is not an upstream-compatible control.
3. Match context, batch/microbatch, MM selection, operation lowering, HMX/HVX/VTCM allocation, KV formats and power settings.
4. Alternate baseline and candidate runs. Measure prefill, decode, long-context decode and multi-token verification separately.
5. Attribute a gain to an optimization only with a matched switch-off control. Do not compare chat/speculative timings directly with autoregressive llama-bench timings.

At this checkpoint, upstream, public baseline and candidate Android/v81 builds pass. Candidate CPU quantization tests and five selected depthwise cases pass. On a v81 device, the candidate passed four common depthwise cases and five added 5x5 cases. Two preserved GDN cases pass when `GGML_HEXAGON_GDN_SELECT=1` forces HVX. The default HMX route exceeds the preserved strict bound on one GDN case in both baseline and candidate; upstream uses a looser tolerance for that family, which this integration does not import. Four explicitly framed generation controls match baseline output with HVX GDN. Longer-context, cache, model-quality and format gates remain pending; this is not full-model numerical qualification.

# Testing the Prism llama.cpp fork on Intel GPUs

This folder is for people at Intel, and their coding agents, who want to run PrismML's Ternary Bonsai models on an Intel GPU with this fork and report what they see. It applies to this fork only; the repository-wide [AGENTS.md](../AGENTS.md) covers contributing to ggml-org/llama.cpp.

## One command

Windows (PowerShell, Arc or Core Ultra GPU, current Intel driver):

```powershell
powershell -ExecutionPolicy Bypass -File intel\run.ps1
```

Linux (Intel GPU driver and the oneAPI 2025.3 runtime installed):

```sh
bash intel/run.sh
```

Either script:

1. Downloads the latest [Prism release](https://github.com/PrismML-Eng/llama.cpp/releases) for your OS. On Windows the SYCL archive is unpacked on top of the CPU archive, as the release requires.
2. Downloads the model from Hugging Face and checks its SHA-256.
3. Stops with a clear message if the Intel GPU is not visible to the build.
4. Runs `llama-bench`, prompt processing (pp512) and decode (tg128), with the default settings and with `GGML_SYCL_PTQ1_T2=all`.
5. Writes `intel/work/results/report-<time>.md`. Paste that file back to us.

Downloads are about 6-8 GB for the model plus about 1 GB for the release. Everything is kept in `intel/work/`, so a second run starts at the benchmark. Nothing is installed system-wide.

## Options

| What | Windows | Linux |
|---|---|---|
| Model | `-Model 2.5-27B-PQ2_0` | `MODEL=2.5-27B-PQ2_0` |
| Backend | `-Backend vulkan` or `-Backend both` | `BACKEND=vulkan` or `BACKEND=both` |
| MTP (speculative decoding) check | `-Mtp` | `MTP=1` |
| Decode at 16K context | `-Long` | `LONG=1` |
| A specific release | `-Tag prism-b12232-f702476` | `TAG=prism-b12232-f702476` |

Models: `2.5-27B-PTQ1_0` (default, smallest), `2.5-27B-PQ2_0`, `2.5-27B-Q2_0`, and the same three for `2-27B`.

- `PTQ1_0` packs 5 ternary weights per byte (1.75 bits per weight with scales).
- `PQ2_0` and `Q2_0` use 2 bits per weight.
- `Q2_0` is the only one that stock upstream llama.cpp also runs.
- The MTP check needs a 2.5 model; it downloads the matching `-mtp` file and compares plain decoding with 3-token MTP drafts on four fixed prompts.

## What we measured

Arc B390 (Xe3, Windows 11, driver 32.0.101.8860), Ternary Bonsai 2 27B PTQ1_0, SYCL, tokens per second:

| setting | pp512 | tg128 | tg128 at 16K |
|---|---|---|---|
| defaults | 353 | 15.8 | 14.8 |
| `GGML_SYCL_PTQ1_T2=all` | 490 | 14.5 | 13.8 |

Use `GGML_SYCL_PTQ1_T2=all` for long prompts and the defaults for chat-length prompts. Numbers from other Intel GPUs are exactly what we are missing.

## Switches

All switches are environment variables. The full table, with defaults per GPU generation, is in [docs/backend/SYCL-bonsai.md](../docs/backend/SYCL-bonsai.md). The ones most worth trying:

- `GGML_SYCL_PTQ1_T2=all`: TernSYCL int2 x int8 DPAS kernels. Faster prompt processing; on Xe3, single-token decode is slower.
- `GGML_SYCL_DISABLE_XMX=0|1`: XMX weight layout vs the MMVQ reorder layout for PQ2_0/PTQ1_0.
- `GGML_SYCL_FA_DEC_DPAS=1`: XMX decode attention. It reads a q4_0 KV cache, which is why the scripts pass `-ctk q4_0 -ctv q4_0` on SYCL.

## Checking correctness

Speed numbers mean little if the output is wrong. The scripts' MTP check reports how many of the four prompts give the same text with and without MTP. For a full check against the CPU backend (KL divergence on wikitext), follow "Check correctness" in [SYCL-bonsai.md](../docs/backend/SYCL-bonsai.md). Op-level tests:

```sh
test-backend-ops -b SYCL0 -o MUL_MAT
test-backend-ops -b SYCL0 -o GATED_DELTA_NET
test-backend-ops -b SYCL0 -o FLASH_ATTN_EXT -p hsk=256
```

## Reporting

Send the report file, or open an issue at https://github.com/PrismML-Eng/llama.cpp/issues. Include:

- the release tag or commit;
- GPU, driver, OS and memory size;
- the exact command and every switch set;
- for a failure, the `.err` or `server-*.log` file from `intel/work/results/`.

## For coding agents

- Run the scripts as written first. Change one thing at a time and keep the default run as the baseline in the same session.
- Do not delete or move model files outside `intel/work/`. Check free disk before downloading: about 10 GB per model and backend.
- Do not compare numbers from different models, prompt lengths or KV cache types. The report header records all of them.
- A failed benchmark row is a result: keep the `.err` file and report it rather than retrying with different flags until something passes.
- Do not open pull requests or post comments on ggml-org/llama.cpp about this fork. Report to PrismML.

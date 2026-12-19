# Bonsai 2.5 27B with a tree check, on Apple Silicon

This branch (`bonsai-tree`) of PrismML's llama.cpp fork serves
[Ternary Bonsai 2.5 27B](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-gguf) about
2.4 to 3 times as fast as plain decoding on an M5 Max, by speculative decoding with a tree:

- a small draft model (a DFlash2 "helper", 1.1 GB) guesses the next 15 tokens in one pass;
- the server builds a tree of 16 rows from the helper's best guesses at each position;
- Bonsai verifies the whole tree in one pass and keeps the path it agrees with.

Everything needed to build, run and benchmark it is in this folder. The scripts use only
`cmake`, the Hugging Face CLI (`hf`), `curl`, `zsh` and Python 3's standard library.

## Requirements

- An Apple Silicon Mac. Measured on an M5 Max (32-core GPU) with 36 GB; the two models take about
  12 GB of memory with a 131K context.
- macOS with Xcode command-line tools, `cmake`, and `hf` (`brew install cmake hf`).
- About 9 GB of disk for the models.

## Set up

```sh
git clone -b bonsai-tree https://github.com/dbuxton/llama.cpp.git
cd llama.cpp
bonsai-tree/setup.sh
```

`setup.sh` builds `build/bin/llama-server` (Release, Metal), downloads the two model files into
`models/` and checks their SHA-256. Set `BONSAI_MODELS` to keep the models somewhere else (use the
same setting for the other scripts).

| File | Size | From |
|---|---|---|
| `Ternary-Bonsai-2.5-27B-PQ2_0.gguf` | 7.3 GB | `prism-ml/Ternary-Bonsai-2.5-27B-gguf` |
| `Bonsai25-DFlash2-b16-r16-Q4_K_M.gguf` | 1.1 GB | `I3lueee/Bonsai-2.5-27B-DFlash2-b16-helper-GGUF` |

## Run

```sh
bonsai-tree/serve.sh
```

This starts an OpenAI-compatible server at `http://127.0.0.1:8080/v1` serving the model id
`bonsai-2.5`, with a 131,072-token context and an 8-bit KV cache. Point any OpenAI-compatible client
at it. Quick check:

```sh
curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "What is 17 * 23?"}],
  "chat_template_kwargs": {"enable_thinking": false}}' | python3 -m json.tool
```

The response's `timings.predicted_per_second` is the writing speed. Bonsai thinks by default
(reasoning effort `xhigh`; `medium` and `low` are the other values its template accepts, not `high`).
`chat_template_kwargs: {"enable_thinking": false}` turns thinking off.

### Modes

`MODE=... bonsai-tree/serve.sh` picks one of three:

| Mode | What it does | Output |
|---|---|---|
| `lenient` (default) | Tree check. A guess is also kept when the model could have sampled it itself and gives it at least `LENIENT` (0.2) of its top token's probability. | Not an exact sample of the model: about 7% of kept tokens are not its own draw. Tool calls and other grammar-constrained output stay exact. |
| `exact` | Tree check. A guess is kept only when it is the token the model samples. | Same as plain decoding. |
| `plain` | No draft model. | The baseline. |

Other settings of `serve.sh`: `PORT` (8080), `CTX` (131072), `CACHE` (`q8_0`, or `f16` for a
full-precision KV cache), `TREE_ROWS` (16), `BONSAI_MODELS`. Extra arguments go to `llama-server`.

Under the scripts, the tree check is the helper passed with
`-md ... --spec-type draft-dflash --spec-draft-n-max 15`, the flag `--spec-draft-tree 16`, and a single
slot (`-np 1`). `--spec-draft-tree-lenient 0.2` turns on lenient acceptance. If the target cannot
verify a tree (more than one slot, not Metal, not a hybrid model) the server logs a warning and
drafts a plain chain instead. `LLAMA_SPEC_TIMING=1` in the environment logs the milliseconds each
step of a check takes.

## Benchmark

```sh
bonsai-tree/compare.sh
```

It takes about 10 minutes and runs one server at a time on four fixed prompts (two code, two
prose; thinking off; 384 tokens each), with a 45-second cool-down before each run. Close other
GPU-heavy apps first. It prints one line per run and does two things:

1. **Exactness**, deterministic with a full-precision cache: plain, then the exact tree. The line
   `answers equal to .../plain.json: 4 of 4` must appear. Anything less is a bug.
2. **Speed in the serving setup**, temperature 1.0 over two seeds, 8-bit cache, 131K context:
   plain, exact tree, lenient tree.

`bench.py` on its own benchmarks whatever server is already running
(`bench.py --port 8080 --temp 1`).

### Reference numbers

M5 Max (32-core GPU, 36 GB), macOS 26.6, mains power, automatic power mode, machine cool.
Tokens per second; mean of the four prompts.

| | Code | Code 2 | Prose | Explainer | Mean |
|---|---|---|---|---|---|
| Deterministic, plain | 33-36 | 36 | 36 | 36 | 35 |
| Deterministic, exact tree | 94-95 | 124-128 | 55-57 | 66 | 85 |
| Temperature 1.0, exact tree | 87 | 95 | 49 | 55 | 71 |
| Temperature 1.0, lenient tree (0.2) | 121 | 124 | 72 | 84 | 100 |

Read them with these in mind:

- **The machine's state matters more than anything else here.** Back-to-back runs without
  cool-downs lose up to 30%, and other work on the machine (a VM, a test runner, a charger that
  cannot keep up) has cost 35-45% in the tree modes. Suspect that first if your numbers are low:
  check `plain`, which should be about 35 deterministic.
- **Speed depends on the text.** The helper guesses predictable text better: code runs at 95-125,
  prose at 50-70.
- **Sampling is slower than deterministic output** in exact mode, because sampled tokens match the
  guesses less often. Lenient mode exists to win that back.
- A different chip scales roughly with GPU memory bandwidth. Compare the ratio to `plain` on the
  same machine, not the absolute numbers.

## What is and is not checked

- Exact mode matched plain decoding word for word on all four prompts, deterministic, with a
  full-precision cache. With the 8-bit cache one prompt of four diverges at a near-tie between two
  tokens; PrismML's own MTP drafting diverges on the same prompt, so that is the 8-bit cache's
  rounding under batching, not the tree.
- Lenient mode at 0.2 answered 39 of 40 short checkable questions correctly, against 38 in exact
  mode. That check is coarse: it would catch a broken setting, not subtle damage to long code or
  multi-step reasoning. Compare against `MODE=exact` if output looks off.
- Tested through the server with thinking on, sampling at temperature 1.0, a second turn in the same
  conversation and a tool call.
- Not tested: long contexts (tens of thousands of tokens), long sessions, image input, more than one
  slot, anything other than Metal.

## Limits

- One slot only.
- Metal only: the tree kernels (`kernel_gated_delta_net_tree_*`, `kernel_ssm_conv_tree_*`) have no
  CPU, CUDA or Vulkan versions.
- The target must be a hybrid (gated delta net) model in the `PQ2_0` packing with a 4-step conv, and
  the drafter a DFlash or DFlash2 model. In practice: Bonsai 2.5 27B with the helper above.
- A tree wider than 16 rows is slower: the weight mat-mul kernel works on tiles of 16 rows, and 17 or
  more cost a second tile.

## How it works, and where the code is

A check is: draft (about 12 ms), one target pass over the 16-row tree (about 55 ms), walk and
commit (about 3 ms). It yields 5 to 6.5 tokens on average.

- `src/llama-tree.{h,cpp}`: the tree's shape, the attention mask patch (a node sees its ancestors
  only) and the walk order for the recurrent layers.
- `src/models/delta-net-base.cpp` (`build_tree_conv`, `build_tree_gdn`): the tree pass. Both ops read
  the committed recurrent state straight from the cache and write nothing back.
- `src/llama-context.cpp` (`llama_set_tree`, `llama_tree_commit`): the commit walks the accepted path
  over the pass's own tensors and writes the new state to the cache row in place.
- `ggml/src/ggml-metal/kernels/gated_delta_net.metal` and `ssm.metal`: the tree kernels.
- `common/speculative.cpp` (`tree_draft`, `tree_draft_dflash2`): the tree, best-first from the
  helper's per-position candidates.
- `common/sampling.cpp` (`common_sampler_sample_and_accept_tree`): the walk, and lenient acceptance.
- `tools/server/server-context.cpp`: the server side (search for `spec_tree`).

The tree logic is ported from [Tudor-projs/bonsai-2.5-speed](https://github.com/Tudor-projs/bonsai-2.5-speed)
(CUDA/HIP), which gets about 3.5 times plain decoding on an AMD RX 9070. Its engine is built on
mainline llama.cpp, whose Metal kernel for Bonsai's 2-bit weights does not batch; PrismML's `PQ2_0`
kernel does, which is why this work sits on PrismML's fork.

## Things that were tried and did not help

- Trees of 24 or 32 rows: 6-19% more tokens per check, about 70% more time per pass.
- Adding the guesses of Bonsai's built-in MTP head to the tree: it beat the tree in 2 of 149 checks.
- Running the draft during the verify pass: the helper needs the target's hidden states for the
  accepted tokens, which exist only after the pass.
- The other tile configurations of the `PQ2_0` mat-mul kernel (`GGML_METAL_PQ2_0_FEWROW_CFG`): the
  default is the fastest on an M5 Max.

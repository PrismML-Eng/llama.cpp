#!/bin/sh
# Build llama-server from this branch and download the two model files (about 8.6 GB).
# Usage: bonsai-tree/setup.sh            (run from anywhere; safe to run again)
# Models go to $BONSAI_MODELS (default: <repo>/models).
set -eu
REPO=$(cd "$(dirname "$0")/.." && pwd)
MODELS=${BONSAI_MODELS:-$REPO/models}

[ "$(uname -s)" = Darwin ] && [ "$(uname -m)" = arm64 ] || { echo "setup: needs an Apple Silicon Mac" >&2; exit 1; }
command -v cmake >/dev/null || { echo "setup: cmake not found (brew install cmake)" >&2; exit 1; }
command -v hf >/dev/null || { echo "setup: the Hugging Face CLI 'hf' not found (brew install hf, or: pip install -U huggingface_hub)" >&2; exit 1; }

echo "== building llama-server (Release, Metal)"
cmake -S "$REPO" -B "$REPO/build" -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF >/dev/null
cmake --build "$REPO/build" --target llama-server -j "$(sysctl -n hw.ncpu)" | tail -1
[ -x "$REPO/build/bin/llama-server" ] || { echo "setup: the build did not produce build/bin/llama-server" >&2; exit 1; }

echo "== downloading models to $MODELS"
mkdir -p "$MODELS"
hf download prism-ml/Ternary-Bonsai-2.5-27B-gguf Ternary-Bonsai-2.5-27B-PQ2_0.gguf --local-dir "$MODELS" >/dev/null
hf download I3lueee/Bonsai-2.5-27B-DFlash2-b16-helper-GGUF Bonsai25-DFlash2-b16-r16-Q4_K_M.gguf --local-dir "$MODELS" >/dev/null

echo "== checking the files"
check() {
    got=$(shasum -a 256 "$MODELS/$1" | cut -d' ' -f1)
    [ "$got" = "$2" ] || { echo "setup: $1 has SHA-256 $got, expected $2" >&2; exit 1; }
    echo "ok  $1"
}
check Ternary-Bonsai-2.5-27B-PQ2_0.gguf    103a11c94324029d8bae3f8152f30bba414730064cfb77438f8589db72e1aa85
check Bonsai25-DFlash2-b16-r16-Q4_K_M.gguf 918d2dec0928ee31ce1f523adbf621e544318ecda84a8846ea09dc81c0001a9e
echo "done. Next: bonsai-tree/serve.sh   (or bonsai-tree/compare.sh to benchmark)"

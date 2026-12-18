#!/bin/sh
# Serve Bonsai 2.5 27B with the tree check: an OpenAI-compatible server on 127.0.0.1.
# Usage: [MODE=lenient|exact|plain] [PORT=8080] [CTX=131072] bonsai-tree/serve.sh [extra llama-server flags]
#   lenient (default)  tree check, and a guess is also kept when the model could have sampled it
#                      itself (LENIENT=0.2: at least that fraction of the top token's probability)
#   exact              tree check, output is an exact sample of the model
#   plain              no draft model at all (the baseline)
# Other settings: BONSAI_MODELS (model folder, default <repo>/models), TREE_ROWS (16), CACHE (q8_0 or f16).
set -eu
REPO=$(cd "$(dirname "$0")/.." && pwd)
MODELS=${BONSAI_MODELS:-$REPO/models}
MODE=${MODE:-lenient}
PORT=${PORT:-8080}
SERVER=$REPO/build/bin/llama-server
TARGET=$MODELS/Ternary-Bonsai-2.5-27B-PQ2_0.gguf
HELPER=$MODELS/Bonsai25-DFlash2-b16-r16-Q4_K_M.gguf

[ -x "$SERVER" ] || { echo "serve: no $SERVER - run bonsai-tree/setup.sh" >&2; exit 1; }
[ -f "$TARGET" ] || { echo "serve: no $TARGET - run bonsai-tree/setup.sh" >&2; exit 1; }

unset LLAMA_SPEC_TREE LLAMA_SPEC_TREE_LENIENT
case $MODE in
    plain) ;;
    exact|lenient)
        [ -f "$HELPER" ] || { echo "serve: no $HELPER - run bonsai-tree/setup.sh" >&2; exit 1; }
        export LLAMA_SPEC_TREE=${TREE_ROWS:-16}
        [ "$MODE" = lenient ] && export LLAMA_SPEC_TREE_LENIENT=${LENIENT:-0.2}
        set -- -md "$HELPER" -ngld 99 --spec-type draft-dflash --spec-draft-n-max 15 "$@" ;;
    *) echo "serve: MODE must be lenient, exact or plain" >&2; exit 1 ;;
esac

# -np 1: the tree check needs a single slot. An 8-bit KV cache saves about 4 GiB at 131K context.
# The sampling flags are the model's recommended ones (a request can override them).
exec "$SERVER" -m "$TARGET" --alias bonsai-2.5 --host 127.0.0.1 --port "$PORT" \
    -c "${CTX:-131072}" -ngl 99 -fa on -np 1 -ctk "${CACHE:-q8_0}" -ctv "${CACHE:-q8_0}" --jinja \
    --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 "$@"

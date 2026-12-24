#!/bin/zsh
# Benchmark plain decoding against the tree check, one server at a time, with a cool-down before
# each run (this machine throttles under back-to-back runs and the numbers drift by up to 30%).
# Usage: bonsai-tree/compare.sh            about 10 minutes; nothing else should use the GPU
#   1. deterministic, full-precision cache: plain, then the exact tree. The tree's answers must
#      equal plain's on all four prompts.
#   2. temperature 1.0, 8-bit cache at 131K context (the serving setup): plain, exact, lenient.
# Settings: PORT (8097), COOL (seconds of cool-down, 45), OUT (folder for logs and answers).
D=${0:A:h}; PORT=${PORT:-8097}; COOL=${COOL:-45}; OUT=${OUT:-${TMPDIR:-/tmp}/bonsai-tree-bench}
mkdir -p $OUT
curl -sf localhost:$PORT/health >/dev/null && { echo "compare: port $PORT is in use" >&2; exit 1 }

run() {  # run LABEL MODE CACHE CTX bench-args...
  local label=$1 mode=$2 cache=$3 ctx=$4; shift 4
  sleep $COOL
  MODE=$mode CACHE=$cache CTX=$ctx PORT=$PORT $D/serve.sh > $OUT/$label.log 2>&1 &
  local pid=$!
  for i in {1..120}; do
    curl -sf localhost:$PORT/health >/dev/null && break
    kill -0 $pid 2>/dev/null || { echo "$label: the server exited; see $OUT/$label.log" >&2; tail -5 $OUT/$label.log >&2; return 1 }
    sleep 1
  done
  python3 $D/bench.py --port $PORT --label $label "$@"
  kill $pid 2>/dev/null; sleep 2; kill -9 $pid 2>/dev/null; wait $pid 2>/dev/null
}

echo "== 1. deterministic, full-precision cache (exactness)"
run plain   plain   f16 32768 --temp 0 --save $OUT/plain.json || exit 1
run exact   exact   f16 32768 --temp 0 --compare $OUT/plain.json || exit 1
echo "== 2. temperature 1.0, 8-bit cache, 131K context (the serving setup)"
run plain   plain   q8_0 131072 --temp 1 || exit 1
run exact   exact   q8_0 131072 --temp 1 || exit 1
run lenient lenient q8_0 131072 --temp 1 || exit 1
echo "logs and answers: $OUT"

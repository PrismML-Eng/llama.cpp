#!/usr/bin/env bash
# One-command test of the Prism llama.cpp fork on an Intel GPU (Linux).
# Downloads the latest Prism release (SYCL and/or Vulkan) and a Ternary Bonsai model, checks the GPU is visible,
# runs prompt-processing and decode benchmarks, optionally an MTP (speculative decoding) check, and writes a
# report to paste back. Re-running reuses everything already downloaded.
#
#   bash intel/run.sh                                   # SYCL, Bonsai 2.5 27B PTQ1_0
#   MODEL=2.5-27B-PQ2_0 BACKEND=both MTP=1 bash intel/run.sh
#
# Needs: curl, tar, python3, sha256sum; for SYCL the Intel GPU driver and oneAPI 2025.3 runtime (setvars.sh).
set -euo pipefail
MODEL="${MODEL:-2.5-27B-PTQ1_0}"   # 2.5-27B-{PTQ1_0,PQ2_0,Q2_0} or 2-27B-{PTQ1_0,PQ2_0,Q2_0}
BACKEND="${BACKEND:-sycl}"        # sycl | vulkan | both
TAG="${TAG:-latest}"              # or a Prism release tag such as prism-b12232-f702476
MTP="${MTP:-0}"                   # 1: also measure MTP speculative decoding (2.5 models only)
LONG="${LONG:-0}"                 # 1: also measure decode at 16K context
DIR="${DIR:-$(cd "$(dirname "$0")" && pwd)/work}"

case "$MODEL" in
  2.5-27B-PTQ1_0) REPO=prism-ml/Ternary-Bonsai-2.5-27B-gguf; STEM=Ternary-Bonsai-2.5-27B-PTQ1_0; SHA=929560ec9d37cf3cadd4b00cc87b51c570082a628dd830b4692dc0b2ed18dbbe; MSHA=e0fc5f3d47b9c926d52677d303b19df356a2376614b3e1cb9973865fc04ca431 ;;
  2.5-27B-PQ2_0)  REPO=prism-ml/Ternary-Bonsai-2.5-27B-gguf; STEM=Ternary-Bonsai-2.5-27B-PQ2_0;  SHA=103a11c94324029d8bae3f8152f30bba414730064cfb77438f8589db72e1aa85; MSHA=ededc9fc0a8a6a8dd30914d107b2d2ce7674d789f1d05a1a481f240609aa6c23 ;;
  2.5-27B-Q2_0)   REPO=prism-ml/Ternary-Bonsai-2.5-27B-gguf; STEM=Ternary-Bonsai-2.5-27B-Q2_0;   SHA=84496171ca79d4d33fb45612a2afd8303ec494baf916281023b7dc9cb3b3b9fa; MSHA=b0f83de8481c3200c529aef5fb495dbfedf2a4a3f017f7a3ea0a69c67be1d306 ;;
  2-27B-PTQ1_0)   REPO=prism-ml/Ternary-Bonsai-2-27B-gguf;   STEM=Ternary-Bonsai-2-27B-PTQ1_0;   SHA=53107f530aa52eb00912263ab1ee29bd199261c87cd7b4ad4ca1318c1fe33ee3; MSHA= ;;
  2-27B-PQ2_0)    REPO=prism-ml/Ternary-Bonsai-2-27B-gguf;   STEM=Ternary-Bonsai-2-27B-PQ2_0;    SHA=3907dc1658db1f78a9826bf8d5bcb8dc65db0d466388937af57f2294fae62ec1; MSHA= ;;
  2-27B-Q2_0)     REPO=prism-ml/Ternary-Bonsai-2-27B-gguf;   STEM=Ternary-Bonsai-2-27B-Q2_0;     SHA=4f99aed01b8a877e153f9aa6569a4440fe17c59701cc0953e36d7f460549e70e; MSHA= ;;
  *) echo "unknown MODEL $MODEL"; exit 1 ;;
esac
[ "$MTP" = 1 ] && [ -z "$MSHA" ] && { echo "MTP=1 needs a 2.5 model"; exit 1; }

mkdir -p "$DIR/models" "$DIR/results"
STAMP=$(date +%Y%m%d-%H%M%S); REPORT="$DIR/results/report-$STAMP.md"
say() { echo "$*" | tee -a "$REPORT"; }

get_verified() { # url dest sha
  if [ -f "$2" ] && echo "$3  $2" | sha256sum -c --quiet - 2>/dev/null; then return; fi
  echo "downloading $1"; curl -fL --retry 8 --retry-delay 5 --retry-all-errors -C - -o "$2.part" "$1"
  echo "$3  $2.part" | sha256sum -c --quiet - || { rm -f "$2.part"; echo "sha256 mismatch for $2"; exit 1; }
  mv "$2.part" "$2"
}

# 1. release
API=https://api.github.com/repos/PrismML-Eng/llama.cpp/releases/latest
[ "$TAG" != latest ] && API=https://api.github.com/repos/PrismML-Eng/llama.cpp/releases/tags/$TAG
curl -fsSL -A prism-intel-quickstart "$API" > "$DIR/release.json"
TAG=$(python3 -c "import json;print(json.load(open('$DIR/release.json'))['tag_name'])")
asset() { python3 - "$DIR/release.json" "$1" <<'PY'
import json, sys, fnmatch
for a in json.load(open(sys.argv[1]))['assets']:
    if fnmatch.fnmatch(a['name'], f'*-bin-{sys.argv[2]}.tar.gz'):
        print(a['browser_download_url']); break
PY
}
declare -A BINS
fetch_bin() { # name suffix
  local d="$DIR/$TAG-$1"
  if [ ! -x "$d/llama-bench" ] && [ -z "$(find "$d" -name llama-bench -type f 2>/dev/null | head -1)" ]; then
    local url; url=$(asset "$2"); [ -n "$url" ] || { echo "release $TAG has no *-bin-$2.tar.gz"; exit 1; }
    mkdir -p "$d"; curl -fL --retry 8 --retry-delay 5 --retry-all-errors -o "$d.tar.gz" "$url" && tar xzf "$d.tar.gz" -C "$d"
  fi
  BINS[$1]=$(dirname "$(find "$d" -name llama-bench -type f | head -1)")
}
if [ "$BACKEND" = sycl ] || [ "$BACKEND" = both ]; then
  fetch_bin sycl ubuntu-sycl-fp16-x64
  [ -f /opt/intel/oneapi/setvars.sh ] && { set +u; source /opt/intel/oneapi/setvars.sh > /dev/null 2>&1 || true; set -u; }
fi
[ "$BACKEND" = vulkan ] || [ "$BACKEND" = both ] && fetch_bin vulkan ubuntu-vulkan-x64

# 2. model
HF=https://huggingface.co/$REPO/resolve/main
GGUF="$DIR/models/$STEM.gguf"; get_verified "$HF/$STEM.gguf" "$GGUF" "$SHA"
[ "$MTP" = 1 ] && { MGGUF="$DIR/models/$STEM-mtp.gguf"; get_verified "$HF/$STEM-mtp.gguf" "$MGGUF" "$MSHA"; }

# 3. system
GPU=$( (command -v sycl-ls > /dev/null && sycl-ls 2>/dev/null | grep -i -m1 "level_zero:gpu") || lspci 2>/dev/null | grep -i -m1 -E "vga|display" || echo unknown)
say "# Prism llama.cpp on Intel: $MODEL"
say ""
say "- release: $TAG"
say "- model: $STEM.gguf (sha256 ${SHA:0:12}...)"
say "- GPU: $GPU"
say "- CPU: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2- | xargs), RAM $(free -g | awk '/Mem:/{print $2}') GB, $(. /etc/os-release && echo "$PRETTY_NAME"), kernel $(uname -r)"
say ""

for be in "${!BINS[@]}"; do
  "${BINS[$be]}/llama-cli" --list-devices > "$DIR/results/devices-$be-$STAMP.txt" 2>&1 || true
  grep -q -i intel "$DIR/results/devices-$be-$STAMP.txt" || { echo "no Intel GPU visible to the $be build; see $DIR/results/devices-$be-$STAMP.txt"; exit 1; }
done

# 4. benchmarks
bench() { # backend label env... -- extra args
  local be=$1 label=$2; shift 2; local envs=(); while [ "$1" != -- ]; do envs+=("$1"); shift; done; shift
  local kv=(); [ "$be" = sycl ] && kv=(-ctk q4_0 -ctv q4_0)
  if env "${envs[@]}" "${BINS[$be]}/llama-bench" -m "$GGUF" -ngl 99 -fa 1 -r 3 "${kv[@]}" "$@" -o jsonl \
       > "$DIR/results/bench-$be-$label-$STAMP.jsonl" 2> "$DIR/results/bench-$be-$label-$STAMP.err"; then
    python3 - "$DIR/results/bench-$be-$label-$STAMP.jsonl" "$be" "$label" <<'PY' | tee -a "$REPORT"
import json, sys
for r in map(json.loads, open(sys.argv[1])):
    t = f"tg{r['n_gen']}" + (f" @ {r['n_depth']}" if r.get('n_depth') else '') if r['n_gen'] else f"pp{r['n_prompt']}"
    print(f"| {sys.argv[2]} | {sys.argv[3]} | {t} | {r['avg_ts']:.1f} | {r['stddev_ts']:.1f} |")
PY
  else say "| $be | $label | FAILED (see bench-$be-$label-$STAMP.err) | | |"; fi
}
say "| backend | setting | test | tokens/s | +- |"
say "|---|---|---|---|---|"
for be in "${!BINS[@]}"; do
  bench "$be" default -- -p 512 -n 128
  [ "$be" = sycl ] && [[ "$STEM" != *-Q2_0 ]] && bench "$be" T2=all GGML_SYCL_PTQ1_T2=all -- -p 512 -n 128
  [ "$LONG" = 1 ] && bench "$be" default -- -p 0 -n 128 -d 16384
done
say ""

# 5. MTP
if [ "$MTP" = 1 ]; then
  cat > "$DIR/mtp_client.py" <<'PY'
import json, sys, urllib.request
P = ["Write a Python function that parses an ISO 8601 date string and returns a datetime, with tests.",
     "Explain how a hash map handles collisions, with a short example.",
     "List the HTTP status codes a REST API should return for common errors, one line each.",
     "Plan a three-day trip to Kyoto for someone who likes food and temples."]
out = []
for p in P:
    body = {"messages": [{"role": "user", "content": p}], "max_tokens": 256, "temperature": 0, "top_k": 1, "top_p": 1, "min_p": 0,
            "repeat_penalty": 1, "seed": 42, "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": False}}
    r = urllib.request.Request("http://127.0.0.1:18460/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    j = json.load(urllib.request.urlopen(r, timeout=900)); t = j["timings"]
    out.append(dict(n=t["predicted_n"], ms=t["predicted_ms"], d=t.get("draft_n", 0), a=t.get("draft_n_accepted", 0), text=j["choices"][0]["message"]["content"]))
json.dump(out, open(sys.argv[1], "w"))
PY
  arm() { # backend name extra...
    local be=$1 name=$2; shift 2; local kv=(); [ "$be" = sycl ] && kv=(-ctk q4_0 -ctv q4_0)
    "${BINS[$be]}/llama-server" -m "$MGGUF" -ngl 99 -fa on -c 8192 -np 1 --jinja --host 127.0.0.1 --port 18460 "${kv[@]}" "$@" \
      > "$DIR/results/server-$be-$name-$STAMP.log" 2>&1 &
    local pid=$!; for _ in $(seq 300); do curl -sf http://127.0.0.1:18460/health > /dev/null && break; sleep 1; done
    python3 "$DIR/mtp_client.py" "$DIR/results/mtp-$be-$name-$STAMP.json"; kill $pid; wait $pid 2> /dev/null || true; sleep 2
  }
  say "| backend | decode | tokens/s | drafts accepted | output same as plain |"
  say "|---|---|---|---|---|"
  for be in "${!BINS[@]}"; do
    arm "$be" plain
    arm "$be" mtp3 --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-n-min 0 --spec-draft-p-min 0.1
    python3 - "$DIR/results/mtp-$be-plain-$STAMP.json" "$DIR/results/mtp-$be-mtp3-$STAMP.json" "$be" <<'PY' | tee -a "$REPORT"
import json, sys
p, m = (json.load(open(f)) for f in sys.argv[1:3])
tps = lambda x: 1000 * sum(o["n"] for o in x) / sum(o["ms"] for o in x)
d = sum(o["d"] for o in m); a = sum(o["a"] for o in m); same = sum(x["text"] == y["text"] for x, y in zip(p, m))
print(f"| {sys.argv[3]} | plain | {tps(p):.1f} | | |")
print(f"| {sys.argv[3]} | MTP, 3 drafts | {tps(m):.1f} ({tps(m)/tps(p):.2f}x) | {a}/{d} ({(a/d if d else 0):.0%}) | {same}/{len(p)} |")
PY
  done
  say ""
fi

echo ""
echo "Report written to $REPORT. Paste its contents back to the Prism team."

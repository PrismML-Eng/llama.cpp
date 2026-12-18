#!/usr/bin/env python3
"""Benchmark a running server on four fixed prompts. Standard library only.

usage: bench.py [--port 8080] [--temp 0|1] [--label NAME] [--save FILE] [--compare FILE]

--temp 0  deterministic output (the default): use it to compare engines and to check exactness
--temp 1  sampling at temperature 1.0 over two seeds: the speed real use sees
--save    write the four answers to FILE (JSON);  --compare  say which answers equal those in FILE
Thinking is off in every request, so the numbers measure writing speed only.
"""
import argparse, json, statistics, sys, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--port", default="8080"); ap.add_argument("--temp", default="0"); ap.add_argument("--label", default="run")
ap.add_argument("--save"); ap.add_argument("--compare")
a = ap.parse_args()

PROMPTS = {
    "code":    "Write a Python function that parses an ISO 8601 duration string like 'P3DT4H12M' into a timedelta, with tests using pytest.",
    "code2":   "Implement an LRU cache in TypeScript with O(1) get and put, generic over key and value types.",
    "prose":   "Explain in two paragraphs why the sky is blue.",
    "explain": "Explain how a B-tree index speeds up database lookups, for a junior developer.",
}

def chat(prompt, max_tokens, seed=None):
    body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False}}
    if a.temp == "0":
        body["temperature"] = 0
    else:
        body["seed"] = seed
    req = urllib.request.Request(f"http://127.0.0.1:{a.port}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    d = json.load(urllib.request.urlopen(req, timeout=900))
    return d["choices"][0]["message"]["content"], d["timings"]

chat("Say hi.", 8, 1)   # warm-up: the first request compiles the GPU kernels
speeds = {k: [] for k in PROMPTS}; kept = []; answers = []
for seed in ((0,) if a.temp == "0" else (11, 22)):
    for k, p in PROMPTS.items():
        text, t = chat(p, 384, seed)
        speeds[k].append(t["predicted_per_second"])
        if t.get("draft_n"):
            kept.append(t["draft_n_accepted"] / t["draft_n"])
        if seed in (0, 11):
            answers.append(text)
means = {k: statistics.mean(v) for k, v in speeds.items()}
line = f"{a.label:9s} temp {a.temp}: " + "  ".join(f"{k} {v:6.1f}" for k, v in means.items())
line += f"  | mean {statistics.mean(means.values()):6.1f} tok/s"
if kept:
    line += f", guesses kept {100 * statistics.mean(kept):.0f}%"
print(line, flush=True)
if a.save:
    json.dump(answers, open(a.save, "w"))
if a.compare:
    ref = json.load(open(a.compare))
    same = [x == y for x, y in zip(ref, answers)]
    print(f"{a.label:9s} answers equal to {a.compare}: {sum(same)} of {len(same)} {same}", flush=True)

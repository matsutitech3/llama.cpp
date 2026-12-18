#!/usr/bin/env python3
# Multi-turn chat against a running llama-server: how much of each turn's prompt the server reuses (timings.cache_n) and how
# long the prefill of the rest takes. The history is re-rendered by the chat template every turn (Qwen templates drop earlier
# turns' reasoning), so the new prompt diverges from the slot's tokens inside the last assistant turn: without a context
# checkpoint at or before that point a recurrent model has to recompute everything.
# usage: server-turns.py URL SYSTEM_FILE [MAX_TOKENS] [OUT_JSON]
#        server-turns.py --compare A.json B.json ...   (per turn: characters in common with the first run's reply)
import json, sys, time, urllib.request, hashlib

if sys.argv[1] == "--compare":
    runs = [(f, json.load(open(f))) for f in sys.argv[2:]]
    ref = runs[0][1]
    for f, r in runs[1:]:
        cells = []
        for a, b in zip(ref, r):
            n = 0
            while n < min(len(a["text"]), len(b["text"])) and a["text"][n] == b["text"][n]: n += 1
            cells.append("%d/%d" % (n, len(a["text"])))
        print("   %s vs %s: chars in common per turn %s" % (f.split("/")[-1], runs[0][0].split("/")[-1], " ".join(cells)))
    sys.exit(0)

url, sysf = sys.argv[1], sys.argv[2]
max_tokens = int(sys.argv[3]) if len(sys.argv) > 3 else 64
out_json = sys.argv[4] if len(sys.argv) > 4 else None

system = open(sysf, encoding="utf-8", errors="replace").read()
questions = [
    "Summarise the document above in three sentences.",
    "Which build options does it mention? List them briefly.",
    "Now explain the first one in more detail.",
    "Write a two-line shell command that would use it.",
]

def post(msgs):
    body = json.dumps({"messages": msgs, "temperature": 0, "top_k": 1, "max_tokens": max_tokens, "cache_prompt": True,
                       "stream": False}).encode()
    req = urllib.request.Request(url + "/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=900) as r:
        d = json.loads(r.read())
    return d, time.time() - t0

msgs = [{"role": "system", "content": system}]
turns = []
for i, q in enumerate(questions):
    msgs.append({"role": "user", "content": q})
    d, wall = post(msgs)
    m = d["choices"][0]["message"]
    content = m.get("content") or ""
    text = (m.get("reasoning_content") or "") + "\n|\n" + content   # what the model produced, reasoning included
    t = d.get("timings", {})
    turns.append({"turn": i + 1, "prompt_n": t.get("prompt_n"), "cache_n": t.get("cache_n"), "prompt_ms": t.get("prompt_ms"),
                  "predicted_n": t.get("predicted_n"), "predicted_per_second": t.get("predicted_per_second"),
                  "wall_s": wall, "text": text})
    print("   turn %d: prompt %5s new + %5s reused, prefill %8.1f ms, gen %3s tok %6.1f tok/s, wall %5.1f s, reply %s" % (
        i + 1, t.get("prompt_n"), t.get("cache_n"), t.get("prompt_ms") or 0, t.get("predicted_n"),
        t.get("predicted_per_second") or 0, wall, hashlib.md5(text.encode()).hexdigest()[:8]), flush=True)
    msgs.append({"role": "assistant", "content": content})   # as chat clients do: the reasoning is not sent back

if out_json:
    json.dump(turns, open(out_json, "w"))

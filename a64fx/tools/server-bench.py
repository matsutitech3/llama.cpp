#!/usr/bin/env python3
# Single-stream request timings from a running llama-server (/completion, raw prompt, the server's own timings), to set beside
# llama-bench: the first request after start (cold), a ~2k-token prompt computed fresh twice, the same prompt again with the
# cache on (reuse), and decode after a short and after the long prompt, greedy and with the default sampler chain.
# usage: server-bench.py URL PROMPT_FILE [N_PREDICT] [OUT_JSON]
import json, sys, time, urllib.request

url, pf = sys.argv[1], sys.argv[2]
npred = int(sys.argv[3]) if len(sys.argv) > 3 else 128
out_json = sys.argv[4] if len(sys.argv) > 4 else None
text = open(pf, encoding="utf-8", errors="replace").read()

def post(prompt, cache, greedy, n=npred):
    body = {"prompt": prompt, "n_predict": n, "cache_prompt": cache, "ignore_eos": True, "stream": False}
    if greedy: body.update({"temperature": 0, "top_k": 1})
    req = urllib.request.Request(url + "/completion", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=1200) as r:
        d = json.loads(r.read())
    t = d.get("timings", {})
    return {"wall_s": time.time() - t0, "prompt_n": t.get("prompt_n"), "cache_n": t.get("cache_n"), "prompt_ms": t.get("prompt_ms"),
            "pp_tps": t.get("prompt_per_second"), "gen_n": t.get("predicted_n"), "tg_tps": t.get("predicted_per_second"),
            "text": d.get("content", "")[:200]}

short = "Write a short story about a lighthouse keeper."
long_p = text
rows = []
def run(name, *a, **k):
    r = post(*a, **k); r["name"] = name; rows.append(r)
    print("   %-34s prompt %5s tok (cached %5s) %7.1f tok/s %8.0f ms | decode %4s tok %6.2f tok/s | wall %6.2f s" % (
        name, r["prompt_n"], r["cache_n"], r["pp_tps"] or 0, r["prompt_ms"] or 0, r["gen_n"], r["tg_tps"] or 0, r["wall_s"]), flush=True)

run("1 first request (short, greedy)", short, False, True)
run("2 short, greedy", short, False, True)
run("3 short, default sampler", short, False, False)
run("4 long fresh, greedy", long_p, False, True)
run("5 long fresh again, greedy", long_p, False, True)
run("6 long cached (reuse), greedy", long_p, True, True)
run("7 long + suffix, cache on, greedy", long_p + "\n\nSummarise the above.", True, True)
run("8 long fresh, default sampler", long_p, False, False)
if out_json: json.dump(rows, open(out_json, "w"))

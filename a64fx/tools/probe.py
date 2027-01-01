#!/usr/bin/env python3
# Accuracy of a running server's reading path: the distribution of the next token at many places of a text, read in steps of STEP tokens, against the file of another run.
# usage: probe.py URL FILE [places=200] [step=48] [start=2048]: writes FILE if it is not there, compares with it otherwise. Text: the documentation of this repository. Key: PD_KEY
import glob, json, math, os, sys, urllib.request
url, ref = sys.argv[1], sys.argv[2]; N, STEP, START = [int(v) for v in (sys.argv[3:] + ["200", "48", "2048"][len(sys.argv) - 3:])]
def post(path, d):
    r = urllib.request.Request(url + path, json.dumps(d).encode(), {"Content-Type": "application/json", "Authorization": "Bearer " + os.environ.get("PD_KEY", "")})
    return json.load(urllib.request.build_opener(urllib.request.ProxyHandler({})).open(r, timeout=600))
text = "\n\n".join(open(f, encoding="utf-8", errors="replace").read() for f in sorted(glob.glob("docs/*.md") + glob.glob("docs/development/*.md") + glob.glob("docs/backend/*.md")))
ids = post("/tokenize", {"content": text})["tokens"]
assert len(ids) > START + N * STEP, "text too short: %d tokens" % len(ids)
out = []
for i in range(N):
    n = START + i * STEP
    o = post("/completion", {"prompt": ids[:n], "n_predict": 1, "n_probs": 40, "temperature": 0, "cache_prompt": True, "return_tokens": True})
    out.append([[t["id"], t["logprob"]] for t in o["completion_probabilities"][0]["top_logprobs"]])
nll = lambda o: sum(-dict(map(tuple, p)).get(ids[START + i * STEP], p[-1][1] - 1) for i, p in enumerate(o)) / len(o)
if not os.path.exists(ref): json.dump(out, open(ref, "w")); print("PROBE %d places up to %d tokens: loss %.4f (reference)" % (N, START + N * STEP, nll(out))); sys.exit()
a = json.load(open(ref)); same = sum(p[0][0] == q[0][0] for p, q in zip(a, out)); k = 0.0
for p, q in zip(a, out):
    d = dict(map(tuple, q)); f = q[-1][1] - 1
    k += sum(math.exp(l) * (l - d.get(t, f)) for t, l in p)
print("PROBE %d places: loss %.4f, reference %.4f; same first token %.1f %%; KL divergence over its 40 best %.4f" % (N, nll(out), nll(a), 100.0 * same / len(a), k / len(a)))

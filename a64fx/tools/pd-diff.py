#!/usr/bin/env python3
# pd-diff.py LABEL ROUTER_URL D_URL TOKENS[,TOKENS]: the same prompt read by P (state handed over) and by D itself: greedy answers with the log-probabilities of the best 5 tokens. Rounding shows as small
# differences and a first other token where two were nearly equal; an error in the state as large ones from the first token on. PD_KEY
import glob, json, os, sys, urllib.request
lab, R, D, sizes = sys.argv[1], sys.argv[2], sys.argv[3], [int(x) for x in sys.argv[4].split(",")]
op = urllib.request.build_opener(urllib.request.ProxyHandler({})); H = { "Content-Type": "application/json", "Authorization": "Bearer " + os.environ.get("PD_KEY", "") }
def ask(u, b): return json.load(op.open(urllib.request.Request(u, json.dumps(b).encode(), H), timeout=3600))
t = "".join(open(f, errors="ignore").read() for p in ("docs/**/*.md", "a64fx/autoloop/*.md") for f in sorted(glob.glob(p, recursive=True)))
ids = ask(D + "/tokenize", { "content": t[:sizes[-1] * 6], "add_special": True })["tokens"]
for n in sizes:
    b = { "prompt": ids[:n], "n_predict": 96, "temperature": 0, "n_probs": 5, "ignore_eos": True, "cache_prompt": True }; a = []
    for u, x in ((R, b), (D, dict(b, cache_prompt=False, id_slot=1))): a.append([(c["id"], { y["id"]: y["logprob"] for y in c["top_logprobs"] }) for c in ask(u + "/completion", x)["completion_probabilities"]])
    same = 0
    while same < min(map(len, a)) and a[0][same][0] == a[1][same][0]: same += 1
    d = [abs(p[1][i] - q[1][i]) for p, q in zip(a[0][:same + 1], a[1][:same + 1]) for i in p[1] if i in q[1]]; d0 = [abs(a[0][0][1][i] - a[1][0][1][i]) for i in a[0][0][1] if i in a[1][0][1]]
    s = "%s, %d tokens: %d of %d tokens the same; log-probabilities differ by %.3f on average, %.3f at most, first token %.3f" % (lab, n, same, len(a[0]), sum(d) / max(1, len(d)), max(d or [0]), max(d0 or [9]))
    if same < min(map(len, a)): v = sorted(a[1][same][1].values(), reverse=True); s += "; there D's best two are %.3f apart" % (v[0] - v[1])
    print(s, flush=True)

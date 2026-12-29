# pd-quality.py P_URL D_URL D_HOST PORT DIR LENGTHS PASSAGES N: is a state read by P as good on D as D's own? A text is read by D itself, by P, and by P with the state handed to D; then its true next N tokens are
# scored one by one from each: mean negative log likelihood of the true token, how often the most likely token is the one of D alone, and KL over D's 50 most likely tokens. PD_KEY, PD_SEND as in pd-test.py
import glob, json, math, os, subprocess, sys, urllib.request
P, D, host, port, dir_, lens, NP, N = sys.argv[1:9]; NP, N = int(NP), int(N); op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
def post(u, b): return json.load(op.open(urllib.request.Request(u, json.dumps(b).encode(), { "Content-Type": "application/json", "Authorization": "Bearer " + os.environ.get("PD_KEY", "x") }), timeout=1800))
def rd(p): return "".join(open(f, errors="ignore").read() for f in sorted(glob.glob(p, recursive=True)))[:900000]
toks = [post(D + "/tokenize", { "content": rd(p) })["tokens"] for p in ("src/llama-*.cpp", "docs/**/*.md")]; at = [0, 0]
def read(u, ids, slot=0): post(u + "/completion", { "prompt": ids, "n_predict": 0, "id_slot": slot, "cache_prompt": True })
def score(u, ids, L):
    out = []
    for i in range(N):
        r = post(u + "/completion", { "prompt": ids[:L + i], "n_predict": 1, "temperature": 0.0, "id_slot": 0, "cache_prompt": True, "n_probs": 50 }); t = r["completion_probabilities"][0]["top_logprobs"]; assert i == 0 or r["timings"]["prompt_n"] <= 2, r["timings"]
        out.append({ x["id"]: x["logprob"] for x in t })
    return out
def against(a, b, true):   # a: D alone
    f = lambda d, t: d.get(t, min(d.values())); nll = sum(-f(d, t) for d, t in zip(b, true)) / N
    top = sum(max(x, key=x.get) == max(y, key=y.get) for x, y in zip(a, b)) / N; kl = sum(sum(math.exp(p) * (p - f(y, t)) for t, p in x.items()) for x, y in zip(a, b)) / N; return nll, 100 * top, kl
al = { k: [] for k in ("D alone", "P alone", "handed over") }
for L in [int(x) for x in lens.split(",")]:
    S = { k: [] for k in al }
    for k in range(NP):
        w = k % 2; T = toks[w]; at[w] = 0 if at[w] + L + N > len(T) else at[w]; ids = T[at[w]:at[w] + L + N]; at[w] += L + N; true = ids[L:]
        if len(ids) < L + N: continue
        read(D, ids[:L - 1]); a = score(D, ids, L); read(P, ids[:L - 1]); post(P + "/slots/0?action=save", { "filename": "q.bin" }); p = score(P, ids, L)
        subprocess.check_call([os.environ["PD_SEND"], "send", host, port, os.path.join(dir_, "q.bin")]); post(D + "/slots/0?action=erase", {}); post(D + "/slots/0?action=restore", { "filename": "q.bin" }); h = score(D, ids, L)
        for n, v in (("D alone", a), ("P alone", p), ("handed over", h)): S[n].append(against(a, v, true))
    for n, v in S.items():
        al[n] += v; print("   QUALITY %6d tokens, %d texts x %d | %-11s | nll %.4f | same most likely token %5.1f%% | KL %.5f" % ((L, len(v), N, n) + tuple(sum(x) / len(v) for x in zip(*v))), flush=True)
for n, v in al.items(): print("   QUALITY all | %-11s | nll %.4f | same most likely token %5.1f%% | KL %.5f" % ((n,) + tuple(sum(x) / len(v) for x in zip(*v))), flush=True)

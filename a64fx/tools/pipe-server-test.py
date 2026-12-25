#!/usr/bin/env python3
"""Pipelined llama-server against the single-node one (PIPELINE-PLAN.md, item 4 step b): the same requests to both, compared token by token.

  pipe-server-test.py run URL OUT.json [textfile] [scale]   answers (tokens, log probabilities) of every scenario
  pipe-server-test.py compare A.json B.json                 differences; exit 1 if a one-at-a-time scenario differs
  pipe-server-test.py bench URL [textfile] [prompt tokens,...] [users,...]   speeds
Python 3.6, standard library only (cluster nodes)."""
import json, sys, threading, time, urllib.request


def post(url, path, body, timeout=1800):
    r = urllib.request.Request(url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(r, timeout=timeout) as f:
        return json.loads(f.read().decode())


def gen(url, prompt, n=48, **kw):
    b = dict(prompt=prompt, n_predict=n, temperature=0, n_probs=3, return_tokens=True, cache_prompt=True, ignore_eos=True)
    b.update(kw)
    r = post(url, "/completion", b)
    pr = [[t["id"], t.get("logprob", t.get("prob"))] for t in r.get("completion_probabilities", [])]
    return dict(text=r["content"], tokens=r["tokens"], probs=pr, cached=r["timings"].get("cache_n", 0), prompt=r["timings"]["prompt_n"])


def para(fs):
    out = [None] * len(fs)

    def go(i):
        try:
            out[i] = fs[i]()
        except Exception as e:
            out[i] = dict(error=repr(e), tokens=[], probs=[])
    th = [threading.Thread(target=go, args=(i,)) for i in range(len(fs))]
    [t.start() for t in th]
    [t.join() for t in th]
    return out


def text_of(path):
    t = open(path, encoding="utf-8", errors="ignore").read() if path else "The quick brown fox jumps over the lazy dog. "
    t = "".join(c for c in t if c == "\n" or 32 <= ord(c) < 127)
    return (t * (400000 // len(t) + 1))[:400000]


def run(url, out, path=None, scale=1.0):
    T = text_of(path)
    L = lambda a, n: T[a:a + int(n * scale)]
    res = {}

    def one(name, *a, **kw):
        try:
            res[name] = gen(url, *a, **kw)
        except Exception as e:
            res[name] = dict(error=repr(e), tokens=[], probs=[])
    one("short", "Hello, my name is")
    one("long", L(0, 12000))                                    # several batches
    a1 = L(20000, 6000)
    one("turn1", a1)
    one("turn2", a1 + res["turn1"].get("text", "") + "\n\n" + L(30000, 1500))     # goes on: prefix reuse
    one("edit", a1 + "\n\n" + L(40000, 1500))                   # another answer to turn 1: back to a checkpoint
    for i in range(6):                                          # more conversations than slots: the prompt cache
        one("conv%d" % i, L(50000 + 9000 * i, 5000))
    for i in range(3):
        one("back%d" % i, L(50000 + 9000 * i, 5000) + L(110000, 600))
    one("json", "Give a city as JSON: ", json_schema={"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "string", "maxLength": 12}}, "required": ["a", "b"], "additionalProperties": False}, ignore_eos=False)
    one("sampled", L(3000, 900), temperature=0.8, top_k=40, seed=7, n_probs=0)
    # a client that leaves in the middle; the server must go on
    try:
        post(url, "/completion", dict(prompt=L(150000, 9000), n_predict=4000, ignore_eos=True), timeout=2)
    except Exception:
        pass
    one("after-abort", L(160000, 2000))
    # several clients that leave at once, twice, with others staying
    for k in range(2):
        def leave(i, k=k):
            try:
                post(url, "/completion", dict(prompt=L(170000 + 3000 * i + 500 * k, 1500 + 400 * i), n_predict=4000, ignore_eos=True), timeout=0.5 + 0.3 * i)
            except Exception:
                pass
            return dict(tokens=[], probs=[])
        r = para([lambda i=i: leave(i) for i in range(5)] + [lambda: gen(url, L(190000 + 700 * k, 2000))])
        res["together-aborts%d" % k] = r[-1]
    one("after-aborts", L(195000, 2000))
    r = para([lambda i=i: gen(url, L(200000 + 7000 * i, 2500 + 700 * i)) for i in range(4)])
    for i in range(4):
        res["together%d" % i] = r[i]
    r = para([lambda i=i: gen(url, L(260000 + 5000 * i, 3000), n=24) for i in range(10)])   # more than the slots: queue
    for i in range(10):
        res["queued%d" % i] = r[i]
    json.dump(res, open(out, "w"))
    print("%d requests, %d errors" % (len(res), sum("error" in v for v in res.values())))
    for k, v in res.items():
        if "error" in v:
            print("  ERROR", k, v["error"])


def compare(a, b):
    A, B = json.load(open(a)), json.load(open(b))
    bad = 0
    for k in A:
        x, y = A[k], B.get(k, {})
        nt = min(len(x["tokens"]), len(y.get("tokens", [])))
        d = next((i for i in range(nt) if x["tokens"][i] != y["tokens"][i]), None)
        same = d is None and len(x["tokens"]) == len(y.get("tokens", [])) and "error" not in x and "error" not in y
        m = nt if d is None else d
        dp = max([abs((p[1] or 0) - (q[1] or 0)) for p, q in zip(x["probs"][:m], y.get("probs", [])[:m])] or [0.0])
        multi = k.startswith("together") or k.startswith("queued")
        bad += (not same) and not multi
        print("  %-12s %-9s tokens %3d  log p differ by at most %.2g  from the cache %6s / %6s%s" % (
            k, "same" if same else "DIFFERENT", len(x["tokens"]), dp, x.get("cached"), y.get("cached"),
            "" if d is None else "  (first at token %d%s)" % (d, ", batches differ with users" if multi else "")))
    print("COMPARE %s: %d requests, %d of the one-at-a-time ones differ" % ("OK" if not bad else "FAILED", len(A), bad))
    return 1 if bad else 0


def bench(url, path=None, prompts=(2048, 16384), users=(1, 2, 4)):
    T = text_of(path)
    off = 0
    toks = post(url, "/tokenize", dict(content=T))["tokens"]
    for n in prompts:
        r = post(url, "/completion", dict(prompt=toks[off:off + n], n_predict=64, temperature=0, ignore_eos=True, cache_prompt=False))["timings"]
        off += 997
        print("BENCH 1 user, prompt %6d: prefill %8.1f tok/s, decode %6.1f tok/s" % (r["prompt_n"], r["prompt_per_second"], r["predicted_per_second"]), flush=True)
    for u in users:
        n = 512
        t0 = time.time()
        rs = para([lambda i=i: post(url, "/completion", dict(prompt=toks[off + 600 * i:off + 600 * i + n], n_predict=256, temperature=0.7, seed=1, ignore_eos=True, cache_prompt=False)) for i in range(u)])
        dt = time.time() - t0
        off += 997
        ts = [x["timings"] for x in rs if "timings" in x]
        print("BENCH %2d users, 512 + 256 tokens each: %.1f generated tok/s over the run, decode per user %.1f tok/s" % (
            u, sum(t["predicted_n"] for t in ts) / dt, sum(t["predicted_per_second"] for t in ts) / max(1, len(ts))), flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "run":
        run(a[1], a[2], a[3] if len(a) > 3 and a[3] != "-" else None, float(a[4]) if len(a) > 4 else 1.0)
    elif a and a[0] == "compare":
        sys.exit(compare(a[1], a[2]))
    elif a and a[0] == "bench":
        ints = lambda s: [int(x) for x in s.split(",")]
        bench(a[1], a[2] if len(a) > 2 and a[2] != "-" else None, *([ints(a[3])] if len(a) > 3 else []), **(dict(users=ints(a[4])) if len(a) > 4 else {}))
    else:
        print(__doc__)

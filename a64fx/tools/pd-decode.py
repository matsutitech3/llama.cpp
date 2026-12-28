#!/usr/bin/env python3
# Steady answer speed of a server with K conversations at once, all in place before the clock starts, then the same with one disturbance at a time in another slot:
#   pd-decode.py LABEL URL K,K,.. CONTEXT TOKENS [K for the disturbed runs]
# undisturbed; a state loaded (slot restore) every 2 s; a state written every 2 s; a prompt part of 300 new tokens every 2 s
import json, os, random, sys, threading, time, urllib.request
LAB, U, KS, NC, NG = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(",")], int(sys.argv[4]), int(sys.argv[5]); KD = int(sys.argv[6]) if len(sys.argv) > 6 else 0
op = urllib.request.build_opener(urllib.request.ProxyHandler({})); random.seed(1)
def post(path, d, to=900):
    return op.open(urllib.request.Request(U + path, json.dumps(d).encode(), {"Content-Type": "application/json"}), timeout=to)
NS = json.load(op.open(U + "/props", timeout=60))["total_slots"]
words = json.load(post("/tokenize", {"content": open("README.md", encoding="utf-8", errors="ignore").read()}))["tokens"]
def prompt(n):
    p = []
    while len(p) < n: i = random.randrange(len(words) - 200); p += words[i:i + 200]
    return p[:n]
PR = [prompt(NC) for _ in range(NS)]   # KS and KD have to stay below the number of slots or equal it
def fill(s): return json.load(post("/completion", {"prompt": PR[s], "n_predict": 1, "id_slot": s, "cache_prompt": True}))["timings"]["prompt_per_second"]
t = time.time(); v = [fill(s) for s in range(max(max(KS), KD))]; print("   %s: %d conversations of %d tokens read in %.0f s" % (LAB, len(v), NC, time.time() - t), flush=True)
def run(k, dist=None):
    ts = [[] for _ in range(k)]; stop = threading.Event(); cnt = [0, 0.0]; rd = []
    def one(s):
        r = post("/completion", {"prompt": PR[s], "n_predict": NG, "id_slot": s, "cache_prompt": True, "ignore_eos": True, "stream": True, "temperature": 0})
        for l in r:
            if l.startswith(b"data:") and b'"stop":false' in l.replace(b" ", b""): ts[s].append(time.time())
    def disturb():
        s = NS - 1; cur = list(PR[s])   # "read": a conversation that grows, as follow-up turns do
        while not stop.wait(2.0):
            t0 = time.time()
            try:
                if dist == "read": cur += prompt(300); rd.append(json.load(post("/completion", {"prompt": cur, "n_predict": 1, "id_slot": s, "cache_prompt": True}))["timings"]["prompt_n"])
                else: post("/slots/%d?action=%s" % (s, dist), {"filename": "dist.bin"}).read()
                cnt[0] += 1; cnt[1] += time.time() - t0
            except Exception as e: print("      disturbance failed:", str(e)[:150]); return
    th = [threading.Thread(target=one, args=(s,)) for s in range(k)]
    d = threading.Thread(target=disturb) if dist else None
    for x in th: x.start()
    if d: time.sleep(1); d.start()
    for x in th: x.join()
    stop.set(); d and d.join()
    a, b = max(x[min(8, len(x) - 1)] for x in ts), min(x[-1] for x in ts); n = sum(sum(a < y <= b for y in x) for x in ts)
    gaps = sorted(y - x for t in ts for x, y in zip(t, t[1:]) if a < y <= b); q = lambda p: 1000 * gaps[min(len(gaps) - 1, int(p * len(gaps)))] if gaps else 0
    r = n / max(1e-3, b - a); print("   RESULT %s | at once %2d%s | %.1f tok/s in all, %.1f each | ms per token: median %.1f, 90%% %.1f, 99%% %.1f, longest %.0f%s" % (LAB, k, " + " + dist if dist else "", r, r / k, q(.5), q(.9), q(.99), q(1), "; %d times, %.2f s each" % (cnt[0], cnt[1] / max(1, cnt[0])) + (", tokens read %s" % rd[:4] if rd else "") if dist else ""), flush=True)
for k in KS: run(k)
if KD and KD < NS:
    try: fill(NS - 1); post("/slots/%d?action=save" % (NS - 1), {"filename": "dist.bin"}).read()
    except Exception as e: print("      save failed:", str(e)[:150])
    for dist in (None, "restore", "save", "read"): run(KD, dist)

#!/usr/bin/env python3
# How fast does a reading server read many prompts at once? pd-read.py URL TOKENS USERS[,USERS..] [SAVE]: each user's prompts one after another in a slot of its own, with SAVE=1 the state is exported after each. PD_KEY
import json, os, random, sys, threading, time, urllib.request as R
u, n, us = sys.argv[1], int(sys.argv[2]), [int(x) for x in sys.argv[3].split(",")]; save = len(sys.argv) > 4 and sys.argv[4] == "1"; op = R.build_opener(R.ProxyHandler({})); rng = random.Random(7)
def q(p, d): return json.load(op.open(R.Request(u + p, json.dumps(d).encode(), { "Content-Type": "application/json", "Authorization": "Bearer " + os.environ.get("PD_KEY", "") }), timeout=900))
for U in us:
    K = max(2, 12 // U) if n < 20000 else 1; T = [[[rng.randrange(1000, 90000) for _ in range(int(n * (0.7 + 0.6 * rng.random())))] for _ in range(K)] for _ in range(U)]; w = []; bad = []
    def user(s):
        try:
            for k, t in enumerate(T[s]):
                t0 = time.time(); q("/completion", dict(prompt=t, n_predict=0, id_slot=s, cache_prompt=True))
                if save:
                    r = q("/slots/%d?action=save" % s, dict(filename="rd%d@0.bin" % (s * 8 + k)))
                    if r["n_saved"] != len(t): bad.append(r["n_saved"])
                w.append(time.time() - t0)
        except Exception as e: bad.append(repr(e))
    t0 = time.time(); th = [threading.Thread(target=user, args=(s,)) for s in range(U)]; [x.start() for x in th]; [x.join() for x in th]; dt = time.time() - t0
    print("   READ %2d at once, %6d tokens each%s: %7.1f tok/s in all, each waited %5.2f s on average%s" % (U, n, ", saved" if save else "", sum(len(t) for x in T for t in x) / dt, sum(w) / max(1, len(w)), "  FAILED " + str(bad[:3]) if bad else ""), flush=True)

# N answers at once from a server: speed by the server's own timings. at-once.py URL N,N,.. MODE[,MODE..] [prompt words] [answer tokens]; PD_KEY: the server's key
# modes: raw (no stream), stream (events as they come), chat (as pd-load.py asks)
import sys, os, json, time, random, urllib.request, threading
U, NS, MODES = sys.argv[1], [int(x) for x in sys.argv[2].split(",")], sys.argv[3].split(","); W = int(sys.argv[4]) if len(sys.argv) > 4 else 700; T = int(sys.argv[5]) if len(sys.argv) > 5 else 300
op = urllib.request.build_opener(urllib.request.ProxyHandler({})); H = {"Content-Type": "application/json"}
if os.environ.get("PD_KEY"): H["Authorization"] = "Bearer " + os.environ["PD_KEY"]
V = "node cache tensor river engine model stone light paper green music window forest signal driver matrix winter copper random method".split()
def one(mode, k, out, go):
    R = random.Random(k); p = "Write a long text about: " + " ".join(R.choice(V) for _ in range(W)); go.wait(); b = dict(temperature=0, ignore_eos=True, stream=mode != "raw")
    if mode == "chat": u = "/v1/chat/completions"; b.update(messages=[dict(role="user", content=p)], max_tokens=T, stream_options=dict(include_usage=True))
    else: u = "/completion"; b.update(prompt=p, n_predict=T)
    r = op.open(urllib.request.Request(U + u, json.dumps(b).encode(), H), timeout=1800)
    if mode == "raw": t = json.load(r)["timings"]; out.append((time.time() - t["predicted_ms"] / 1e3, time.time(), t["predicted_n"])); return
    a = []
    for l in r:
        if l.startswith(b"data: {"): a.append(time.time())
    out.append((a[1], a[-1], T))
for mode in MODES:
    for n in NS:
        out, go = [], threading.Event(); th = [threading.Thread(target=one, args=(mode, 1000 * n + i, out, go)) for i in range(n)]; [t.start() for t in th]; go.set(); [t.join() for t in th]
        if len(out) < n: print("   ", mode, n, "answers: failed"); continue
        print("   %-7s %d at once: %.1f tok/s each (%.1f ms a token), slowest %.1f" % (mode, n, sum(c / (b - a) for a, b, c in out) / n, 1e3 * n / sum(c / (b - a) for a, b, c in out), min(c / (b - a) for a, b, c in out)), flush=True)

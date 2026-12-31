# N answers at once from a server: speed by the server's own timings. at-once.py URL N,N,.. MODE[,MODE..] [prompt words] [answer tokens]; PD_KEY: the server's key
# modes: raw (no stream), stream (events as they come), chat (as pd-load.py asks), code / prose (real requests, so that drafts are right as often as in use; the answers may end by themselves)
import sys, os, json, time, random, urllib.request, threading
U, NS, MODES = sys.argv[1], [int(x) for x in sys.argv[2].split(",")], sys.argv[3].split(","); W = int(sys.argv[4]) if len(sys.argv) > 4 else 700; T = int(sys.argv[5]) if len(sys.argv) > 5 else 300
op = urllib.request.build_opener(urllib.request.ProxyHandler({})); H = {"Content-Type": "application/json"}
if os.environ.get("PD_KEY"): H["Authorization"] = "Bearer " + os.environ["PD_KEY"]
CODE = ["a red-black tree in C with insert, delete and traversal", "a Python module that parses Slurm sacct output into dataclasses", "a Fortran conjugate gradient solver with a CSR matrix and OpenMP", "a bash script that runs a parameter sweep on Slurm and collects a CSV",
        "a thread pool with futures in C++17", "an LRU cache with expiry in Python and its unit tests", "a hash table with open addressing in C and a test program", "a JSON parser in Python without libraries"]
PROSE = ["how a supercomputer is built, from processor to file system", "the history of the printing press and its effects", "why the sky is blue and sunsets are red", "how a bill becomes law in a parliament", "how vaccines train the immune system", "the causes of the fall of the Roman Republic", "how to plan a small vegetable garden", "what inflation is and how central banks react"]
V = "node cache tensor river engine model stone light paper green music window forest signal driver matrix winter copper random method".split()
def one(mode, k, out, go):
    R = random.Random(k); p = "Write a long text about: " + " ".join(R.choice(V) for _ in range(W)); go.wait(); b = dict(temperature=0, ignore_eos=True, stream=mode != "raw")
    if mode in ("code", "prose"): p = "Write " + CODE[k % 8] + ". Give the complete program with comments." if mode == "code" else "Explain in a long, detailed essay " + PROSE[k % 8] + "."; b["ignore_eos"] = False
    if mode in ("chat", "code", "prose"): u = "/v1/chat/completions"; b.update(messages=[dict(role="user", content=p)], max_tokens=T, stream_options=dict(include_usage=True), chat_template_kwargs=json.loads(os.environ.get("CHAT_KW", "{}")))
    else: u = "/completion"; b.update(prompt=p, n_predict=T)
    r = op.open(urllib.request.Request(U + u, json.dumps(b).encode(), H), timeout=1800)
    if mode == "raw": t = json.load(r)["timings"]; out.append((time.time() - t["predicted_ms"] / 1e3, time.time(), t["predicted_n"])); return
    a, nt = [], T
    for l in r:
        if l.startswith(b"data: {"):
            j = json.loads(l[6:]); a.append(time.time())
            if j.get("usage"): nt = j["usage"]["completion_tokens"]
    if len(a) > 1: out.append((a[1], a[-1], nt)); gap.append(max(y - x for x, y in zip(a[1:], a[2:])) if len(a) > 2 else 0)
for mode in MODES:
    for n in NS:
        out, gap, go = [], [], threading.Event(); th = [threading.Thread(target=one, args=(mode, 1000 * n + i, out, go)) for i in range(n)]; [t.start() for t in th]; go.set(); [t.join() for t in th]
        if len(out) < n: print("   ", mode, n, "answers: failed"); continue
        print("   %-7s %d at once: %.1f tok/s each (%.1f ms a token), slowest %.1f, longest pause %.2f s" % (mode, n, sum(c / (b - a) for a, b, c in out) / n, 1e3 * n / sum(c / (b - a) for a, b, c in out), min(c / (b - a) for a, b, c in out), max(gap or [0])), flush=True)

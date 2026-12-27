# Separate prefill and decode with two ordinary llama-servers: server P reads the prompt and saves the slot's state to a file, the file goes to the other node, server D loads it and answers.
#   receiver on D's node:  pd-test.py recv PORT DIR P_HOST   (takes files from these hosts only, a comma between them)
#   on P's node:           pd-test.py run P_URL D_URL D_HOST PORT DIR SHARED_DIR LENGTHS N
#   one server for all:    pd-test.py stall URL URL - - - - LENGTH N    (or P_URL D_URL D_HOST PORT DIR SHARED LENGTH N: what a long prompt does to another user's answer)
import glob, json, os, shutil, socket, struct, subprocess, sys, threading, time, urllib.request
op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
def post(u, b, stream=False):
    r = op.open(urllib.request.Request(u, json.dumps(b).encode(), { "Content-Type": "application/json", "Authorization": "Bearer " + os.environ.get("PD_KEY", "x") }), timeout=1800)
    return r if stream else json.load(r)
mode = sys.argv[1]
if mode == "recv":   # one request per connection: a JSON line, then the bytes; or a file of the shared folder to copy
    s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); s.bind(("", int(sys.argv[2]))); s.listen(4); d = sys.argv[3]; ok = { a[4][0] for h in sys.argv[4].split(",") for a in socket.getaddrinfo(h, None) }
    while True:
        c, a = s.accept()
        if a[0] not in ok: c.close(); print("refused", a[0], flush=True); continue
        f = c.makefile("rb"); h = json.loads(f.readline())
        with open(os.path.join(d, os.path.basename(h["name"])), "wb") as o:
            if h.get("copy"):
                with open(h["copy"], "rb") as i: shutil.copyfileobj(i, o, 16 << 20)
            else:
                buf = memoryview(bytearray(16 << 20)); left = h["size"]
                while left:
                    n = f.readinto(buf[:min(left, len(buf))])
                    if not n: break
                    o.write(buf[:n]); left -= n
        c.sendall(b"ok\n"); c.close()
P, D, host, port, dir_, shared, lens, N = sys.argv[2:10]; N = int(N)
def send(name, copy=None):
    if os.environ.get("PD_SEND") and not copy: subprocess.check_call([os.environ["PD_SEND"], "send", host, port, os.path.join(dir_, name)]); return   # over InfiniBand (state-send.cpp)
    p = os.path.join(dir_, name); c = socket.create_connection((host, int(port))); h = { "name": name, "size": os.path.getsize(p) }
    if copy: h["copy"] = copy
    c.sendall((json.dumps(h) + "\n").encode())
    if not copy:
        with open(p, "rb") as f: c.sendfile(f)
    assert c.recv(8).startswith(b"ok"); c.close()
text = "".join(open(f, errors="ignore").read() for f in sorted(glob.glob("common/*.cpp")) + sorted(glob.glob("src/llama-*.cpp")))[:1200000]
toks = post(P + "/tokenize", { "content": text })["tokens"]; at = 0
def prompt(n):
    global at
    if at + n > len(toks): at = 0
    at += n; return toks[at - n:at]
def gen(u, ids, n, slot, cache=True): return post(u + "/completion", { "prompt": ids, "n_predict": n, "temperature": 0.0, "id_slot": slot, "cache_prompt": cache, "return_tokens": True, "ignore_eos": True })
def remote(ids, slot, how="network"):   # everything but the last token is read by P: D needs one token to run
    t = [time.time()]; gen(P, ids[:-1], 0, 0); t.append(time.time())
    r = post(P + "/slots/0?action=save", { "filename": "pd.bin" }); t.append(time.time())
    if D != P:
        if how == "network": send("pd.bin")
        else: q = os.path.join(shared, "pd.bin"); shutil.copyfile(os.path.join(dir_, "pd.bin"), q); send("pd.bin", q)
    t.append(time.time()); post(D + "/slots/%d?action=erase" % slot, {}); post(D + "/slots/%d?action=restore" % slot, { "filename": "pd.bin" }); t.append(time.time())
    return r["n_written"], [b - a for a, b in zip(t, t[1:])]
if mode == "run":
    for L in [int(x) for x in lens.split(",")]:
        ids = prompt(L); a = gen(D, ids, N, 0, False); own = a["timings"]
        gen(D, ids[:-1], 0, 0, False); c = gen(D, ids, N, 0)   # one node, the last token read by itself, as after a hand-over: the exact comparison (another split of the prompt rounds differently)
        first = lambda x, y: next((i for i, (u, v) in enumerate(zip(x["tokens"], y["tokens"])) if u != v), "none")
        for how in ("network", "shared folder")[:1 if os.environ.get("PD_SEND") else 2]:   # the second time P has the prompt already
            size, t = remote(ids, 0, how); pre = t[0] if how == "network" else pre; b = gen(D, ids, N, 0); tb = b["timings"]
            print("   PD %6d tokens, %-13s: prefill %7.2f s, save %5.2f, move %5.2f, load %5.2f s for %7.1f MB; then %d token(s) read, first after %.3f s, decode %6.2f tok/s, first token that differs from one node with the same split: %s, with the prompt in one go: %s | one node: %7.2f s, %6.2f tok/s" % (
                L, how, pre, t[1], t[2], t[3], size / 1e6, tb["prompt_n"], tb["prompt_ms"] / 1000, tb["predicted_per_second"], first(c, b), first(a, b), own["prompt_ms"] / 1000, own["predicted_per_second"]), flush=True)
else:   # user 1 gets a long answer; 2 s later user 2 sends a long prompt
    times = []
    def user1():
        r = post(D + "/completion", { "prompt": prompt(500), "n_predict": N, "temperature": 0.0, "id_slot": 0, "stream": True, "ignore_eos": True }, True)
        for l in r:
            if l.startswith(b"data: "): times.append(time.time())
    L = int(lens); at = 100000 if D == P else 0; ids = prompt(L); w = threading.Thread(target=user1); w.start(); time.sleep(2); t0 = time.time()
    if D == P: gen(D, ids, 1, 1)
    else: remote(ids, 1); gen(D, ids, 1, 1)
    t1 = time.time(); w.join(); g = [b - a for a, b in zip(times, times[1:])]
    during = [x for x in times if t0 <= x <= t1]
    print("   STALL %s: a prompt of %d tokens takes %.1f s to its first token; meanwhile the other user gets %.1f tok/s (%.1f over the whole answer), longest pause %.2f s" % ("one server " if D == P else "two servers", L, t1 - t0,
          len(during) / max(1e-9, min(t1, times[-1]) - t0), len(g) / (times[-1] - times[0]), max(g)), flush=True)

# pd-exact.py P_URL D_URL DIR N SKIP: is the state that a pipeline P hands over the one that server D computes itself? Runs on D's node (its --slot-save-path DIR); P sends its parts there, stage 0's file by
# itself too (PD_SELF: a command that sends DIR/ex.bin from P's node). Compares, layer by layer, P's state with D's own, D's own with D's own a second time, P's with P's a second time
import glob, json, os, struct, subprocess, sys, urllib.request
P, D, dir_, N, SKIP = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]); op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
def post(u, b): return json.load(op.open(urllib.request.Request(u, json.dumps(b).encode(), { "Content-Type": "application/json", "Authorization": "Bearer " + os.environ.get("PD_KEY", "") }), timeout=1800))
text = "".join(open(f, errors="ignore").read() for f in sorted(glob.glob("common/*.cpp")) + sorted(glob.glob("src/llama-*.cpp")))[:1200000]
ids = post(P + "/tokenize", { "content": text })["tokens"][SKIP:SKIP + N]
def read(u): post(u + "/slots/0?action=erase", {}) if u == D else post(u + "/completion", dict(prompt=ids[5:9], n_predict=0, id_slot=0, cache_prompt=False)); post(u + "/completion", dict(prompt=ids[:-1], n_predict=0, id_slot=0, cache_prompt=False))
def own(n): read(D); post(D + "/slots/0?action=save", { "filename": n })
def parts(n):
    read(P); post(P + "/slots/0?action=save", { "filename": "ex.bin" }); subprocess.check_call(os.environ["PD_SELF"], shell=True)
    post(D + "/slots/0?action=erase", {}); post(D + "/slots/0?action=restore", { "filename": "ex.bin" }); post(D + "/slots/0?action=save", { "filename": n })
def rows(n):   # plain caches without cell extensions: what a Muse state consists of
    b = open(os.path.join(dir_, n), "rb").read(); at = 12 + 4 * struct.unpack_from("<I", b, 8)[0]; r = []
    for cache in range(2):
        ns, cells = struct.unpack_from("<II", b, at); at += 8 + 12 * cells; vt, nl, a, c = struct.unpack_from("<4I", b, at); at += 16
        for kv in "KV":
            for l in range(nl): ty, row = struct.unpack_from("<iQ", b, at); at += 12; r.append(("cache %d %s%d" % (cache, kv, l), cells, row, ty, b[at:at + cells * row])); at += cells * row
    return r
def compare(what, x, y):
    x, y = rows(x), rows(y); bad = []
    for i, (p, q) in enumerate(zip(x, y)):
        if p[4] != q[4]:
            row = p[2]; first = next((c for c in range(p[1]) if p[4][c * row:(c + 1) * row] != q[4][c * row:(c + 1) * row]), -1); n = sum(p[4][c * row:(c + 1) * row] != q[4][c * row:(c + 1) * row] for c in range(p[1])); bad.append((i, p[0], n, p[1], first))
    print("   %-28s %d of %d tensors differ%s" % (what, len(bad), len(x), "" if not bad else ": " + ", ".join("%s %d of %d cells from cell %d" % (k, n, t0, f) for i, k, n, t0, f in bad[:6])), flush=True)
own("o1.bin"); own("o2.bin"); parts("p1.bin"); parts("p2.bin")
compare("one node twice:", "o1.bin", "o2.bin"); compare("pipeline twice:", "p1.bin", "p2.bin"); compare("pipeline against one node:", "p1.bin", "o1.bin")
for n in ("o1.bin", "o2.bin", "p1.bin", "p2.bin", "ex.bin"): os.path.exists(os.path.join(dir_, n)) and os.unlink(os.path.join(dir_, n))

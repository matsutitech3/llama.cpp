#!/usr/bin/env python3
# Do layers of a GGUF hold the same bytes (a looped transformer written out as separate layers)? Python 3.6.
# usage: gguf-twins.py MODEL.gguf FIRST PERIOD TIMES     e.g. 16 4 3: layers 16..19 against 20..23 and 24..27
import hashlib, importlib.util, os, struct, sys
p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gguf-kv.py")
sp = importlib.util.spec_from_file_location("gguf_kv", p); kv = importlib.util.module_from_spec(sp); sp.loader.exec_module(kv)
path, first, period, times = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
with open(path, "rb") as f:
    assert f.read(4) == b"GGUF"
    kv.rd(f, "<I"); nt = kv.rd(f, "<Q"); nk = kv.rd(f, "<Q"); align = 32
    for _ in range(nk):
        key = kv.rstr(f); t = kv.rd(f, "<I"); v = kv.rval(f, t, key == "general.alignment")
        if key == "general.alignment": align = v
    ts = []
    for _ in range(nt):
        name = kv.rstr(f); dims = [kv.rd(f, "<Q") for _ in range(kv.rd(f, "<I"))]; ty = kv.rd(f, "<I"); ts.append((name, dims, ty, kv.rd(f, "<Q")))
    base = (f.tell() + align - 1) // align * align; end = os.path.getsize(path) - base
    off = sorted(t[3] for t in ts) + [end]; nxt = {a: b for a, b in zip(off, off[1:])}
    at = {t[0]: t for t in ts}
    def digest(name):
        _, _, _, o = at[name]; n = nxt[o] - o; h = hashlib.sha256(); f.seek(base + o)
        while n > 0:
            b = f.read(min(n, 1 << 24)); h.update(b); n -= len(b)
        return h.hexdigest()
    same = 0; saved = 0; diff = {}
    for l in range(first, first + period):
        pre = "blk.%d." % l
        for name in sorted(n for n in at if n.startswith(pre)):
            d = digest(name)
            for k in range(1, times):
                o = "blk.%d.%s" % (l + k * period, name[len(pre):])
                if o not in at: diff.setdefault(name[len(pre):], []).append("%d missing" % (l + k * period)); continue
                if at[o][2] == at[name][2] and digest(o) == d: same += 1; saved += nxt[at[o][3]] - at[o][3]
                else: diff.setdefault(name[len(pre):], []).append("%d" % (l + k * period))
    print("layers %d..%d, %d times: %d tensors equal (%.2f GB stored again)" % (first, first + period - 1, times, same, saved / 1e9))
    for n in sorted(diff): print("   differs: %-34s in layers %s" % (n, " ".join(diff[n])))

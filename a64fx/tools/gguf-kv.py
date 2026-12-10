#!/usr/bin/env python3
# Print GGUF metadata keys matching a regex (Python 3.6 compatible, reads only the header).
# usage: gguf-kv.py MODEL.gguf REGEX [REGEX...]
import re, struct, sys

SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}

def rd(f, fmt):
    n = struct.calcsize(fmt)
    return struct.unpack(fmt, f.read(n))[0]

def rstr(f, keep=True):
    n = rd(f, "<Q")
    if keep:
        return f.read(n).decode("utf-8", "replace")
    f.seek(n, 1)
    return None

def rval(f, t, keep):
    if t in SCALAR:
        return rd(f, SCALAR[t])
    if t == 8:
        return rstr(f, keep)
    if t == 9:
        et = rd(f, "<I"); n = rd(f, "<Q")
        if not keep and et in SCALAR:
            f.seek(n * struct.calcsize(SCALAR[et]), 1)
            return None
        out = [rval(f, et, keep) for _ in range(n)]
        return out if keep else None
    raise ValueError("bad gguf type %d" % t)

def main():
    path, pats = sys.argv[1], [re.compile(p) for p in sys.argv[2:]] or [re.compile(".")]
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            sys.exit("not a gguf file")
        ver = rd(f, "<I"); nt = rd(f, "<Q"); nk = rd(f, "<Q")
        print("gguf v%d tensors=%d kv=%d" % (ver, nt, nk))
        for _ in range(nk):
            key = rstr(f)
            t = rd(f, "<I")
            keep = any(p.search(key) for p in pats)
            v = rval(f, t, keep)
            if keep:
                if isinstance(v, list) and len(v) > 64:
                    v = "%s ... (%d items)" % (v[:64], len(v))
                print("%s = %s" % (key, v))

main()

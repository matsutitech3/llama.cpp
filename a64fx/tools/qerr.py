#!/usr/bin/env python3
# Weight quantization error of candidate 4-bit formats, from the BF16 safetensors of the original model (no torch needed).
# Usage: qerr.py MODEL_DIR [NAME_REGEX] [MAX_TENSORS] [MAX_ROWS]
#   MODEL_DIR    directory with *.safetensors shards (e.g. ~/models/Qwen4-35B-A3B-hf)
#   NAME_REGEX   tensors to test (default: one of each kind of 2-D weight in a few layers)
#   MAX_TENSORS  default 40;  MAX_ROWS rows sampled per tensor (default 2048)
# Formats (round-to-nearest, scales stored as fp16 like ggml):
#   q4_0        symmetric, one scale per 32            (current file)
#   q4_K~       asymmetric per 32, sub-scales and mins re-quantized to 6 bits per 256 (ggml Q4_K, without its scale search)
#   g64a/g128a/g256a   asymmetric (scale + min) per 64 / 128 / 256 values
#   g64a*/g128a*/g256a*  asymmetric with ggml-style scale/min search (least squares over 21 candidate roundings)
# Output per tensor and per kind: relative RMS error ||W - Q(W)|| / ||W||. The kernel cost of the per-32 formats is
# ~40% of the matmul (kasm2); per-128/256 formats remove most of it. A format is worth a perplexity run if its error is
# close to q4_K~ / q4_0.
import json, os, re, sys, struct, glob
import numpy as np


def shards(d):
    out = {}
    for f in sorted(glob.glob(os.path.join(os.path.expanduser(d), "*.safetensors"))):
        with open(f, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            h = json.loads(fh.read(n))
        for k, v in h.items():
            if k != "__metadata__":
                out[k] = (f, 8 + n, v)
    return out


def load(entry, max_rows):
    f, base, v = entry
    shape = v["shape"]; dt = v["dtype"]; a, b = v["data_offsets"]
    if len(shape) != 2 or dt not in ("BF16", "F16", "F32"):
        return None
    rows, cols = shape
    esz = {"BF16": 2, "F16": 2, "F32": 4}[dt]
    take = min(rows, max_rows)
    step = max(1, rows // take)
    mm = np.memmap(f, dtype=np.uint8, mode="r", offset=base + a, shape=(b - a,))
    raw = np.asarray(mm.reshape(rows, cols * esz)[::step][:take])
    if dt == "BF16":
        w = (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    elif dt == "F16":
        w = raw.view(np.float16).astype(np.float32)
    else:
        w = raw.view(np.float32).copy()
    return w


def fp16(x):
    return x.astype(np.float16).astype(np.float32)


def q_sym(w, g):
    r, c = w.shape; x = w.reshape(r, c // g, g)
    idx = np.abs(x).argmax(axis=2)
    mx = np.take_along_axis(x, idx[..., None], axis=2)[..., 0]
    d = fp16(mx / -8.0); d[d == 0] = 1e-30
    q = np.clip(np.round(x / d[..., None]) + 8, 0, 15)
    return ((q - 8) * d[..., None]).reshape(r, c)


def q_asym(w, g):
    r, c = w.shape; x = w.reshape(r, c // g, g)
    lo = np.minimum(x.min(axis=2), 0.0); hi = x.max(axis=2)
    d = fp16((hi - lo) / 15.0); d[d == 0] = 1e-30
    m = fp16(-lo)
    q = np.clip(np.round((x + m[..., None]) / d[..., None]), 0, 15)
    return (q * d[..., None] - m[..., None]).reshape(r, c)


def q_k(w):
    # per-32 asymmetric, then sub-scales and mins quantized to 6 bits against per-256 fp16 super-scales
    r, c = w.shape; x = w.reshape(r, c // 256, 8, 32)
    lo = np.minimum(x.min(axis=3), 0.0); hi = x.max(axis=3)
    sc = (hi - lo) / 15.0; mn = -lo
    dS = fp16(sc.max(axis=2) / 63.0); dS[dS == 0] = 1e-30
    dM = fp16(mn.max(axis=2) / 63.0); dM[dM == 0] = 1e-30
    sc6 = np.clip(np.round(sc / dS[..., None]), 1, 63); mn6 = np.clip(np.round(mn / dM[..., None]), 0, 63)
    d = (dS[..., None] * sc6); m = (dM[..., None] * mn6)
    q = np.clip(np.round((x + m[..., None]) / d[..., None]), 0, 15)
    return (q * d[..., None] - m[..., None]).reshape(r, c)


def q_asym_opt(w, g, nstep=20, rdelta=0.1):
    # ggml make_qkx2_quants-style search: try nstep+1 inverse scales around 15/(max-min), round, then least-squares (scale, min)
    # for that rounding (min clamped to <= 0 as in ggml), keep the best; weights uniform (no imatrix)
    r, c = w.shape; x = w.reshape(r, c // g, g).astype(np.float32)
    lo = np.minimum(x.min(axis=2), 0.0); hi = x.max(axis=2); rng = np.maximum(hi - lo, 1e-30)
    best_err = np.full(lo.shape, np.inf, np.float32); best_d = rng / 15.0; best_m = lo.copy()
    n = float(g); sx = x.sum(axis=2)
    for i in range(nstep + 1):
        iscale = (-1.0 + rdelta * i + 15.0) / rng
        q = np.clip(np.round(iscale[..., None] * (x - lo[..., None])), 0, 15)
        sq = q.sum(axis=2); sqq = (q * q).sum(axis=2); sqx = (q * x).sum(axis=2)
        det = n * sqq - sq * sq; ok = det > 0
        d = np.where(ok, (n * sqx - sq * sx) / np.where(ok, det, 1), best_d)
        m = np.where(ok, (sqq * sx - sq * sqx) / np.where(ok, det, 1), best_m)
        m = np.minimum(m, 0.0)
        d = np.where(ok, np.where(m == 0, sqx / np.maximum(sqq, 1e-30), d), d)
        d = fp16(d); m = fp16(m)
        err = ((d[..., None] * q + m[..., None] - x) ** 2).sum(axis=2)
        better = err < best_err
        best_err = np.where(better, err, best_err); best_d = np.where(better, d, best_d); best_m = np.where(better, m, best_m)
    q = np.clip(np.round((x - best_m[..., None]) / np.where(best_d == 0, 1e-30, best_d)[..., None]), 0, 15)
    return (q * best_d[..., None] + best_m[..., None]).reshape(r, c)


FORMATS = [("q4_0", lambda w: q_sym(w, 32)), ("q4_K~", q_k), ("g64a", lambda w: q_asym(w, 64)),
           ("g128a", lambda w: q_asym(w, 128)), ("g64a*", lambda w: q_asym_opt(w, 64)),
           ("g128a*", lambda w: q_asym_opt(w, 128)), ("g256a*", lambda w: q_asym_opt(w, 256))]


def kind(name):
    n = re.sub(r"\.\d+\.", ".N.", name)
    n = re.sub(r"experts\.N\.", "experts.E.", n)
    return n


def main():
    d = sys.argv[1]
    rx = re.compile(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2] else re.compile(r"layers\.(0|1|2|3|17|38|39)\.")
    max_t = int(sys.argv[3]) if len(sys.argv) > 3 else 40
    max_rows = int(sys.argv[4]) if len(sys.argv) > 4 else 2048
    sh = shards(d)
    names = [k for k in sorted(sh) if rx.search(k) and len(sh[k][2]["shape"]) == 2 and sh[k][2]["shape"][1] % 256 == 0]
    # one tensor per kind first, then more layers of the same kinds
    seen, pick = set(), []
    for k in names:
        if kind(k) not in seen and not re.search(r"experts\.(?!0\.|1\.)\d+\.", k):
            seen.add(kind(k)); pick.append(k)
    pick = pick[:max_t]
    print(f"{len(sh)} tensors in {d}; testing {len(pick)} (2-D, cols % 256 == 0), up to {max_rows} rows each")
    print("relative RMS error ||W - Q(W)|| / ||W||")
    hdr = "   %-60s %12s " % ("tensor", "shape") + " ".join("%7s" % f for f, _ in FORMATS)
    print(hdr)
    agg = {f: [] for f, _ in FORMATS}
    for k in pick:
        w = load(sh[k], max_rows)
        if w is None:
            continue
        nw = np.sqrt((w.astype(np.float64) ** 2).sum()) + 1e-30
        errs = []
        for f, fn in FORMATS:
            e = np.sqrt(((w - fn(w)).astype(np.float64) ** 2).sum()) / nw
            errs.append(e); agg[f].append(e)
        print("   %-60s %12s " % (k[-60:], "x".join(map(str, sh[k][2]["shape"]))) + " ".join("%7.4f" % e for e in errs), flush=True)
    print("   %-60s %12s " % ("MEAN over tensors", "") + " ".join("%7.4f" % (np.mean(agg[f]) if agg[f] else float('nan')) for f, _ in FORMATS))
    print("   %-60s %12s " % ("relative to q4_0", "") + " ".join("%7.2f" % (np.mean(agg[f]) / np.mean(agg['q4_0']) if agg[f] else float('nan')) for f, _ in FORMATS))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# Count fp16 subnormal block scales (and q4_g64 mins) per tensor class in a GGUF: q4_0 d, q4_g64 d and m.
# A64FX converts subnormal fp16 inputs (FCVT/SVE FCVT) on a slow path unless FPCR.FZ16 is set.
# Usage (login node): ~/hfenv/bin/python a64fx/tools/subnorm.py FILE.gguf [REGEX]
import sys, re, collections
import numpy as np
sys.path.insert(0, 'gguf-py')
from gguf import GGUFReader
path = sys.argv[1]; rx = re.compile(sys.argv[2]) if len(sys.argv) > 2 else None
r = GGUFReader(path)
acc = collections.defaultdict(lambda: [0, 0, 0, 0, 0])   # blocks, d subnormal, d zero, m subnormal, m zero
for t in r.tensors:
    tn = t.tensor_type.name if hasattr(t.tensor_type, 'name') else str(t.tensor_type)
    if tn not in ('Q4_0', 'Q4_G64'): continue
    if rx and not rx.search(t.name): continue
    raw = np.asarray(t.data).view(np.uint8).reshape(-1)
    bs = 18 if tn == 'Q4_0' else 36
    blk = raw.reshape(-1, bs)
    d = blk[:, 0:2].copy().view(np.uint16).reshape(-1)
    cls = re.sub(r'blk\.\d+\.', '', t.name)
    a = acc[(tn, cls)]
    a[0] += d.size
    de = (d >> 10) & 0x1f; dm = d & 0x3ff
    a[1] += int(np.count_nonzero((de == 0) & (dm != 0))); a[2] += int(np.count_nonzero((d & 0x7fff) == 0))
    if tn == 'Q4_G64':
        m = blk[:, 2:4].copy().view(np.uint16).reshape(-1)
        me = (m >> 10) & 0x1f; mm = m & 0x3ff
        a[3] += int(np.count_nonzero((me == 0) & (mm != 0))); a[4] += int(np.count_nonzero((m & 0x7fff) == 0))
print(f"{path}")
print(f"  {'type':7s} {'tensor class':40s} {'blocks':>12s} {'d subn %':>9s} {'d zero %':>9s} {'m subn %':>9s} {'m zero %':>9s}")
for (tn, cls), a in sorted(acc.items(), key=lambda kv: -kv[1][0]):
    n = max(a[0], 1)
    print(f"  {tn:7s} {cls[:40]:40s} {a[0]:12d} {100*a[1]/n:9.4f} {100*a[2]/n:9.4f} {100*a[3]/n:9.4f} {100*a[4]/n:9.4f}")

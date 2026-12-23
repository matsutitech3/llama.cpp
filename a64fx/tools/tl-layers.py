#!/usr/bin/env python3
# Per-layer cost of one graph from a GGML_TL timeline CSV (pipeline stage balancing, PIPELINE-PLAN.md P0):
#   python3 tl-layers.py tl.csv
# Thread 0's rows: compute = col10 - col9, wait = col11 - col10 (us). A node belongs to layer L when its name ends in "-L";
# everything else is "other" (embedding, PLE gather, output head). Layers holding FLASH_ATTN_EXT are marked "attn".
import sys, re, collections
comp = collections.defaultdict(float); wait = collections.defaultdict(float); attn = set()
oth = collections.defaultdict(float); othn = collections.Counter()
span0 = None; span1 = None
for line in open(sys.argv[1]):
    if not line[:1].isdigit(): continue
    r = line.rstrip('\n').split(',')
    t0, t1, t2 = float(r[9]), float(r[10]), float(r[11])
    span0 = t0 if span0 is None else min(span0, t0); span1 = t2 if span1 is None else max(span1, t2)
    if r[0] != '0': continue
    m = re.search(r'-(\d+)(?: \([^)]*\))*$', r[3])   # 'name-L', also 'name-L (reshaped)' and the like
    key = int(m.group(1)) if m else 'other'
    comp[key] += t1 - t0; wait[key] += t2 - t1
    if r[2] == 'FLASH_ATTN_EXT' and m: attn.add(key)
    if not m:
        g = (r[2], re.sub(r'\d+', '#', r[3])); oth[g] += t2 - t0; othn[g] += 1
tot = sum(comp.values()) + sum(wait.values())
print('   graph span %.1f ms; thread 0 compute+wait %.1f ms' % ((span1 - span0) / 1000, tot / 1000))
print('   layer  type   compute_ms  wait_ms  total_ms  cum_%')
cum = 0.0
keys = sorted([k for k in comp if k != 'other']) + (['other'] if 'other' in comp else [])
for k in keys:
    t = comp[k] + wait[k]; cum += t
    print('   %5s  %-5s  %10.2f  %7.2f  %8.2f  %5.1f' % (k, 'attn' if k in attn else ('' if k == 'other' else 'gdn'), comp[k] / 1000, wait[k] / 1000, t / 1000, 100 * cum / tot))
if oth:
    print('   "other" by op and name pattern (thread 0, compute + wait):')
    for g, t in sorted(oth.items(), key=lambda x: -x[1])[:14]:
        print('     %-22s %-40s %4d nodes %8.2f ms' % (g[0], g[1][:40], othn[g], t / 1000))

#!/usr/bin/env python3
# Summarize a GGML_PMU=1 CSV (ggml-cpu.c pmu_dump): per node label, all threads' work and barrier time with cycles, instructions,
# backend / frontend stall cycles. Prints the effective clock (cycles / ns), IPC and the stall share per label and in total, and a
# clock-scaling split: cycles not stalled on the backend scale with the core clock, backend-stall cycles mostly do not (memory).
# usage: pmusum.py file.csv [graphs]   (graphs: decode graphs counted, to print per-token numbers)
import sys, csv, collections

fn = sys.argv[1]
graphs = None
rows = []
with open(fn) as f:
    for line in f:
        if line.startswith('#'):
            for kv in line[1:].split():
                if kv.startswith('graphs='): graphs = int(kv.split('=')[1])
                if kv.startswith('skip='): skip = int(kv.split('=')[1])
            continue
        rows.append(line.rstrip('\n'))
r = csv.reader(rows)
hdr = next(r)
agg = collections.defaultdict(lambda: [0, 0.0, 0, 0, 0, 0])   # calls, ns, cycles, instr, stall_be, stall_fe
for row in r:
    if len(row) < 11: continue
    node, label, calls, part, ns, cyc, ins, sbe, sfe = row[0], row[1], int(row[2]), row[3], float(row[4]), int(row[5]), int(row[6]), int(row[7]), int(row[8])
    if part not in ('work', 'barrier'): continue
    key = (label.split('#')[0][:60], part)
    a = agg[key]; a[0] += calls; a[1] += ns; a[2] += cyc; a[3] += ins; a[4] += sbe; a[5] += sfe
ntok = None
if len(sys.argv) > 2: ntok = int(sys.argv[2])
elif graphs is not None: ntok = graphs - (skip if 'skip' in dir() else 0)
print("%-62s %-7s %10s %6s %5s %7s %7s" % ("label", "part", "ms(thr-sum)", "GHz", "IPC", "be-stl%", "fe-stl%"))
tot = collections.defaultdict(lambda: [0.0, 0, 0, 0, 0])
for (label, part), a in sorted(agg.items(), key=lambda kv: -kv[1][1])[:40]:
    ghz = a[2] / a[1] if a[1] else 0
    print("%-62s %-7s %10.1f %6.2f %5.2f %7.1f %7.1f" % (label, part, a[1] / 1e6, ghz, a[3] / max(a[2], 1), 100.0 * a[4] / max(a[2], 1), 100.0 * a[5] / max(a[2], 1)))
for (label, part), a in agg.items():
    t = tot[part]; t[0] += a[1]; t[1] += a[2]; t[2] += a[3]; t[3] += a[4]; t[4] += a[5]
for part in ('work', 'barrier'):
    t = tot[part]
    if not t[0]: continue
    print("TOTAL %-7s thread-sum %.1f ms, %.3f GHz effective, IPC %.2f, backend stall %.1f%%, frontend stall %.1f%%" %
          (part, t[0] / 1e6, t[1] / t[0], t[2] / max(t[1], 1), 100.0 * t[3] / max(t[1], 1), 100.0 * t[4] / max(t[1], 1)))
w = tot['work']
if w[1]:
    core = (w[1] - w[3]) / w[1]
    print("work cycles not stalled on the backend (scale with the clock): %.1f%%; backend-stall cycles (memory, mostly fixed in ns): %.1f%%" % (100 * core, 100 * (1 - core)))

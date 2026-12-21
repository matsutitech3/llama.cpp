#!/usr/bin/env python3
# Summarize a GGML_TL timeline CSV: per-op totals on thread 0 (compute / wait), then the slowest nodes by their slowest
# thread's compute time, with name, shape and source type. Usage: tl-top.py FILE [N_TOP_NODES]
import sys, collections

rows = [l.rstrip('\n').split(',') for l in open(sys.argv[1]) if not l.startswith('#') and not l.startswith('ith')]
ntop = int(sys.argv[2]) if len(sys.argv) > 2 else 10
if not rows:
    print('   (empty timeline)'); sys.exit(0)
span = max(float(r[11]) for r in rows) - min(float(r[9]) for r in rows)
t0 = [r for r in rows if r[0] == '0']
print('   graph span %.2f ms, nodes (thread 0) %d' % (span / 1000, len(t0)))
agg = collections.OrderedDict()
for r in t0:
    a = agg.setdefault(r[2], [0, 0.0, 0.0]); a[0] += 1; a[1] += float(r[10]) - float(r[9]); a[2] += float(r[11]) - float(r[10])
for k, a in sorted(agg.items(), key=lambda kv: -(kv[1][1] + kv[1][2]))[:12]:
    print('   %-20s n=%4d comp %9.2f  wait %8.2f ms  (%4.1f%%)' % (k, a[0], a[1] / 1000, a[2] / 1000, 100 * (a[1] + a[2]) / span))
# per node: slowest thread's compute, how many threads did work, the node's identity
node = {}
for r in rows:
    c = float(r[10]) - float(r[9])
    n = node.setdefault(int(r[1]), {'op': r[2], 'name': r[3], 'shape': '%s,%s,%s' % (r[4], r[5], r[6]), 'src0': r[7], 'max': 0.0, 'busy': 0, 'tmax': '-'})
    if c > n['max']: n['max'] = c; n['tmax'] = r[0]
    if c > 5.0: n['busy'] += 1
print('   slowest nodes (by slowest thread):')
for i, n in sorted(node.items(), key=lambda kv: -kv[1]['max'])[:ntop]:
    print('     #%-5d %-18s %-28s %-16s %-6s max %8.2f ms (t%s), %2d threads > 5 us' % (i, n['op'], n['name'][:28], n['shape'], n['src0'], n['max'] / 1000, n['tmax'], n['busy']))

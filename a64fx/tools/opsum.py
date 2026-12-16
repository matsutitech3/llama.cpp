#!/usr/bin/env python3
# Per-token decode budget from one GGML_OP_PROF block (stdin): where the graph wall goes.
#   compute by category, barrier wait, and the residual (wall - compute - wait) = per-node executor cost not inside any op,
#   bytes moved by matmuls (from the GB/s column) vs the time a STREAM-rate read of them would take.
# Usage: ... | python3 opsum.py [stream_GBps]
import re, sys
bw = float(sys.argv[1]) if len(sys.argv) > 1 else 830.0
txt = sys.stdin.read().splitlines()
hdr = [l for l in txt if 'GGML_OP_PROF (thread 0)' in l]
grp = [l for l in txt if 'per decode graph: wall in' in l]
pct = [l for l in txt if 'per decode graph wall:' in l]
if not hdr or not grp:
    print("   no GGML_OP_PROF block"); sys.exit(0)
comp_all, wait_all = map(float, re.search(r'compute ([\d.]+) ms, barrier-wait ([\d.]+) ms', hdr[-1]).groups())
m = re.search(r'wall in ggml_graph_compute (\d+) us, host gap between graphs (\d+) us \((\d+) graphs\)', grp[-1])
wall_us, gap_us, ng = int(m.group(1)), int(m.group(2)), int(m.group(3))
rows = []
for l in txt:
    r = re.match(r'\s*(\S.*?\])\s+([\d.]+)\s+([\d.]+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)\s*$', l)
    if r: rows.append((r.group(1), float(r.group(2)), float(r.group(3)), int(r.group(4)), float(r.group(7))))
cat = {}
def key(name):
    op = name.split('[')[0]
    if op == 'MUL_MAT_ID': return 'MoE matmul'
    if op == 'MUL_MAT': return 'dense matmul'
    if op.startswith('CUSTOM') or 'ENGINE' in op or 'sdot' in name: return 'engines (CUSTOM)'
    if op in ('FLASH_ATTN_EXT', 'LIGHTNING_INDEXER', 'TOP_K', 'TOP_K_MASK', 'ROPE'): return 'attention'
    if op in ('GATED_DELTA_NET', 'DCONV_CAUSAL', 'SSM_CONV'): return 'delta-net'
    if op == 'GET_ROWS': return 'gathers (PLE, embd)'
    return 'small ops'
mb = 0.0; listed_c = listed_w = 0.0; ncalls = 0
for name, c, w, n, gbs in rows:
    k = key(name); a = cat.setdefault(k, [0.0, 0.0, 0])
    a[0] += c / ng; a[1] += w / ng; a[2] += n / ng
    listed_c += c; listed_w += w; ncalls += n
    if name.startswith('MUL_MAT'): mb += gbs * c / ng   # GB/s x ms = MB
wall = wall_us / 1000.0
print("   per token (%d graphs): wall %.2f ms + host gap %.2f ms; thread 0 compute %.2f ms, barrier wait %.2f ms, residual %.2f ms" %
      (ng, wall, gap_us / 1000.0, comp_all / ng, wait_all / ng, wall - comp_all / ng - wait_all / ng))
if pct: print("  " + pct[-1].strip().strip("=").strip())
print("   listed rows cover %.2f ms compute + %.2f ms wait, %d calls per token" % (listed_c / ng, listed_w / ng, ncalls / ng))
for k, (c, w, n) in sorted(cat.items(), key=lambda kv: -kv[1][0] - kv[1][1]):
    print("     %-22s compute %6.2f ms  wait %5.2f ms  calls %6.0f  (%.1f us/call)" % (k, c, w, n, 1000.0 * (c + w) / max(n, 1)))
print("   matmul bytes per token ~%.0f MB: %.2f ms at %.0f GB/s (the bandwidth floor of the token)" % (mb, mb / bw, bw))

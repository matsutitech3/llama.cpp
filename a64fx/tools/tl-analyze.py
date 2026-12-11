#!/usr/bin/env python3
# Analysis of the ggml-cpu deep-profiling dumps (no third-party modules).
#   timeline (GGML_TL=K):  tl-analyze.py tl  <ggml-tl.csv>
#   counters (GGML_PMU=1): tl-analyze.py pmu <ggml-pmu.csv> [nth]
# Timeline accounting per node (all threads sync at the barrier that ends a node, so node spans tile the graph):
#   span      = end of this node's barrier (last thread out) - end of the previous node's barrier
#   useful    = mean over ALL threads of own work time (an idle thread counts 0)  -> what perfect balance would take
#   imbalance = slowest thread's work - useful                                     -> load imbalance / serial work
#   sync      = span - slowest thread's work                                       -> barrier latency, exit skew, dispatch
import csv, sys
from collections import defaultdict


def tl(path):
    meta = open(path).readline()
    rows = list(csv.DictReader(l for l in open(path) if not l.startswith('#')))
    nth = int(meta.split('nth=')[1].split()[0])
    nodes = defaultdict(list)
    for r in rows:
        nodes[int(r['node'])].append(r)
    order = sorted(nodes, key=lambda n: max(float(r['t2_us']) for r in nodes[n]))
    prev_end = 0.0
    recs = []
    for n in order:
        rs = nodes[n]
        w = [float(r['t1_us']) - float(r['t0_us']) for r in rs]
        end = max(float(r['t2_us']) for r in rs)
        span = end - prev_end
        prev_end = end
        wmax = max(w)
        useful = sum(w) / nth
        active = sum(1 for x in w if x > 0.2)
        f = int(rs[0]['flags'])
        kind = 'tiny' if f & 1 else 'batched' if f & 2 else 'fused' if f & 4 else ''
        op = rs[0]['op'] + ('[' + rs[0]['src0type'] + ']' if rs[0]['op'].startswith('MUL_MAT') else '')
        recs.append(dict(node=n, op=op, name=rs[0]['name'], kind=kind, span=span, useful=useful, imb=wmax - useful,
                         sync=span - wmax, active=active, ne=rs[0]['ne0'] + 'x' + rs[0]['ne1'] + 'x' + rs[0]['ne2'],
                         work=[(int(r['ith']), x) for r, x in zip(rs, w)]))
    tot = sum(r['span'] for r in recs)
    U = sum(r['useful'] for r in recs); I = sum(r['imb'] for r in recs); S = sum(r['sync'] for r in recs)
    print(f"== timeline: {len(recs)} nodes executed, {nth} threads, graph wall {tot/1000:.3f} ms")
    print(f"   useful (perfectly balanced work) {U/1000:8.3f} ms  {100*U/tot:5.1f}%")
    print(f"   imbalance (slowest - mean work)  {I/1000:8.3f} ms  {100*I/tot:5.1f}%")
    print(f"   sync (barrier, skew, dispatch)   {S/1000:8.3f} ms  {100*S/tot:5.1f}%")
    by = defaultdict(lambda: [0, 0.0, 0.0, 0.0, 0.0, 0])
    for r in recs:
        k = r['op'] + ('|' + r['kind'] if r['kind'] else '')
        b = by[k]; b[0] += 1; b[1] += r['span']; b[2] += r['useful']; b[3] += r['imb']; b[4] += r['sync']; b[5] += r['active']
    print("\n== by op (sorted by span)\n   op                                   nodes   span_ms  useful_ms  imbal_ms   sync_ms  us/node  avg_active")
    for k, b in sorted(by.items(), key=lambda kv: -kv[1][1])[:30]:
        print(f"   {k:36s} {b[0]:6d} {b[1]/1000:9.3f} {b[2]/1000:10.3f} {b[3]/1000:9.3f} {b[4]/1000:9.3f} {b[1]/b[0]:8.2f} {b[5]/b[0]:9.1f}")
    print("\n== node span histogram (how much time goes to nodes of each size)")
    edges = [0, 2, 5, 10, 20, 50, 200, 1e12]
    for lo, hi in zip(edges, edges[1:]):
        sel = [r for r in recs if lo <= r['span'] < hi]
        if sel:
            print(f"   {lo:5.0f}-{hi if hi < 1e11 else float('inf'):>5} us: {len(sel):5d} nodes  {sum(r['span'] for r in sel)/1000:8.3f} ms  sync {sum(r['sync'] for r in sel)/1000:7.3f} ms  useful {sum(r['useful'] for r in sel)/1000:7.3f} ms")
    syncs = sorted(r['sync'] for r in recs if r['kind'] != 'tiny')
    if syncs:
        print(f"\n== sync per barriered node: median {syncs[len(syncs)//2]:.2f} us, p10 {syncs[len(syncs)//10]:.2f}, p90 {syncs[9*len(syncs)//10]:.2f}, n={len(syncs)}")
    # per thread and per CMG (12 threads each at 48)
    wt = defaultdict(float)
    for r in recs:
        for ith, x in r['work']:
            wt[ith] += x
    g = max(1, nth // 4)
    print("\n== work per thread (ms): " + " ".join(f"{wt[t]/1000:.2f}" for t in range(nth)))
    print("== work per CMG group (ms, mean of its threads): " + "  ".join(f"g{c}: {sum(wt[t] for t in range(c*g, min(nth,(c+1)*g)))/g/1000:.3f}" for c in range((nth + g - 1)//g)))
    # thread 0 path: what fills its time between and around nodes (the serial tiny chains run here)
    t0rows = sorted(((int(r['node']), float(r['t0_us']), float(r['t1_us']), float(r['t2_us']), int(r['flags'])) for r in rows if r['ith'] == '0'), key=lambda x: x[1])
    gap = defaultdict(float); work = defaultdict(float); post = defaultdict(float); cnt = defaultdict(int)
    prev_t2 = t0rows[0][1] if t0rows else 0.0
    for n, a, b, c, f in t0rows:
        k = 'tiny' if f & 1 else 'batched' if f & 2 else 'fused' if f & 4 else 'plain'
        gap[k] += a - prev_t2; work[k] += b - a; post[k] += c - b; cnt[k] += 1; prev_t2 = c
    T = sum(gap.values()) + sum(work.values()) + sum(post.values())
    print(f"\n== thread 0 time split ({T/1000:.3f} ms): gap = loop overhead before the node starts, work = compute incl. dispatch/fusion/prefetch, post = after work (barrier or next-node checks)")
    print("   kind       nodes   gap_ms  work_ms  post_ms   gap_us/node  work_us/node  post_us/node")
    for k in sorted(cnt, key=lambda k: -(gap[k] + work[k] + post[k])):
        print(f"   {k:9s} {cnt[k]:6d} {gap[k]/1000:8.3f} {work[k]/1000:8.3f} {post[k]/1000:8.3f} {gap[k]/cnt[k]:12.2f} {work[k]/cnt[k]:13.2f} {post[k]/cnt[k]:13.2f}")
    # tiny chains on thread 0: maximal runs of consecutive tiny nodes, ending at the barrier of their last node
    oprow = {int(r['node']): r for r in rows if r['ith'] == '0'}
    chains = []; cur = []
    for n, a, b, c, f in t0rows:
        if f & 1:
            cur.append((n, a, b, c))
        elif cur:
            chains.append(cur); cur = []
    if cur:
        chains.append(cur)
    if chains:
        tot_c = sum(ch[-1][3] - ch[0][1] for ch in chains)
        lens = sorted(len(ch) for ch in chains)
        print(f"== tiny chains on thread 0: {len(chains)} chains, {sum(lens)} nodes, length median {lens[len(lens)//2]} max {lens[-1]}, total {tot_c/1000:.3f} ms (start of first node to end of last node incl. its barrier)")
        sig = defaultdict(lambda: [0, 0.0])
        for ch in chains:
            k = '>'.join(oprow[n]['op'] + '(' + oprow[n]['ne0'] + 'x' + oprow[n]['ne1'] + ')' for n, *_ in ch)
            sig[k][0] += 1; sig[k][1] += ch[-1][3] - ch[0][1]
        print("   count  total_ms  us/chain  chain")
        for k, v in sorted(sig.items(), key=lambda kv: -kv[1][1])[:14]:
            print(f"   {v[0]:5d} {v[1]/1000:9.3f} {v[1]/v[0]:9.2f}  {k[:150]}")
        per = defaultdict(lambda: [0, 0.0, 0.0])
        for ch in chains:
            for n, a, b, c in ch:
                o = oprow[n]['op']; per[o][0] += 1; per[o][1] += b - a; per[o][2] += c - b
        print("   tiny op on thread 0: nodes, work us/node, post us/node: " + ";  ".join(f"{o} {v[0]} {v[1]/v[0]:.2f} {v[2]/v[0]:.2f}" for o, v in sorted(per.items(), key=lambda kv: -(kv[1][1] + kv[1][2]))))
    # other threads: how long they wait in total for thread 0 and for each other
    oth = defaultdict(float)
    for r in rows:
        if r['ith'] != '0':
            oth[int(r['ith'])] += float(r['t2_us']) - float(r['t1_us'])
    if oth:
        v = sorted(oth.values())
        print(f"== other threads, time in barriers per thread: min {v[0]/1000:.3f} ms, median {v[len(v)//2]/1000:.3f} ms, max {v[-1]/1000:.3f} ms")

    print("\n== top 20 nodes by imbalance + sync\n   node  op                         name                       ne                 span_us  useful   imbal    sync  active")
    for r in sorted(recs, key=lambda r: -(r['imb'] + r['sync']))[:20]:
        print(f"   {r['node']:5d} {r['op']:26s} {r['name'][:26]:26s} {r['ne']:18s} {r['span']:7.1f} {r['useful']:7.1f} {r['imb']:7.1f} {r['sync']:7.1f} {r['active']:5d}")


def pmu(path, nth):
    rows = list(csv.DictReader(l for l in open(path) if not l.startswith('#')))
    if rows and 'itlb_walk' in rows[0]:
        return pmu2(rows, nth)
    by = defaultdict(lambda: defaultdict(float))
    for r in rows:
        lab = r['label'].split('|')
        shape = (' M=' + lab[3].split('x')[0]) if lab[0].startswith('MUL_MAT') else ''
        k = lab[0] + '[' + lab[1] + ']' + shape + ('|' + lab[4] if len(lab) > 4 else '') + ('|bar' if r['part'] == 'barrier' else '')
        b = by[k]
        for f in ('calls', 'ns_sum_threads', 'cycles', 'instr', 'stall_be', 'stall_fe', 'l1d_refill', 'l2d_refill'):
            b[f] += float(r[f])
    print(f"== hardware counters by op ({nth} threads; ms = summed thread time / nth; GB/s from L2D refills x 256 B)")
    print("   op                                   calls      ms    IPC  stall_be  stall_fe  L1refill/kinstr  L2 GB    GB/s")
    tot = sum(b['ns_sum_threads'] for b in by.values())
    for k, b in sorted(by.items(), key=lambda kv: -kv[1]['ns_sum_threads'])[:34]:
        cyc = max(b['cycles'], 1)
        ms = b['ns_sum_threads'] / nth / 1e6
        gb = b['l2d_refill'] * 256 / 1e9
        print(f"   {k:36s} {b['calls']:6.0f} {ms:8.2f} {b['instr']/cyc:6.2f} {b['stall_be']/cyc:8.2f} {b['stall_fe']/cyc:9.2f} {1000*b['l1d_refill']/max(b['instr'],1):15.1f} {gb:7.2f} {gb/max(ms,1e-9)*1000:7.1f}")
    print(f"   (total {tot/nth/1e6:.2f} ms of thread time per thread)")


def pmu2(rows, nth):
    # GGML_PMU=2: instruction-cache refills and TLB walks per op (per thread, per call) and per 1000 instructions
    by = defaultdict(lambda: defaultdict(float))
    for r in rows:
        lab = r['label'].split('|')
        shape = (' M=' + lab[3].split('x')[0]) if lab[0].startswith('MUL_MAT') else ''
        k = lab[0] + '[' + lab[1] + ']' + shape + ('|' + lab[4] if len(lab) > 4 else '') + ('|bar' if r['part'] == 'barrier' else '')
        b = by[k]
        for f in ('calls', 'ns_sum_threads', 'cycles', 'instr', 'l1i_refill', 'l1i_tlb_refill', 'dtlb_walk', 'itlb_walk'):
            b[f] += float(r[f])
    print(f"== instruction cache and TLB by op ({nth} threads; per call = per thread per call; tiny work = thread 0 alone)")
    print("   op                                   calls      ms    IPC  cyc/call  L1I_refill/call  L1I_TLB/call  DTLB_walk/call  ITLB_walk/call  L1I_refill/kinstr")
    for k, b in sorted(by.items(), key=lambda kv: -kv[1]['ns_sum_threads'])[:34]:
        c = max(b['calls'], 1) * (1 if ('|tiny' in k and not k.endswith('|bar')) else nth)   # tiny work runs on thread 0 only
        print(f"   {k:36s} {b['calls']:6.0f} {b['ns_sum_threads']/nth/1e6:8.2f} {b['instr']/max(b['cycles'],1):6.2f} {b['cycles']/c:9.0f} {b['l1i_refill']/c:16.1f} {b['l1i_tlb_refill']/c:13.2f} {b['dtlb_walk']/c:15.2f} {b['itlb_walk']/c:15.2f} {1000*b['l1i_refill']/max(b['instr'],1):18.1f}")


if __name__ == '__main__':
    if sys.argv[1] == 'tl':
        tl(sys.argv[2])
    else:
        pmu(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 48)

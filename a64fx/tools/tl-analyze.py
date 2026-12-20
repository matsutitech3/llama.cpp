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
    # any GGML_PMU set: columns after 'instr' are the set's events. Parts: work/barrier summed over all threads, and
    # work_t0/barrier_t0 for thread 0 alone (tiny nodes run on thread 0 only, so read their _t0 rows).
    rows = list(csv.DictReader(l for l in open(path) if not l.startswith('#')))
    if not rows:
        return
    evs = [c for c in rows[0].keys() if c not in ('node', 'label', 'calls', 'part', 'ns_sum_threads', 'cycles', 'instr')]
    by = defaultdict(lambda: defaultdict(float)); t0 = {}
    for r in rows:
        lab = r['label'].split('|')
        shape = (' M=' + lab[3].split('x')[0]) if lab[0].startswith('MUL_MAT') else ''
        part = {'work': '', 'barrier': '|bar', 'work_t0': '|t0', 'barrier_t0': '|bar|t0'}[r['part']]
        k = lab[0] + '[' + lab[1] + ']' + shape + ('|' + lab[4] if len(lab) > 4 else '') + part
        t0[k] = r['part'].endswith('t0')
        b = by[k]
        for f in ['calls', 'ns_sum_threads', 'cycles', 'instr'] + evs:
            b[f] += float(r[f])
    print(f"== hardware counters by op ({nth} threads). Rows without |t0: per thread per call, ms = thread time / nth.")
    print("   Rows with |t0: thread 0 alone, per call, ms = thread 0 time. stall_* = fraction of cycles; others = count per call.")
    hdr = ''.join(f"{e:>15s}" for e in evs)
    print(f"   {'op':40s} {'calls':>6s} {'ms':>8s} {'IPC':>5s} {'cyc/call':>9s}{hdr}" + ("    GB/s" if 'l2d_refill' in evs else ''))
    keys = sorted(by, key=lambda k: -(by[k]['ns_sum_threads'] / (1 if t0[k] else nth)))
    for k in keys[:46]:
        b = by[k]; div = max(b['calls'], 1) * (1 if t0[k] else nth); ms = b['ns_sum_threads'] / (1 if t0[k] else nth) / 1e6
        cols = ''.join(f"{(b[e] / max(b['cycles'], 1)) if e.startswith('stall') else (b[e] / div):15.2f}" for e in evs)
        gbs = f" {b['l2d_refill'] * 256 / 1e9 / max(ms, 1e-9) * 1000 * (1 if t0[k] else 1):7.1f}" if 'l2d_refill' in evs else ''
        print(f"   {k:40s} {b['calls']:6.0f} {ms:8.2f} {b['instr'] / max(b['cycles'], 1):5.2f} {b['cycles'] / div:9.0f}{cols}{gbs}")


def join(pmu_path, ops):
    # thread 0's counters per node (work_t0 rows), with the node name and shape from the label: which exact nodes carry the
    # instructions / cycles of an op class
    rows = [r for r in csv.DictReader(l for l in open(pmu_path) if not l.startswith('#')) if r['part'] == 'work_t0']
    evs = [c for c in rows[0].keys() if c not in ('node', 'label', 'calls', 'part', 'ns_sum_threads', 'cycles', 'instr')] if rows else []
    sel = [r for r in rows if r['label'].split('|')[0] in ops and float(r['calls']) > 0]
    sel.sort(key=lambda r: -float(r['cycles']) / float(r['calls']))
    print(f"== thread 0, per call, nodes of {','.join(ops)}")
    print(f"   {'node':>5s} {'name':30s} {'shape':13s} {'kind':7s} {'src0':5s} {'calls':>6s} {'instr':>7s} {'cycles':>7s} {'IPC':>5s}" + ''.join(f"{e[:12]:>13s}" for e in evs))
    for r in sel[:60]:
        lab = r['label'].split('|') + ['', '', '', '', '']
        c = float(r['calls']); cyc = float(r['cycles']) / c; ins = float(r['instr']) / c
        print(f"   {int(r['node']):5d} {lab[2][:30]:30s} {lab[3]:13s} {lab[4] or 'plain':7s} {lab[1]:5s} {c:6.0f} {ins:7.0f} {cyc:7.0f} {ins / max(cyc, 1):5.2f}" + ''.join(f"{float(r[e]) / (float(r['cycles']) if e.startswith('stall') else c):13.2f}" for e in evs))

def tl_byop(path):
    rows = list(csv.DictReader(l for l in open(path) if not l.startswith('#')))
    nodes = defaultdict(list)
    for r in rows:
        nodes[int(r['node'])].append(r)
    order = sorted(nodes, key=lambda n: max(float(r['t2_us']) for r in nodes[n]))
    prev_end, by, wall = 0.0, defaultdict(float), 0.0
    for n in order:
        rs = nodes[n]
        end = max(float(r['t2_us']) for r in rs)
        op = rs[0]['op'] + ('[' + rs[0]['src0type'] + ']' if rs[0]['op'].startswith('MUL_MAT') else '')
        by[op] += end - prev_end; wall += end - prev_end; prev_end = end
    return by, wall


def tldiff(pa, pb, top=15):
    # per-op span of two timelines of the same graph (A, B), largest differences first
    a, wa = tl_byop(pa); b, wb = tl_byop(pb)
    print(f"== graph wall A {wa/1000:.3f} ms, B {wb/1000:.3f} ms, B - A {(wb - wa)/1000:+.3f} ms; per op span (ms), largest |B - A| first")
    for k in sorted(set(a) | set(b), key=lambda k: -abs(b.get(k, 0) - a.get(k, 0)))[:top]:
        print(f"   {k:30s} A {a.get(k, 0)/1000:9.3f}  B {b.get(k, 0)/1000:9.3f}  B-A {(b.get(k, 0) - a.get(k, 0))/1000:+8.3f}")



def seq(path, layer):
    """nodes of one layer in execution order: kind, op, name, shape, span / useful / imbalance / sync (us), active threads"""
    meta = open(path).readline()
    rows = list(csv.DictReader(l for l in open(path) if not l.startswith('#')))
    nth = int(meta.split('nth=')[1].split()[0])
    nodes = defaultdict(list)
    for r in rows: nodes[int(r['node'])].append(r)
    order = sorted(nodes, key=lambda n: max(float(r['t2_us']) for r in nodes[n]))
    prev_end = None; out = []
    import re as _re
    tag = _re.compile(r'-(\d+)$')
    cur_layer = None
    for n in order:
        rs = nodes[n]
        end = max(float(r['t2_us']) for r in rs)
        start = min(float(r['t0_us']) for r in rs)
        if prev_end is None: prev_end = start
        w = [float(r['t1_us']) - float(r['t0_us']) for r in rs]
        span = end - prev_end; prev_end = end
        m = tag.search(rs[0]['name'])
        if m: cur_layer = int(m.group(1))
        if cur_layer != layer: continue
        f = int(rs[0]['flags'])
        kind = 'tiny' if f & 1 else 'batch' if f & 2 else 'fused' if f & 4 else ''
        useful = sum(w) / nth; wmax = max(w)
        out.append((n, kind, rs[0]['op'] + ('[' + rs[0]['src0type'] + ']' if rs[0]['op'].startswith('MUL_MAT') else ''), rs[0]['name'],
                    rs[0]['ne0'] + 'x' + rs[0]['ne1'] + 'x' + rs[0]['ne2'], span, useful, wmax - useful, span - wmax, sum(1 for x in w if x > 0.2)))
    tot = sum(o[5] for o in out)
    print(f"== layer {layer}: {len(out)} nodes, {tot:.1f} us (useful {sum(o[6] for o in out):.1f}, imbalance {sum(o[7] for o in out):.1f}, sync {sum(o[8] for o in out):.1f})")
    print("   node  kind   op                       name                         ne              span   useful    imbal     sync  act")
    for o in out:
        print(f"   {o[0]:5d} {o[1]:6s} {o[2][:24]:24s} {o[3][:28]:28s} {o[4][:14]:14s} {o[5]:7.1f} {o[6]:8.1f} {o[7]:8.1f} {o[8]:8.1f} {o[9]:4d}")


def chk(a_path, b_path, tol=1e-4):
    """align two GGML_CHK dumps by node name (names ending in -<layer> or explicit names; generic node_<n> skipped), print the
    first nodes whose sum / sum of squares differ beyond tol (relative), and per-layer max differences"""
    import re as _re
    def load(p):
        out = {}; order = []
        for r in csv.DictReader(open(p)):
            nm = r['name']
            if nm.startswith('node_') or '(view)' in nm or '(reshaped)' in nm or '(permuted)' in nm or '(transposed)' in nm: continue
            key = nm
            k = 1
            while key in out: k += 1; key = f"{nm}#{k}"
            out[key] = (int(r['idx']), r['op'], float(r['sum']), float(r['sumsq']), float(r['first']), r['ne0'] + 'x' + r['ne1'] + 'x' + r['ne2'])
            order.append(key)
        return out, order
    A, oa = load(a_path); B, _ = load(b_path)
    common = [k for k in oa if k in B]
    onlyA = [k for k in oa if k not in B]; onlyB = [k for k in B if k not in A]
    print(f"== chk: {len(common)} named nodes in both, {len(onlyA)} only in A, {len(onlyB)} only in B")
    if onlyA[:8]: print("   only in A: " + ", ".join(onlyA[:8]))
    if onlyB[:8]: print("   only in B: " + ", ".join(onlyB[:8]))
    def rel(x, y): return abs(x - y) / max(abs(x), abs(y), 1e-12)
    bad = 0
    print("   first divergent nodes (A order): name, op, shape, rel diff of sum / sumsq / first")
    for k in common:
        a, b = A[k], B[k]
        d = max(rel(a[3], b[3]), rel(a[2], b[2]) if abs(a[2]) > 1e-3 * (a[3] ** 0.5) else 0.0)
        if d > tol:
            bad += 1
            if bad <= 15:
                print(f"   {k[:34]:34s} {a[1][:16]:16s} {a[5]:16s} {rel(a[2], b[2]):9.2e} {rel(a[3], b[3]):9.2e} {rel(a[4], b[4]):9.2e}")
    print(f"   {bad} of {len(common)} named nodes differ beyond {tol}")

def around(path, pat):
    """Nodes whose op[src0type] or name contains pat: the 2 nodes before them, the arrival skew of the threads (t0 - previous
    node's last barrier exit), work min / median / max and thread 0's work, span; then the mean over the matching nodes."""
    rows = list(csv.DictReader(l for l in open(path) if not l.startswith('#')))
    nodes = defaultdict(list)
    for r in rows: nodes[int(r['node'])].append(r)
    order = sorted(nodes, key=lambda n: max(float(r['t2_us']) for r in nodes[n]))
    end = {n: max(float(r['t2_us']) for r in nodes[n]) for n in order}
    def desc(n):
        r0 = nodes[n][0]
        return '%s%s %s %sx%s' % (r0['op'], '[' + r0['src0type'] + ']' if r0['op'].startswith('MUL_MAT') else '', r0['name'][:28], r0['ne0'], r0['ne1'])
    hits = [i for i, n in enumerate(order) if pat in desc(order[i])]
    acc = defaultdict(list)
    for i in hits[:12]:
        n = order[i]; pe = end[order[i - 1]] if i > 0 else 0.0
        rs = nodes[n]
        arr = sorted(float(r['t0_us']) - pe for r in rs); w = sorted(float(r['t1_us']) - float(r['t0_us']) for r in rs)
        w0 = [float(r['t1_us']) - float(r['t0_us']) for r in rs if r['ith'] == '0']
        span = end[n] - pe
        print('-- %s   span %.1f us' % (desc(n), span))
        for j in (2, 1):
            if i - j >= 0:
                m = order[i - j]; ps = end[order[i - j - 1]] if i - j > 0 else 0.0
                print('     prev-%d: %-60s span %.1f us' % (j, desc(m), end[m] - ps))
        print('     arrival skew us: min %.1f med %.1f max %.1f | work us: min %.1f med %.1f max %.1f | thread 0 work %.1f | threads %d'
              % (arr[0], arr[len(arr)//2], arr[-1], w[0], w[len(w)//2], w[-1], w0[0] if w0 else -1, len(rs)))
        for k, v in (('span', span), ('arr_max', arr[-1]), ('w_max', w[-1]), ('w0', w0[0] if w0 else 0)): acc[k].append(v)
    if acc:
        print('== mean over %d matching nodes: ' % len(acc['span']) + '  '.join('%s %.1f' % (k, sum(v)/len(v)) for k, v in acc.items()))

if __name__ == '__main__':
    if sys.argv[1] == 'tl':
        tl(sys.argv[2])
    elif sys.argv[1] == 'around':
        around(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == 'tldiff':
        tldiff(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == 'chk':
        chk(sys.argv[2], sys.argv[3], float(sys.argv[4]) if len(sys.argv) > 4 else 1e-4)
    elif sys.argv[1] == 'seq':
        for L in sys.argv[3].split(','): seq(sys.argv[2], int(L))
    elif sys.argv[1] == 'join':
        join(sys.argv[2], sys.argv[3].split(',') if len(sys.argv) > 3 else ['MUL', 'ADD', 'SOFT_MAX'])
    else:
        pmu(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 48)

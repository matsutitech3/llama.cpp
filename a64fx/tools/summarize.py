#!/usr/bin/env python3
"""Summarize a phase0 result directory into summary.md (standard library only).

  python3 summarize.py <OUT dir> [--hbm-usable-gib 28] [--ghz 2.2]

Judges every decode shape by achieved GB/s against the measured read ceiling and every
prefill shape by achieved TOPS against the measured SDOT plateau (handoff sec. 3, item 1).
"""
import csv, glob, os, re, sys, statistics

def rows(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [r for r in csv.DictReader(l for l in f if not l.startswith('#'))]

def main():
    out = sys.argv[1]
    hbm = float(sys.argv[sys.argv.index('--hbm-usable-gib') + 1]) if '--hbm-usable-gib' in sys.argv else 28.0
    ghz = float(sys.argv[sys.argv.index('--ghz') + 1]) if '--ghz' in sys.argv else 2.2
    md = []

    # ---- ceilings
    bw = rows(f'{out}/bw.csv')
    ceil = {}
    for r in bw:
        ceil[(r['kernel'], r['placement'], int(r['threads']))] = float(r['best_GBps'])
    nmax = max([int(r['threads']) for r in bw] or [48])
    read_ceiling = ceil.get(('read', 'local', nmax), float('nan'))
    md.append('## Ceilings\n')
    md.append('| kernel | placement | threads | best GB/s |\n|---|---|---|---|')
    for (k, p, t), v in sorted(ceil.items()):
        md.append(f'| {k} | {p} | {t} | {v:.0f} |')

    pk = rows(f'{out}/peak.csv')
    sdot_peak = None
    if pk:
        md.append('\n| instr | 1-chain latency (cycles @%.1f GHz) | 1-core plateau Gops/s | all-core Gops/s |\n|---|---|---|---|' % ghz)
        for ins in sorted({r['instr'] for r in pk}):
            rr = [r for r in pk if r['instr'] == ins]
            lat = [float(r['ns_per_instr_per_core']) * ghz for r in rr if r['chains'] == '1' and r['threads'] == '1']
            one = max(float(r['Gops_per_s']) for r in rr if r['threads'] == '1')
            allc = max([float(r['Gops_per_s']) for r in rr if r['threads'] != '1'] or [float('nan')])
            if ins == 'sdot':
                sdot_peak = allc
                md.append(f'| (clock implied by 1-core SDOT plateau at 2 x 512-bit pipes: {one / (2 * 128):.2f} GHz) | | | |')
            md.append(f'| {ins} | {lat[0]:.1f} | {one:.1f} | {allc:.0f} |')

    # ---- inventory
    inv = open(f'{out}/inventory.txt').read() if os.path.exists(f'{out}/inventory.txt') else ''
    m = re.search(r'HBM-resident if PLE table stays on SSD: ([\d.]+) GiB; decode matmul stream per token: ([\d.]+) MB', inv)
    if m:
        res, stream = float(m.group(1)), float(m.group(2))
        md.append(f'\n## HBM budget\n\nResident weights (PLE table on SSD): **{res:.2f} GiB**; usable HBM assumed {hbm:.0f} GiB '
                  f'-> **{hbm - res:.2f} GiB** left for KV, recurrent state and compute buffers.\n'
                  f'Decode matmul stream: {stream:.0f} MB/token -> bandwidth bound at the measured read ceiling: '
                  f'**{read_ceiling * 1e3 / stream:.1f} tok/s** (matmuls only).')

    # ---- per shape
    for f in sorted(glob.glob(f'{out}/opbench-*.csv')):
        rr = rows(f)
        if not rr:
            continue
        tag = os.path.basename(f)[8:-4]
        md.append(f'\n## Matmul shapes: {tag}\n')
        md.append('| weight | type | shape | calls/tok | thr | buft | n=1 us | GB/s | % read ceil | n=512 TOPS | % SDOT peak |\n|---|---|---|---|---|---|---|---|---|---|---|')
        tok_us = {}
        for r in rr:
            if r['n_tokens'] != '1':
                continue
            pre = [p for p in rr if p['weight'] == r['weight'] and p['threads'] == r['threads'] and p['n_tokens'] != '1']
            tops = float(pre[0]['TOPS']) if pre else float('nan')
            gbps = float(r['GBps'])
            shape = f"{r['ne0']}x{r['ne1']}" + (f"x{r['ne2']}" if r['ne2'] != '1' else '')
            pct_pk = 100 * tops * 1e3 / sdot_peak if sdot_peak else float('nan')
            md.append(f"| {r['weight']} | {r['type']} | {shape} | {r['calls_per_token']} | {r['threads']} | {r['buft']} | "
                      f"{float(r['us_per_call']):.1f} | {gbps:.0f} | {100 * gbps / read_ceiling:.0f}% | {tops:.2f} | {pct_pk:.0f}% |")
            tok_us[r['threads']] = tok_us.get(r['threads'], 0) + float(r['us_per_call']) * int(r['calls_per_token'])
        for t, us in tok_us.items():
            md.append(f'\nSum over shapes at {t} threads: **{us / 1e3:.2f} ms/token** of matmul -> {1e6 / us:.1f} tok/s if nothing else ran.')

    # ---- whole model
    for f in sorted(glob.glob(f'{out}/bench-*.csv')):
        rr = rows(f)
        if rr:
            md.append(f'\n## {os.path.basename(f)}\n\n| n_prompt | n_gen | n_depth | t/s |\n|---|---|---|---|')
            for r in rr:
                md.append(f"| {r.get('n_prompt')} | {r.get('n_gen')} | {r.get('n_depth', '0')} | {float(r.get('avg_ts', 'nan')):.2f} |")
    for f in sorted(glob.glob(f'{out}/opprof-*.txt')):
        txt = open(f).read().split('=== GGML_OP_PROF')
        if len(txt) > 1:
            md.append(f'\n## {os.path.basename(f)} (last dump)\n\n```\n=== GGML_OP_PROF' + '\n'.join(txt[-1].splitlines()[:30]) + '\n```')
    for f in sorted(glob.glob(f'{out}/ssd*.csv')):
        md.append(f'\n## {os.path.basename(f)}\n\n```\n' + open(f).read().strip() + '\n```')

    open(f'{out}/summary.md', 'w').write('\n'.join(md) + '\n')
    print('\n'.join(md))

if __name__ == '__main__':
    main()

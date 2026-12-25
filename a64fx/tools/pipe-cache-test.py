#!/usr/bin/env python3
"""Prompt cache of a pipeline on every stage's SSD, across launches (server-pipe.cpp). All stages on this machine.
usage: pipe-cache-test.py LLAMA_SERVER MODEL CUTS|- WORKDIR TEXT   (-: one server with the cache instead of a pipeline) [extra server args]
One server without a cache gives the reference tokens. Then launches of the pipeline with a cache directory per stage:
save and end; relaunch and continue the conversations; one stage's file deleted, one damaged; stages killed."""
import glob, json, os, shutil, signal, subprocess, sys, time, urllib.request
srv, model, cuts, wd, text = sys.argv[1:6]; extra = sys.argv[6:]
S = 1 if cuts == '-' else len(cuts.split(',')) + 1; url = 'http://127.0.0.1:18081'; bad = 0
op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
def post(p, b): return json.load(op.open(urllib.request.Request(url + p, json.dumps(b).encode(), {'Content-Type': 'application/json'}), timeout=1500))
def start(pipe, name):
    ps = []
    for s in (range(S - 1, -1, -1) if pipe else [0]):
        e = dict(os.environ)
        if pipe: e['LLAMA_CACHE_DISK'] = f'{wd}/ssd{s}'
        if pipe and S > 1: e.update(PIPE_HOSTS=','.join(['127.0.0.1'] * S), PIPE_CUTS=cuts, PIPE_LINK='tcp', PIPE_PORT='29500', PIPE_STAGE=str(s))
        os.makedirs(f'{wd}/ssd{s}', exist_ok=True)
        ps.insert(0, subprocess.Popen([srv, '-m', model, '--port', '18081', '-np', '1', '--no-warmup'] + extra, env=e, stdout=open(f'{wd}/{name}-{s}.log', 'w'), stderr=subprocess.STDOUT))
    for _ in range(300):
        try:
            if op.open(url + '/health', timeout=2).status == 200: return ps
        except Exception: time.sleep(0.5)
        if any(p.poll() is not None for p in ps): break
    sys.exit(f'{name}: no server')
def stop(ps, kill=False):
    for p in (ps if kill else ps[:1]): p.send_signal(signal.SIGKILL if kill else signal.SIGTERM)
    for p in ps: p.wait(timeout=120)
def gen(toks, n=24):
    r = post('/completion', dict(prompt=toks, n_predict=n, temperature=0, seed=1, cache_prompt=True, return_tokens=True))
    return r['tokens'], r['timings'].get('cache_n', -1)
def check(what, got, want, cached, need):
    global bad
    ok = got == want and (cached > 0) == need; bad += not ok
    print(f'  {what}: tokens {"same" if got == want else "DIFFER"}, {cached} tokens from the cache {"OK" if ok else "FAIL"}', flush=True)
def files(s): return sorted(glob.glob(f'{wd}/ssd{s}/p[cs]-*.bin'), key=os.path.getmtime)
def count(): return [len(files(s)) for s in range(S)]
def grep(name, *w):
    for s in range(S):
        for l in open(f'{wd}/{name}-{s}.log', errors='replace'):
            if any(x in l for x in w): print('    |', s, l.strip()[:200])
shutil.rmtree(wd, ignore_errors=True); os.makedirs(wd)
p = start(False, 'one')
t = post('/tokenize', dict(content=open(text, errors='replace').read()))['tokens']
n = min(1200, len(t) // 5); conv = [t[i * n:i * n + n] for i in range(4)] + [t[n // 2:n // 2 + n]]; more = t[4 * n:4 * n + 60]
ref = []
for c in conv: a = gen(c)[0]; b = gen(c + a + more)[0]; ref.append((a, b, gen(c + a + more + b + more)[0], gen(c + more)[0]))
stop(p)
print('launch 1: four conversations, then end'); p = start(True, 'l1')
for i, c in enumerate(conv[:4]): r, k = gen(c); check(f'conversation {i}', r, ref[i][0], k, False)
stop(p); print('  files per stage', count()); bad += len(set(count())) != 1 or count()[0] != 4
print('launch 2: conversations 1 and 0 go on'); p = start(True, 'l2'); grep('l2', 'whole on all')
for i in (1, 0): r, k = gen(conv[i] + ref[i][0] + more); check(f'conversation {i}', r, ref[i][1], k, True)
stop(p); print('  files per stage', count()); bad += len(set(count())) != 1; grep('l2', 'SSD:')
if S > 1:
    print('launch 3: a file of stage 1 deleted, one of the last stage damaged')
    ids = [os.path.basename(f)[5:-4] for f in files(1)]
    os.unlink(files(1)[0]); f = files(S - 1)[1]
    with open(f, 'r+b') as h: h.seek(os.path.getsize(f) // 2); h.write(b'\x55' * 64)
    p = start(True, 'l3'); grep('l3', 'whole on all')
    hits = 0
    for i in (2, 3): r, k = gen(conv[i] + ref[i][0] + more); hits += k > 0; check(f'conversation {i}', r, ref[i][1], k, k > 0)
    for i in (0, 1): r, k = gen(conv[i] + ref[i][0] + more + ref[i][1] + more); hits += k > 0; check(f'conversation {i}', r, ref[i][2], k, k > 0)
    print('  from the cache:', hits, 'of 4 (2 expected)'); bad += hits != 2; grep('l3', 'damaged', 'no longer has')
else: p = start(True, 'l3'); r, k = gen(conv[2] + ref[2][0] + more); check('conversation 2', r, ref[2][1], k, True); r, k = gen(conv[0] + ref[0][0] + more + ref[0][1] + more); check('conversation 0', r, ref[0][2], k, True)
print('all stages killed'); stop(p, True)
p = start(True, 'l4'); grep('l4', 'whole on all'); print('  files per stage', count()); bad += len(set(count())) != 1
r, k = gen(conv[2] + ref[2][0] + more + ref[2][1] + more); check('conversation 2', r, ref[2][2], k, True)
r, k = gen(conv[4]); check('conversation 4', r, ref[4][0], k, False); stop(p)
print('launch 5: conversation 4 goes on without its last answer, as a chat template drops earlier reasoning'); p = start(True, 'l5')
r, k = gen(conv[4] + more); check('conversation 4', r, ref[4][3], k, True); stop(p)
print('FAILED' if bad else 'ALL OK'); sys.exit(bool(bad))

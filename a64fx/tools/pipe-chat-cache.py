#!/usr/bin/env python3
"""Chats across server launches: how long does a long conversation take to go on?
  first URL TEXT STATE.json TOKENS,TOKENS,...   one chat per size, first turn; the chats are kept in STATE.json
  go URL STATE.json [OUT.json]                  second turn of each chat (the first answer's reasoning is not sent back)
  compare A.json B.json                         the second answers"""
import json, sys, time, urllib.request
op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
def ask(url, msgs, n=96):
    b = json.dumps(dict(messages=msgs, temperature=0, max_tokens=n, cache_prompt=True)).encode(); t0 = time.time()
    j = json.load(op.open(urllib.request.Request(url + '/v1/chat/completions', b, {'Content-Type': 'application/json'}), timeout=1500))
    m, t = j['choices'][0]['message'], j.get('timings', {})
    return m, t, time.time() - t0
def line(what, t, wall): print(f"{what}: {t.get('cache_n', 0):7d} tokens reused, {t.get('prompt_n', 0):6d} read in {t.get('prompt_ms', 0) / 1000:7.2f} s, decode {t.get('predicted_per_second', 0):5.1f} tok/s, {wall:7.2f} s in all", flush=True)
c = sys.argv[1]
if c == 'first':
    url, text, state, sizes = sys.argv[2:6]; T = open(text, errors='replace').read(); out = []; at = 0
    for k, n in enumerate(int(x) for x in sizes.split(',')):
        doc = T[at:at + int(n * 3.4)]; at += len(doc)
        msgs = [dict(role='user', content=f'Document {k}:\n\n{doc}\n\nWhat is this document about? Answer in two sentences.')]
        m, t, w = ask(url, msgs); line(f'chat {k} turn 1', t, w)
        out.append(msgs + [dict(role='assistant', content=m.get('content') or 'It is about software.'), dict(role='user', content='Name three files or functions that it mentions.')])
    json.dump(out, open(state, 'w'))
elif c == 'go':
    url, state = sys.argv[2:4]; res = []
    for k, msgs in enumerate(json.load(open(state))):
        m, t, w = ask(url, msgs); line(f'chat {k} turn 2', t, w); res.append((m.get('reasoning_content') or '') + '|' + (m.get('content') or ''))
    if len(sys.argv) > 4: json.dump(res, open(sys.argv[4], 'w'))
else:
    a, b = (json.load(open(f)) for f in sys.argv[2:4])
    for k, (x, y) in enumerate(zip(a, b)):
        n = next((i for i, (p, q) in enumerate(zip(x, y)) if p != q), min(len(x), len(y))); print(f'chat {k}: second answer {"the same" if x == y else f"the same for {n} of {len(x)} characters"}')

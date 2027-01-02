#!/usr/bin/env python3
# The choice of pd-router.py (PD_AUTO) in virtual time: one reading server, answering servers, users in conversations with pauses. Uses the router's own costs(); thousands of requests in seconds.
#   pd-model.py NODES_D POLICY USERS MEAN_PROMPT SPREAD MEAN_ANSWER [SECONDS]     POLICY: fixed (the thresholds), auto, alone (no reading server). MODEL_SPEED=P,D,T1,T2,H0,H1,P0 as PD_SPEED; MODEL_RUN slots, MODEL_CAP tokens
import heapq, math, os, random, re, sys, threading
nd, pol, U, MP, SP, MA = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]), float(sys.argv[6]); END = float(sys.argv[7]) if len(sys.argv) > 7 else 6000
V = [float(x) for x in os.environ.get("MODEL_SPEED", "2700,680,11.8,5,0.3,0.01,0.4").split(",")]; RP, RD, T1, T2, H0, H1, P0 = V; RUN, CAP = int(os.environ.get("MODEL_RUN", 4)), int(os.environ.get("MODEL_CAP", 163840))
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "pd-router.py")).read(); g = dict(os=os, threading=threading, re=re); os.environ["PD_SPEED"] = ",".join(map(str, V)); a = src.index("AUTO = "); exec(src[a:src.index("def pick(")], g)
class Ids(int):   # a prompt: only its length counts; conv and turn say what it continues
    def __len__(s): return int(s)
class held:
    def __init__(h): h.conv, h.n, h.busy, h.need, h.used, h.n_gen = None, 0, False, 0, -1.0, 0
    ids = property(lambda h: range(h.n))
    def cost(h, i): return max(1, int(i) - h.n) if h.conv == i.conv and h.n <= int(i) else int(i)
class node:
    def __init__(d, isd, k): d.v, d.slots, d.cap, d.run, d.gb, d.cv = g["speeds"](isd), [held() for _ in range(k)], CAP, k, 0, threading.Lock(); d.reads, d.w, d.t, d.wait, d.coming = [], {}, 0.0, [], 0
    def load(d): return sum(s.busy for s in d.slots) + len(d.wait) + d.coming
    def new(d, i): return min(x.cost(i) for x in d.slots)
    def rate(d): return 1000 / (T1 + T2 * (len(d.w) - 1))
    def go(d, t):   # the time passes: reading stops the answers
        dt = t - d.t; d.t = t
        while dt > 1e-9:
            if d.reads: x = min(dt, d.reads[0][0]); d.reads[0][0] -= x; dt -= x; return
            for r in d.w: d.w[r] -= dt * d.rate()
            return
    def next(d):
        if d.reads: return d.t + d.reads[0][0]
        return d.t + max(0.0, min(d.w.values())) / d.rate() if d.w else float("inf")
pp = node(False, 8); dds = [node(True, RUN) for _ in range(nd)]; g["pp"], g["dds"] = pp, dds; rng = random.Random(5); ev = []; seq = 0; done = []; pq = []; p_free = 0.0; now = 0.0; ways = {}
def at(t, f, *a):
    global seq; seq += 1; heapq.heappush(ev, (t, seq, f, a))
class req: pass
def ask(t, conv, turn, n_ctx, left):
    r = req(); r.t0, r.conv, r.turn, r.left = t, conv, turn, left; r.ids = Ids(n_ctx); r.ids.conv = conv; r.out = max(16, int(MA * math.exp(rng.gauss(-0.2, 0.63)))); best = min(range(nd), key=lambda i: (dds[i].new(r.ids), dds[i].load())); new = dds[best].new(r.ids)
    for d in dds: d.v.crowd += 0.1 * (min(d.load(), d.run) - d.v.crowd)
    pp.v.crowd += 0.1 * (len(pq) - pp.v.crowd)
    if pol == "alone": way, i = "here", best if 2 * new < n_ctx else min(range(nd), key=lambda i: dds[i].load())
    elif pol == "fixed": way, i = ("here", best) if new < max(1024, n_ctx // 32) else ("moved", best)
    else: _, way, i = g["choose" if os.environ.get("M_OLD") != "1" else "costs"](r.ids, 0)[0]
    ways[way] = ways.get(way, 0) + 1
    if way == "here": enter(t, r, i, dds[i].new(r.ids), False)
    else: pq.append(r); r.newp = min(x.cost(r.ids) for x in pp.slots); pp.v.back += r.newp; s = min(pp.slots, key=lambda s: (s.cost(r.ids), s.used)); s.conv, s.n, s.used = conv, n_ctx, t; start_p(t)
def start_p(t):
    global p_free
    if pq and p_free <= t: p_free = t + P0 + pq[0].newp / RP; at(p_free, read_done)
def read_done(t):
    r = pq.pop(0); pp.v.back -= r.newp; i = g["costs"](r.ids, 0, ("moved",))[0][2] if pol == "auto" else min(range(nd), key=lambda i: dds[i].load()); dds[i].coming += 1; at(t + H0 + H1 * r.ids / 1000, moved, r, i); start_p(t)
def moved(t, r, i): dds[i].coming -= 1; enter(t, r, i, 0, True)
def enter(t, r, i, new, mv): d = dds[i]; d.go(t); r.new = new; d.v.back += new; d.wait.append((r, mv)); admit(t, d)
def admit(t, d):
    while d.wait and any(not s.busy for s in d.slots):
        r, mv = d.wait[0]; need = r.ids + r.out; free = [s for s in d.slots if not s.busy]
        if sum(s.need for s in d.slots if s.busy) + need > CAP: break
        d.wait.pop(0); s = min(free, key=lambda s: ((s.n > 0, s.used) if mv else (s.cost(r.ids), s.n > 0, s.used))); real = s.cost(r.ids); s.busy, s.need, s.conv, s.n = True, need, r.conv, int(r.ids); r.s = s
        while sum(x.need if x.busy else x.n for x in d.slots) > CAP: x = min((x for x in d.slots if not x.busy and x.n), key=lambda x: x.used); x.n, x.conv = 0, None
        d.reads.append([H1 * r.ids / 1000 if mv else real / RD, r])
def step(t, d):
    d.go(t)
    while d.reads and d.reads[0][0] < 1e-6: _, r = d.reads.pop(0); d.v.back -= r.new; r.t1 = t; d.w[r] = float(r.out)
    for r in [r for r, x in d.w.items() if x < 1e-6]:
        del d.w[r]; s = r.s; s.busy, s.need, s.n, s.used = False, 0, int(r.ids) + r.out, t; d.v.saw_answer(r.out, (t - r.t1) * 1000, max(1, len(d.w) + 1)); done.append((t - r.t0, r.t1 - r.t0, r.out / max(1e-9, t - r.t1), r.out, int(r.ids))); pause = rng.gammavariate(1, 8)
        if r.left: at(t + pause, ask, r.conv, r.turn + 1, int(r.ids) + r.out + rng.randrange(30, 600), r.left - 1)
        else: at(t + pause, fresh)
    admit(t, d)
n_conv = 0
def fresh(t):
    global n_conv; n_conv += 1; ask(t, n_conv, 0, max(200, min(120000, int(MP * math.exp(rng.gauss(-SP * SP / 2, SP))))), rng.randrange(0, 5))
for u in range(U): at(rng.random() * 8, fresh)
while now < END:
    d = min(dds, key=lambda d: d.next()); td = d.next(); te = ev[0][0] if ev else float("inf")
    if td <= te: now = td; step(now, d)
    else: now, _, f, a = heapq.heappop(ev); f(now, *a)
    for d in dds:
        if d.t < now and (d.next() > now): d.go(now)
q = lambda i, p: sorted(x[i] for x in done)[int(p * (len(done) - 1))]
print("%-6s %d D %3d users prompt %6.0f | %5d answers %6.1f tok/s | first token %5.1f / %6.1f s | each %5.1f, slowest 5%% %5.1f tok/s | whole answer mean %6.1f s | %s" % (pol, nd, U, MP, len(done), sum(x[3] for x in done) / END, q(1, .5), q(1, .95), q(2, .5), q(2, .05), sum(x[0] for x in done) / len(done), ways))

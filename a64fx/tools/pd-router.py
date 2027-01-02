#!/usr/bin/env python3
# One address in front of two llama-servers: P reads long prompts, D answers. Runs on P's node (it sends the files that P saves there).
#   pd-router.py [HOST:]PORT P_URL D_URL D_HOST D_PORT DIR
#   HOST is 127.0.0.1 unless given. DIR: --slot-save-path of P. state-send recv D_PORT DIR P_HOST runs on D's node with D's --slot-save-path.
#   PD_KEY: the --api-key of both servers, also asked of clients. PD_MIN: new tokens from which a prompt goes to P (1024), or 1/32 of the conversation if that is more: the whole state has to be moved, 18 s for 250k tokens. 256 gave no more throughput (s015). PD_SEND: the state-send program (PIPE_LINK=tcp: without InfiniBand).
# A chat or completion whose new part (what no slot of D holds yet) is short goes straight to D, to the slot that knows most of it. A long one is read by P up to its last token, the state moves to a
# free slot of D, and D gets the request as the client sent it. If anything on that way fails, D reads the prompt itself.
# Many users: P reads as many prompts at once as it has slots. The slots of a server share its context (--kv-unified), so a request waits, first come first served, until its prompt and its longest answer
# (max_tokens, 4096 if the client names none) fit beside the running ones; idle conversations are dropped for it, the one unused for longest first.
# With LLAMA_SLOT_CACHE=1 and LLAMA_CACHE_DISK on D, dropped conversations go to D's SSD and come back from there: PD_CACHE_GB (0: none) is a little less than LLAMA_CACHE_DISK_MIB, PD_KB the size of
# a token's state in kB (30: Qwen4). P has its own SSD cache in the same way and needs nothing here.
# Several answering servers, each on its own: D_URL is a list with commas, in the order of the nodes in P's PD_TO (PD_REMOTE=1). A conversation stays where its context is; a new one goes to the server
# with the fewest requests. Without PD_REMOTE (P is one server, e.g. on a GPU, and the router runs beside it) D_HOST is a list in the same order. While P has a prompt waiting and a server has nothing to do, that one reads a prompt of less than PD_LONG new tokens (16384) itself.
# PD_REMOTE=1: P is a pipeline whose stages all send their files themselves (PD_SEND, PD_TO there), so the router can run on a node of its own. GET /pd-stats: how busy P and D are.
# PD_RUN: the most answers a server writes at once (default: its slots); the others wait for their turn, with their prompts read by P meanwhile. More answers at once are more tokens per second together, but
# fewer for each: PD_RUN is what keeps every user at the wanted speed.
# PD_PASS=A,B,C: a pass of a server takes A + B x answers + C x thousands of tokens in their contexts, in ms (measured: Muse on 4 nodes 10,5.5,0.033, Inkling 14.8,8.4,0.034). An answer starts only if
# all of them keep PD_TPS (30) tokens per second by that; one alone always starts.
# PD_READ=A,B,C,D,E: who reads the new tokens of a follow-up turn. D takes A + B x k seconds for each (k: thousands of tokens of context) and the other answers there stand still meanwhile; P reads E a second and
# the hand-over takes C + D x k seconds. D gets them only if that is sooner, its answers' pause counted. Without it: up to PD_MIN new tokens or 1/32 of the context (at 230k 7000 tokens: over a minute on 4 nodes).
# PD_POOL_P: tokens that P holds in all, if its slots have a memory each (--no-kv-unified): it reports one slot's then
# PD_MAX: the most requests here at a time, running and waiting (0: no limit); the next one gets status 429 and Retry-After, and does not make all others wait longer.
# PD_ALIVE: a streamed request that waits gets a comment line every so many seconds (10; 0: none), so that clients and proxies do not give up on it.
# PD_AUTO=1: for every request the router predicts what each way costs all users together, and takes the cheapest: each answering server by itself (with what it still holds of the conversation in memory or on
# its SSD), or reading by P (with what P still holds, and the prompts that wait there) and a hand-over to each of them. Counted are the user's own wait and answer, the standstill and the slower answers of the
# others on that server, and what has to be dropped there. All speeds are learned from the requests as they run, for each server by itself; PD_SPEED=P,D,T1,T2,H0,H1,P0 is where they start: tokens read a second
# by P and by D, ms a token with one answer, ms more with each further one, hand-over in s, in s for each 1000 tokens, s that a prompt needs through P beside its tokens. Servers may differ (one node, 4 nodes ...). GET /pd-stats shows the speeds and choices.
import io, json, os, re, socketserver, subprocess, sys, threading, time, urllib.error, urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
addr, P, D, d_host, d_port, DIR = sys.argv[1:7]
DS = D.split(","); D = DS[0]; LONG = int(os.environ.get("PD_LONG", 16384))
READ = [float(x) for x in os.environ["PD_READ"].split(",")] if os.environ.get("PD_READ") else None
KEY, MIN, SEND = os.environ.get("PD_KEY", ""), int(os.environ.get("PD_MIN", 1024)), os.environ.get("PD_SEND", "state-send")
op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
def ask(url, body=None, raw=False):
    try: r = op.open(urllib.request.Request(url, None if body is None else json.dumps(body).encode(), { "Content-Type": "application/json", "Authorization": "Bearer " + KEY }), timeout=3600)
    except urllib.error.HTTPError as e: b = e.read(); e.msg = "%s (%s: %s)" % (e.msg, url.split("/", 3)[-1], b[:160].decode(errors="replace")); raise urllib.error.HTTPError(url, e.code, e.msg, e.headers, io.BytesIO(b))
    return r if raw else json.load(r)
def say(*a): print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)
def common(a, b):
    n = min(len(a), len(b))
    if a[:n] == b[:n]: return n
    lo, hi = 0, n   # a[:lo] == b[:lo], a[:hi] != b[:hi]
    while hi - lo > 1:
        m = (lo + hi) // 2
        if a[lo:m] == b[lo:m]: lo = m
        else: hi = m
    return lo
class meter:   # how many at a time: seconds with at least one, and their sum over time
    def __init__(m): m.n, m.t, m.busy, m.sum, m.l = 0, time.time(), 0.0, 0.0, threading.Lock()
    def add(m, d):
        with m.l: t = time.time(); m.busy += (t - m.t) * (m.n > 0); m.sum += (t - m.t) * m.n; m.t = t; m.n += d
    def get(m): m.add(0); return { "now": m.n, "busy_s": m.busy, "sum_s": m.sum }
M = { k: meter() for k in ("p_wait", "p_read", "d_wait", "d_run") }
class slot:
    def __init__(s, i): s.i, s.ids, s.n_gen, s.busy, s.used, s.need = i, [], 0, False, 0.0, 0
    def cost(s, ids): return cost(s.ids, s.n_gen, ids)
def cost(have, n_gen, ids):   # tokens to read for ids if a conversation with the prompt `have` and an answer of n_gen tokens is there. It has to go on from its prompt's end at least: Qwen4's state cannot
    return max(1, len(ids) - len(have) - n_gen) if have and len(have) <= len(ids) and ids[:len(have)] == have else len(ids)   # be taken back further
class pool:
    def __init__(p, url):
        j = ask(url + "/props"); p.url, p.cap = url, int(os.environ.get("PD_POOL_P" if url == P else "PD_POOL", 0)) or int(os.environ.get("PD_POOL", 0)) or j["default_generation_settings"]["n_ctx"]
        p.v = speeds(url in DS)
        p.ms = [float(x) for x in os.environ["PD_PASS"].split(",")] if url in DS and os.environ.get("PD_PASS") else None; p.tps = float(os.environ.get("PD_TPS", 30))
        p.slots = [slot(i) for i in range(j["total_slots"])]; p.cv = threading.Condition(); p.line = []; p.disk = []; p.hits = p.kept = p.missed = p.coming = 0; p.gb = float(os.environ.get("PD_CACHE_GB", 0)) if url in DS else 0
        p.run = min(len(p.slots), int(os.environ.get("PD_RUN", 0)) or len(p.slots)) if url in DS else len(p.slots)
    def slow(p, n):   # would one more answer with n tokens of context make all of them too slow?
        run = [s.need for s in p.slots if s.busy]
        return bool(p.ms and run) and p.ms[0] + p.ms[1] * (len(run) + 1) + p.ms[2] * (sum(run) + n) / 1000 > 1000 / p.tps
    def take(p, ids, need, moved=False):   # moved: the state comes from P, so no slot is better than another, but a conversation of others is spared as long as there is a slot without one
        me = object(); need = min(need, p.cap)
        with p.cv:
            p.line.append(me)
            while p.line[0] is not me or sum(s.busy for s in p.slots) >= p.run or p.slow(len(ids)) or sum(s.need for s in p.slots if s.busy) + need > p.cap: p.cv.wait()
            free = [s for s in p.slots if not s.busy]
            s = min(free, key=(lambda s: (len(s.ids) > 0, s.used)) if moved else (lambda s: (s.cost(ids), len(s.ids) > 0, s.used)))
            s.busy, s.need = True, need; out = []
            if s.ids and s.cost(ids) == len(ids): p.keep(s)
            if not moved and p.on_disk(ids) < min(MIN, s.cost(ids)): p.hits += 1
            room = p.cap - sum(x.need for x in p.slots if x.busy); idle = sorted((x for x in p.slots if not x.busy and x.ids), key=lambda x: x.used)
            while idle and sum(len(x.ids) + x.n_gen for x in idle) > room: x = idle.pop(0); p.keep(x); x.busy, x.need, x.ids, x.n_gen = True, 0, [], 0; out.append(x)
            p.line.pop(0); p.cv.notify_all()
        for x in out:
            try: ask(p.url + "/slots/%d?action=erase" % x.i, {})
            finally: p.give(x)
        return s
    def keep(p, s):   # the slot's conversation goes to the SSD
        if p.gb and s.ids:
            p.disk = [e for e in p.disk if cost(e[0], 0, s.ids) == len(s.ids)] + [(s.ids, s.n_gen)]; p.kept += 1
            while sum(len(a) + n for a, n in p.disk) * float(os.environ.get("PD_KB", 30)) / 1e6 > p.gb: p.disk.pop(0)
    def forget(p, ids):
        with p.cv: p.disk = [e for e in p.disk if cost(e[0], e[1], ids) == len(ids)]
    def on_disk(p, ids): return min([cost(a, n, ids) for a, n in p.disk] or [len(ids)])
    def give(p, s):
        with p.cv: s.busy, s.need, s.used = False, 0, time.time(); p.cv.notify_all()
    def load(p):   # requests there and on their way
        with p.cv: return sum(s.busy for s in p.slots) + len(p.line) + p.coming
    def writing(p):
        with p.cv: return sum(s.busy for s in p.slots)
    def come(p, d):
        with p.cv: p.coming += d
    def new(p, ids):
        with p.cv: return min(p.on_disk(ids), min(x.cost(ids) for x in p.slots))
AUTO = os.environ.get("PD_AUTO") == "1"; WD, WP = [float(x) for x in os.environ.get("PD_WEIGHTS", "2,0").split(",")]; SP0 = [float(x) for x in os.environ.get("PD_SPEED", "2000,600,14,6,0.3,0.01,0.4").split(",")]
class speeds:   # of one server, learned
    def __init__(v, d): v.read, v.t1, v.t2, v.h0, v.h1, v.n_ans, v.back, v.l, v.r0 = SP0[0 if not d else 1], SP0[2], SP0[3], SP0[4], SP0[5], 400.0, 0, threading.Lock(), (SP0 + [0.4])[6] if not d else 0.0; v.crowd = 0.0; v.w_n, v.w_t, v.w_b = 20000.0, 20000 / SP0[0], 0.0   # as if it had read 20000 tokens at the speed given
    def ms(v, n): return v.t1 + v.t2 * (max(1, n) - 1)   # of a token while n answers are written
    def saw_read(v, n, sec):
        sec = max(sec - v.r0, 0.3 * sec)
        if n >= 256 and sec > 0:
            with v.l: v.read += 0.2 * min(1, n / 2048) * (n / sec - v.read)
    def saw_work(v, n, busy):   # P: prompts overlap, so tokens against the time in which it read at all
        with v.l:
            v.w_n, v.w_t = 0.9 * v.w_n + n, 0.9 * v.w_t + max(0.3 * (busy - v.w_b), busy - v.w_b - v.r0); v.w_b = busy; v.read = v.w_n / max(0.01, v.w_t)
    def saw_answer(v, n, ms, at_once):   # at_once: how many were written on average
        with v.l:
            v.n_ans += 0.1 * (n - v.n_ans)
            if n >= 16 and ms > 0:   # the slope learns only from crowded passes, the base from quiet ones
                e = ms / n - v.ms(at_once); k = max(0.0, at_once - 1); g = 0.25 / (1 + k * k / 9); v.t1 = max(0.5, v.t1 + g * e); v.t2 = max(0.0, v.t2 + 0.25 * k / (1 + k * k) * e)
    def saw_move(v, k, sec):
        with v.l: f = sec / max(1e-3, v.h0 + v.h1 * k); f = 1 + 0.2 * (min(4, f) - 1); v.h0 *= f; v.h1 *= f
    def queue(v, n):
        with v.l: v.back += n
    def get(v): return dict(read=round(v.read), ms1=round(v.t1, 1), ms_more=round(v.t2, 2), move0=round(v.h0, 2), move_k=round(v.h1, 4), answer=round(v.n_ans), waiting_tokens=v.back)
pp = None; dds = []; pick_l = threading.Lock(); chose = dict(here=0, moved=0, home_left=0)
def lost(d, ids, need, hit):   # seconds of reading that room for this request destroys: conversations without a copy on the SSD
    with d.cv:
        room = d.cap - sum(x.need for x in d.slots if x.busy) - need; idle = sorted((x for x in d.slots if not x.busy and x.ids and not (hit and x.cost(ids) < len(ids))), key=lambda x: x.used); have = sum(len(x.ids) + x.n_gen for x in idle); out = 0
        for x in idle:
            if have <= room: break
            have -= len(x.ids); out += len(x.ids)
    return out * (0.05 if d.gb else 0.5) / pp.v.read   # half of the conversations go on
# PD_FLOOR=tok/s: no answer should get slower than this, and a server that writes reads at most PD_STALL s of prompt itself. What breaks that costs extra, so it is taken only where nothing else is left
FLOOR, STALL = float(os.environ.get("PD_FLOOR", 30)), float(os.environ.get("PD_STALL", 1))
def costs(ids, n_out, ways=("here", "moved")):   # -> [(seconds, way, server)]
    k = len(ids) / 1000; res = []; newp = min(x.cost(ids) for x in pp.slots); behind = pp.v.crowd   # those who come later wait too: the usual number of requests, where it is more than the present one
    for i, d in enumerate(dds):
        v, n, new = d.v, d.load(), d.new(ids); m = v.ms(n + 1); n_ans = min(n_out, v.n_ans * 1.5) if n_out > 0 else v.n_ans; full = max(0, n + 1 - d.run)
        t_slot = full * v.n_ans * v.ms(d.run) / 1000 / d.run; write = n_ans * m / 1000; run = min(n, d.run); slower = run * v.n_ans / 2 * (m - v.ms(n)) / 1000
        slow = 60 * max(0.0, m * FLOOR / 1000 - 1) if n < d.run else 0   # below the floor
        if len(ids) + max(0, n_out) > d.cap: slow += 1e6   # does not fit there at all: only if it fits nowhere
        if "here" in ways:
            read = new / v.read; t = (v.back + new) / v.read; res.append(((20 * (read - STALL) if run and read > STALL else 0) + slow + t_slot + t + write + WD * max(run, v.crowd) * read + slower + lost(d, ids, len(ids) + n_ans, new < len(ids)), "here", i))
        if "moved" in ways:
            move = v.h0 + v.h1 * k; res.append((slow + t_slot + pp.v.r0 + (pp.v.back + newp) / pp.v.read + move + write + WP * behind * newp / pp.v.read + max(run, v.crowd) * v.h1 * k + slower + lost(d, ids, len(ids) + n_ans, False), "moved", i))
    return sorted(res)
def choose(ids, n_out):   # -> as costs(): a turn of a conversation that its server still holds stays there, if that is a matter of a moment; all else by cost
    c = costs(ids, n_out); best = min(range(len(dds)), key=lambda i: (dds[i].new(ids), dds[i].load())); d = dds[best]; new = d.new(ids)
    if 2 * new < len(ids) and new / d.v.read <= STALL and d.load() < d.run: return [x for x in c if x[1:] == ("here", best)] + [x for x in c if x[1:] != ("here", best)]
    return c
def pick(ids=None, n_out=0):   # the answering server with the fewest requests; the caller takes the reservation back
    with pick_l: dd = dds[costs(ids, n_out, ("moved",))[0][2]] if AUTO and ids else min(dds, key=lambda d: d.load()); dd.come(1); return dd
names = list(range(256)); names_l = threading.Lock()
def tokens(path, b):
    if path.endswith("chat/completions"):
        if any(not isinstance(m.get("content"), (str, type(None))) and any(c.get("type") != "text" for c in m["content"]) for m in b.get("messages", [])): return None   # pictures: D alone
        p = ask(D + "/apply-template", { k: v for k, v in b.items() if k != "stream" })["prompt"]
    else: p = b.get("prompt")
    if isinstance(p, list): return p if p and all(isinstance(t, int) for t in p) else None
    return ask(D + "/tokenize", { "content": p, "add_special": True, "parse_special": True })["tokens"] if isinstance(p, str) else None
def ship(dd, name):   # the state's file to the server's node; D_HOST h0+h1+h2: the server is a pipeline on these nodes and P saves a file for each stage (LLAMA_STATE_CUTS = its PIPE_CUTS)
    hs = d_host.split(",")[min(dds.index(dd), d_host.count(","))].split("+"); f = os.path.join(DIR, name); ps = [subprocess.Popen([SEND, "send", h, d_port, f + (".s%d" % i if i else "")]) for i, h in enumerate(hs)]
    try:
        if any([p.wait(timeout=600) for p in ps]): raise RuntimeError("sending the state failed")
    finally:
        for i in range(1, len(hs)):
            try: os.unlink(f + ".s%d" % i)
            except OSError: pass
def whole(r, key, n):   # a server that clears its idle slots (neither LLAMA_SLOT_CACHE=1 nor --cache-ram 0) hands over nothing, and the answering server would read all again
    if isinstance(r, dict) and r.get(key, n) != n: raise RuntimeError("%s is %d of %d tokens: does the server clear its idle slots? (LLAMA_SLOT_CACHE=1)" % (key, r[key], n))
def through_p(ids, need, n_out=0):   # -> a server and a slot taken there that holds all of ids but the last token
    q = s = dd = None; remote = os.environ.get("PD_REMOTE") == "1"
    with names_l: k = names.pop(0)   # the oldest name: its file on D's node was loaded long ago
    name = "pd%d.bin" % k; newp = min(x.cost(ids) for x in pp.slots); pp.v.queue(newp); queued = True
    try:
        t = [time.time()]; M["p_wait"].add(1)
        try: q = pp.take(ids, len(ids))
        finally: M["p_wait"].add(-1)
        t.append(time.time()); M["p_read"].add(1)
        try: q.ids = []; ask(P + "/completion", { "prompt": ids[:-1], "n_predict": 0, "id_slot": q.i, "cache_prompt": True }); q.ids = ids[:-1]
        finally: M["p_read"].add(-1)
        pp.v.queue(-newp); queued = False; pp.v.saw_work(newp, M["p_read"].get()["busy_s"])
        dd = pick(ids, n_out)
        if len(dds) > 1: name = "pd%d@%d.bin" % (k, dds.index(dd))
        t.append(time.time()); r = ask(P + "/slots/%d?action=save" % q.i, { "filename": name }); whole(r, "n_saved", len(ids) - 1); pp.give(q); q = None; t.append(time.time())
        if not remote: ship(dd, name)
        t.append(time.time()); M["d_wait"].add(1)
        try: s = dd.take(ids, need, True)
        finally: M["d_wait"].add(-1)
        t.append(time.time()); s.ids, s.n_gen = [], 0; ask(dd.url + "/slots/%d?action=erase" % s.i, {}); whole(ask(dd.url + "/slots/%d?action=restore" % s.i, { "filename": name }), "n_restored", len(ids) - 1); t.append(time.time()); s.ids = ids[:-1]; dd.v.saw_move(len(ids) / 1000, t[3] - t[2] + t[4] - t[3] + t[6] - t[5])
        say("prompt of %d tokens through P: waited %.2f s, read %.2f, saved %.2f, moved %.2f, waited for D %.2f, loaded %.2f s, server %d slot %d" % ((len(ids),) + tuple(b - a for a, b in zip(t, t[1:])) + (dds.index(dd), s.i)))
        return dd, s
    except Exception as e:
        say("prefill server not used:", repr(e))
        if q: pp.give(q)
        if s: s.ids = []; dd.give(s)
        return None, None
    finally:
        if queued: pp.v.queue(-newp)
        if dd: dd.come(-1)
        with names_l: names.append(k)
        try: remote or os.unlink(os.path.join(DIR, name))
        except OSError: pass
def limit(ids, dd):   # new tokens from which on P is sooner
    if not READ: return max(MIN, len(ids) // 32)
    a, b, c, d, e = READ; k = len(ids) / 1000
    return max(64, int((c + d * k + pp.new(ids) / e) / ((a + b * k) * (1 + dd.load()))))
MAX, ALIVE = int(os.environ.get("PD_MAX", 0)), float(os.environ.get("PD_ALIVE", 10)); here = [0, 0]; here_l = threading.Lock()   # requests here, turned away
class waiting:   # keeps a streamed answer's connection alive until the first byte of D's answer
    def __init__(w, h): w.h, w.on, w.end, w.l = h, False, threading.Event(), threading.Lock(); threading.Thread(target=w.run, daemon=True).start()
    def run(w):
        while not w.end.wait(ALIVE):
            with w.l:
                if w.end.is_set(): return
                try:
                    if not w.on: w.on = True; w.h.send_response(200); w.h.send_header("Content-Type", "text/event-stream"); w.h.send_header("Transfer-Encoding", "chunked"); w.h.end_headers()
                    w.h.wfile.write(b"b\r\n: waiting\n\n\r\n"); w.h.wfile.flush()
                except OSError: return
    def stop(w):   # -> was the head of the answer sent already
        w.end.set()
        with w.l: return w.on
class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"; first = None; seen = {}
    def log_message(self, *a): pass
    def answer(self, code, body, typ="application/json"):
        w = getattr(self, "wait", None)
        if w and w.stop(): m = b"data: " + body.replace(b"\n", b" ") + b"\n\n"; self.wfile.write(b"%x\r\n" % len(m) + m + b"\r\n0\r\n\r\n"); return   # too late for a status
        self.send_response(code); self.send_header("Content-Type", typ); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
    def forward(self, data, s=None, retry=False, url=None):
        h = { k: v for k, v in self.headers.items() if k.lower() in ("content-type", "authorization", "accept") }
        try: r = op.open(urllib.request.Request((url or D) + self.path, data, h, method=self.command), timeout=3600)
        except urllib.error.HTTPError as e:
            r = e
            if retry:   # D does not hold what the router thought (another end of the prompt, a file gone): nothing is lost, P reads it
                m = e.read()
                if b"n_new_max" in m: return False
                self.answer(e.code, m); return True
        w = getattr(self, "wait", None); n = 0; last = b""
        if not (w and w.stop()):
            self.send_response(r.status if hasattr(r, "status") and r.status else r.code)
            for k, v in r.headers.items():
                if k.lower() not in ("transfer-encoding", "connection", "content-length", "server", "date", "keep-alive"): self.send_header(k, v)
            self.send_header("Transfer-Encoding", "chunked"); self.end_headers()
        elif isinstance(r, urllib.error.HTTPError): self.answer(r.code, r.read()); return True
        while True:
            c = r.read1(65536)
            if not c: break
            if self.first: self.first(); self.first = None
            n += c.count(b"data: "); last = (last + c)[-4096:]
            self.wfile.write(b"%x\r\n" % len(c) + c + b"\r\n"); self.wfile.flush()
        self.wfile.write(b"0\r\n\r\n")
        if s:
            i = last.rfind(b'"predicted_n":'); s.n_gen = int(last[i + 14:].split(b",")[0].split(b"}")[0]) if i >= 0 else n
            self.seen = { k: float(m[-1]) for k in ("prompt_n", "prompt_ms", "predicted_n", "predicted_ms") for m in [re.findall(('"%s": *([0-9.]+)' % k).encode(), last)] if m }
        return True
    def do_GET(self):
        if self.path == "/pd-stats": return self.answer(200, json.dumps(dict({ k: m.get() for k, m in M.items() }, ssd_kept=sum(d.kept for d in dds), ssd_hits=sum(d.hits for d in dds), missed=sum(d.missed for d in dds), slots=sum(len(d.slots) for d in dds), here=here[0], turned_away=here[1], requests=[d.load() for d in dds], speed=dict(P=pp.v.get(), D=[d.v.get() for d in dds]), chose=chose)).encode())
        try: self.forward(None)
        except (BrokenPipeError, ConnectionResetError): self.close_connection = True
        except Exception as e: say("GET", self.path, repr(e)); self.close_connection = True
    do_DELETE = do_GET
    def do_POST(self):
        data = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        if KEY and self.headers.get("Authorization", "") != "Bearer " + KEY: return self.answer(401, b'{"error":{"code":401,"message":"Invalid API Key","type":"authentication_error"}}')
        self.wait = None
        with here_l: full = MAX and here[0] >= MAX; here[1 if full else 0] += 1
        if full:
            m = b'{"error":{"code":429,"message":"The server is full, try again later","type":"rate_limit_error"}}'
            self.send_response(429); self.send_header("Retry-After", "20"); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(m))); self.end_headers(); self.wfile.write(m); return
        try: self.serve(data)
        finally:
            if self.wait: self.wait.stop()
            with here_l: here[0] -= 1
    def learn(self, dd, at):   # the speeds of this answer, as its server reports them
        g = self.seen; n = (at[0] + dd.writing()) / 2
        if g.get("prompt_n"): dd.v.saw_read(g["prompt_n"], g.get("prompt_ms", 0) / 1000)
        if g.get("predicted_n"): dd.v.saw_answer(g["predicted_n"], g.get("predicted_ms", 0), max(1.0, n))
    def serve(self, data):
        s = dd = None; running = False; queued = home = 0
        try:
            if self.path.split("?")[0] in ("/v1/chat/completions", "/chat/completions", "/completion", "/completions", "/v1/completions"):
                ids = None
                try:
                    b = json.loads(data)
                    if ALIVE and b.get("stream"): self.wait = waiting(self)
                    ids = tokens(self.path.split("?")[0], b) if "id_slot" not in b else None
                except Exception as e: say("no tokens for this request, D takes it as it is:", repr(e))
                if ids:
                    n = b.get("max_tokens") or b.get("max_completion_tokens") or b.get("n_predict") or 0; need = len(ids) + (n if n > 0 else 4096) + 8
                    new, _, home = min((d.new(ids), d.load(), i) for i, d in enumerate(dds)); lim = limit(ids, dds[home]); known = new < lim; moved = False
                    use_p = not known and (len(dds) == 1 or new >= LONG or not pp.line or min(d.load() for d in dds) > 0)   # P has a prompt waiting and a server is idle: it reads a short one itself
                    queued = 0
                    if AUTO:
                        with pick_l:   # one after another: each sees what the others have chosen
                            for d in dds: d.v.crowd += 0.1 * (min(d.load(), d.run) - d.v.crowd)
                            pp.v.crowd += 0.1 * (M["p_wait"].n + M["p_read"].n - pp.v.crowd)
                            c = choose(ids, n); _, way, best = c[0]; use_p = way == "moved"; held = dds[best].new(ids); known = not use_p and held < len(ids); chose[way] += 1; chose["home_left"] += new < len(ids) and best != home
                            lim = max(lim, held + 1) if known else lim; home = best; queued = 0 if use_p else held
                            if queued: dds[home].v.queue(queued); dds[home].come(1)
                        say("cheapest: %s server %d, %.1f s; then %s" % (way, best, c[0][0], ", ".join("%s %d %.1f" % (w, i, t) for t, w, i in c[1:4])))
                    if use_p: dd, s = through_p(ids, need, n); moved = s is not None
                    if not s:
                        if queued: dd = dds[home]
                        elif known or 2 * new < len(ids): dd = dds[home]; dd.come(1)
                        else: dd = pick()
                        M["d_wait"].add(1)
                        try: s = dd.take(ids, need)
                        finally: M["d_wait"].add(-1); dd.come(-1)
                        if known and lim <= min(s.cost(ids), dd.on_disk(ids)):   # the conversation was dropped meanwhile
                            dd.give(s); s = None; d2, s = through_p(ids, need); moved = s is not None; dd = d2 or dd; s = s or dd.take(ids, need)
                    direct = not moved; s.ids, s.n_gen = ids, 0; b["id_slot"] = s.i
                    if direct and known: b["n_new_max"] = 2 * lim
                    data = json.dumps(b).encode(); M["d_run"].add(1); running = True; self.seen = {}; at = [dd.writing()]
                    say("%d tokens, %d of them new, server %d slot %d%s" % (len(ids), new, dds.index(dd), s.i, "" if moved or known else ", reads them itself"))
                    if direct:
                        if queued: self.first = lambda v=dd.v, q=queued: v.queue(-q); queued = 0   # until its first token
                        try: ok = self.forward(data, s, known, dd.url)
                        finally:
                            if self.first: self.first(); self.first = None
                        if ok: self.learn(dd, at); return
                        say("D does not hold %d of these tokens as expected, through P" % len(ids)); dd.missed += 1; s.ids = []; dd.forget(ids); dd.give(s); s = None
                        d2, s = through_p(ids, need); dd = d2 or dd; s = s or dd.take(ids, need); s.ids, s.n_gen = ids, 0; b.pop("n_new_max", None); b["id_slot"] = s.i; data = json.dumps(b).encode()
            self.forward(data, s, False, dd and dd.url)
            if running: self.learn(dd, at)
        except (BrokenPipeError, ConnectionResetError): self.close_connection = True   # the client left: closing D's connection stops its answer
        except Exception as e: say("POST", self.path, repr(e)); self.close_connection = True
        finally:
            if running: M["d_run"].add(-1)
            if queued: dd = dd or dds[home]; dd.v.queue(-queued)
            if s: dd.give(s)
class S(socketserver.ThreadingMixIn, HTTPServer): daemon_threads = True; allow_reuse_address = True; request_queue_size = 64
if __name__ == "__main__":
    pp = pool(P); dds += [pool(u) for u in DS]; host, _, port = addr.rpartition(":")
    say("ready: %d x D %d slots, %d tokens of context; P %d slots, %d tokens; prompts with %d new tokens or more through %s" % (len(dds), len(dds[0].slots), dds[0].cap, len(pp.slots), pp.cap, MIN, P)); S((host or "127.0.0.1", int(port)), H).serve_forever()

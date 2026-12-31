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
import json, os, socketserver, subprocess, sys, threading, time, urllib.error, urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
addr, P, D, d_host, d_port, DIR = sys.argv[1:7]
DS = D.split(","); D = DS[0]; LONG = int(os.environ.get("PD_LONG", 16384))
READ = [float(x) for x in os.environ["PD_READ"].split(",")] if os.environ.get("PD_READ") else None
KEY, MIN, SEND = os.environ.get("PD_KEY", ""), int(os.environ.get("PD_MIN", 1024)), os.environ.get("PD_SEND", "state-send")
op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
def ask(url, body=None, raw=False):
    r = op.open(urllib.request.Request(url, None if body is None else json.dumps(body).encode(), { "Content-Type": "application/json", "Authorization": "Bearer " + KEY }), timeout=3600)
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
    def come(p, d):
        with p.cv: p.coming += d
    def new(p, ids):
        with p.cv: return min(p.on_disk(ids), min(x.cost(ids) for x in p.slots))
pp = None; dds = []; pick_l = threading.Lock()
def pick():   # the answering server with the fewest requests; the caller takes the reservation back
    with pick_l: dd = min(dds, key=lambda d: d.load()); dd.come(1); return dd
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
def through_p(ids, need):   # -> a server and a slot taken there that holds all of ids but the last token
    q = s = dd = None; remote = os.environ.get("PD_REMOTE") == "1"
    with names_l: k = names.pop(0)   # the oldest name: its file on D's node was loaded long ago
    name = "pd%d.bin" % k
    try:
        t = [time.time()]; M["p_wait"].add(1)
        try: q = pp.take(ids, len(ids))
        finally: M["p_wait"].add(-1)
        t.append(time.time()); M["p_read"].add(1)
        try: q.ids = []; ask(P + "/completion", { "prompt": ids[:-1], "n_predict": 0, "id_slot": q.i, "cache_prompt": True }); q.ids = ids[:-1]
        finally: M["p_read"].add(-1)
        dd = pick()
        if len(dds) > 1: name = "pd%d@%d.bin" % (k, dds.index(dd))
        t.append(time.time()); r = ask(P + "/slots/%d?action=save" % q.i, { "filename": name }); pp.give(q); q = None; t.append(time.time())
        if not remote: ship(dd, name)
        t.append(time.time()); M["d_wait"].add(1)
        try: s = dd.take(ids, need, True)
        finally: M["d_wait"].add(-1)
        t.append(time.time()); s.ids, s.n_gen = [], 0; ask(dd.url + "/slots/%d?action=erase" % s.i, {}); ask(dd.url + "/slots/%d?action=restore" % s.i, { "filename": name }); t.append(time.time()); s.ids = ids[:-1]
        say("prompt of %d tokens through P: waited %.2f s, read %.2f, saved %.2f, moved %.2f, waited for D %.2f, loaded %.2f s, server %d slot %d" % ((len(ids),) + tuple(b - a for a, b in zip(t, t[1:])) + (dds.index(dd), s.i)))
        return dd, s
    except Exception as e:
        say("prefill server not used:", repr(e))
        if q: pp.give(q)
        if s: s.ids = []; dd.give(s)
        return None, None
    finally:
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
    protocol_version = "HTTP/1.1"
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
            n += c.count(b"data: "); last = (last + c)[-4096:]
            self.wfile.write(b"%x\r\n" % len(c) + c + b"\r\n"); self.wfile.flush()
        self.wfile.write(b"0\r\n\r\n")
        if s:
            i = last.rfind(b'"predicted_n":'); s.n_gen = int(last[i + 14:].split(b",")[0].split(b"}")[0]) if i >= 0 else n
        return True
    def do_GET(self):
        if self.path == "/pd-stats": return self.answer(200, json.dumps(dict({ k: m.get() for k, m in M.items() }, ssd_kept=sum(d.kept for d in dds), ssd_hits=sum(d.hits for d in dds), missed=sum(d.missed for d in dds), slots=sum(len(d.slots) for d in dds), here=here[0], turned_away=here[1], requests=[d.load() for d in dds])).encode())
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
    def serve(self, data):
        s = dd = None; running = False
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
                    if use_p: dd, s = through_p(ids, need); moved = s is not None
                    if not s:
                        if known or 2 * new < len(ids): dd = dds[home]; dd.come(1)
                        else: dd = pick()
                        M["d_wait"].add(1)
                        try: s = dd.take(ids, need)
                        finally: M["d_wait"].add(-1); dd.come(-1)
                        if known and lim <= min(s.cost(ids), dd.on_disk(ids)):   # the conversation was dropped meanwhile
                            dd.give(s); s = None; d2, s = through_p(ids, need); moved = s is not None; dd = d2 or dd; s = s or dd.take(ids, need)
                    direct = not moved; s.ids, s.n_gen = ids, 0; b["id_slot"] = s.i
                    if direct and known: b["n_new_max"] = 2 * lim
                    data = json.dumps(b).encode(); M["d_run"].add(1); running = True
                    say("%d tokens, %d of them new, server %d slot %d%s" % (len(ids), new, dds.index(dd), s.i, "" if moved or known else ", reads them itself"))
                    if direct:
                        if self.forward(data, s, known, dd.url): return
                        say("D does not hold %d of these tokens as expected, through P" % len(ids)); dd.missed += 1; s.ids = []; dd.forget(ids); dd.give(s); s = None
                        d2, s = through_p(ids, need); dd = d2 or dd; s = s or dd.take(ids, need); s.ids, s.n_gen = ids, 0; b.pop("n_new_max", None); b["id_slot"] = s.i; data = json.dumps(b).encode()
            self.forward(data, s, False, dd and dd.url)
        except (BrokenPipeError, ConnectionResetError): self.close_connection = True   # the client left: closing D's connection stops its answer
        except Exception as e: say("POST", self.path, repr(e)); self.close_connection = True
        finally:
            if running: M["d_run"].add(-1)
            if s: dd.give(s)
class S(socketserver.ThreadingMixIn, HTTPServer): daemon_threads = True; allow_reuse_address = True; request_queue_size = 64
if __name__ == "__main__":
    pp = pool(P); dds += [pool(u) for u in DS]; host, _, port = addr.rpartition(":")
    say("ready: %d x D %d slots, %d tokens of context; P %d slots, %d tokens; prompts with %d new tokens or more through %s" % (len(dds), len(dds[0].slots), dds[0].cap, len(pp.slots), pp.cap, MIN, P)); S((host or "127.0.0.1", int(port)), H).serve_forever()

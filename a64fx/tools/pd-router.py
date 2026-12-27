#!/usr/bin/env python3
# One address in front of two llama-servers: P reads long prompts, D answers. Runs on P's node (it sends the files that P saves there).
#   pd-router.py [HOST:]PORT P_URL D_URL D_HOST D_PORT DIR
#   HOST is 127.0.0.1 unless given. DIR: --slot-save-path of P. state-send recv D_PORT DIR P_HOST runs on D's node with D's --slot-save-path.
#   PD_KEY: the --api-key of both servers, also asked of clients. PD_MIN: new tokens from which a prompt goes to P (1024). PD_SEND: the state-send program (PIPE_LINK=tcp: without InfiniBand).
# A chat or completion whose new part (what no slot of D holds yet) is short goes straight to D, to the slot that knows most of it. A long one is read by P up to its last token, the state moves to a
# free slot of D, and D gets the request as the client sent it. If anything on that way fails, D reads the prompt itself.
import json, os, socketserver, subprocess, sys, threading, time, urllib.error, urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
addr, P, D, d_host, d_port, DIR = sys.argv[1:7]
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
class slot:
    def __init__(s, i): s.i, s.ids, s.n_gen, s.busy, s.used = i, [], 0, False, 0.0
    def missing(s, ids):   # tokens of ids that the slot does not hold; its last answer is known by its length only
        c = common(s.ids, ids); return max(0, len(ids) - c - (s.n_gen if c == len(s.ids) else 0))
slots, cv, reading = [], threading.Condition(), threading.Lock()   # reading: one prompt at a time on P
def take(ids, any_slot):   # the free slot that misses least; any_slot: the state comes from P, so the one unused for longest, but never a better known conversation's
    with cv:
        while True:
            free = [s for s in slots if not s.busy]
            if free: break
            cv.wait()
        s = min(free, key=lambda s: (s.missing(ids) if common(s.ids, ids) > 64 else len(ids), s.used)) if not any_slot else min(free, key=lambda s: (common(s.ids, ids) < len(s.ids) // 2, s.used))
        s.busy = True; return s
def give(s):
    with cv: s.busy = False; s.used = time.time(); cv.notify_all()
def tokens(path, b):
    if path.endswith("chat/completions"):
        if any(not isinstance(m.get("content"), (str, type(None))) and any(c.get("type") != "text" for c in m["content"]) for m in b.get("messages", [])): return None   # pictures: D alone
        p = ask(D + "/apply-template", { k: v for k, v in b.items() if k != "stream" })["prompt"]
    else: p = b.get("prompt")
    if isinstance(p, list): return p if p and all(isinstance(t, int) for t in p) else None
    return ask(D + "/tokenize", { "content": p, "add_special": True, "parse_special": True })["tokens"] if isinstance(p, str) else None
def through_p(ids):   # -> a taken slot of D that holds all of ids but the last token
    s = None; name = ""
    try:
        t = [time.time()]
        with reading:
            t.append(time.time()); ask(P + "/completion", { "prompt": ids[:-1], "n_predict": 0, "id_slot": 0, "cache_prompt": True }); t.append(time.time())
            s = take(ids, True); name = "pd%d.bin" % s.i; r = ask(P + "/slots/0?action=save", { "filename": name }); t.append(time.time())
            subprocess.check_call([SEND, "send", d_host, d_port, os.path.join(DIR, name)], timeout=600); t.append(time.time())
        s.ids, s.n_gen = [], 0; ask(D + "/slots/%d?action=erase" % s.i, {}); ask(D + "/slots/%d?action=restore" % s.i, { "filename": name }); t.append(time.time()); s.ids = ids[:-1]
        say("prompt of %d tokens through P: waited %.2f s, read %.2f, saved %.2f, moved %.2f, loaded %.2f s, %.0f MB, slot %d" % ((len(ids),) + tuple(b - a for a, b in zip(t, t[1:])) + (r["n_written"] / 1e6, s.i)))
        return s
    except Exception as e:
        say("prefill server not used:", repr(e))
        if s: give(s)
        return None
    finally:
        try: name and os.unlink(os.path.join(DIR, name))
        except OSError: pass
class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass
    def answer(self, code, body, typ="application/json"):
        self.send_response(code); self.send_header("Content-Type", typ); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
    def forward(self, data, s=None):
        h = { k: v for k, v in self.headers.items() if k.lower() in ("content-type", "authorization", "accept") }
        try: r = op.open(urllib.request.Request(D + self.path, data, h, method=self.command), timeout=3600)
        except urllib.error.HTTPError as e: r = e
        self.send_response(r.status if hasattr(r, "status") and r.status else r.code)
        for k, v in r.headers.items():
            if k.lower() not in ("transfer-encoding", "connection", "content-length", "server", "date", "keep-alive"): self.send_header(k, v)
        self.send_header("Transfer-Encoding", "chunked"); self.end_headers(); n = 0; last = b""
        while True:
            c = r.read1(65536)
            if not c: break
            n += c.count(b"data: "); last = (last + c)[-4096:]
            self.wfile.write(b"%x\r\n" % len(c) + c + b"\r\n"); self.wfile.flush()
        self.wfile.write(b"0\r\n\r\n")
        if s:
            i = last.rfind(b'"predicted_n":'); s.n_gen = int(last[i + 14:].split(b",")[0].split(b"}")[0]) if i >= 0 else n
    def do_GET(self):
        try: self.forward(None)
        except (BrokenPipeError, ConnectionResetError): self.close_connection = True
        except Exception as e: say("GET", self.path, repr(e)); self.close_connection = True
    do_DELETE = do_GET
    def do_POST(self):
        data = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        if KEY and self.headers.get("Authorization", "") != "Bearer " + KEY: return self.answer(401, b'{"error":{"code":401,"message":"Invalid API Key","type":"authentication_error"}}')
        s = None
        try:
            if self.path.split("?")[0] in ("/v1/chat/completions", "/chat/completions", "/completion", "/completions", "/v1/completions"):
                ids = None
                try: b = json.loads(data); ids = tokens(self.path.split("?")[0], b) if "id_slot" not in b else None
                except Exception as e: say("no tokens for this request, D takes it as it is:", repr(e))
                if ids:
                    with cv: new = min(x.missing(ids) if common(x.ids, ids) > 64 else len(ids) for x in slots)
                    if new >= MIN: s = through_p(ids)
                    s = s or take(ids, False); s.ids, s.n_gen = ids, 0; b["id_slot"] = s.i; data = json.dumps(b).encode()
                    say("%d tokens, %d of them new, slot %d" % (len(ids), new, s.i))
            self.forward(data, s)
        except (BrokenPipeError, ConnectionResetError): self.close_connection = True   # the client left: closing D's connection stops its answer
        except Exception as e: say("POST", self.path, repr(e)); self.close_connection = True
        finally:
            if s: give(s)
class S(socketserver.ThreadingMixIn, HTTPServer): daemon_threads = True; allow_reuse_address = True; request_queue_size = 64
if __name__ == "__main__":
    slots.extend(slot(i) for i in range(ask(D + "/props")["total_slots"])); host, _, port = addr.rpartition(":")
    say("ready: %d slots, prompts with %d new tokens or more through %s" % (len(slots), MIN, P)); S((host or "127.0.0.1", int(port)), H).serve_forever()

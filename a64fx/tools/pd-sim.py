#!/usr/bin/env python3
# A reading server and answering servers that only keep the time, for tests of pd-router.py without nodes: pd-sim.py P_PORT D_PORT,D_PORT.. SCALE. Speeds as measured with Qwen4 (4 nodes read, one node answers):
# SIM_P=tok/s, SIM_D=tok/s, SIM_MS=ms a token with one answer,ms more for each further one, SIM_MOVE=s,s per 1000 tokens, SIM_CTX, SIM_SLOTS. A server that reads does not write meanwhile, as the real one.
import json, os, sys, threading, time, zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
X = float(sys.argv[3]); E = lambda k, d: [float(x) for x in os.environ.get(k, d).split(",")]
RP, RD, (T1, T2), (H0, H1) = E("SIM_P", "2500")[0], E("SIM_D", "660")[0], E("SIM_MS", "12,5"), E("SIM_MOVE", "0.3,0.01"); CTX, SL = int(E("SIM_CTX", "163840")[0]), int(E("SIM_SLOTS", "4")[0]); shelf = {}
words = lambda t: [zlib.crc32(w.encode()) % 100000 for w in t.split()]
def text(b): return " ".join("<%s> %s" % (m["role"], m["content"]) for m in b["messages"]) + " <assistant>"
class server:
    def __init__(v, p): v.p, v.ids, v.gpu, v.cv, v.w, v.turn = p, {}, threading.Lock(), threading.Condition(), {}, 0; p or threading.Thread(target=v.passes, daemon=True).start()
    def passes(v):
        while True:
            with v.cv:
                while not v.w: v.cv.wait()
                n = len(v.w)
            with v.gpu: time.sleep((T1 + T2 * (n - 1)) / 1000 / X)
            with v.cv:
                for k in list(v.w): v.w[k] -= 1
                v.w = { k: x for k, x in v.w.items() if x > 0 }; v.turn += 1; v.cv.notify_all()
    def read(v, slot, ids):
        h = v.ids.get(slot, []); n = len(h) if h and ids[:len(h)] == h else 0; new = max(1, len(ids) - n)
        for a in range(0, new, 2048):
            with v.gpu: time.sleep(min(2048, new - a) / (RP if v.p else RD) / X)
        if v.p: time.sleep(0.4 / X)
        v.ids[slot] = list(ids); return new
def handler(v):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        def log_message(self, *a): pass
        def out(self, j, code=200): b = json.dumps(j).encode(); self.send_response(code); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
        def do_GET(self): self.out(dict(total_slots=SL, default_generation_settings=dict(n_ctx=CTX)))
        def do_POST(self):
            b = json.loads(self.rfile.read(int(self.headers["Content-Length"]))); u = self.path
            if u == "/tokenize": return self.out(dict(tokens=words(b["content"])))
            if u == "/apply-template": return self.out(dict(prompt=text(b)))
            if u.startswith("/slots/"):
                i = int(u.split("/")[2].split("?")[0])
                if "erase" in u: v.ids.pop(i, None)
                elif "save" in u: k = len(v.ids[i]) / 1000; time.sleep((H0 + H1 * k) / 2 / X); shelf[b["filename"]] = v.ids[i]
                else:
                    k = len(shelf[b["filename"]]) / 1000
                    with v.gpu: time.sleep((H0 + H1 * k) / 2 / X)
                    v.ids[i] = shelf[b["filename"]]
                return self.out({})
            ids = b["prompt"] if "prompt" in b else words(text(b)); slot = b.get("id_slot", 0); t0 = time.time(); new = v.read(slot, ids); t1 = time.time(); n = b.get("max_tokens") or b.get("n_predict") or 0
            if not n: return self.out(dict(timings=dict(prompt_n=new)))
            self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.send_header("Transfer-Encoding", "chunked"); self.end_headers(); k = object(); got = 0; ans = []
            def ev(j): m = b"data: " + json.dumps(j).encode() + b"\n\n"; self.wfile.write(b"%x\r\n" % len(m) + m + b"\r\n"); self.wfile.flush()
            with v.cv: v.w[k] = n; v.cv.notify_all()
            while got < n:
                with v.cv:
                    have = n - v.w.get(k, 0)
                    while have == got: v.cv.wait(); have = n - v.w.get(k, 0)
                for i in range(got, have): w = "w%d_%d" % (slot, zlib.crc32(b"%d" % (len(ids) + i)) % 9999); ans.append(w); ev(dict(choices=[dict(delta=dict(content=w + " "))]))
                got = have
            v.ids[slot] = ids + words(" ".join(ans)); t2 = time.time()
            ev(dict(choices=[], usage=dict(prompt_tokens=len(ids), completion_tokens=n), timings=dict(prompt_n=new, prompt_ms=(t1 - t0) * 1000, predicted_n=n, predicted_ms=(t2 - t1) * 1000))); self.wfile.write(b"0\r\n\r\n")
    return H
class S(ThreadingHTTPServer): daemon_threads = True; request_queue_size = 128
for p, ps in ((True, sys.argv[1]), (False, sys.argv[2])):
    for q in ps.split(","): threading.Thread(target=S(("127.0.0.1", int(q)), handler(server(p))).serve_forever, daemon=True).start()
print("up", flush=True); threading.Event().wait()

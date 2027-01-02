# pd-load.py LABEL URL[,URL...] USERS[,USERS...] MEAN_PROMPT MEAN_ANSWER WINDOW LEVELS: a deployment in small: 1 .. many users in conversations with pauses, against one address (or several servers, a user
# stays on one), from very uniform to very mixed work. Only the variety changes with the level: the mean length of a conversation's first prompt and of the answers, the mean pause (8 s) and the turns per
# conversation (2 on average) stay the same. Lengths are quantiles of the level's distribution in a random order with a fixed seed: every configuration gets the same work.
# PD_KEY; the answers have exactly the wanted length (ignore_eos). Level 9: one conversation that fills the window, two turns
import glob, json, math, os, queue, random, statistics, sys, threading, time, urllib.request
lab, urls, users, MP, MA, LONG, levels = sys.argv[1], sys.argv[2].split(","), [int(x) for x in sys.argv[3].split(",")], float(sys.argv[4]), float(sys.argv[5]), int(sys.argv[6]), [int(x) for x in sys.argv[7].split(",")]
PAUSE = float(os.environ.get("PD_PAUSE", 8))
op = urllib.request.build_opener(urllib.request.ProxyHandler({})); H = { "Content-Type": "application/json", "Authorization": "Bearer " + os.environ.get("PD_KEY", "") }; KW = json.loads(os.environ.get("CHAT_KW", "{}"))
def rd(ps): return "".join(open(f, errors="ignore").read() for p in ps for f in sorted(glob.glob(p, recursive=True)))
code, prose = rd(["src/*.cpp", "ggml/src/*.c", "common/*.cpp"]), rd(["docs/**/*.md", "tools/**/README.md", "a64fx/autoloop/*.md", "*.md"])
#        name            code / prose / edits      spread of prompts, answers   of pauses (sd / mean)   turns     conversations on an earlier one's document
LEVEL = { 0: ("uniform",        (1.0, 0.0, 0.0),    0.0, 0.0, 0.3, (2, 2), 0.0), 1: ("slightly mixed", (0.75, 0.25, 0.0),  0.4, 0.3, 0.7, (1, 3), 0.0),
          2: ("mixed",          (0.4, 0.4, 0.2),    1.0, 0.7, 1.0, (1, 3), 0.15), 3: ("very mixed",    (0.34, 0.33, 0.33), 1.6, 1.0, 2.5, (1, 3), 0.3), 8: ("full windows, answers at the same time", (0.0, 1.0, 0.0), 0.0, 0.0, 0.3, (2, 2), 0.0), 9: ("one full window", (0.0, 1.0, 0.0), 0.0, 0.0, 0.3, (2, 2), 0.0) }
def get(u): return json.load(op.open(urllib.request.Request(u, headers=H), timeout=60))
def ratio(t):   # characters per token
    x = t[len(t) // 3:][:200000]; r = json.load(op.open(urllib.request.Request(urls[0] + "/tokenize", json.dumps({ "content": x }).encode(), H), timeout=120)); return len(x) / len(r["tokens"])
cpt = { "code": ratio(code), "prose": ratio(prose) }; cpt["edit"] = cpt["code"]
def spread(n, mean, sigma, lo, hi, rng):   # n quantiles of a lognormal, cut to lo .. hi, with exactly this mean
    z = [statistics.NormalDist().inv_cdf((i + 0.5) / n) for i in range(n)] if hasattr(statistics, "NormalDist") else [inv((i + 0.5) / n) for i in range(n)]
    a, b = 1e-3 * mean, 1e3 * mean
    for _ in range(80):
        m = math.sqrt(a * b); v = [min(hi, max(lo, m * math.exp(sigma * x))) for x in z]
        if sum(v) / n < mean: a = m
        else: b = m
    rng.shuffle(v); return [int(x) for x in v]
def inv(p):   # Python 3.6 has no NormalDist
    a, b = -8.0, 8.0
    for _ in range(60):
        m = (a + b) / 2
        if 0.5 * (1 + math.erf(m / math.sqrt(2))) < p: a = m
        else: b = m
    return a
def text(kind, n, rng):
    t = prose if kind == "prose" else code; k = min(int(n * cpt[kind]), len(t) - 1); a = rng.randrange(len(t) - k); return t[a:a + k]
ASK = { "code": "Continue this code with further functions in the same style.", "prose": "Write a detailed essay about the ideas in this text.", "edit": "Repeat the last part of this code with every variable renamed to a longer name." }
def ask(u, msgs, n):
    t0 = time.time(); ts = []; out = []; use = {}; tail = b""
    r = op.open(urllib.request.Request(u + "/v1/chat/completions", json.dumps(dict(messages=msgs, max_tokens=n, temperature=0, ignore_eos=True, stream=True, stream_options={ "include_usage": True }, chat_template_kwargs=KW)).encode(), H), timeout=3600)
    for l in r:
        if l.strip(): tail = l
        if not l.startswith(b"data: {"): continue
        j = json.loads(l[6:].decode()); use = j.get("usage") or use; d = (j.get("choices") or [{}])[0].get("delta", {}); x = (d.get("content") or "") + (d.get("reasoning_content") or "")
        if x: ts.append(time.time()); out.append(x)
        if "error" in j: raise RuntimeError(json.dumps(j["error"])[:200])
    if not ts or not use: raise RuntimeError("no answer, last line: %r" % tail[:160])
    return t0, ts, "".join(out), use
q = lambda v, p: sorted(v)[min(len(v) - 1, int(p * len(v)))] if v else float("nan")
def run(lv, U):
    name, share, sp, sa, sd, tr, again = LEVEL[lv]; NS = 1 if lv == 9 else U if lv == 8 else max(6, 3 * U // 2); meet = threading.Barrier(U); rng = random.Random(1000 + 10 * U + lv); P = spread(NS, MP, sp, 200, LONG // 2, rng); A = spread(NS, MA, sa, 32, 4 * MA, rng)
    if lv == 9: P = [int(0.955 * LONG)]
    if lv == 8: P = [int(0.94 * LONG)] * NS   # a first answer of 32 tokens, then all go on together
    kinds = rng.choices(["code", "prose", "edit"], share, k=NS); turns = [rng.randint(*tr) - 1 for _ in range(NS)]; doc = list(range(NS))
    for i in range(3, NS):   # another question on the text of an earlier conversation
        if rng.random() < again: j = rng.randrange(max(0, i - 2 * U - 4), i); doc[i], P[i], kinds[i] = doc[j], P[j], kinds[j]
    work = queue.Queue(); [work.put(i) for i in range(NS)]; res = []; bad = []; lock = threading.Lock(); t_empty = [None]
    def user(w):
        r = random.Random(77 * lv + w); u = urls[w % len(urls)]; time.sleep(r.random() * min(PAUSE, U / 4.0))
        while True:
            try: i = work.get_nowait()
            except queue.Empty:
                with lock: t_empty[0] = t_empty[0] or time.time()
                return
            g = random.Random(10000 * lv + 7 * i); k = kinds[i]; msgs = [{ "role": "user", "content": "Text %s%d-%d-%d.\n%s\n\n%s%s" % (os.environ.get("PD_SALT", ""), lv, U, doc[i], text(k, P[i], random.Random(1000000 * lv + 1000 * U + doc[i])), ASK[k], "" if doc[i] == i else " Take point %d of it first." % i) }]; seen = 0; n = 32 if lv == 8 else A[i]
            for turn in range(1 + turns[i]):
                try: t0, ts, out, use = ask(u, msgs, n)
                except Exception as e:
                    why = e.read()[:200] if hasattr(e, "read") else b""
                    with lock: bad.append("%d tokens, turn %d: %r %s" % (P[i], turn, e, why))
                    meet.abort()
                    break
                with lock: res.append(dict(t0=t0, ts=ts, kind=k, turn=turn, ctx=use["prompt_tokens"], new=use["prompt_tokens"] - seen, out=use["completion_tokens"]))
                seen = use["prompt_tokens"] + use["completion_tokens"]; msgs += [{ "role": "assistant", "content": out }, { "role": "user", "content": text(k, g.randrange(30, 600), g) + "\n\nGo on with this." }]; n = max(32, int(n * g.uniform(0.4, 1.4)))
                if lv == 8:
                    n = int(MA)
                    try: turn or meet.wait()
                    except threading.BrokenBarrierError: pass
                    continue
                time.sleep(min(12 * PAUSE, r.gammavariate(1 / sd ** 2, PAUSE * sd ** 2)))
    st0 = [stats(u) for u in urls]; t0 = time.time(); th = [threading.Thread(target=user, args=(w,)) for w in range(U)]; [t.start() for t in th]; [t.join() for t in th]
    t1 = max(r["ts"][-1] for r in res); T = t1 - t0; te = (t_empty[0] or t1) - t0; first = [r["ts"][0] - r["t0"] for r in res]; rate = [(len(r["ts"]) - 1) / (r["ts"][-1] - r["ts"][0]) for r in res if len(r["ts"]) > 8 and (lv != 8 or r["turn"])]; gaps = [b - a for r in res for a, b in zip(r["ts"], r["ts"][1:])]
    allt = sorted(t for r in res for t in r["ts"]); steady = [t for t in allt if t0 + 30 <= t <= t0 + te]; ctx = [r["ctx"] for r in res]
    print("== %s, %s, %d users: %d requests in %.0f s, %d failed" % (lab, name, U, len(res), T, len(bad)))
    print("   work: prompts %d .. %d tokens (median %d), new tokens %d, answers %d .. %d, %d tokens; %s; %d follow-up turns" % (min(ctx), max(ctx), q(ctx, 0.5), sum(r["new"] for r in res), min(r["out"] for r in res), max(r["out"] for r in res), sum(r["out"] for r in res),
          ", ".join("%s %d" % (k, sum(r["kind"] == k for r in res)) for k in ("code", "prose", "edit")), sum(r["turn"] > 0 for r in res)))
    print("   RESULT %s | level %d | users %d | prompt %.0f tok/s | answers %.1f tok/s (while requests were waiting %.1f) | %.2f requests/min" % (lab, lv, U, sum(r["new"] for r in res) / T, sum(r["out"] for r in res) / T, len(steady) / max(1.0, te - 30), 60 * len(res) / T))
    f1 = [f for f, r in zip(first, res) if r["new"] < 1024]; f2 = [f for f, r in zip(first, res) if r["new"] >= 1024]
    print("   first token: median %.1f s, 95%% %.1f; prompts under 1k new tokens %.1f / %.1f (%d), longer %.1f / %.1f; each answer: median %.1f tok/s, slowest 5%% %.1f; pauses between tokens: 99%% %.2f s, longest %.1f" % (
        q(first, 0.5), q(first, 0.95), q(f1, 0.5), q(f1, 0.95), len(f1), q(f2, 0.5), q(f2, 0.95), q(rate, 0.5), q(rate, 0.05), q(gaps, 0.99), max(gaps)))
    rt = lambda r: (len(r["ts"]) - 1) / max(1e-9, r["ts"][-1] - r["ts"][0]); sp = [(rt(r), r["ctx"]) for r in res if len(r["ts"]) > 8 and (lv != 8 or r["turn"])]; deep = [x for x, c in sp if c >= 65536]; pc = lambda v, m: 100.0 * sum(x >= m for x in v) / max(1, len(v))
    print("   per user (wanted: 30 - 50 tok/s): %.0f%% of the answers at 30 tok/s or more, %.0f%% at 50 or more, slowest %.1f; with 64k tokens or more of context: %d answers, %.0f%% at 30 or more" % (pc([x for x, _ in sp], 30), pc([x for x, _ in sp], 50), min(x for x, _ in sp), len(deep), pc(deep, 30)))
    for a, b in zip(st0, [stats(u) for u in urls]):
        if a and b: print("   busy: reading %.0f%% of the time (%.1f prompts at once, %.1f waiting), answering %.0f%% (%.1f at once, %.1f waiting); conversations sent to the SSD %d, back from it %d, missing there %d" % (tuple(100 * (b[k]["busy_s"] - a[k]["busy_s"]) / T if w == "b" else (b[k]["sum_s"] - a[k]["sum_s"]) / T for k, w in (("p_read", "b"), ("p_read", "s"), ("p_wait", "s"), ("d_run", "b"), ("d_run", "s"), ("d_wait", "s"))) + (b["ssd_kept"] - a["ssd_kept"], b["ssd_hits"] - a["ssd_hits"], b["missed"] - a["missed"])))
    for b in bad[:4]: print("   failed:", b[:260])
    big = max(res, key=lambda r: r["ctx"]); print("   longest: %d tokens of prompt, first token after %.1f s, %d tokens of answer at %.1f tok/s" % (big["ctx"], big["ts"][0] - big["t0"], big["out"], (len(big["ts"]) - 1) / max(1e-9, big["ts"][-1] - big["ts"][0])))
    if os.environ.get("PD_JSON"):
        with open(os.environ["PD_JSON"], "a") as f: f.write(json.dumps(dict(label=lab, level=lv, users=U, T=T, te=te, req=[[round(r["t0"] - t0, 2), round(r["ts"][0] - t0, 2), round(r["ts"][-1] - t0, 2), r["ctx"], r["new"], r["out"], r["kind"], r["turn"]] for r in res])) + "\n")
    sys.stdout.flush()
def stats(u):
    try: return get(u + "/pd-stats")
    except Exception: return None
for lv in levels:
    for U in ([1] if lv == 9 else users): run(lv, U); time.sleep(3)

# window-chat.py URL LABEL DEPTHS N: decode speed deep in one conversation that grows to DEPTHS (the target: 30 - 50 tok/s for a user at ~250k tokens, whatever the model). Every step appends text and a question as
# tokens, so only the new part is read; then N answer tokens each for code and prose. CHAT_KW as in length-chat.py
import glob, json, os, sys, time, urllib.request
url, lab, n = sys.argv[1], sys.argv[2], int(sys.argv[4]); depths = [int(x) for x in sys.argv[3].split(",")]; op = urllib.request.build_opener(urllib.request.ProxyHandler({})); kw = json.loads(os.environ.get("CHAT_KW", '{ "enable_thinking": false }'))
def post(p, b): return json.load(op.open(urllib.request.Request(url + p, json.dumps(b).encode(), { "Content-Type": "application/json", "Authorization": "Bearer " + os.environ.get("PD_KEY", "") }), timeout=10800))
tok = lambda t: post("/tokenize", { "content": t, "parse_special": True })["tokens"]
rd = lambda ps: "".join("\n// file: %s\n" % f + open(f, errors="ignore").read() for p in ps for f in sorted(glob.glob(p, recursive=True)))
text = tok((rd(["common/*.cpp", "src/llama-*.cpp"])[:700000] + rd(["docs/**/*.md"])[:300000] + rd(["ggml/src/*.cpp", "ggml/src/*.c"]))[:1600000]); at = 0
ask = { "code": "\n\nWrite a C++ unit test for one function of the code above, with comments.", "prose": "\n\nExplain to a new graduate student, in plain prose without lists or code, what the text above does and how its parts fit together." }
mark = "@@TEXT@@"; head, tail = post("/apply-template", { "messages": [{ "role": "user", "content": mark }], "chat_template_kwargs": kw })["prompt"].split(mark); ids = []
for d in depths:
    for kind in ("code", "prose"):
        q = tok(ask[kind] + tail); h = tok(head); k = max(16, d - len(ids) - len(q) - len(h)) if kind == "code" else 16
        assert at + k <= len(text), "the text is too short"
        ids += h + text[at:at + k] + q; at += k; t0 = time.time()
        r = post("/completion", { "prompt": ids, "n_predict": n, "temperature": 0.0, "cache_prompt": True, "ignore_eos": True, "return_tokens": True, "id_slot": 0 }); t = r["timings"]; dn = t.get("draft_n") or 0
        print("   WIN %-22s %-5s depth %6d: %6d tokens read at %6.1f tok/s, first token after %7.1f s | decode %6.2f tok/s%s" % (lab, kind, len(ids), t["prompt_n"], t["prompt_per_second"], t["prompt_ms"] / 1000, t["predicted_per_second"], " | %d drafted, %.0f%% accepted" % (dn, 100.0 * (t.get("draft_n_accepted") or 0) / dn) if dn else ""), flush=True)
        ids += r["tokens"]

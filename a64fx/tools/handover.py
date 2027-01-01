#!/usr/bin/env python3
# One conversation: the reading server P takes the prompt, its state goes to the answering server D, D writes. handover.py P_URL D_URL DEPTHS N. Text and key as in window-chat.py (run from the repository's root)
import glob, json, os, sys, time, urllib.request
P, D, depths, n = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(",")], int(sys.argv[4]); op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
def post(u, b): return json.load(op.open(urllib.request.Request(u, json.dumps(b).encode(), {"Content-Type": "application/json", "Authorization": "Bearer " + os.environ.get("PD_KEY", "")}), timeout=10800))
tok = lambda t: post(D + "/tokenize", {"content": t, "parse_special": True})["tokens"]
rd = lambda ps: "".join("\n// file: %s\n" % f + open(f, errors="ignore").read() for p in ps for f in sorted(glob.glob(p, recursive=True)))
text = tok((rd(["common/*.cpp", "src/llama-*.cpp"])[:700000] + rd(["docs/**/*.md"])[:300000] + rd(["ggml/src/*.cpp", "ggml/src/*.c"]))[:1600000]); at = 0; ids = []
mark = "@@TEXT@@"; head, tail = post(D + "/apply-template", {"messages": [{"role": "user", "content": mark}], "chat_template_kwargs": {"enable_thinking": False}})["prompt"].split(mark); head, tail = tok(head), tok(tail)
ask = {"code": tok("\n\nWrite a C++ unit test for one function of the code above, with comments."), "prose": tok("\n\nExplain to a new graduate student, in plain prose without lists or code, what the text above does.")}
for d in depths:
    for kind in ("code", "prose"):
        k = max(16, d - len(ids) - 60) if kind == "code" else 400
        ids += head + text[at:at + k] + ask[kind] + tail; at += k; t = [time.time()]; f = "ho%d%s.bin" % (d, kind); c = dict(cache_prompt=True, temperature=0, id_slot=0)
        r = post(P + "/completion", dict(prompt=ids[:-1], n_predict=0, **c)); t.append(time.time()); post(P + "/slots/0?action=save", {"filename": f}); t.append(time.time())
        try: post(D + "/slots/0?action=restore", {"filename": f})
        except urllib.error.HTTPError as e: print("   HANDOVER restore failed:", e.read()[:300]); sys.exit(1)
        t.append(time.time()); a = post(D + "/completion", dict(prompt=ids, n_predict=n, ignore_eos=True, return_tokens=True, **c)); g, q = a["timings"], r["timings"]
        print("   HANDOVER %-5s depth %6d: %6d tokens read at %6.1f tok/s, state sent in %5.2f s, loaded in %5.2f s, first token after %6.2f s in all | %d read by the writer | writes %6.2f tok/s%s" % (kind, len(ids), q["prompt_n"], q["prompt_per_second"],
              t[2] - t[1], t[3] - t[2], t[3] - t[0] + g["prompt_ms"] / 1000, g["prompt_n"], g["predicted_per_second"], ", drafts taken %d of %d" % (g.get("draft_n_accepted", 0), g["draft_n"]) if g.get("draft_n") else ""), flush=True)
        if kind == "code" and d == depths[0]: print("   its answer begins:", json.dumps(a["content"][:160]))
        ids += a["tokens"]

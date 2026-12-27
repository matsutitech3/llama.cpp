# Prompt and decode speed of a running llama-server against prompt length.  URL LABEL LENGTHS N [LENGTHS2]
# code: source code as context, a new function asked for | edit: the same with a function to be printed again with small changes | prose: documents as context, an explanation asked for.
# LENGTHS2: the lengths for edit and prose. DUMP=DIR: only write the prompts in the model's chat template there, for pipe-node
import glob, json, os, sys, urllib.request
url, lab, n = sys.argv[1], sys.argv[2], int(sys.argv[4]); lengths = [int(x) for x in sys.argv[3].split(",")]; some = [int(x) for x in (sys.argv[5] if len(sys.argv) > 5 else sys.argv[3]).split(",")]
op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
def post(path, b): return json.load(op.open(urllib.request.Request(url + path, json.dumps(b).encode(), { "Content-Type": "application/json" }), timeout=1800))
def read(fs, size): return "".join("\n// file: %s\n" % f + open(f, errors="ignore").read() for f in fs)[:size]
def tok(t): return post("/tokenize", { "content": t })["tokens"]
src = open("a64fx/tools/server-bench.py").read()[:3000 if n > 64 else 200]
code = tok(read(sorted(glob.glob("common/*.cpp")) + sorted(glob.glob("src/llama-*.cpp")), 1200000)); docs = tok(read(sorted(glob.glob("docs/**/*.md", recursive=True)) + sorted(glob.glob("tools/*/README*.md")), 800000))
ask = { "code":  (code, "\n\nWrite a C++ unit test for one function of the code above, with comments."),
        "edit":  (code, "\n\nThat was the project. Now rewrite this Python script with type hints and docstrings, keep everything else as it is, and print the whole result:\n" + src),
        "prose": (docs, "\n\nExplain to a new graduate student, in plain prose without lists or code, what the project documented above does and how its parts fit together.") }
at = {}; kw = json.loads(os.environ.get("CHAT_KW", '{ "enable_thinking": false }')); D = os.environ.get("DUMP")
for kind in ("code", "edit", "prose"):
    toks, q = ask[kind]; extra = len(tok(q)) + 12
    for L in lengths if kind == "code" else some:   # every request takes the next piece of the text, so nothing comes from a cache
        k = max(16, L - extra); a = at.get(id(toks), 0)
        if a + k > len(toks): a = 0
        ctx = post("/detokenize", { "tokens": toks[a:a + k] })["content"]; at[id(toks)] = a + k
        if D:
            open("%s/%s_%06d.txt" % (D, kind, L), "w").write(post("/apply-template", { "messages": [{ "role": "user", "content": ctx + q }], "chat_template_kwargs": kw })["prompt"]); continue
        r = post("/v1/chat/completions", { "messages": [{ "role": "user", "content": ctx + q }], "temperature": 0.0, "max_tokens": n, "cache_prompt": False, "chat_template_kwargs": kw })
        t = r["timings"]; d = t.get("draft_n") or 0
        print("   LEN %-13s %-5s prompt %6d tokens %7.1f tok/s, first token after %7.2f s | decode %4d tokens %6.2f tok/s%s" % (lab, kind, t["prompt_n"], t["prompt_per_second"], t["prompt_ms"] / 1000, t["predicted_n"], t["predicted_per_second"],
              " | %d drafted, %.0f%% accepted" % (d, 100.0 * (t.get("draft_n_accepted") or 0) / d) if d else ""), flush=True)

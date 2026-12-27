# Prompt and decode speed of a running llama-server against prompt length: chat requests, source code as context, a coding question at the end.  URL LABEL LENGTHS N
import glob, json, sys, urllib.request
url, lab, lengths, n = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(",")], int(sys.argv[4])
op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
def post(path, b): return json.load(op.open(urllib.request.Request(url + path, json.dumps(b).encode(), { "Content-Type": "application/json" }), timeout=1800))
text = "".join("\n// file: %s\n" % f + open(f, errors="ignore").read() for f in sorted(glob.glob("common/*.cpp")) + sorted(glob.glob("src/llama-*.cpp")))[:1200000]
toks = post("/tokenize", { "content": text })["tokens"]
at = 0
for L in lengths:   # every length takes the next piece of the sources, so nothing comes from a cache
    k = max(16, L - 60)
    if at + k > len(toks): at = 0
    ctx = post("/detokenize", { "tokens": toks[at:at + k] })["content"]; at += k
    r = post("/v1/chat/completions", { "messages": [{ "role": "user", "content": ctx + "\n\nWrite a C++ unit test for one function of the code above, with comments." }], "temperature": 0.0, "max_tokens": n,
                                       "cache_prompt": False, "chat_template_kwargs": { "enable_thinking": False } })
    t = r["timings"]; d = t.get("draft_n") or 0
    print("   LEN %-14s prompt %6d tokens %7.1f tok/s, first token after %7.2f s | decode %4d tokens %6.2f tok/s%s" % (lab, t["prompt_n"], t["prompt_per_second"], t["prompt_ms"] / 1000, t["predicted_n"], t["predicted_per_second"],
          " | %d drafted, %.0f%% accepted" % (d, 100.0 * (t.get("draft_n_accepted") or 0) / d) if d else ""), flush=True)

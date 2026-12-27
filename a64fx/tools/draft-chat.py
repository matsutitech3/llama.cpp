# Drafts and context cache on a running llama-server.  speed URL LABEL REF.json: ten prompts (code, edits, prose) | cache URL LABEL STATE.json: turns of two
# conversations that push each other out of the slot; the state goes on after a restart of the server
import json, os, sys, time, urllib.request
mode, url, lab, path = sys.argv[1:5]
op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
src = open("a64fx/tools/server-bench.py").read()
def dump(url, name, msgs):
    b = { "messages": msgs, "chat_template_kwargs": json.loads(os.environ.get("CHAT_KW", '{ "reasoning_effort": "low" }')) }
    r = json.load(op.open(urllib.request.Request(url + "/apply-template", json.dumps(b).encode(), { "Content-Type": "application/json" }), timeout=300))
    open(os.path.join(os.environ["DUMP"], name.replace(" ", "_").replace("+", "and") + ".txt"), "w").write(r["prompt"])
def ask(msgs, n=400, temp=0.0, cache=False):
    b = { "messages": msgs, "temperature": temp, "seed": 7, "max_tokens": n, "cache_prompt": cache, "chat_template_kwargs": json.loads(os.environ.get("CHAT_KW", '{ "reasoning_effort": "low" }')) }
    t0 = time.time(); r = json.load(op.open(urllib.request.Request(url + "/v1/chat/completions", json.dumps(b).encode(), { "Content-Type": "application/json" }), timeout=900))
    m = r["choices"][0]["message"]; return m, r.get("timings", {}), time.time() - t0
def acc(t): d = t.get("draft_n") or 0; return "%4d drafted, %3.0f%% accepted" % (d, 100.0 * (t.get("draft_n_accepted") or 0) / d) if d else "no drafts"
if mode == "speed":
    qs = [("C code", "Write a complete C implementation of a red-black tree with insert, delete and in-order traversal, with comments.", 0.0),
          ("Python code", "Write a Python module that parses Slurm sacct output into dataclasses, with a command line, error handling and unit tests.", 0.0),
          ("Python, t=0.7", "Write a Python module that parses Slurm sacct output into dataclasses, with a command line, error handling and unit tests.", 0.7),
          ("edit", "Rewrite this Python function with type hints and a docstring, keep everything else as it is, and print the whole result:\n" + src[:3500], 0.0),
          ("code + text", "Explain step by step how a hash table with open addressing works, with a short C function after each step.", 0.0),
          ("Fortran code", "Write a Fortran module for a conjugate gradient solver with a CSR matrix, OpenMP, and a small test program.", 0.0),
          ("shell script", "Write a bash script that submits a parameter sweep to Slurm, collects the results into a CSV file and resubmits failed jobs.", 0.0),
          ("refactor", "Refactor this Python code into smaller functions and print the complete new version:\n" + src[3500:7000], 0.0),
          ("bug hunt", "Find and explain the bugs in this C function, then give a corrected version:\nint *merge(int *a, int n, int *b, int m) { int r[n+m]; int i, j, k; while (i < n && j < m) { if (a[i] < b[j]) r[k++] = a[i++]; else r[k++] = b[i++]; } return r; }", 0.0),
          ("prose", "Explain to a new graduate student how a modern supercomputer is built, from the processor to the network and the file system.", 0.0)]
    tot = [0, 0.0]
    if os.environ.get("DUMP"):   # the prompts in the model's chat template, one file each, for pipe-node (greedy: without the one at t = 0.7)
        for k, q, temp in qs:
            if temp == 0.0: dump(url, k, [{ "role": "user", "content": q }])
        sys.exit(0)
    for k, q, temp in qs:
        m, t, _ = ask([{ "role": "user", "content": q }], temp=temp); n = t.get("predicted_n", 0); s = t.get("predicted_per_second", 1e-9)
        if k != "prose": tot[0] += n; tot[1] += n / s
        print("   %-24s %-14s %6.2f tok/s, %s" % (lab, k, s, acc(t)), flush=True)
    print("   %-24s %-14s %6.2f tok/s" % (lab, "all code", tot[0] / max(tot[1], 1e-9)), flush=True)
else:
    try: st = json.load(open(path))
    except OSError: st = { "A": [], "B": [], "n": 0 }
    first = { "A": "Here is a program.\n" + src[:9000] + "\nList its functions with one line each.", "B": "Here is a document.\n" + open("README.md").read()[:9000] + "\nSummarize it in five points." }
    more = { "A": ["Now write the first function again with type hints.", "Write a unit test for it.", "Write that test with pytest fixtures."], "B": ["Which point matters most, and why?", "Give a counterargument.", "Combine both in one paragraph."] }
    for c in ("A", "B", "A", "B"):
        k = len(st[c]) // 2; st[c].append({ "role": "user", "content": first[c] if k == 0 else more[c][(k - 1) % 3] })
        m, t, dt = ask(st[c], n=160, cache=True)
        print("   %-24s conversation %s, turn %d: %5d tokens from the cache, %5d read, first token after %5.2f s, %6.2f tok/s, %s" % (lab, c, k + 1, t.get("cache_n", 0), t.get("prompt_n", 0),
              t.get("prompt_ms", 0) / 1000, t.get("predicted_per_second", 0), acc(t)), flush=True)
        st[c].append({ "role": "assistant", "content": m.get("content") or "", **({ "reasoning_content": m["reasoning_content"] } if m.get("reasoning_content") else {}) })
    m, t, dt = ask(st["A"][:-1], n=160)
    print("   %-24s conversation A, last turn again without the cache: %5d read, first token after %5.2f s, %6.2f tok/s, %s" % (lab, t.get("prompt_n", 0), t.get("prompt_ms", 0) / 1000, t.get("predicted_per_second", 0), acc(t)), flush=True)
    json.dump(st, open(path, "w"))

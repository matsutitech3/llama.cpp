# pd-chat-test.py LABEL URL WORDS N [KEY from PD_KEY]: through the chat API, as a client: a long prompt (first token, answer), its second turn, then a long prompt while another user reads an answer
import glob, hashlib, json, os, sys, threading, time, urllib.request
lab, U, words, N = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); op = urllib.request.build_opener(urllib.request.ProxyHandler({})); KW = json.loads(os.environ.get("CHAT_KW", "{}"))
W = " ".join(open(f, errors="ignore").read() for f in sorted(glob.glob("src/llama-*.cpp"))[:14]).split(" ")
def chat(msgs, n, times=None):
    t0 = time.time(); first = None; out = []; tm = {}
    r = op.open(urllib.request.Request(U + "/v1/chat/completions", json.dumps(dict(messages=msgs, max_tokens=n, temperature=0, stream=True, timings_per_token=True, chat_template_kwargs=KW)).encode(), { "Content-Type": "application/json", "Authorization": "Bearer " + os.environ.get("PD_KEY", "") }), timeout=1800)
    for l in r:
        if not l.startswith(b"data: {"): continue
        j = json.loads(l[6:].decode()); tm = j.get("timings") or tm; d = (j.get("choices") or [{}])[0].get("delta", {}); x = (d.get("content") or "") + (d.get("reasoning_content") or "")
        if x: first = first or time.time() - t0; out.append(x); times is None or times.append(time.time())
    return "".join(out), first or 0, tm
q = lambda k, n: [{ "role": "user", "content": "Text %d:\n" % k + " ".join(W[k * 1000:k * 1000 + n]) + "\n\nSummarise what this code does." }]
def show(what, a): print("   %-9s %-24s first token %7.2f s, D read %5d tokens, decode %6.1f tok/s, answer %s" % (lab, what, a[1], a[2].get("prompt_n", -1), a[2].get("predicted_per_second", 0), hashlib.md5(a[0].encode()).hexdigest()[:8]), flush=True)
m = q(1, words); a = chat(m, N); show("long prompt", a)
m += [{ "role": "assistant", "content": a[0] }, { "role": "user", "content": "Shorter, please." }]; show("second turn", chat(m, N))
show("short prompt", chat(q(3, 30), N)); times = []; w = threading.Thread(target=lambda: chat([{ "role": "user", "content": "Write a very long story about a lighthouse, at least 5000 words." }], N * 40, times)); w.start(); time.sleep(1.5)
t0 = time.time(); a = chat(q(5, words), 1); t1 = time.time(); w.join(); show("long prompt, 2 users", a); d = [x for x in times if t0 <= x <= t1]
print("   %-9s the other user meanwhile: %.1f tok/s, longest pause %.2f s" % (lab, len(d) / max(1e-9, min(t1, times[-1]) - t0), max([b - a for a, b in zip(times, times[1:])] + [0])), flush=True)

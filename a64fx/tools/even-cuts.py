#!/usr/bin/env python3
# PIPE_CUTS for S stages: as even as possible in MoE layers, with an attention layer in every stage. even-cuts.py MODEL.gguf S   (the layer table on stderr)
import itertools, os, re, subprocess, sys
o = subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "gguf-kv.py"), sys.argv[1], r"attention\.head_count_kv$", r"expert_feed_forward_length$", r"block_count$", r"nextn_predict_layers$"], stdout=subprocess.PIPE, universal_newlines=True).stdout
val = {}
for l in o.splitlines():
    for k in ("head_count_kv", "expert_feed_forward_length", "block_count", "nextn_predict_layers"):
        if k in l: val[k] = [int(x) for x in re.findall(r"-?\d+", l.split(k, 1)[1])]
n = val["block_count"][0] - (val.get("nextn_predict_layers") or [0])[0]; S = int(sys.argv[2]); full = lambda k: (val[k] * n if len(val[k]) == 1 else val[k])[:n]
att = [x > 0 for x in full("head_count_kv")]; w = [1.0 + (1.2 if e > 0 else 0) + (0.4 if a else 0) for e, a in zip(full("expert_feed_forward_length"), att)]
print("layers %d, attention %s, without experts %s" % (n, [i for i, a in enumerate(att) if a], [i for i, e in enumerate(full("expert_feed_forward_length")) if e == 0]), file=sys.stderr)
best = {(0, 0): (0.0, [])}   # stages, layers -> heaviest stage, cuts
for s in range(1, S + 1):
    for e in range(1, n + 1):
        c = [(max(best[(s - 1, b)][0], sum(w[b:e])), best[(s - 1, b)][1] + [b]) for b in range(e) if (s - 1, b) in best and any(att[b:e])]
        if c: best[(s, e)] = min(c)
print(",".join(str(x) for x in best[(S, n)][1][1:]))

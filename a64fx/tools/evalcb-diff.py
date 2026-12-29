# evalcb-diff.py A B: two logs of llama-eval-callback, tensor by tensor in the order of the first: the sums that differ by more than 0.5%
import re, sys
def rd(f):
    d = {}; o = []; name = None
    for l in open(f, errors="ignore"):
        m = re.search(r"common_debug_cb_eval:\s+(\S.*?) = \((\w+)\)\s+(\S+)\(", l) or re.search(r"cb_eval:\s+(\S.*?) = \((\w+)\)\s+(\S+)\(", l)
        if m: name = (m.group(1).strip(), m.group(3)); continue
        m = re.search(r"sum = (\S+)", l)
        if m and name:
            k = (name, sum(1 for x in o if x[0] == name)); d[k] = float(m.group(1)); o.append(k); name = None
    return d, o
a, o = rd(sys.argv[1]); b, _ = rd(sys.argv[2]); both = [k for k in o if k in b]; print("   %d and %d tensors, %d in both" % (len(a), len(b), len(both)))
n = 0
for i, k in enumerate(both):
    x, y = a[k], b[k]; r = abs(x - y) / (abs(x) + abs(y) + 1e-9)
    if r > 0.005: n += 1; print("   %5d %-34s %-20s %14.5f %14.5f  %.3f" % (i, k[0][0][:34], k[0][1], x, y, r))
print("   %d differ" % n)

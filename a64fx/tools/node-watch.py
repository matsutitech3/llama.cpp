# node-watch.py watch SECONDS: a line a second about this node (CPU time by kind, slowest clock, swap and reclaim, InfiniBand waits and errors, other users' processes)
# node-watch.py slow LOG WATCH_DIR: TRACE lines (server-pipe.cpp, srun -l) far slower than the same stage's median, with that node's lines of the same seconds (WATCH_DIR/STAGE)
import glob, os, re, statistics, sys, time
if sys.argv[1] == "watch":
    me = os.getuid(); tick = os.sysconf("SC_CLK_TCK")
    def rd(p):
        try: return open(p).read()
        except OSError: return ""
    def snap():
        st = [int(x) for x in rd("/proc/stat").split("\n", 1)[0].split()[1:9]]; vm = dict(l.split() for l in rd("/proc/vmstat").splitlines()); pr = {}
        for p in glob.glob("/proc/[0-9]*/stat"):
            t = rd(p)
            if t: a = t.rsplit(")", 1); f = a[1].split(); pr[p] = (int(f[11]) + int(f[12]), a[0].split("(", 1)[1])
        ib = {}
        for d in glob.glob("/sys/class/infiniband/*/ports/1/counters/"):
            for c in ("port_xmit_wait", "port_rcv_errors", "symbol_error", "port_xmit_discards"): ib[c] = ib.get(c, 0) + int(rd(d + c).strip() or 0)
        return st, vm, pr, ib
    a = snap(); end = time.time() + float(sys.argv[2])
    while time.time() < end:
        time.sleep(1); b = snap(); d = [y - x for x, y in zip(a[0], b[0])]; f = [int(x) for x in (rd(p).strip() for p in glob.glob("/sys/devices/system/cpu/cpu*/cpufreq/scaling_cur_freq")) if x]
        v = " ".join("%s=%d" % (k, int(b[1][k]) - int(a[1].get(k, 0))) for k in b[1] if re.match(r"pswp|pgmajfault|compact_stall|allocstall|pgscan_direct|pgscan_kswapd|numa_pages_migrated|thp_split_page$|pgmigrate_success", k) and b[1][k] != a[1].get(k))
        top = sorted(((c - a[2].get(p, (0,))[0], n) for p, (c, n) in b[2].items() if not n.startswith("llama-server")), reverse=True)[:4]
        print(time.strftime("%H:%M:%S"), "user %.1f sys %.1f irq %.1f steal %.1f cores" % ((d[0] + d[1]) / tick, d[2] / tick, (d[5] + d[6]) / tick, d[7] / tick), "clock %s MHz" % (min(f) // 1000 if f else "?"), v,
              " ".join("%s=%d" % (k, b[3][k] - a[3][k]) for k in b[3] if b[3][k] != a[3].get(k)), "| " + ", ".join("%s %.2f" % (n, c / tick) for c, n in top if c > 1), flush=True); a = b
else:
    T = re.compile(r"TRACE (\S+) (\w+) stage (\d+) passes (\d+) tokens (\d+) comp (\S+) max (\S+) draft (\S+) wait (\S+) max (\S+) send (\S+) (.*)"); rows = []
    for l in open(sys.argv[2], errors="ignore"):
        m = T.search(l)
        if m: rows.append((m.group(1), m.group(2), int(m.group(3)), int(m.group(4)), [float(m.group(i)) for i in (6, 7, 8, 9, 10, 11)], m.group(12)))
    med = {}
    for r in rows:
        if r[3] > 3 or r[1] == "prompt": med.setdefault(r[1:3], []).append(r[4])
    med = {k: [statistics.median(c) for c in zip(*v)] for k, v in med.items()}
    for k in sorted(med): print("   median %-6s stage %d (%d lines): comp %.2f max %.2f draft %.2f wait %.2f max %.2f send %.2f ms" % ((k[0], k[1], sum(r[1:3] == k for r in rows)) + tuple(med[k])))
    W = {}
    for s in range(16):
        for f in glob.glob(os.path.join(sys.argv[3], str(s))): W[s] = {l[:8]: l[9:].strip() for l in open(f, errors="ignore")}
    n = 0
    for r in rows:
        m = med.get(r[1:3])
        if not m or (r[3] <= 3 and r[1] == "decode"): continue
        c, sl = r[4][0] > 1.4 * m[0], r[4][5] > 3 * m[5] + 0.5
        if (c or sl) and n < 40: n += 1; print("   SLOW %s %s stage %d, %d passes: comp %.2f max %.2f draft %.2f wait %.2f send %.2f ms, %s | node: %s" % (r[0], r[1], r[2], r[3], r[4][0], r[4][1], r[4][2], r[4][3], r[4][5], r[5], W.get(r[2], {}).get(r[0], "-")))
    print("   %d slow lines of %d" % (n, len(rows)))

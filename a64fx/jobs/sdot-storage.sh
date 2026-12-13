#!/bin/bash
#SBATCH -p fx700 -N 1 --ntasks=1 --cpus-per-task=48 --exclusive -t 00:15:00
# Storage facts for the PLE / token-embedding gathers: filesystem, RAM, page-cache residency, random-read latency at 4 KiB and 64 KiB.
M=${MODEL:-$HOME/models/Qwen4-35B-A3B-Q4_G64.gguf}; [ -s "$M" ] || M=$HOME/models/Qwen4-35B-A3B-Q4_0.gguf; Q40=$HOME/models/Qwen4-35B-A3B-Q4_0.gguf
echo "== node: $(hostname)  page size: $(getconf PAGESIZE)"
echo "== filesystem"; df -T "$M"; mount | grep -E " $(df --output=target "$M" | tail -n 1) " | head -n 2
echo "== file"; ls -l "$M"
echo "== RAM"; free -m | head -n 2
echo "== page-cache residency of the model file (before)"; fincore "$M" 2>&1 | head -n 3
echo "== random reads (200 per thread): O_DIRECT and buffered, 4 KiB and 64 KiB, 1/16/48 threads"
python3 - "$M" <<'PY'
import os, sys, time, random, mmap, threading
path = sys.argv[1]; size = os.path.getsize(path)
def run(nthreads, blk, direct, n=200):
    flags = os.O_RDONLY | (os.O_DIRECT if direct else 0)
    lat = []; lock = threading.Lock(); errs = []
    def w(seed):
        try:
            r = random.Random(seed); fd = os.open(path, flags)
            buf = mmap.mmap(-1, 65536)          # page aligned, large enough for either block size
            loc = []
            for _ in range(n):
                off = r.randrange(0, size // 65536 - 1) * 65536
                t = time.perf_counter(); os.lseek(fd, off, os.SEEK_SET); os.readv(fd, [memoryview(buf)[:blk]]); loc.append(time.perf_counter() - t)
            os.close(fd)
            with lock: lat.extend(loc)
        except Exception as e:
            errs.append(repr(e))
    t0 = time.perf_counter()
    th = [threading.Thread(target=w, args=(i + 1,)) for i in range(nthreads)]
    [t.start() for t in th]; [t.join() for t in th]
    el = time.perf_counter() - t0
    if errs or not lat: print("%s blk=%d thr=%d FAILED: %s" % ("O_DIRECT" if direct else "buffered", blk, nthreads, errs[:1])); return
    lat.sort()
    print("%-8s blk=%6d thr=%2d: %9.0f reads/s %8.1f MB/s  lat p50=%7.0f us p99=%7.0f us" % ("O_DIRECT" if direct else "buffered", blk, nthreads, len(lat) / el, len(lat) * blk / el / 1e6, lat[len(lat) // 2] * 1e6, lat[int(len(lat) * 0.99)] * 1e6))
for direct in (True, False):
    for blk in (4096, 65536):
        for nt in (1, 16, 48):
            run(nt, blk, direct)
PY
echo "== page-cache residency (after)"; fincore "$M" 2>&1 | head -n 3

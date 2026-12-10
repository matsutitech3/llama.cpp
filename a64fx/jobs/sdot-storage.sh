#!/bin/bash
#SBATCH -p fx700 -N 1 --ntasks=1 --cpus-per-task=48 --exclusive -t 00:15:00 -o /home/users/satoshi.matsuoka/sdot-storage-%j.log
# Storage facts for the PLE / token-embedding gathers: filesystem, RAM, page-cache residency, random-read latency at 4 KiB and 64 KiB.
M=$HOME/models/Qwen4-35B-A3B-Q4_0.gguf
echo "== node: $(hostname)  page size: $(getconf PAGESIZE)"
echo "== filesystem"; df -T "$M"; mount | grep -E " $(df --output=target "$M" | tail -n 1) " | head -n 2
echo "== file"; ls -l "$M"
echo "== RAM"; free -m | head -n 2
echo "== page-cache residency of the model file (before)"; fincore "$M" 2>&1 | head -n 3
echo "== random reads, 4096 B, O_DIRECT, 1 thread then 16 threads (200 reads each)"
python3 - "$M" <<'PY'
import os, sys, time, random, mmap, threading
path = sys.argv[1]; size = os.path.getsize(path)
def run(nthreads, blk, direct, n=200):
    flags = os.O_RDONLY | (os.O_DIRECT if direct else 0)
    lat = []; lock = threading.Lock()
    def w(seed):
        r = random.Random(seed); fd = os.open(path, flags)
        buf = mmap.mmap(-1, blk)
        loc = []
        for _ in range(n):
            off = r.randrange(0, size // 65536 - 1) * 65536
            t = time.perf_counter(); os.preadv(fd, [buf], off); loc.append(time.perf_counter() - t)
        os.close(fd)
        with lock: lat.extend(loc)
    t0 = time.perf_counter()
    th = [threading.Thread(target=w, args=(i + 1,)) for i in range(nthreads)]
    [t.start() for t in th]; [t.join() for t in th]
    el = time.perf_counter() - t0; lat.sort()
    print(f"{'O_DIRECT' if direct else 'buffered'} blk={blk:6d} thr={nthreads:2d}: {len(lat)/el:9.0f} reads/s  {len(lat)*blk/el/1e6:8.1f} MB/s  lat p50={lat[len(lat)//2]*1e6:7.0f} us p99={lat[int(len(lat)*0.99)]*1e6:7.0f} us")
for direct in (True,):
    for blk in (4096, 65536):
        for nt in (1, 16):
            try: run(nt, blk, direct)
            except Exception as e: print("failed", direct, blk, nt, e)
PY
echo "== page-cache residency (after)"; fincore "$M" 2>&1 | head -n 3

// bench-dio: random direct reads from a file (the NVMe-staged PLE table) with Linux native AIO, to find the floor of the PLE
// gather. For each block size (512 / 4096 B) and queue depth (1 / 4 / 16 / 64): latency of a batch of QD reads submitted at
// once (what a decode token's 16 rows see) and the read rate when QD reads are kept in flight. Usage: bench-dio FILE [OPS]
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <linux/aio_abi.h>
#include <random>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <vector>
#include <algorithm>

static double now_us() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// all reads go through ggml_io_* so GGML_IO_EMU (LLIO emulation) applies here too
extern "C" { long ggml_io_submit(unsigned long, long, void *); long ggml_io_getevents(unsigned long, long, long, void *, void *); }

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s FILE [OPS]\n", argv[0]); return 1; }
    const int ops = argc > 2 ? atoi(argv[2]) : 4000;
    const int fd = open(argv[1], O_RDONLY | O_DIRECT);
    if (fd < 0) { perror("open"); return 1; }
    struct stat st; fstat(fd, &st);
    const uint64_t size = (uint64_t) st.st_size;
    printf("file %.2f GiB, %d ops per point\n", size / 1073741824.0, ops);
    aio_context_t ctx = 0;
    if (syscall(SYS_io_setup, 128, &ctx) != 0) { perror("io_setup"); return 1; }
    uint8_t * buf = nullptr;
    if (posix_memalign((void **) &buf, 4096, 128 * 8192) != 0) return 1;
    std::mt19937_64 rng(12345);
    for (int bs : {512, 4096}) {
        for (int qd : {1, 4, 16, 64}) {
            // (a) batch latency: submit qd reads, wait for all (a decode token's rows)
            std::vector<double> lat;
            const int batches = std::max(1, ops / qd);
            std::vector<iocb> cb(qd); std::vector<iocb *> cbp(qd); std::vector<io_event> ev(qd);
            for (int b = 0; b < batches; b++) {
                for (int k = 0; k < qd; k++) {
                    memset(&cb[k], 0, sizeof(iocb));
                    cb[k].aio_fildes = (uint32_t) fd; cb[k].aio_lio_opcode = IOCB_CMD_PREAD;
                    cb[k].aio_buf = (uint64_t) (uintptr_t) (buf + (size_t) k * 8192); cb[k].aio_nbytes = (uint64_t) bs;
                    cb[k].aio_offset = (int64_t) ((rng() % (size / bs)) * (uint64_t) bs); cbp[k] = &cb[k];
                }
                const double t0 = now_us();
                int sub = 0; while (sub < qd) { long r = ggml_io_submit(ctx, (long) (qd - sub), cbp.data() + sub); if (r <= 0) break; sub += (int) r; }
                int got = 0; while (got < sub) { long r = ggml_io_getevents(ctx, (long) (sub - got), (long) (sub - got), ev.data(), nullptr); if (r <= 0) { if (errno == EINTR) continue; break; } got += (int) r; }
                lat.push_back(now_us() - t0);
            }
            std::sort(lat.begin(), lat.end());
            double mean = 0; for (double v : lat) mean += v; mean /= lat.size();
            // (b) throughput: keep qd in flight for ops reads
            const double t1 = now_us();
            int inflight = 0, done = 0, issued = 0; std::vector<int> freeslot; for (int k = 0; k < qd; k++) freeslot.push_back(k);
            while (done < ops) {
                while (inflight < qd && issued < ops) {
                    const int k = freeslot.back(); freeslot.pop_back();
                    memset(&cb[k], 0, sizeof(iocb));
                    cb[k].aio_fildes = (uint32_t) fd; cb[k].aio_lio_opcode = IOCB_CMD_PREAD; cb[k].aio_data = (uint64_t) k;
                    cb[k].aio_buf = (uint64_t) (uintptr_t) (buf + (size_t) k * 8192); cb[k].aio_nbytes = (uint64_t) bs;
                    cb[k].aio_offset = (int64_t) ((rng() % (size / bs)) * (uint64_t) bs);
                    iocb * p = &cb[k]; if (ggml_io_submit(ctx, 1L, &p) != 1) { perror("io_submit"); return 1; }
                    inflight++; issued++;
                }
                long r = ggml_io_getevents(ctx, 1L, (long) inflight, ev.data(), nullptr);
                if (r <= 0) { if (errno == EINTR) continue; break; }
                for (long j = 0; j < r; j++) freeslot.push_back((int) ev[j].data);
                inflight -= (int) r; done += (int) r;
            }
            const double iops = ops / ((now_us() - t1) * 1e-6);
            printf("bs %4d B  QD %2d: batch latency mean %7.1f  p50 %7.1f  p99 %7.1f us | sustained %8.0f IOPS (%6.1f MB/s)\n",
                   bs, qd, mean, lat[lat.size() / 2], lat[(size_t) (lat.size() * 0.99)], iops, iops * bs / 1e6);
        }
    }
    return 0;
}

// ssdprobe: latency and throughput of PLE n-gram table row reads from the file that holds
// the model, as llama.cpp --lazy-mode on would issue them (demand faults on an mmap), or as
// an explicit reader would (pread, optionally O_DIRECT).
//
//   ssdprobe FILE OFFSET BYTES ROW_BYTES [heads=16] [tokens=2000] [mode=mmap|pread|direct]
//
// OFFSET/BYTES/ROW_BYTES: from `opbench --inventory` ("# PLE table ... file_offset=...").
// Each "token" reads `heads` random rows concurrently (one thread per head) and waits for
// all of them: that wall time is what a decode step pays on a page-cache miss.
// Output: mode,heads,tokens,p50_us,p90_us,p99_us,max_us,rows_per_s,MBps
// Run one copy per node at the same time on the 16 nodes that share an SSD to see contention.

#define _GNU_SOURCE
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

static double now_us(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e6 + t.tv_nsec / 1e3; }
static int cmp_d(const void * a, const void * b) { double x = *(const double *) a, y = *(const double *) b; return (x > y) - (x < y); }

static int fd; static uint8_t * map; static size_t off, bytes, row_bytes, nrows;
static int mode; // 0 mmap, 1 pread, 2 direct
static volatile uint64_t sink;

struct job { pthread_barrier_t * b0, * b1; int heads, tokens, id; uint64_t seed; uint8_t * buf; };

static uint64_t xs(uint64_t * s) { *s ^= *s << 13; *s ^= *s >> 7; *s ^= *s << 17; return *s; }

static void * worker(void * p) {
    struct job * j = p;
    for (int t = 0; t < j->tokens; t++) {
        pthread_barrier_wait(j->b0);
        const size_t r = xs(&j->seed) % nrows;
        const size_t o = off + r * row_bytes;
        if (mode == 0) {
            uint64_t s = 0;
            for (size_t a = o & ~(size_t) 4095; a < o + row_bytes; a += 4096) s += map[a < o ? o : a];
            sink += s;
        } else {
            const size_t a = 4096, lo = o & ~(a - 1), hi = (o + row_bytes + a - 1) & ~(a - 1);
            if (pread(fd, j->buf, hi - lo, (off_t) lo) < 0) { perror("pread"); exit(1); }
            sink += j->buf[o - lo];
        }
        pthread_barrier_wait(j->b1);
    }
    return NULL;
}

int main(int argc, char ** argv) {
    if (argc < 5) { fprintf(stderr, "usage: ssdprobe FILE OFFSET BYTES ROW_BYTES [heads] [tokens] [mmap|pread|direct]\n"); return 1; }
    off = strtoull(argv[2], 0, 10); bytes = strtoull(argv[3], 0, 10); row_bytes = strtoull(argv[4], 0, 10);
    const int heads  = argc > 5 ? atoi(argv[5]) : 16;
    const int tokens = argc > 6 ? atoi(argv[6]) : 2000;
    const char * ms  = argc > 7 ? argv[7] : "mmap";
    mode = !strcmp(ms, "mmap") ? 0 : !strcmp(ms, "pread") ? 1 : 2;
    nrows = bytes / row_bytes;
    fd = open(argv[1], O_RDONLY | (mode == 2 ? O_DIRECT : 0));
    if (fd < 0) { perror("open"); return 1; }
    if (mode == 0) {
        const off_t fsz = lseek(fd, 0, SEEK_END);
        map = mmap(NULL, (size_t) fsz, PROT_READ, MAP_SHARED, fd, 0);
        if (map == MAP_FAILED) { perror("mmap"); return 1; }
        madvise(map, (size_t) fsz, MADV_RANDOM);
    }
    pthread_barrier_t b0, b1;
    pthread_barrier_init(&b0, NULL, heads + 1); pthread_barrier_init(&b1, NULL, heads + 1);
    pthread_t th[256]; struct job jb[256];
    for (int i = 0; i < heads; i++) {
        jb[i] = (struct job) { &b0, &b1, heads, tokens, i, 0x9E3779B97F4A7C15ull * (i + 1) ^ (uint64_t) getpid(), NULL };
        if (posix_memalign((void **) &jb[i].buf, 4096, row_bytes + 8192)) return 1;
        pthread_create(&th[i], NULL, worker, &jb[i]);
    }
    double * lat = malloc(sizeof(double) * tokens);
    const double t_start = now_us();
    for (int t = 0; t < tokens; t++) {
        const double t0 = now_us();
        pthread_barrier_wait(&b0);
        pthread_barrier_wait(&b1);
        lat[t] = now_us() - t0;
    }
    const double wall = now_us() - t_start;
    for (int i = 0; i < heads; i++) pthread_join(th[i], NULL);
    qsort(lat, tokens, sizeof(double), cmp_d);
    printf("mode,heads,tokens,p50_us,p90_us,p99_us,max_us,rows_per_s,MBps\n");
    printf("%s,%d,%d,%.1f,%.1f,%.1f,%.1f,%.0f,%.1f\n", ms, heads, tokens, lat[tokens / 2], lat[tokens * 9 / 10],
           lat[tokens * 99 / 100], lat[tokens - 1], (double) heads * tokens / wall * 1e6,
           (double) heads * tokens * row_bytes / wall);
    fprintf(stderr, "sink=%llu\n", (unsigned long long) sink);
    return 0;
}

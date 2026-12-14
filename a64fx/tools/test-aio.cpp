// GET_ROWS of a q4_0 table registered as an O_DIRECT file range (the staged PLE path): rows read with Linux native AIO
// (GGML_GETROWS_AIO, default) or one pread per row must equal dequantizing the mmapped rows. Run it on the node's local disk:
//   test-aio [dir]   (default /tmp); 1 and 4 and 48 threads; rows that straddle a 4 KiB block included. Then the same with the
//   rows read ahead by ggml_file_rows_prefetch: GET_ROWS takes them from its cache.
// Prints the path used: "aio" if this thread count's reads went through AIO (counted from /proc/self/io syscr: AIO submits
// do not count as read syscalls, preads do).
#include "ggml.h"
#include "ggml-cpu.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <random>
#include <string>
#include <vector>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

static long syscr() {
    FILE * f = fopen("/proc/self/io", "r"); if (!f) return -1;
    char k[64]; long v, r = -1;
    while (fscanf(f, "%63s %ld", k, &v) == 2) if (!strcmp(k, "syscr:")) r = v;
    fclose(f); return r;
}

int main(int argc, char ** argv) {
    setenv("GGML_ROWS_PREFETCH", "1", 1);   // the read-ahead is off by default
    const std::string dir = argc > 1 ? argv[1] : "/tmp";
    const std::string path = dir + "/test-aio-" + std::to_string(getpid()) + ".bin";
    const int64_t ncol = 128, nrow = 50000;                      // q4_0 rows of 72 bytes, like the PLE table
    const size_t rb = ggml_row_size(GGML_TYPE_Q4_0, ncol), sz = rb * nrow + 1000;
    std::vector<uint8_t> data(sz);
    std::mt19937 rng(3);
    for (size_t i = 0; i < sz; i++) data[i] = (uint8_t) rng();
    for (int64_t r = 0; r < nrow; r++) { ggml_fp16_t d = ggml_fp32_to_fp16(0.01f * (1 + r % 7)); for (int b = 0; b < (int) (ncol / 32); b++) memcpy(&data[1000 + r * rb + b * 18], &d, 2); }
    { FILE * f = fopen(path.c_str(), "wb"); fwrite(data.data(), 1, sz, f); fclose(f); }
    const int fd = open(path.c_str(), O_RDONLY), dfd = open(path.c_str(), O_RDONLY | O_DIRECT);
    if (fd < 0 || dfd < 0) { printf("open failed (O_DIRECT unsupported on %s?)\nFAILED\n", dir.c_str()); return 1; }
    uint8_t * map = (uint8_t *) mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, fd, 0);
    const uint8_t * table = map + 1000;                             // rows start 1000 bytes into the file: some straddle 4 KiB
    ggml_file_range_register(table, rb * nrow, dfd, 1000);
    int bad = 0;
    for (int pf : {0, 1}) for (int nth : {1, 4, 48}) for (int n_ids : {3, 512, 8192}) {
        ggml_init_params ip = { 64 << 20, nullptr, true };
        ggml_context * c = ggml_init(ip);
        ggml_tensor * t = ggml_new_tensor_2d(c, GGML_TYPE_Q4_0, ncol, nrow); t->data = (void *) table;
        ggml_init_params ip2 = { (size_t) 256 << 20, nullptr, false };
        ggml_context * c2 = ggml_init(ip2);
        ggml_tensor * ids = ggml_new_tensor_1d(c2, GGML_TYPE_I32, n_ids);
        for (int i = 0; i < n_ids; i++) ((int32_t *) ids->data)[i] = (int32_t) (rng() % nrow);
        int hits = 0;
        if (pf) {   // read ahead by ggml_file_rows_prefetch (the next ubatch's PLE rows), then let the reads land
            ggml_file_rows_prefetch(table, rb, rb, (const int32_t *) ids->data, n_ids);
            for (int w = 0; w < 400; w++) {
                hits = 0;
                for (int i = 0; i < n_ids; i++) hits += ggml_file_rows_cached(table + (size_t) ((int32_t *) ids->data)[i] * rb) != nullptr;
                if (hits == n_ids) break;
                usleep(5000);
            }
        }
        ggml_tensor * out = ggml_get_rows(c2, t, ids);
        ggml_cgraph * g = ggml_new_graph(c2); ggml_build_forward_expand(g, out);
        const long r0 = syscr();
        ggml_graph_compute_with_ctx(c2, g, nth);
        const long reads = syscr() - r0;
        std::vector<float> ref(ncol); int mism = 0;
        for (int i = 0; i < n_ids; i++) {
            ggml_get_type_traits(GGML_TYPE_Q4_0)->to_float(table + (size_t) ((int32_t *) ids->data)[i] * rb, ref.data(), ncol);
            if (memcmp(ref.data(), (float *) out->data + (size_t) i * ncol, ncol * 4)) mism++;
        }
        if (pf) printf("  nth=%2d rows=%5d mismatched=%d prefetched, %d rows from the cache\n", nth, n_ids, mism, hits);
        else    printf("  nth=%2d rows=%5d mismatched=%d read syscalls=%ld (%s)\n", nth, n_ids, mism, reads, reads < n_ids / 2 ? "aio" : "pread");
        if (mism) { printf("FAIL rows nth=%d n=%d\n", nth, n_ids); bad++; }
        ggml_free(c); ggml_free(c2);
    }
    ggml_file_range_unregister(table, rb * nrow);
    munmap(map, sz); close(fd); unlink(path.c_str());
    printf(bad ? "FAILED\n" : "ALL OK\n");
    return bad != 0;
}

// test-topk: GGML_OP_TOP_K rows (indexer shapes: Nkv 2048-8192 scores per query, causal tail at -inf) - the selected SET must
// equal the exact top k (ties at the k-th value excepted). Prints an FNV hash of each row's sorted selection so
// GGML_CPU_TOPK_FAST=1 / 0 can be compared. TOPK_BENCH=n: time 1024 rows x 8192, k 512 / 2048 on all threads.
#include "ggml.h"
#include "ggml-cpu.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
static std::mt19937 rng(5);
static int run(int64_t n, int64_t rows, int k, int nth, int bench, uint64_t & hsh) {
    ggml_init_params ip = { (size_t) (rows * n * 8 + (64 << 20)), nullptr, false };
    ggml_context * c = ggml_init(ip);
    ggml_tensor * x = ggml_new_tensor_2d(c, GGML_TYPE_F32, n, rows);
    float * xd = (float *) x->data;
    std::normal_distribution<float> nd(0, 1);
    for (int64_t r = 0; r < rows; r++) {
        const int64_t valid = rows > 1 ? n * (r + 1) / rows : n;   // causal: query r sees its first keys, the rest -inf
        for (int64_t j = 0; j < n; j++) xd[r * n + j] = j < valid ? nd(rng) : -INFINITY;
    }
    ggml_tensor * y = ggml_top_k(c, x, k);
    ggml_cgraph * g = ggml_new_graph(c); ggml_build_forward_expand(g, y);
    ggml_graph_compute_with_ctx(c, g, nth);
    if (bench) {
        const int64_t t0 = ggml_time_us();
        for (int i = 0; i < bench; i++) ggml_graph_compute_with_ctx(c, g, nth);
        printf("BENCH n=%lld rows=%lld k=%d nth=%d: %.1f us per call\n", (long long) n, (long long) rows, k, nth, (double) (ggml_time_us() - t0) / bench);
    }
    int bad = 0;
    for (int64_t r = 0; r < rows; r++) {
        const int32_t * o = (const int32_t *) ((char *) y->data + r * y->nb[1]);
        const float * xr = xd + r * n;
        std::vector<float> v(xr, xr + n); std::nth_element(v.begin(), v.begin() + (k - 1), v.end(), std::greater<float>());
        const float kth = v[k - 1];
        std::vector<int32_t> s(o, o + k); std::sort(s.begin(), s.end());
        bool ok = std::adjacent_find(s.begin(), s.end()) == s.end();
        for (int32_t i : s) ok = ok && i >= 0 && i < n && xr[i] >= kth;
        bad += !ok;
        for (int32_t i : s) { hsh ^= (uint64_t) i; hsh *= 1099511628211ull; }
    }
    if (!bench) printf("TOPK n=%lld rows=%lld k=%d nth=%d: %s\n", (long long) n, (long long) rows, k, nth, bad ? "FAIL" : "OK");
    ggml_free(c);
    return bad != 0;
}
int main() {
    ggml_time_init();
    uint64_t h = 1469598103934665603ull; int bad = 0;
    for (int nth : {1, 7}) for (int k : {64, 512}) for (int64_t n : {2048, 8192}) bad += run(n, 24, k, nth, 0, h);
    bad += run(8192, 3, 2048, 4, 0, h);
    for (int nth : {2, 7, 48}) for (int k : {512, 2048}) { bad += run(32768, 1, k, nth, 0, h); bad += run(33344, 1, k, nth, 0, h); }   // decode rows at depth: parallel scan (GGML_TOPK_PSCAN)
    for (int nth : {1, 7}) { bad += run(4096, 1, 2048, nth, 0, h); bad += run(4096, 2, 2048, nth, 0, h); bad += run(3000, 1, 2048, nth, 0, h); }   // decode shapes: nth_element path
    printf("HASH %016llx\n", (unsigned long long) h);
    if (const char * e = getenv("TOPK_BENCH")) { uint64_t d = 0; for (int k : {512, 2048}) run(8192, 1024, k, 48, atoi(e), d); for (int k : {512, 2048}) run(131072, 1, k, 48, atoi(e), d); for (int k : {512, 2048}) run(33344, 1, k, 48, atoi(e), d); }
    printf(bad ? "FAILED %d\n" : "ALL OK\n", bad);
    return bad != 0;
}

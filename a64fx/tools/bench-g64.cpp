// Isolated op timing on the SDOT buffer: q4_0 vs q4_g64 weights, same shapes, same threads, interleaved A/B.
// Usage: bench-g64 [nth] [reps]   (GGML_SDOT_Q4=1 required). Prints median / min us per call per shape and type.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <thread>
#include <random>
#include <vector>
extern "C" ggml_backend_buffer_type_t ggml_backend_cpu_sdot_buffer_type(void);

struct shape { const char * name; bool moe; int K, M, E, used, T; bool bcast; };

struct prepared {
    ggml_context * cw = nullptr, * ca = nullptr;
    ggml_backend_buffer_t bw = nullptr, ba = nullptr;
    ggml_cgraph * g = nullptr;
};

static std::mt19937 rng(7);
static auto g_t0 = std::chrono::steady_clock::now();
static void stamp(const char * what, const char * name) {
    fprintf(stderr, "  [%7.1f s] %s %s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - g_t0).count(), what, name); fflush(stderr);
}
// cheap normal-ish weights (sum of 4 uniforms from a xorshift), filled in parallel
static void fill(std::vector<float> & v, float scale, uint64_t seed) {
    const int nt = std::max(1, (int) std::thread::hardware_concurrency()); std::vector<std::thread> th;
    for (int i = 0; i < nt; i++) th.emplace_back([&, i] {
        uint64_t x = seed * 0x9E3779B97F4A7C15ull + (uint64_t) i * 0xD1B54A32D192ED03ull + 1;
        const size_t a = v.size() * i / nt, b = v.size() * (i + 1) / nt;
        for (size_t k = a; k < b; k++) {
            float u = 0;
            for (int j = 0; j < 4; j++) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; u += (float) (x >> 40) * (1.0f / 16777216.0f); }
            v[k] = (u - 2.0f) * 1.7320508f * scale;
        }
    });
    for (auto & t : th) t.join();
}

static prepared prep(ggml_backend_t be, const shape & s, ggml_type WT, const std::vector<float> & wf, const std::vector<float> & xf, const std::vector<int32_t> & ids) {
    prepared p;
    const int E = s.moe ? s.E : 1;
    std::vector<uint8_t> wq(ggml_row_size(WT, s.K) * (size_t) s.M * E);
    {   // quantize rows in parallel (the q4_g64 scale/min search is slow single-threaded)
        const int64_t rows = (int64_t) s.M * E; const int nt = std::max(1, (int) std::thread::hardware_concurrency());
        std::vector<std::thread> th;
        for (int i = 0; i < nt; i++) th.emplace_back([&, i] {
            const int64_t r0 = rows * i / nt, r1 = rows * (i + 1) / nt;
            if (r1 > r0) ggml_quantize_chunk(WT, wf.data() + (size_t) r0 * s.K, wq.data() + ggml_row_size(WT, s.K) * r0, 0, r1 - r0, s.K, nullptr);
        });
        for (auto & t : th) t.join();
    }
    ggml_init_params ip = { 1 << 20, nullptr, true };
    p.cw = ggml_init(ip); p.ca = ggml_init(ip);
    ggml_tensor * w = s.moe ? ggml_new_tensor_3d(p.cw, WT, s.K, s.M, E) : ggml_new_tensor_2d(p.cw, WT, s.K, s.M);
    p.bw = ggml_backend_alloc_ctx_tensors_from_buft(p.cw, ggml_backend_cpu_sdot_buffer_type());
    ggml_backend_tensor_set(w, wq.data(), 0, wq.size());
    const int ne11 = s.moe ? (s.bcast ? 1 : s.used) : 1;
    ggml_tensor * x = s.moe ? ggml_new_tensor_3d(p.ca, GGML_TYPE_F32, s.K, ne11, s.T) : ggml_new_tensor_2d(p.ca, GGML_TYPE_F32, s.K, s.T);
    ggml_tensor * id = s.moe ? ggml_new_tensor_2d(p.ca, GGML_TYPE_I32, s.used, s.T) : nullptr;
    ggml_tensor * o = s.moe ? ggml_mul_mat_id(p.ca, w, x, id) : ggml_mul_mat(p.ca, w, x);
    p.g = ggml_new_graph(p.ca); ggml_build_forward_expand(p.g, o);
    p.ba = ggml_backend_alloc_ctx_tensors(p.ca, be);
    ggml_backend_tensor_set(x, xf.data(), 0, xf.size() * 4);
    if (id) ggml_backend_tensor_set(id, ids.data(), 0, ids.size() * 4);
    return p;
}

static void release(prepared & p) { ggml_backend_buffer_free(p.ba); ggml_backend_buffer_free(p.bw); ggml_free(p.cw); ggml_free(p.ca); }

int main(int argc, char ** argv) {
    const int nth = argc > 1 ? atoi(argv[1]) : 48, reps = argc > 2 ? atoi(argv[2]) : 30;
    if (!ggml_backend_cpu_sdot_buffer_type()) { printf("set GGML_SDOT_Q4=1\n"); return 1; }
    ggml_backend_t be = ggml_backend_cpu_init(); ggml_backend_cpu_set_n_threads(be, nth);
    const shape S[] = {
        { "moe gate/up K2048 M512 T512 bcast", true, 2048, 512, 256, 8, 512, true },
        { "moe gate/up K2048 M512 T512 rows ", true, 2048, 512, 256, 8, 512, false },
        { "moe down    K512 M2048 T512 rows ", true, 512, 2048, 256, 8, 512, false },
        { "moe gate/up K2048 M512 T1 bcast  ", true, 2048, 512, 256, 8, 1, true },
        { "moe down    K512 M2048 T1 rows   ", true, 512, 2048, 256, 8, 1, false },
        { "dense K2048 M12288 T512          ", false, 2048, 12288, 0, 0, 512, false },
        { "dense K2048 M8192 T512           ", false, 2048, 8192, 0, 0, 512, false },
        { "dense K2048 M512 T512            ", false, 2048, 512, 0, 0, 512, false },
        { "dense K8192 M260 T512            ", false, 8192, 260, 0, 0, 512, false },
        { "dense K2048 M12288 T1            ", false, 2048, 12288, 0, 0, 1, false },
        { "dense K8192 M260 T1              ", false, 8192, 260, 0, 0, 1, false },
        { "dense K4096 M2048 T1             ", false, 4096, 2048, 0, 0, 1, false },
        { "dense K2048 M12288 T13 (rem)     ", false, 2048, 12288, 0, 0, 13, false },
    };
    const char * only = getenv("BG_ONLY");
    printf("nth %d reps %d   (median / min us per call; q4_g64 vs q4_0)\n", nth, reps);
    for (const shape & s : S) {
        if (only) {   // BG_ONLY: substrings separated by '|'
            bool hit = false; std::string o(only); size_t a = 0;
            while (a <= o.size()) { size_t b = o.find('|', a); if (b == std::string::npos) b = o.size(); if (b > a && strstr(s.name, o.substr(a, b - a).c_str())) hit = true; a = b + 1; }
            if (!hit) continue;
        }
        stamp("start", s.name);
        const int E = s.moe ? s.E : 1, ne11 = s.moe ? (s.bcast ? 1 : s.used) : 1;
        std::vector<float> wf((size_t) s.K * s.M * E), xf((size_t) s.K * ne11 * s.T);
        static const float wscale = getenv("BG_WSCALE") ? (float) atof(getenv("BG_WSCALE")) : 0.02f;   // tiny: fp16 subnormal scales
        fill(wf, wscale, 1); fill(xf, 1.0f, 2);
        std::vector<int32_t> ids((size_t) (s.moe ? s.used : 0) * s.T);
        // BG_ZIPF=a: expert popularity ~ 1 / rank^a (random rank order), 8 distinct experts per token; 0 = uniform
        static const double zipf = getenv("BG_ZIPF") ? atof(getenv("BG_ZIPF")) : 0.0;
        if (s.moe) {
            std::vector<int> rank(s.E); for (int i = 0; i < s.E; i++) rank[i] = i; std::shuffle(rank.begin(), rank.end(), rng);
            std::vector<double> w(s.E); for (int e = 0; e < s.E; e++) w[e] = 1.0 / std::pow(rank[e] + 1.0, zipf);
            std::discrete_distribution<int> dd(w.begin(), w.end());
            std::vector<int> cnt(s.E, 0);
            for (int t = 0; t < s.T; t++) {
                int u = 0;
                while (u < s.used) {
                    const int e = dd(rng); bool dup = false;
                    for (int j = 0; j < u; j++) dup |= ids[(size_t) t * s.used + j] == e;
                    if (!dup) { ids[(size_t) t * s.used + u++] = e; cnt[e]++; }
                }
            }
            if (s.T > 1) {
                std::sort(cnt.begin(), cnt.end());
                int act = 0; for (int c : cnt) act += c > 0;
                fprintf(stderr, "  routing zipf %.2f: active experts %d, tokens per expert max %d p90 %d median %d\n", zipf, act, cnt.back(), cnt[cnt.size() * 9 / 10], cnt[cnt.size() / 2]);
            }
        }
        stamp("inputs", s.name);
        // BG_TYPE=0 / 1: build and run only q4_0 / only q4_g64 (per-format counters such as GGML_SDOT_MOE_STAT)
        static const int only_type = getenv("BG_TYPE") ? atoi(getenv("BG_TYPE")) : -1;
        prepared P[2];
        if (only_type != 1) { P[0] = prep(be, s, GGML_TYPE_Q4_0, wf, xf, ids);   stamp("q4_0 ready", s.name); }
        if (only_type != 0) { P[1] = prep(be, s, GGML_TYPE_Q4_G64, wf, xf, ids); stamp("q4_g64 ready", s.name); }
        std::vector<double> t[2];
        for (int r = 0; r < reps + 3; r++)
            for (int v = 0; v < 2; v++) {
                const int vv = (r & 1) ? 1 - v : v;   // alternate the order
                if (only_type >= 0 && vv != only_type) { if (r >= 3) t[vv].push_back(0.0); continue; }
                auto a = std::chrono::steady_clock::now();
                ggml_backend_graph_compute(be, P[vv].g);
                if (r == 0) stamp(vv ? "first q4_g64 call done" : "first q4_0 call done", s.name);
                auto b = std::chrono::steady_clock::now();
                if (r >= 3) t[vv].push_back(std::chrono::duration<double, std::micro>(b - a).count());
            }
        double med[2], mn[2];
        for (int v = 0; v < 2; v++) { std::sort(t[v].begin(), t[v].end()); med[v] = t[v][t[v].size() / 2]; mn[v] = t[v][0]; }
        printf("%s  q4_0 %9.1f / %9.1f   q4_g64 %9.1f / %9.1f   %+6.1f%%\n", s.name, med[0], mn[0], med[1], mn[1], 100.0 * (med[1] - med[0]) / med[0]);
        fflush(stdout);
        if (P[0].g) release(P[0]); if (P[1].g) release(P[1]);
    }
    ggml_backend_free(be);
    return 0;
}

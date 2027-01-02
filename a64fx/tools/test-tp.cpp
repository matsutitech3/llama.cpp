// Tensor parallelism in the one-node steps (qwen4exp, LLAMA_TP): a group of E processes, each with its share of the weights cut as the loader does, against the same step with all weights in
// one process. Mixer half: 1 and several sequences; FFN half: 1 .. 4 tokens. All processes have to give the same bits.
//   test-tp [E=2] [small]      needs ggml-xgroup.cpp built with GGML_USE_RDMA (for GGML_XG_SHM; no network is used)
#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "../../ggml/src/ggml-cpu/sdot/sdot.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
typedef std::vector<std::pair<int64_t, int64_t>> rg;
static uint64_t xs = 88172645463325252ull;
static float frand(float sd) { xs ^= xs << 13; xs ^= xs >> 7; xs ^= xs << 17; return sd * 3.4641f * ((float) (xs >> 40) / 16777216.0f - 0.5f); }
static int64_t len(const rg & r) { int64_t n = 0; for (auto & x : r) n += x.second - x.first; return n; }
static int64_t unit(int64_t h, int64_t E, int64_t k) { const int64_t u = h % 64 == 0 && h / 64 >= E ? 64 : 32, b = h / u; return (b / E * k + std::min<int64_t>(k, b % E)) * u; }
static uint64_t * shared;   // [step][rank]: a hash of the output
static const bool bf = getenv("TTP_BF16") != nullptr;   // f32 weights that are bf16 numbers, as in the models: the router is then read from its bf16 copy
static int E = 2, me = 0, steps = 0, bad = 0, reps = 0;
extern "C" void ggml_sdot_engine_prof(int nth, int on);
// TTP_BENCH=n: the time of one node's share alone, without the exchange, with 48 threads and weights from memory
static const bool same = getenv("TTP_SAME") != nullptr;   // the same input every time: the experts stay in the cache as far as they fit
static void bench(ggml_backend_t be, ggml_context * c, ggml_tensor * op, ggml_tensor * x, const char * what, int nth) {
    std::vector<std::vector<float>> xs(16, std::vector<float>((size_t) ggml_nelements(x))); for (auto & v : xs) for (auto & f : v) f = frand(1); ggml_cgraph * g = ggml_new_graph(c); ggml_build_forward_expand(g, op); int64_t us = 0;
    for (int i = -50; i < reps; i++) { memcpy(x->data, xs[same ? 0 : i & 15].data(), ggml_nbytes(x)); if (i == 0) ggml_sdot_engine_prof(nth, 1); const int64_t t = ggml_time_us(); ggml_backend_graph_compute(be, g); if (i >= 0) us += ggml_time_us() - t; }
    printf("== %s, %d threads: %.1f us\n", what, nth, (double) us / reps); fflush(stdout); ggml_sdot_engine_prof(nth, 0); fflush(stdout);
}
struct W { ggml_tensor * all, * own; std::vector<uint8_t> qa, qo; };
struct weights {
    ggml_context * cs, * ch; std::vector<W *> v;
    weights() { ggml_init_params ip = { 64 * ggml_tensor_overhead(), nullptr, true }; cs = ggml_init(ip); ch = ggml_init(ip); }
    W * add(ggml_type t, int64_t K, int64_t M, int64_t N, const rg & rows, const rg & cols, float m, float sd) {
        W * w = new W; const size_t rs = ggml_row_size(t, K); w->qa.resize(rs * M * N); std::vector<float> f(K);
        for (int64_t y = 0; y < M * N; y++) { for (auto & x : f) x = m + frand(sd); if (bf) for (auto & x : f) { uint32_t u; memcpy(&u, &x, 4); u &= 0xffff0000u; memcpy(&x, &u, 4); }
            if (t == GGML_TYPE_F32) memcpy(w->qa.data() + y * rs, f.data(), rs); else ggml_quantize_chunk(t, f.data(), w->qa.data() + y * rs, 0, 1, K, nullptr); }
        for (int64_t e = 0; e < N; e++) for (auto & r : rows) for (int64_t y = r.first; y < r.second; y++) for (auto & c : cols) { const size_t a = ggml_row_size(t, c.first), b = ggml_row_size(t, c.second); const uint8_t * p = w->qa.data() + (e * M + y) * rs; w->qo.insert(w->qo.end(), p + a, p + b); }
        ggml_context * c = t == GGML_TYPE_F32 ? ch : cs; w->all = ggml_new_tensor_3d(c, t, K, M, N); w->own = ggml_new_tensor_3d(c, t, len(cols), len(rows), N); v.push_back(w); return w; }
    void load() { ggml_backend_alloc_ctx_tensors_from_buft(cs, ggml_backend_cpu_sdot_buffer_type()); ggml_backend_alloc_ctx_tensors_from_buft(ch, ggml_backend_cpu_buffer_type());
        for (W * w : v) { ggml_backend_tensor_set(w->all, w->qa.data(), 0, w->qa.size()); ggml_backend_tensor_set(w->own, w->qo.data(), 0, w->qo.size()); } }
};
static void check(const char * what, const float * a, const float * b, size_t n, int nth) {   // a: the group's, b: all in one
    double se = 0, sr = 0; uint64_t h = 1469598103934665603ull; for (size_t i = 0; i < n; i++) { const double d = (double) a[i] - b[i]; se += d * d; sr += (double) b[i] * b[i]; uint32_t u; memcpy(&u, a + i, 4); h = (h ^ u) * 1099511628211ull; }
    const double r = std::sqrt(se / (sr + 1e-30)); __atomic_store_n(&shared[steps * 16 + me], h | 1, __ATOMIC_RELEASE); bool same = true;
    for (int q = 0; q < E; q++) { uint64_t o; while (!(o = __atomic_load_n(&shared[steps * 16 + q], __ATOMIC_ACQUIRE))) usleep(1000); same = same && o == (h | 1); }
    steps++; static const bool half = !(getenv("GGML_TP_F16") && atoi(getenv("GGML_TP_F16")) == 0); const bool ok = r < (half ? 3e-4 : 2e-5) && same; /* 16-bit floats on the wire */ if (!ok) bad++; if (me == 0 || !ok) printf("node %d, %d threads, %-34s rel_rms %.2e, %s on all nodes: %s\n", me, nth, what, r, same ? "the same bits" : "DIFFERENT", ok ? "OK" : "FAILED"); fflush(stdout);
}

static void mixer(int64_t n, int64_t hc, int64_t lo, int64_t Hk, int64_t Hv, ggml_type WT, ggml_type HT, int nth) {
    const int64_t S = 128, hk = Hk / E, J = Hv / Hk, r = me, dc = 4; weights w; const rg all_n = { { 0, n } };
    auto heads = [&](int64_t v, int64_t o) { rg x; for (int64_t j = 0; j < J; j++) x.push_back({ o + (j * Hk + r * hk) * v, o + (j * Hk + (r + 1) * hk) * v }); return x; }; auto cat = [](rg a, const rg & b) { a.insert(a.end(), b.begin(), b.end()); return a; };
    const rg qkv = cat({ { r * hk * S, (r + 1) * hk * S }, { (Hk + r * hk) * S, (Hk + (r + 1) * hk) * S } }, heads(S, 2 * Hk * S)); const int64_t n_qkv = (2 * Hk + Hv) * S;
    W * wd = w.add(HT, hc * n, lo + hc, 1, { { 0, lo + hc } }, { { 0, hc * n } }, 0, .05f), * wu = w.add(HT, lo, hc * n, 1, { { 0, hc * n } }, { { 0, lo } }, 0, .05f), * wn = w.add(GGML_TYPE_F32, n, hc, 1, { { 0, hc } }, all_n, 1, .1f);
    W * wq = w.add(WT, n, n_qkv + Hv * S, 1, cat(qkv, heads(S, n_qkv)), all_n, 0, .05f), * ba = w.add(WT, n, 2 * Hv, 1, cat(heads(1, 0), heads(1, Hv)), all_n, 0, .05f), * wo = w.add(WT, Hv * S, n, 1, all_n, heads(S, 0), 0, .05f);
    W * dt = w.add(GGML_TYPE_F32, Hv, 1, 1, { { 0, 1 } }, heads(1, 0), 0, .5f), * A = w.add(GGML_TYPE_F32, Hv, 1, 1, { { 0, 1 } }, heads(1, 0), -1, .2f), * cw = w.add(GGML_TYPE_F32, dc, n_qkv, 1, qkv, { { 0, dc } }, 0, .3f), * nw = w.add(GGML_TYPE_F32, S, 1, 1, { { 0, 1 } }, { { 0, S } }, 1, .1f);
    w.load(); ggml_backend_t be = ggml_backend_cpu_init(); ggml_backend_cpu_set_n_threads(be, nth); ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    for (int64_t NS : reps ? std::vector<int64_t>{ 1, 2, 4, 8 } : std::vector<int64_t>{ 1, 3, 6 }) {
        ggml_init_params ip = { (size_t) 400 << 20, nullptr, false }; ggml_context * c = ggml_init(ip); ggml_tensor * x = ggml_new_tensor_3d(c, GGML_TYPE_F32, n, hc, NS), * op[2]; static ggml_sdot_mixer_extra ex[2]; const float eps = 1e-6f;
        for (int k = 0; k < 2; k++) { const auto T = [&](W * t) { return k ? t->own : t->all; }; const int64_t d = k ? E : 1;
            ggml_tensor * cs = ggml_new_tensor_2d(c, GGML_TYPE_F32, (dc - 1) * n_qkv / d, NS), * ss = ggml_new_tensor_2d(c, GGML_TYPE_F32, S * S * Hv / d, NS); memset(cs->data, 0, ggml_nbytes(cs)); memset(ss->data, 0, ggml_nbytes(ss));
            ggml_tensor * a[8] = { x, wd->all, wu->all, T(wq), T(ba), T(wo), cs, ss }; op[k] = ggml_custom_4d(c, GGML_TYPE_F32, n, hc, NS, 1, a, 8, nullptr, GGML_N_TASKS_MAX, (void *) GGML_SDOT_MIXER_OP_ID);
            ex[k] = { wn->all, T(dt), T(A), T(cw), nw->all, nullptr, nullptr, reps ? 0 : k }; const uintptr_t ep = (uintptr_t) &ex[k]; int32_t * p = &op[k]->op_params[GGML_INTERNAL_OP_PARAMS]; p[0] = (int32_t) (Hk / d); p[1] = (int32_t) (Hv / d); p[2] = (int32_t) S; memcpy(p + 3, &eps, 4); memcpy(p + 4, &ep, sizeof ep);
            if (!ggml_backend_dev_supports_op(cpu, op[k])) { printf("mixer, %s: not supported FAILED\n", k ? "share" : "all"); bad++; return; } }
        if (reps) { char b[80]; snprintf(b, sizeof b, "mixer, share of 1/%d, %d users", E, (int) NS); bench(be, c, op[1], x, b, nth); ggml_free(c); continue; }
        for (int t = 0; t < 3; t++) { for (int64_t i = 0; i < ggml_nelements(x); i++) ((float *) x->data)[i] = frand(1); for (int k = 0; k < 2; k++) { ggml_cgraph * g = ggml_new_graph(c); ggml_build_forward_expand(g, op[k]); ggml_backend_graph_compute(be, g); }
            std::vector<float> ya((size_t) ggml_nelements(x)), yb(ya); for (size_t i = 0; i < ya.size(); i++) { ya[i] = ((float *) op[1]->data)[i] - ((float *) x->data)[i]; yb[i] = ((float *) op[0]->data)[i] - ((float *) x->data)[i]; }
            char b[80]; snprintf(b, sizeof b, "mixer, %d sequences, token %d", (int) NS, t); check(b, ya.data(), yb.data(), ya.size(), nth); }
        ggml_free(c); }
    ggml_backend_free(be);
}
static void ffn(int64_t n, int64_t hc, int64_t lo, int64_t NE, int used, int64_t F, int64_t Fs, ggml_type WT, ggml_type ST, ggml_type HT, int nth) {
    weights w; const rg all_n = { { 0, n } }, u = { { unit(F, E, me), unit(F, E, me + 1) } }, us = { { unit(Fs, E, me), unit(Fs, E, me + 1) } }; const bool nv = WT == GGML_TYPE_NVFP4;
    W * wd = w.add(HT, hc * n, lo + hc, 1, { { 0, lo + hc } }, { { 0, hc * n } }, 0, .05f), * wu = w.add(HT, lo, hc * n, 1, { { 0, hc * n } }, { { 0, lo } }, 0, .05f), * wn = w.add(GGML_TYPE_F32, n, hc, 1, { { 0, hc } }, all_n, 1, .1f), * rt = w.add(GGML_TYPE_F32, n, NE, 1, { { 0, NE } }, all_n, 0, .05f);
    W * g = w.add(WT, n, F, NE, u, all_n, 0, .05f), * up = w.add(WT, n, F, NE, u, all_n, 0, .05f), * d = w.add(WT, F, n, NE, all_n, u, 0, .05f), * sg = w.add(ST, n, Fs, 1, us, all_n, 0, .05f), * su = w.add(ST, n, Fs, 1, us, all_n, 0, .05f), * sd = w.add(ST, Fs, n, 1, all_n, us, 0, .05f);
    W * gi = w.add(GGML_TYPE_F32, n, 1, 1, { { 0, 1 } }, all_n, 0, .05f), * sc[3]; for (auto & s : sc) s = w.add(GGML_TYPE_F32, NE, 1, 1, { { 0, 1 } }, { { 0, NE } }, 1, .1f);
    w.load(); ggml_backend_t be = ggml_backend_cpu_init(); ggml_backend_cpu_set_n_threads(be, nth); ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    for (int64_t T : reps ? std::vector<int64_t>{ 1, 2, 4, 8 } : std::vector<int64_t>{ 1, 2, 3, 4, 5, 8 }) {
        ggml_init_params ip = { (size_t) 64 << 20, nullptr, false }; ggml_context * c = ggml_init(ip); ggml_tensor * x = ggml_new_tensor_3d(c, GGML_TYPE_F32, n, hc, T), * op[2]; static ggml_sdot_ffn_half_extra ex[2]; const float eps = 1e-6f, one = 1;
        for (int k = 0; k < 2; k++) { const auto Q = [&](W * t) { return k ? t->own : t->all; }; ggml_tensor * a[9] = { x, wd->all, wu->all, rt->all, Q(g), Q(d), Q(sg), Q(su), Q(sd) }; op[k] = ggml_custom_4d(c, GGML_TYPE_F32, n, hc, T, 1, a, 9, nullptr, GGML_N_TASKS_MAX, (void *) GGML_SDOT_FFN_HALF_OP_ID);
            ex[k] = { gi->all, wn->all, Q(up), nullptr, nullptr, nv ? sc[0]->all : nullptr, nv ? sc[1]->all : nullptr, nv ? sc[2]->all : nullptr, reps ? 0 : k }; const uintptr_t ep = (uintptr_t) &ex[k]; int32_t * p = &op[k]->op_params[GGML_INTERNAL_OP_PARAMS]; p[0] = used; memcpy(p + 1, &one, 4); memcpy(p + 2, &eps, 4); memcpy(p + 3, &ep, sizeof ep);
            if (!ggml_backend_dev_supports_op(cpu, op[k])) { printf("ffn, %s: not supported FAILED\n", k ? "share" : "all"); bad++; return; } }
        if (reps) { char b[80]; snprintf(b, sizeof b, "ffn, share of 1/%d, %d tokens", E, (int) T); bench(be, c, op[1], x, b, nth); ggml_free(c); continue; }
        for (int t = 0; t < 3; t++) { for (int64_t i = 0; i < ggml_nelements(x); i++) ((float *) x->data)[i] = frand(1); for (int k = 0; k < 2; k++) { ggml_cgraph * gr = ggml_new_graph(c); ggml_build_forward_expand(gr, op[k]); ggml_backend_graph_compute(be, gr); }
            std::vector<float> ya((size_t) ggml_nelements(x)), yb(ya); for (size_t i = 0; i < ya.size(); i++) { ya[i] = ((float *) op[1]->data)[i] - ((float *) x->data)[i]; yb[i] = ((float *) op[0]->data)[i] - ((float *) x->data)[i]; }
            char b[80]; snprintf(b, sizeof b, "ffn %s, %d tokens, %d", ggml_type_name(WT), (int) T, t); check(b, ya.data(), yb.data(), ya.size(), nth); }
        ggml_free(c); }
    ggml_backend_free(be);
}
int main(int argc, char ** argv) {
    E = argc > 1 ? atoi(argv[1]) : 2; if (E < 2 || E > 16) return 1; const bool small = argc > 2; reps = getenv("TTP_BENCH") ? atoi(getenv("TTP_BENCH")) : 0;
    if (reps) { ggml_time_init(); mixer(2560, 4, 320, 16, 48, GGML_TYPE_BF16, GGML_TYPE_BF16, 48); ffn(2560, 4, 320, 128, 10, 768, 640, GGML_TYPE_NVFP4, GGML_TYPE_BF16, GGML_TYPE_BF16, 48); return 0; }
    shared = (uint64_t *) mmap(nullptr, 1 << 20, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    std::string h = "a"; for (int i = 1; i < E; i++) h += ",a"; const std::string f = "/tmp/test-tp-" + std::to_string(getpid()); setenv("GGML_XG_HOSTS", h.c_str(), 1); setenv("GGML_XG_SHM", f.c_str(), 1);
    for (me = E - 1; me > 0; me--) if (fork() == 0) break;
    setenv("GGML_XG_RANK", std::to_string(me).c_str(), 1);
    for (int nth : small ? std::vector<int>{ 1, 4 } : std::vector<int>{ 4, 12 }) {
        if (small) { mixer(256, 4, 64, 4, 12, GGML_TYPE_BF16, GGML_TYPE_BF16, nth); mixer(256, 4, 64, 8, 16, GGML_TYPE_Q4_G64, GGML_TYPE_Q4_G64, nth); ffn(256, 4, 64, 16, 4, 320, 192, GGML_TYPE_NVFP4, GGML_TYPE_BF16, GGML_TYPE_BF16, nth); ffn(256, 4, 64, 4, 2, 256, 256, GGML_TYPE_Q4_G64, GGML_TYPE_Q4_G64, GGML_TYPE_Q4_G64, nth); }
        else { mixer(2560, 4, 320, 16, 48, GGML_TYPE_BF16, GGML_TYPE_BF16, nth); ffn(2560, 4, 320, 16, 10, 640, 640, GGML_TYPE_NVFP4, GGML_TYPE_BF16, GGML_TYPE_BF16, nth); }
    }
    if (me) { fflush(stdout); _exit(bad != 0); }
    int st, any = bad; while (wait(&st) > 0) any += !WIFEXITED(st) || WEXITSTATUS(st); unlink(f.c_str()); puts(any ? "FAILED" : "ALL OK"); return any != 0;
}

// Mistral's sparse attention in a cache of several users: indexer scores -> top k -> mask -> attention, with the hint of the user's own cells in the
// cache's mask against without it. Same kernels, same values. LI_BENCH=n_kv,cells: time of one decode pass with the user's cells in the last quarter
#include "ggml.h"
#include "ggml-cpu.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
static float rnd() { return (float) rand() / RAND_MAX - 0.5f; }
static void fill(ggml_tensor * t) { const int64_t n = ggml_nelements(t); if (t->type == GGML_TYPE_F32) for (int64_t i = 0; i < n; i++) ((float *) t->data)[i] = rnd(); else for (int64_t i = 0; i < n; i++) ((ggml_fp16_t *) t->data)[i] = ggml_fp32_to_fp16(rnd()); }
static std::vector<float> run(int64_t nkv, int64_t N, const std::vector<std::pair<int64_t, int64_t>> & part, int64_t top, bool hint, int nth, int reps, double * ms) {
    const int64_t D = 128, H = 64, ID = 128, IH = 64; srand(7);
    ggml_init_params ip = { (size_t) (nkv * (D * 2 + ID * 4 + 40) + N * nkv * 12 + (200u << 20)), nullptr, false }; ggml_context * c = ggml_init(ip);
    ggml_tensor * k = ggml_new_tensor_4d(c, GGML_TYPE_F16, D, nkv, 1, 1), * q = ggml_new_tensor_4d(c, GGML_TYPE_F32, D, N, H, 1), * m = ggml_new_tensor_4d(c, GGML_TYPE_F16, nkv, N, 1, 1);
    ggml_tensor * ik = ggml_new_tensor_4d(c, GGML_TYPE_F32, ID, 1, nkv, 1), * iq = ggml_new_tensor_4d(c, GGML_TYPE_F32, ID, IH, N, 1), * w = ggml_new_tensor_4d(c, GGML_TYPE_F32, IH, N, 1, 1);
    fill(k); fill(q); fill(ik); fill(iq); fill(w);
    ggml_fp16_t * md = (ggml_fp16_t *) m->data; const ggml_fp16_t inf = ggml_fp32_to_fp16(-INFINITY), z = ggml_fp32_to_fp16(0.0f);
    for (int64_t t = 0; t < N; t++) for (int64_t j = 0; j < nkv; j++) md[t * nkv + j] = j >= part[t].first && j < part[t].second ? z : inf;
    if (hint) { int32_t * o = m->op_params; o[0] = 0x4b565247; o[1] = N; for (int64_t t = 0; t < N; t++) o[2 + t] = (int32_t) (part[t].first / 256 << 16 | (part[t].second + 255) / 256); }
    ggml_tensor * s = ggml_lightning_indexer(c, iq, ik, w, m), * tk = ggml_top_k(c, s, top), * mk = ggml_top_k_mask(c, m, ggml_reshape_4d(c, tk, top, N, 1, 1), nullptr, nullptr, nullptr);
    ggml_tensor * o = ggml_flash_attn_ext(c, q, k, k, mk, 1.0f / sqrtf(D), 0.0f, 0.0f);
    ggml_cgraph * g = ggml_new_graph(c); ggml_build_forward_expand(g, o); ggml_cplan p = ggml_graph_plan(g, nth, nullptr); std::vector<uint8_t> wd(p.work_size + 64); p.work_data = wd.data();
    ggml_graph_compute(g, &p); const int64_t t0 = ggml_time_us(); for (int r = 0; r < reps; r++) ggml_graph_compute(g, &p); if (ms) *ms = (ggml_time_us() - t0) / 1e3 / (reps ? reps : 1);
    std::vector<float> v((float *) o->data, (float *) o->data + ggml_nelements(o)); ggml_free(c); return v;
}
int main() {
    ggml_time_init(); ggml_cpu_init(); const int nth = getenv("OMP_NUM_THREADS") ? atoi(getenv("OMP_NUM_THREADS")) : 4;
    if (const char * b = getenv("LI_BENCH")) { long long n = 0, u = 0; sscanf(b, "%lld,%lld", &n, &u); double a, h; const std::vector<std::pair<int64_t, int64_t>> pt = { { n / 4 * 3, n / 4 * 3 + u } };
        run(n, 1, pt, 2048, false, nth, 30, &a); run(n, 1, pt, 2048, true, nth, 30, &h); printf("BENCH cache %lld, %lld cells of the user: %.2f ms a layer without the hint, %.2f with it\n", n, u, a, h); return 0; }
    int bad = 0; struct tc { int64_t n, N, top; std::vector<std::pair<int64_t, int64_t>> p; };
    for (const tc & t : std::vector<tc>{ { 20480, 1, 200, { { 15360, 15660 } } }, { 20480, 1, 200, { { 0, 3000 } } }, { 20480, 2, 200, { { 5120, 5500 }, { 15360, 20480 } } }, { 20480, 3, 100, { { 10240, 11000 }, { 10240, 11001 }, { 10240, 11002 } } }, { 40960, 1, 2048, { { 10240, 30000 } } } }) {
        const auto a = run(t.n, t.N, t.p, t.top, false, nth, 0, nullptr), b = run(t.n, t.N, t.p, t.top, true, nth, 0, nullptr); double d = 0, x = 0; for (size_t i = 0; i < a.size(); i++) { d = std::max(d, (double) fabsf(a[i] - b[i])); x = std::max(x, (double) fabsf(a[i])); }
        const bool ok = d <= 2e-5 * (1 + x) && x > 0; bad += !ok; printf("cache %6lld, %lld queries, top %4lld: largest difference %.2g of %.2g %s\n", (long long) t.n, (long long) t.N, (long long) t.top, d, x, ok ? "OK" : "WRONG"); }
    return bad;
}

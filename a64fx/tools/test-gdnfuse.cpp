// The decode GDN fusions (internal ops ggml_internal_gdn_gates / gdn_qk_l2 / gdn_norm_gate) against the graph chains they replace.
#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static double rel(const ggml_tensor * a, const ggml_tensor * b) {
    double se = 0, sr = 0; const int64_t n = ggml_nelements(a);
    for (int64_t i = 0; i < n; i++) { const double x = ((float *) a->data)[i], y = ((float *) b->data)[i]; se += (x - y) * (x - y); sr += y * y; }
    return std::sqrt(se / (sr + 1e-30));
}
static ggml_tensor * internal(ggml_context * c, const char * id, ggml_tensor ** a, int n, int64_t ne0, int64_t ne1) {
    return ggml_custom_4d(c, GGML_TYPE_F32, ne0, ne1, 1, 1, a, n, nullptr, GGML_N_TASKS_MAX, (void *) id);
}

int main() {
    std::mt19937 rng(3); std::normal_distribution<float> nd(0.f, 1.5f);
    ggml_init_params ip = { (size_t) 64 << 20, nullptr, false };
    ggml_context * c = ggml_init(ip);
    auto rnd = [&](int64_t a, int64_t b) { ggml_tensor * t = ggml_new_tensor_2d(c, GGML_TYPE_F32, a, b); for (int64_t i = 0; i < a * b; i++) ((float *) t->data)[i] = nd(rng); return t; };
    const int64_t H = 32, nk = 16, hd = 128; const float eps = 1e-6f;
    // gates
    ggml_tensor * ba = rnd(2 * H, 1), * dt = rnd(H, 1), * A = rnd(H, 1);
    ggml_tensor * beta = ggml_sigmoid(c, ggml_view_1d(c, ba, H, 0));
    ggml_tensor * gate = ggml_mul(c, ggml_softplus(c, ggml_add(c, ggml_view_1d(c, ba, H, H * 4), dt)), A);
    ggml_tensor * ga[3] = { ba, dt, A }; ggml_tensor * g1 = internal(c, "ggml_internal_gdn_gates", ga, 3, 2 * H, 1);
    // qk l2
    ggml_tensor * x = rnd(2 * nk * hd + 4096, 1);
    auto l2 = [&](ggml_tensor * v) { return ggml_scale(c, ggml_rms_norm(c, v, eps / hd), 1.0f / sqrtf((float) hd)); };
    ggml_tensor * qr = ggml_cont(c, l2(ggml_view_2d(c, x, hd, nk, hd * 4, 0))), * kr = ggml_cont(c, l2(ggml_view_2d(c, x, hd, nk, hd * 4, nk * hd * 4)));
    ggml_tensor * xa[1] = { x }; ggml_tensor * g2 = internal(c, "ggml_internal_gdn_qk_l2", xa, 1, 2 * nk * hd, 1);
    g2->op_params[GGML_INTERNAL_OP_PARAMS] = (int32_t) nk; g2->op_params[GGML_INTERNAL_OP_PARAMS + 1] = (int32_t) hd; memcpy(&g2->op_params[GGML_INTERNAL_OP_PARAMS + 2], &eps, 4);
    // gated norm (z strided)
    ggml_tensor * o = rnd(hd, H), * w = rnd(hd, 1), * zz = rnd(3 * hd, H);
    ggml_tensor * z = ggml_view_2d(c, zz, hd, H, zz->nb[1], hd * 4);
    ggml_tensor * nr = ggml_mul(c, ggml_mul(c, ggml_rms_norm(c, o, eps), w), ggml_sigmoid(c, z));
    ggml_tensor * na[3] = { o, w, z }; ggml_tensor * g3 = internal(c, "ggml_internal_gdn_norm_gate", na, 3, hd, H);
    memcpy(&g3->op_params[GGML_INTERNAL_OP_PARAMS], &eps, 4);
    ggml_cgraph * gf = ggml_new_graph(c);
    for (ggml_tensor * t : { beta, gate, g1, qr, kr, g2, nr, g3 }) ggml_build_forward_expand(gf, t);
    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    int bad = 0;
    for (ggml_tensor * t : { g1, g2, g3 }) if (!ggml_backend_dev_supports_op(cpu, t)) { printf("supports_op NO\n"); bad++; }
    for (int nth : { 1, 4, 13 }) {
        ggml_backend_t be = ggml_backend_cpu_init(); ggml_backend_cpu_set_n_threads(be, nth);
        ggml_backend_graph_compute(be, gf);
        ggml_tensor * g1b = ggml_view_1d(c, g1, H, 0), * g1g = ggml_view_1d(c, g1, H, H * 4);
        g1b->data = g1->data; g1g->data = (char *) g1->data + H * 4;
        ggml_tensor * g2q = ggml_view_1d(c, g2, nk * hd, 0), * g2k = ggml_view_1d(c, g2, nk * hd, 0);
        g2q->data = g2->data; g2k->data = (char *) g2->data + nk * hd * 4;
        const double e[5] = { rel(g1b, beta), rel(g1g, gate), rel(g2q, qr), rel(g2k, kr), rel(g3, nr) };
        const bool ok = e[0] < 1e-5 && e[1] < 1e-5 && e[2] < 1e-5 && e[3] < 1e-5 && e[4] < 1e-5;
        printf("nth=%d: gates beta %.1e gate %.1e | qk_l2 q %.1e k %.1e | norm_gate %.1e %s\n", nth, e[0], e[1], e[2], e[3], e[4], ok ? "OK" : "FAIL");
        bad += !ok; ggml_backend_free(be);
    }
    printf(bad ? "FAILED\n" : "ALL OK\n");
    return bad != 0;
}

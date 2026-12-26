// SILU / SIGMOID / SWIGLU (unrolled SVE exp loops), REPEAT (rows split over threads), CONCAT dim 0 with a transposed source
// (64-row tile + prefetch) and the prefill MoE weight-normalization chain (no longer tiny), against scalar references,
// at 1 and 4 threads. Exp-based ops: relative error <= 2e-6 (the SVE expf + 2 Newton steps); copies must be exact.
// Run twice (GGML_EXP_UNROLL=0 / default, GGML_CONCAT_PF=0 / default): the printed checksums of the exp ops must match exactly.
#include "ggml.h"
#include "ggml-cpu.h"
#include <cstdio>
#include <cmath>
#include <cstring>
#include <random>
#include <vector>

static int bad = 0;
static void check(const char * what, double err, double lim) {
    if (!(err <= lim)) { printf("FAIL %s err=%g\n", what, err); bad++; }
}
static void fill(ggml_tensor * t, std::mt19937 & rng, float lo, float hi) {
    std::uniform_real_distribution<float> U(lo, hi);
    for (int64_t i = 0; i < ggml_nelements(t); i++) ((float *) t->data)[i] = U(rng);
}
static double sum_bits(const ggml_tensor * t) {   // order-independent checksum of the exact bits
    double s = 0; const uint32_t * u = (const uint32_t *) t->data;
    for (int64_t i = 0; i < ggml_nelements(t); i++) s += (double) (u[i] & 0xffff) * (double) ((i % 97) + 1) + (double) (u[i] >> 16);
    return s;
}

int main() {
    std::mt19937 rng(5);
    double cks = 0;
    // ARGMAX: the last of equal maxima, in rows
    for (int n : {1, 5, 16, 63, 64, 100, 1000, 129280}) for (int rep = 0; rep < 4; rep++) {
        ggml_init_params ip = { 64 << 20, nullptr, false }; ggml_context * c = ggml_init(ip); std::uniform_real_distribution<float> u(-30, rep == 1 ? -1 : 30);
        ggml_tensor * x = ggml_new_tensor_2d(c, GGML_TYPE_F32, n, 3); float * d = (float *) x->data;
        for (int i = 0; i < 3 * n; i++) d[i] = rep == 2 ? (float) (rng() % 7) : u(rng);
        ggml_tensor * o = ggml_argmax(c, x); ggml_cgraph * gr = ggml_new_graph(c); ggml_build_forward_expand(gr, o); ggml_graph_compute_with_ctx(c, gr, 1);
        double bad = 0; for (int q = 0; q < 3; q++) { int b = 0; for (int i = 0; i < n; i++) if (d[q * n + i] >= d[q * n + b]) b = i; bad += b != ((int32_t *) o->data)[q]; }
        char w[64]; snprintf(w, sizeof w, "argmax n=%d rep=%d", n, rep); check(w, bad, 0.5); ggml_free(c);
    }
    if (getenv("MISC_ARGMAX_ONLY")) return bad != 0;
    // exp-based unary + GLU: sizes around the 4-vector (64-float) block, decode and prefill shapes
    const int ns[] = {1, 15, 16, 17, 63, 64, 65, 129, 256, 260, 2048, 4097, 512 * 128 + 5};
    for (int n : ns) for (int nth : {1, 4}) for (int k = 0; k < 6; k++) {
        ggml_init_params ip = { 64 << 20, nullptr, false };
        ggml_context * c = ggml_init(ip);
        ggml_tensor * x = ggml_new_tensor_1d(c, GGML_TYPE_F32, n); fill(x, rng, -30.f, 30.f);
        ggml_tensor * g = ggml_new_tensor_1d(c, GGML_TYPE_F32, n); fill(g, rng, -2.f, 2.f);
        ggml_tensor * r = k == 0 ? ggml_silu(c, x) : k == 1 ? ggml_sigmoid(c, x) : k == 2 ? ggml_swiglu_split(c, x, g) : k == 3 ? ggml_softplus(c, x) : k == 4 ? ggml_swiglu_clamp(c, x, g, 1.5f) : ggml_sqrt(c, ggml_abs(c, x));
        ggml_cgraph * gr = ggml_new_graph(c); ggml_build_forward_expand(gr, r);
        ggml_graph_compute_with_ctx(c, gr, nth);
        double mx = 0;
        for (int i = 0; i < n; i++) {
            const double xv = ((float *) x->data)[i], sg = 1.0 / (1.0 + std::exp(-xv));
            const double ref = k == 0 ? xv * sg : k == 1 ? sg : k == 2 ? xv * sg * ((float *) g->data)[i] : k == 3 ? std::log1p(std::exp(xv)) :
                k == 5 ? std::sqrt(std::fabs(xv)) : std::min(xv, 1.5) / (1.0 + std::exp(-std::min(xv, 1.5))) * std::min(1.5, std::max(-1.5, (double) ((float *) g->data)[i]));
            mx = std::max(mx, std::fabs(((float *) r->data)[i] - ref) / std::max(1e-30, std::fabs(ref)));
        }
        char w[64]; snprintf(w, sizeof w, "%s n=%d nth=%d", k == 0 ? "silu" : k == 1 ? "sigmoid" : k == 2 ? "swiglu" : k == 3 ? "softplus" : k == 4 ? "swiglu_clamp" : "sqrt", n, nth);
        check(w, mx, 2e-6);
        cks += sum_bits(r);
        ggml_free(c);
    }
    // SSM_CONV, many tokens (channels and tokens that are not multiples of 16 too), two sequences
    for (int nth : {1, 7, 8}) for (int C : {16, 100, 16 * 40 + 5}) for (int T : {16, 40, 131}) for (int nc : {2, 4}) {
        ggml_init_params ip = { 64 << 20, nullptr, false }; ggml_context * c = ggml_init(ip); std::mt19937 r(C + T);
        std::uniform_real_distribution<float> u(-1, 1); const int S = 2;
        ggml_tensor * x = ggml_new_tensor_3d(c, GGML_TYPE_F32, nc - 1 + T, C, S), * h = ggml_new_tensor_2d(c, GGML_TYPE_F32, nc, C);
        for (int64_t i = 0; i < ggml_nelements(x); i++) ((float *) x->data)[i] = u(r);
        for (int64_t i = 0; i < ggml_nelements(h); i++) ((float *) h->data)[i] = u(r);
        ggml_tensor * o = ggml_ssm_conv(c, x, h); ggml_cgraph * gr = ggml_new_graph(c); ggml_build_forward_expand(gr, o); ggml_graph_compute_with_ctx(c, gr, nth);
        double mx = 0; for (int q = 0; q < S; q++) for (int t = 0; t < T; t++) for (int j = 0; j < C; j++) {
            double s = 0; for (int k = 0; k < nc; k++) s += (double) ((float *) x->data)[((size_t) q * C + j) * (nc - 1 + T) + t + k] * ((float *) h->data)[j * nc + k];
            mx = std::max(mx, std::fabs(((float *) o->data)[((size_t) q * T + t) * C + j] - s)); }
        char w[64]; snprintf(w, sizeof w, "ssm_conv C=%d T=%d nc=%d nth=%d", C, T, nc, nth); check(w, mx, 1e-6); ggml_free(c);
    }
    // tanh (small and large arguments) and MUL_MAT with a tiny weight matrix (residual-stream mixes)
    for (int n : ns) for (int nth : {1, 4}) for (float hi : {0.7f, 30.f}) {
        ggml_init_params ip = { 64 << 20, nullptr, false }; ggml_context * c = ggml_init(ip);
        ggml_tensor * x = ggml_new_tensor_1d(c, GGML_TYPE_F32, n); fill(x, rng, -hi, hi);
        ggml_tensor * r = ggml_tanh(c, x); ggml_cgraph * gr = ggml_new_graph(c); ggml_build_forward_expand(gr, r); ggml_graph_compute_with_ctx(c, gr, nth);
        double mx = 0; for (int i = 0; i < n; i++) { const double ref = std::tanh((double) ((float *) x->data)[i]); mx = std::max(mx, std::fabs(((float *) r->data)[i] - ref) / std::max(1e-30, std::fabs(ref))); }
        char w[64]; snprintf(w, sizeof w, "tanh n=%d nth=%d hi=%g", n, nth, hi); check(w, mx, 1e-6); ggml_free(c);
    }
    for (int K = 1; K <= 4; K++) for (int M = 1; M <= 4; M++) for (int n : {1, 17, 64, 1000, 3072 * 5}) for (int nth : {1, 4}) {
        ggml_init_params ip = { 64 << 20, nullptr, false }; ggml_context * c = ggml_init(ip);
        ggml_tensor * wt = ggml_new_tensor_2d(c, GGML_TYPE_F32, K, M), * x = ggml_new_tensor_2d(c, GGML_TYPE_F32, K, n); fill(wt, rng, -1.f, 1.f); fill(x, rng, -3.f, 3.f);
        ggml_tensor * r = ggml_mul_mat(c, wt, x); ggml_cgraph * gr = ggml_new_graph(c); ggml_build_forward_expand(gr, r); ggml_graph_compute_with_ctx(c, gr, nth);
        double mx = 0; for (int i = 0; i < n; i++) for (int m = 0; m < M; m++) { double s = 0; for (int k = 0; k < K; k++) s += (double) ((float *) wt->data)[m * K + k] * ((float *) x->data)[i * K + k]; mx = std::max(mx, std::fabs(s - ((float *) r->data)[i * M + m])); }
        char w[64]; snprintf(w, sizeof w, "small mul_mat K=%d M=%d n=%d nth=%d", K, M, n, nth); check(w, mx, 3e-6); ggml_free(c);
    }
    // REPEAT f32: rows split over threads; exact
    const int rs[][8] = {{2048, 1, 512, 1, 2048, 4, 512, 1}, {3, 2, 1, 1, 12, 6, 4, 2}, {7, 1, 1, 1, 7, 9, 1, 1}, {5, 3, 2, 1, 5, 3, 2, 3}};
    for (auto & s : rs) for (int nth : {1, 4}) {
        ggml_init_params ip = { 256 << 20, nullptr, false };
        ggml_context * c = ggml_init(ip);
        ggml_tensor * a = ggml_new_tensor_4d(c, GGML_TYPE_F32, s[0], s[1], s[2], s[3]); fill(a, rng, -1.f, 1.f);
        ggml_tensor * t = ggml_new_tensor_4d(c, GGML_TYPE_F32, s[4], s[5], s[6], s[7]);
        ggml_tensor * r = ggml_repeat(c, a, t);
        ggml_cgraph * gr = ggml_new_graph(c); ggml_build_forward_expand(gr, r);
        ggml_graph_compute_with_ctx(c, gr, nth);
        double mx = 0;
        for (int64_t i3 = 0; i3 < s[7]; i3++) for (int64_t i2 = 0; i2 < s[6]; i2++) for (int64_t i1 = 0; i1 < s[5]; i1++) for (int64_t i0 = 0; i0 < s[4]; i0++) {
            const float v = *(float *) ((char *) r->data + i0 * r->nb[0] + i1 * r->nb[1] + i2 * r->nb[2] + i3 * r->nb[3]);
            const float ref = *(float *) ((char *) a->data + (i0 % s[0]) * a->nb[0] + (i1 % s[1]) * a->nb[1] + (i2 % s[2]) * a->nb[2] + (i3 % s[3]) * a->nb[3]);
            mx = std::max(mx, (double) std::fabs(v - ref));
        }
        char w[64]; snprintf(w, sizeof w, "repeat %dx%dx%dx%d nth=%d", s[4], s[5], s[6], s[7], nth);
        check(w, mx, 0);
        ggml_free(c);
    }
    // CONCAT dim 0: conv state (contiguous [3, ch]) + transposed activation ([ch, T] viewed as [T, ch]), as in the GDN conv input
    const int cs[][2] = {{8192, 512}, {200, 33}, {130, 7}, {64, 1}};
    for (auto & s : cs) for (int nth : {1, 4}) {
        const int ch = s[0], T = s[1];
        ggml_init_params ip = { 256 << 20, nullptr, false };
        ggml_context * c = ggml_init(ip);
        ggml_tensor * st = ggml_new_tensor_2d(c, GGML_TYPE_F32, 3, ch); fill(st, rng, -1.f, 1.f);
        ggml_tensor * xa = ggml_new_tensor_2d(c, GGML_TYPE_F32, ch, T); fill(xa, rng, -1.f, 1.f);
        ggml_tensor * r = ggml_concat(c, st, ggml_transpose(c, xa), 0);
        ggml_cgraph * gr = ggml_new_graph(c); ggml_build_forward_expand(gr, r);
        ggml_graph_compute_with_ctx(c, gr, nth);
        double mx = 0;
        for (int64_t i1 = 0; i1 < ch; i1++) for (int64_t i0 = 0; i0 < 3 + T; i0++) {
            const float v = ((float *) r->data)[i1 * (3 + T) + i0];
            const float ref = i0 < 3 ? ((float *) st->data)[i1 * 3 + i0] : ((float *) xa->data)[(i0 - 3) * ch + i1];
            mx = std::max(mx, (double) std::fabs(v - ref));
        }
        char w[64]; snprintf(w, sizeof w, "concat ch=%d T=%d nth=%d", ch, T, nth);
        check(w, mx, 0);
        ggml_free(c);
    }
    // prefill MoE weight normalization: get_rows(probs, ids) -> sum_rows -> clamp -> div (512 tokens, 8 of 256 experts)
    for (int nth : {1, 4}) {
        const int E = 256, K = 8, T = 512;
        ggml_init_params ip = { 64 << 20, nullptr, false };
        ggml_context * c = ggml_init(ip);
        ggml_tensor * pr = ggml_new_tensor_3d(c, GGML_TYPE_F32, 1, E, T); fill(pr, rng, 0.f, 1.f);
        ggml_tensor * id = ggml_new_tensor_2d(c, GGML_TYPE_I32, K, T);
        for (int t = 0; t < T; t++) for (int k = 0; k < K; k++) ((int32_t *) id->data)[t * K + k] = (t * 7 + k * 31) % E;
        ggml_tensor * w = ggml_get_rows(c, pr, id);                          // [1, K, T]
        ggml_tensor * sm = ggml_clamp(c, ggml_sum_rows(c, ggml_reshape_2d(c, w, K, T)), 6.103515625e-5f, INFINITY);
        ggml_tensor * r = ggml_div(c, ggml_reshape_2d(c, w, K, T), sm);
        ggml_cgraph * gr = ggml_new_graph(c); ggml_build_forward_expand(gr, r);
        ggml_graph_compute_with_ctx(c, gr, nth);
        double mx = 0;
        for (int t = 0; t < T; t++) {
            float s = 0; for (int k = 0; k < K; k++) s += ((float *) pr->data)[t * E + ((int32_t *) id->data)[t * K + k]];
            s = std::max(s, 6.103515625e-5f);
            for (int k = 0; k < K; k++) mx = std::max(mx, (double) std::fabs(((float *) r->data)[t * K + k] - ((float *) pr->data)[t * E + ((int32_t *) id->data)[t * K + k]] / s));
        }
        char wn[64]; snprintf(wn, sizeof wn, "moe weight norm nth=%d", nth);
        check(wn, mx, 1e-6);
        ggml_free(c);
    }
    // DSV4_HC_PRE (gated and plain), four-vector units + single-vector tail; checksum must match GGML_HC_QUAD=0
    for (int ne : {2048, 2048 + 16, 2048 + 7, 40}) for (int gated = 0; gated < 2; gated++) for (int nth : {1, 4}) {
        const int hc = 4, T = 9;
        ggml_init_params ip = { 64 << 20, nullptr, false };
        ggml_context * c = ggml_init(ip);
        ggml_tensor * x = ggml_new_tensor_3d(c, GGML_TYPE_F32, ne, hc, T); fill(x, rng, -2.f, 2.f);
        ggml_tensor * w = gated ? ggml_new_tensor_3d(c, GGML_TYPE_F32, ne, hc, T) : ggml_new_tensor_2d(c, GGML_TYPE_F32, hc, T); fill(w, rng, -6.f, 6.f);
        ggml_tensor * r = gated ? ggml_dsv4_hc_pre_gated(c, x, w, 0.5f) : ggml_dsv4_hc_pre(c, x, w);
        ggml_cgraph * gr = ggml_new_graph(c); ggml_build_forward_expand(gr, r);
        ggml_graph_compute_with_ctx(c, gr, nth);
        double mx = 0;
        for (int t = 0; t < T; t++) for (int i = 0; i < ne; i++) {
            double sum = 0;
            for (int h = 0; h < hc; h++) {
                const double xv = ((float *) x->data)[(t * hc + h) * ne + i];
                const double wv = gated ? 1.0 / (1.0 + std::exp(-(double) ((float *) w->data)[(t * hc + h) * ne + i])) : ((float *) w->data)[t * hc + h];
                sum += xv * wv;
            }
            if (gated) sum *= 0.5;
            mx = std::max(mx, std::fabs(((float *) r->data)[t * ne + i] - sum));
        }
        char wn[64]; snprintf(wn, sizeof wn, "hc_pre ne=%d gated=%d nth=%d", ne, gated, nth);
        check(wn, mx, 2e-5);
        cks += sum_bits(r);
        ggml_free(c);
    }
    printf("exp-op checksum %.17g\n", cks);
    printf(bad ? "FAILED %d\n" : "ALL OK\n", bad);
    return bad != 0;
}

// Byte weights for reading ("x8"): one scale for 128 values of a row, in the weights and in the activations, so that the integer sums run through 32 steps before anything becomes a float (k128.inc).
// The older kernels convert, scale and add after every 16 (nvfp4) or 32 (bytes) values: 20 - 33 % of the peak at best (a042).
//   GGML_SDOT_X8 bit 1: large dense matrices (bf16, q8_0) get a second copy in this layout behind the first, used from X8_MINT tokens on; the decode paths keep theirs
//                bit 2: nvfp4 experts are stored this way only (1.03 bytes per weight in place of 0.56): for nodes that read prompts; the nodes of one-token engine paths have to be off
// layout: [pair of tiles][chunk of 128 values][32 steps][2 tiles][64 bytes], the scales [pair][chunk][2][16] float
#include "k128.inc"
enum { X8_ROW = 132 };   // an activation row: n times (128 bytes, the float scale)
static inline int64_t x8_nc(int64_t K) { return (K + 127) / 128; }   // the last chunk is filled up with zeros
static inline size_t x8_stride(int64_t K) { return GGML_PAD((size_t) x8_nc(K) * X8_ROW, 256); }
static inline int x8_pf() { static const int v = getenv("GGML_SDOT_X8_PF") ? atoi(getenv("GGML_SDOT_X8_PF")) : 2048; return v; }
static inline int x8_mint() { static const int v = getenv("GGML_SDOT_X8_MINT") ? atoi(getenv("GGML_SDOT_X8_MINT")) : 9; return v; }

static void x8_quant_row(const float * x, int64_t K, int8_t * o) {
    const svbool_t p = svptrue_b32();
    for (int64_t c = 0; c < x8_nc(K); c++, x += 128, o += X8_ROW) {
        alignas(256) float last[128]; if (c * 128 + 128 > K) { memset(last, 0, sizeof last); memcpy(last, x, (size_t) (K - c * 128) * 4); x = last; }
        v_f32 m0 = svdup_n_f32(0.0f), m1 = m0;
        for (int i = 0; i < 128; i += 32) { m0 = svmax_f32_x(p, m0, svabs_f32_x(p, svld1_f32(p, x + i))); m1 = svmax_f32_x(p, m1, svabs_f32_x(p, svld1_f32(p, x + i + 16))); }
        const float mx = svmaxv_f32(p, svmax_f32_x(p, m0, m1)), d = mx / 127.0f, id = d > 0.0f ? 1.0f / d : 0.0f;
        for (int i = 0; i < 128; i += 16) svst1b_s32(p, o + i, svcvt_s32_f32_x(p, svrintn_f32_x(p, svmul_n_f32_x(p, svld1_f32(p, x + i), id))));
        memcpy(o + 128, &d, 4);
    }
}
// rows r0 .. r0 + 31 of a matrix (row(r, buf): its floats) into the pair's tiles and scales
template <class F> static void x8_convert_pair(int64_t K, int64_t r0, int8_t * w, float * s, const F & row) {
    std::vector<float> b(x8_nc(K) * 128, 0.0f);
    for (int r = 0; r < 32; r++) {
        row(r0 + r, b.data());
        for (int64_t c = 0; c < x8_nc(K); c++) {
            const float * v = b.data() + c * 128; float m = 0.0f; for (int i = 0; i < 128; i++) m = std::max(m, std::fabs(v[i]));
            const float d = m / 127.0f, id = d > 0.0f ? 1.0f / d : 0.0f; s[c * 32 + r] = d; int8_t * o = w + c * 4096 + (r / 16) * 64 + (r % 16) * 4;
            for (int j = 0; j < 32; j++) for (int i = 0; i < 4; i++) o[j * 128 + i] = (int8_t) std::max(-127, std::min(127, (int) std::lrintf(v[4 * j + i] * id)));
        }
    }
}
static inline void x8_ask(const int8_t * w, size_t n) { for (size_t o = 0; o < n; o += 256) PF2(w + o); }

// GGML_SDOT_X8_STAT=1: thread 0's time per phase
namespace x8stat { static bool on() { static const bool v = getenv("GGML_SDOT_X8_STAT") && atoi(getenv("GGML_SDOT_X8_STAT")); return v; }
    static double t[2][4]; static long n[2]; static uint64_t now() { uint64_t v; __asm__ volatile("isb; mrs %0, cntvct_el0" : "=r"(v)); return v; }
    static void dump() { uint64_t f; __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(f)); for (int k = 0; k < 2; k++) if (n[k]) fprintf(stderr, "X8_STAT %s: %ld calls, us per call: route %.0f, rows to bytes %.0f, products %.0f, wait %.0f\n",
        k ? "dense" : "experts", n[k], t[k][0] * 1e6 / f / n[k], t[k][1] * 1e6 / f / n[k], t[k][2] * 1e6 / f / n[k], t[k][3] * 1e6 / f / n[k]); } }

// experts: every thread routes and converts its own tokens' rows (once each, read by all experts they go to), then the threads of a memory group take (expert, up to 10 pairs of tiles) units of the group's tiles
static size_t x8_id_wsize(const ggml_tensor * op) {
    const int64_t E = op->src[0]->ne[2], P = op->src[2]->ne[0] * op->src[2]->ne[1];
    return GGML_PAD((size_t) 64 * E * 4, 256) + 3 * GGML_PAD((size_t) E * 4 + 64, 256) + GGML_PAD((size_t) P * 16, 256) + (size_t) op->src[1]->ne[1] * op->src[1]->ne[2] * x8_stride(op->src[0]->ne[0]) + 512;
}
static void mul_mat_id_x8(const ggml_compute_params * params, const ggml_tensor * op) {
    const ggml_tensor * w = op->src[0], * x = op->src[1], * ids = op->src[2];
    const int64_t K = w->ne[0], N = w->ne[1] / 16, E = w->ne[2], U = ids->ne[0], T = ids->ne[1], R = x->ne[1], nc = K / 128; const int ith = params->ith, nth = params->nth;
    GGML_ASSERT(nth <= 64 && x->ne[2] == T && x->nb[0] == 4 && op->nb[0] == 4 && x->type == GGML_TYPE_F32);
    struct pr { const int8_t * x; float * y; }; const size_t rs = x8_stride(K);
    char * b = (char *) GGML_PAD((uintptr_t) params->wdata, 256); auto take = [&](size_t n) { char * r = b; b += GGML_PAD(n, 256); return r; };
    int32_t * cntT = (int32_t *) take((size_t) 64 * E * 4), * cnt = (int32_t *) take(E * 4 + 64), * start = (int32_t *) take(E * 4 + 64), * act = (int32_t *) take(E * 4 + 64); pr * pairs = (pr *) take((size_t) T * U * 16); int8_t * rows = (int8_t *) b;
    const bool st = x8stat::on() && ith == 0; uint64_t t0 = st ? x8stat::now() : 0; if (st) { static const bool reg = [] { atexit(x8stat::dump); return true; }(); (void) reg; x8stat::n[0]++; }
    auto mark = [&](int k) { if (st) { const uint64_t n = x8stat::now(); x8stat::t[0][k] += n - t0; t0 = n; } };
    const int64_t a = T * ith / nth, z = T * (ith + 1) / nth; auto eid = [&](int64_t t, int64_t u) { return *(const int32_t *) ((const char *) ids->data + t * ids->nb[1] + u * ids->nb[0]); };
    int32_t * my = cntT + (size_t) ith * E; memset(my, 0, E * 4);
    for (int64_t t = a; t < z; t++) for (int64_t u = 0; u < U; u++) { const int32_t e = eid(t, u); GGML_ASSERT(e >= 0 && e < E); my[e]++; }
    ggml_barrier(params->threadpool);
    // every thread adds up the counts of its share of the experts (one thread read the other 47's tables: 0.3 ms per call, a044)
    for (int64_t e = E * ith / nth; e < E * (ith + 1) / nth; e++) { int32_t c = 0; for (int t = 0; t < nth; t++) { int32_t & v = cntT[(size_t) t * E + e]; const int32_t n = v; v = c; c += n; } cnt[e] = c; }
    ggml_barrier(params->threadpool);
    if (ith == 0) {
        int32_t s = 0, na = 0; for (int64_t e = 0; e < E; e++) { start[e] = s; s += cnt[e]; if (cnt[e]) act[na++] = (int32_t) e; }
        act[E] = na; for (int g = 0; g < 8; g++) g_moe_next[g].v.store(0, std::memory_order_relaxed);
    }
    ggml_barrier(params->threadpool); mark(0);
    for (int64_t t = a; t < z; t++) {
        for (int64_t r = 0; r < R; r++) x8_quant_row((const float *) ((const char *) x->data + r * x->nb[1] + t * x->nb[2]), K, rows + (size_t) (t * R + r) * rs);
        for (int64_t u = 0; u < U; u++) { const int32_t e = eid(t, u); pairs[start[e] + my[e]++] = { rows + (size_t) (t * R + u % R) * rs, (float *) ((char *) op->data + u * op->nb[1] + t * op->nb[2]) }; }
    }
    ggml_barrier(params->threadpool); mark(1);
    const int G = sdot_groups(nth), g = ith / (nth / G); int64_t glo, ghi; group_range(N, G, g, glo, ghi);
    const int64_t np = (ghi - glo) / 2, nu = (np + 9) / 10, na = act[E], W = na * nu; const svbool_t p32 = svptrue_b32();
    auto pair_at = [&](int64_t e, int64_t p, const float *& s) { const sdot_etile et = sdot_etile_of(w, e, glo + 2 * p); const size_t o = (size_t) (glo + 2 * p) * nc; s = (const float *) ((const uint8_t *) et.ws + o * 64); return (const int8_t *) et.wq + o * 2048; };
    auto next = [&] { return (int64_t) g_moe_next[g].v.fetch_add(1, std::memory_order_relaxed); };
    for (int64_t i = next(), n1 = next(); i < W; i = n1, n1 = next()) {
        const int64_t e = act[i / nu], p0 = np * (i % nu) / nu, p1 = np * (i % nu + 1) / nu, c = cnt[e], ng = pk_ng(c, 12); const pr * q = pairs + start[e];
        if (n1 < W) { const float * s; const int8_t * wn = pair_at(act[n1 / nu], np * (n1 % nu) / nu, s); x8_ask(wn, 4096); PF2(s); const pr * qn = pairs + start[act[n1 / nu]]; for (int64_t k = 0; k < std::min<int64_t>(cnt[act[n1 / nu]], 12); k++) x8_ask(qn[k].x, (size_t) nc * X8_ROW); }
        for (int64_t k = 0; k < ng; k++) {
            const int64_t s0 = pk_s(c, ng, k), wk = pk_s(c, ng, k + 1) - s0; const int8_t * xr[12]; for (int64_t t = 0; t < wk; t++) xr[t] = q[s0 + t].x;
            for (int64_t p = p0; p < p1; p++) {
                alignas(256) float res[12 * 32]; for (int64_t t = 0; t < 2 * wk; t++) svst1_f32(p32, res + 16 * t, svdup_n_f32(0.0f));
                const float * s; const int8_t * wp = pair_at(e, p, s); g_k128[wk - 1](wp, s, xr, res, nc, x8_pf());
                for (int64_t t = 0; t < wk; t++) { float * y = q[s0 + t].y + (size_t) (glo + 2 * p) * 16; svst1_f32(p32, y, svld1_f32(p32, res + 32 * t)); svst1_f32(p32, y + 16, svld1_f32(p32, res + 32 * t + 16)); }
            }
        }
    }
    mark(2); if (x8stat::on()) { ggml_barrier(params->threadpool); mark(3); }
}

// dense: the second copy of the weights
static inline bool x8_dense(const ggml_tensor * t) {
    return (x8_bits() & 1) && (t->type == GGML_TYPE_BF16 || t->type == GGML_TYPE_Q8_0) && !t->view_src && t->ne[2] == 1 && t->ne[3] == 1 && t->ne[0] % 32 == 0 && t->ne[0] >= 256 && t->ne[1] >= 128 && t->ne[1] <= 65536;
}
static inline size_t x8_dense_off(const ggml_tensor * t) { return GGML_PAD((size_t) ((t->ne[1] + 15) / 16) * (t->ne[0] / 32) * 544, 256); }
static inline size_t x8_dense_bytes(const ggml_tensor * t) { return (size_t) ((t->ne[1] + 31) / 32) * x8_nc(t->ne[0]) * (4096 + 128); }
static void mul_mat_x8(const ggml_compute_params * params, const ggml_tensor * op) {
    const ggml_tensor * w = op->src[0], * x = op->src[1]; const int64_t K = w->ne[0], M = w->ne[1], np = (M + 31) / 32, nc = x8_nc(K), T = x->ne[1] * x->ne[2] * x->ne[3]; const int ith = params->ith, nth = params->nth;
    const size_t rs = x8_stride(K); int8_t * rows = (int8_t *) GGML_PAD((uintptr_t) params->wdata, 256); const svbool_t p32 = svptrue_b32();
    const bool st = x8stat::on() && ith == 0; uint64_t t0 = st ? x8stat::now() : 0; if (st) { static const bool reg = [] { atexit(x8stat::dump); return true; }(); (void) reg; x8stat::n[1]++; }
    auto mark = [&](int k) { if (st) { const uint64_t n = x8stat::now(); x8stat::t[1][k] += n - t0; t0 = n; } };
    for (int64_t t = T * ith / nth; t < T * (ith + 1) / nth; t++) { const int64_t i1 = t % x->ne[1], i2 = t / x->ne[1] % x->ne[2], i3 = t / (x->ne[1] * x->ne[2]); x8_quant_row((const float *) ((const char *) x->data + i1 * x->nb[1] + i2 * x->nb[2] + i3 * x->nb[3]), K, rows + (size_t) t * rs); }
    ggml_barrier(params->threadpool); mark(1);
    const int8_t * W = (const int8_t *) w->data + x8_dense_off(w); const float * S = (const float *) (W + (size_t) np * nc * 4096); float * Y = (float *) op->data;
    // the group's pairs of tiles; its threads share them in two dimensions (pairs x token groups) when there are few
    const int G = sdot_groups(nth), gsz = nth / G, g = ith / gsz, me = ith % gsz; const int64_t lo = np * g / G, hi = np * (g + 1) / G, ng = pk_ng(T, 12);
    const int sp = pick_split(hi - lo, ng, gsz), ti = me % sp, gi = me / sp, tgs = gsz / sp; int64_t pa, pb; thread_range(lo, hi, gi, tgs, pa, pb); const int64_t k0 = ng * ti / sp, k1 = ng * (ti + 1) / sp;
    if (me < sp * tgs) for (int64_t p = pa; p < pb; p++) for (int64_t k = k0; k < k1; k++) {
        const int64_t s0 = pk_s(T, ng, k), wk = pk_s(T, ng, k + 1) - s0; const int8_t * xr[12]; for (int64_t t = 0; t < wk; t++) xr[t] = rows + (size_t) (s0 + t) * rs;
        alignas(256) float res[12 * 32]; for (int64_t t = 0; t < 2 * wk; t++) svst1_f32(p32, res + 16 * t, svdup_n_f32(0.0f));
        g_k128[wk - 1](W + (size_t) p * nc * 4096, S + (size_t) p * nc * 32, xr, res, nc, x8_pf());
        for (int64_t t = 0; t < wk; t++) { float * y = Y + (size_t) (s0 + t) * M + p * 32; const int64_t left = M - p * 32; svst1_f32(svwhilelt_b32_s64(0, left), y, svld1_f32(p32, res + 32 * t)); if (left > 16) svst1_f32(svwhilelt_b32_s64(16, left), y + 16, svld1_f32(p32, res + 32 * t + 16)); }
    }
    mark(2); if (x8stat::on()) { ggml_barrier(params->threadpool); mark(3); }
}

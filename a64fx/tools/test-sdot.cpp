// Correctness test: SDOT q4_0 buffer path vs stock q4_0 path (MUL_MAT and MUL_MAT_ID). Run with GGML_SDOT_Q4=1.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
extern "C" ggml_backend_buffer_type_t ggml_backend_cpu_sdot_buffer_type(void);

static std::mt19937 rng(1234);
static float frand() { return std::uniform_real_distribution<float>(-1.f, 1.f)(rng); }

static bool g_nv = false, g_nl = false, g_bf16 = false, g_q6 = false, g_q8 = false, g_g64 = false, g_fp4 = false, g_bcast = false;   // g_bcast: MUL_MAT_ID input has one row per token (ne11 = 1), as gate/up do
static bool g_same256 = false;
static int run(bool moe, int K, int M, int E, int n_used, int T, int nth) {
    const bool grp = !moe && E > 1; const int NE = moe || grp ? E : 1;   // grp: MUL_MAT with a matrix per group, input rows interleaved (permuted view)
    ggml_backend_t be = ggml_backend_cpu_init(); ggml_backend_cpu_set_n_threads(be, nth);
    ggml_backend_buffer_type_t bs = ggml_backend_cpu_sdot_buffer_type();
    if (!bs) { printf("sdot buffer type unavailable\n"); return 1; }
    const size_t mem = 1 << 20;
    std::vector<float> wf((size_t) K * M * NE); for (auto & v : wf) v = frand();
    const ggml_type WT = g_bf16 ? GGML_TYPE_BF16 : g_q6 ? GGML_TYPE_Q6_K : g_q8 ? GGML_TYPE_Q8_0 : g_nv ? GGML_TYPE_NVFP4 : g_nl ? GGML_TYPE_IQ4_NL : g_fp4 ? GGML_TYPE_MXFP4 : g_g64 ? GGML_TYPE_Q4_G64 : GGML_TYPE_Q4_0;
    std::vector<uint8_t> wq(ggml_row_size(WT, K) * M * NE);
    if (g_bf16) ggml_fp32_to_bf16_row(wf.data(), (ggml_bf16_t *) wq.data(), (int64_t) wf.size());
    else ggml_quantize_chunk(WT, wf.data(), wq.data(), 0, (int64_t) M * NE, K, nullptr);
    if (g_same256) for (size_t b = 0; b + 144 <= wq.size(); b += 144) for (int k = 1; k < 4; k++) memcpy(wq.data() + b + 36 * k, wq.data() + b, 4);   // one scale + min per 256
    const int ne11 = moe ? (g_bcast ? 1 : n_used) : 1;
    std::vector<float> xf((size_t) K * ne11 * T * (grp ? E : 1)); for (auto & v : xf) v = frand() * 3.f;
    std::vector<int32_t> ids((size_t) n_used * T);
    for (int t = 0; t < T; t++) { // distinct experts per token
        std::vector<int> p(E); for (int i = 0; i < E; i++) p[i] = i; std::shuffle(p.begin(), p.end(), rng);
        for (int s = 0; s < n_used; s++) ids[(size_t) t * n_used + s] = p[s];
    }
    std::vector<float> out[2];
    for (int variant = 0; variant < 2; variant++) {
        ggml_init_params ip = { mem, nullptr, true };
        ggml_context * cw = ggml_init(ip), * ca = ggml_init(ip);
        ggml_tensor * w = moe || grp ? ggml_new_tensor_3d(cw, WT, K, M, E) : ggml_new_tensor_2d(cw, WT, K, M);
        ggml_backend_buffer_t bw = variant ? ggml_backend_alloc_ctx_tensors_from_buft(cw, bs)
                                           : ggml_backend_alloc_ctx_tensors_from_buft(cw, ggml_backend_cpu_buffer_type());
        ggml_backend_tensor_set(w, wq.data(), 0, wq.size());
        ggml_tensor * x = grp ? ggml_new_tensor_3d(ca, GGML_TYPE_F32, K, E, T) : moe ? ggml_new_tensor_3d(ca, GGML_TYPE_F32, K, ne11, T) : ggml_new_tensor_2d(ca, GGML_TYPE_F32, K, T);
        ggml_tensor * id = moe ? ggml_new_tensor_2d(ca, GGML_TYPE_I32, n_used, T) : nullptr;
        ggml_tensor * sc = g_nv ? ggml_new_tensor_1d(ca, GGML_TYPE_F32, 1) : nullptr;
        ggml_tensor * o = moe ? ggml_mul_mat_id_ext(ca, w, x, id, sc, nullptr) : ggml_mul_mat(ca, w, grp ? ggml_permute(ca, x, 0, 2, 1, 3) : x);
        ggml_cgraph * g = ggml_new_graph(ca); ggml_build_forward_expand(g, o);
        ggml_backend_buffer_t ba = ggml_backend_alloc_ctx_tensors(ca, be);
        ggml_backend_tensor_set(x, xf.data(), 0, xf.size() * 4);
        if (id) ggml_backend_tensor_set(id, ids.data(), 0, ids.size() * 4);
        if (sc) { const float v = 0.7f; ggml_backend_tensor_set(sc, &v, 0, 4); }
        ggml_backend_graph_compute(be, g);
        out[variant].resize(ggml_nelements(o)); ggml_backend_tensor_get(o, out[variant].data(), 0, out[variant].size() * 4);
        ggml_backend_buffer_free(ba); ggml_backend_buffer_free(bw); ggml_free(cw); ggml_free(ca);
    }
    double se = 0, sr = 0, mx = 0;
    for (size_t i = 0; i < out[0].size(); i++) { double d = out[0][i] - out[1][i]; se += d * d; sr += (double) out[0][i] * out[0][i]; mx = std::max(mx, std::fabs(d)); }
    const double rel = std::sqrt(se / (sr + 1e-30));
    printf("%s%s%s%s K=%d M=%d E=%d used=%d T=%d nth=%d  rel_rms_err=%.2e max_abs=%.3g  %s\n", g_bf16 ? "[bf16] " : g_q6 ? "[q6_K] " : g_q8 ? "[q8_0] " : "", g_nv ? "[nvfp4] " : g_nl ? "[iq4_nl] " : g_fp4 ? "[mxfp4] " : g_g64 ? "[q4_g64] " : "", g_bcast ? "[ne11=1] " : "", moe ? "MUL_MAT_ID" : "MUL_MAT   ", K, M, E, n_used, T, nth, rel, mx, rel < ((g_bf16 || g_q6 || g_q8) ? 3e-2 : 1e-2) ? "OK" : "FAIL");
    ggml_backend_free(be);
    return rel < ((g_bf16 || g_q6 || g_q8) ? 3e-2 : 1e-2) ? 0 : 1;
}

// ggml_swiglu_clamp (DeepSeek V4.x) with a limit that many values pass
static float g_clamp = 0;
static ggml_tensor * mk_glu(ggml_context * c, ggml_tensor * g, ggml_tensor * u) { return g_clamp > 0 ? ggml_swiglu_clamp(c, g, u, g_clamp) : ggml_swiglu_split(c, g, u); }

// gate + up + SwiGLU graph (decode): stock path on plain weights vs sdot weights with GGML_FUSE_GLU=1 (one fused node)
static int run_glu(bool moe, int K, int M, int E, int n_used, int nth) {
    ggml_backend_t be = ggml_backend_cpu_init(); ggml_backend_cpu_set_n_threads(be, nth);
    ggml_backend_buffer_type_t bs = ggml_backend_cpu_sdot_buffer_type();
    const int ne11 = moe ? (g_bcast ? 1 : n_used) : 1;
    const size_t rows = (size_t) M * (moe ? E : 1);
    std::vector<float> wf((size_t) K * rows);
    std::vector<uint8_t> wq[2];
    const ggml_type WTG = g_q8 ? GGML_TYPE_Q8_0 : g_nv ? GGML_TYPE_NVFP4 : g_nl ? GGML_TYPE_IQ4_NL : g_fp4 ? GGML_TYPE_MXFP4 : g_g64 ? GGML_TYPE_Q4_G64 : GGML_TYPE_Q4_0;
    for (int v = 0; v < 2; v++) { for (auto & x : wf) x = frand(); wq[v].resize(ggml_row_size(WTG, K) * rows); ggml_quantize_chunk(WTG, wf.data(), wq[v].data(), 0, rows, K, nullptr); }
    std::vector<float> xf((size_t) K * ne11); for (auto & v : xf) v = frand() * 3.f;
    std::vector<int32_t> ids(n_used); { std::vector<int> p(E ? E : 1); for (int i = 0; i < E; i++) p[i] = i; std::shuffle(p.begin(), p.end(), rng); for (int s = 0; s < n_used; s++) ids[s] = p[s]; }
    std::vector<float> out[2];
    for (int variant = 0; variant < 2; variant++) {
        ggml_init_params ip = { 1 << 20, nullptr, true };
        ggml_context * cw = ggml_init(ip), * ca = ggml_init(ip);
        ggml_tensor * wg = moe ? ggml_new_tensor_3d(cw, WTG, K, M, E) : ggml_new_tensor_2d(cw, WTG, K, M);
        ggml_tensor * wu = moe ? ggml_new_tensor_3d(cw, WTG, K, M, E) : ggml_new_tensor_2d(cw, WTG, K, M);
        ggml_backend_buffer_t bw = variant ? ggml_backend_alloc_ctx_tensors_from_buft(cw, bs) : ggml_backend_alloc_ctx_tensors_from_buft(cw, ggml_backend_cpu_buffer_type());
        ggml_backend_tensor_set(wg, wq[0].data(), 0, wq[0].size()); ggml_backend_tensor_set(wu, wq[1].data(), 0, wq[1].size());
        ggml_tensor * x = moe ? ggml_new_tensor_3d(ca, GGML_TYPE_F32, K, ne11, 1) : ggml_new_tensor_2d(ca, GGML_TYPE_F32, K, 1);
        ggml_tensor * id = moe ? ggml_new_tensor_2d(ca, GGML_TYPE_I32, n_used, 1) : nullptr;
        ggml_tensor * gt = moe ? ggml_mul_mat_id(ca, wg, x, id) : ggml_mul_mat(ca, wg, x);
        ggml_tensor * up = moe ? ggml_mul_mat_id(ca, wu, x, id) : ggml_mul_mat(ca, wu, x);
        ggml_tensor * o = mk_glu(ca, gt, up);
        ggml_cgraph * g = ggml_new_graph(ca); ggml_build_forward_expand(g, o);
        ggml_backend_buffer_t ba = ggml_backend_alloc_ctx_tensors(ca, be);
        ggml_backend_tensor_set(x, xf.data(), 0, xf.size() * 4);
        if (id) ggml_backend_tensor_set(id, ids.data(), 0, ids.size() * 4);
        ggml_backend_graph_compute(be, g);
        out[variant].resize(ggml_nelements(o)); ggml_backend_tensor_get(o, out[variant].data(), 0, out[variant].size() * 4);
        ggml_backend_buffer_free(ba); ggml_backend_buffer_free(bw); ggml_free(cw); ggml_free(ca);
    }
    double se = 0, sr = 0;
    for (size_t i = 0; i < out[0].size(); i++) { double d = out[0][i] - out[1][i]; se += d * d; sr += (double) out[0][i] * out[0][i]; }
    const double rel = std::sqrt(se / (sr + 1e-30));
    printf("clamp %g %s%s%s GLU K=%d M=%d E=%d used=%d nth=%d  rel_rms_err=%.2e  %s\n", g_clamp, g_nv ? "[nvfp4] " : g_nl ? "[iq4_nl] " : g_fp4 ? "[mxfp4] " : g_g64 ? "[q4_g64] " : "", g_bcast ? "[ne11=1] " : "", moe ? "MUL_MAT_ID" : "MUL_MAT   ", K, M, E, n_used, nth, rel, rel < 1e-2 ? "OK" : "FAIL");
    ggml_backend_free(be);
    return rel < 1e-2 ? 0 : 1;
}

// decode hc mix: MUL_MAT(K1 -> M1 = n_lo + 4) -> SCALE(1/4) of the n_lo rows -> SILU -> MUL_MAT(n_lo -> M2), plus the 4 inject
// rows of the matmul output read later. Fused (SCALE -> SILU -> MUL_MAT as one node, SILU applied while quantizing) vs the same
// sdot weights unfused (a second reader of the SILU output blocks the fusion): results must be bit-identical.
static int run_xsilu(int K1, int n_lo, int M2, int nth) {
    ggml_backend_t be = ggml_backend_cpu_init(); ggml_backend_cpu_set_n_threads(be, nth);
    ggml_backend_buffer_type_t bs = ggml_backend_cpu_sdot_buffer_type();
    const int M1 = n_lo + 4;
    const ggml_type WT = g_g64 ? GGML_TYPE_Q4_G64 : GGML_TYPE_Q4_0;
    std::vector<float> f1((size_t) K1 * M1), f2((size_t) n_lo * M2); for (auto & v : f1) v = frand(); for (auto & v : f2) v = frand();
    std::vector<uint8_t> q1(ggml_row_size(WT, K1) * M1), q2(ggml_row_size(WT, n_lo) * M2);
    ggml_quantize_chunk(WT, f1.data(), q1.data(), 0, M1, K1, nullptr); ggml_quantize_chunk(WT, f2.data(), q2.data(), 0, M2, n_lo, nullptr);
    std::vector<float> xf(K1); for (auto & v : xf) v = frand() * 3.f;
    std::vector<float> out[2], inj[2];
    for (int variant = 0; variant < 2; variant++) {   // 0: unfused, 1: fused
        ggml_init_params ip = { 1 << 20, nullptr, true };
        ggml_context * cw = ggml_init(ip), * ca = ggml_init(ip);
        ggml_tensor * w1 = ggml_new_tensor_2d(cw, WT, K1, M1), * w2 = ggml_new_tensor_2d(cw, WT, n_lo, M2);
        ggml_backend_buffer_t bw = ggml_backend_alloc_ctx_tensors_from_buft(cw, bs);
        // the sdot upload drops the source pages after converting (madvise DONTNEED zeroes anonymous memory): upload copies
        { std::vector<uint8_t> c1 = q1, c2 = q2; ggml_backend_tensor_set(w1, c1.data(), 0, c1.size()); ggml_backend_tensor_set(w2, c2.data(), 0, c2.size()); }
        ggml_tensor * x  = ggml_new_tensor_2d(ca, GGML_TYPE_F32, K1, 1);
        ggml_tensor * ra = ggml_mul_mat(ca, w1, x);   // the model graph: SCALE on the lo rows, inject rows read raw later
        ggml_tensor * lo = ggml_scale(ca, ggml_view_2d(ca, ra, n_lo, 1, ra->nb[1], 0), 0.25f);
        ggml_tensor * in = ggml_view_2d(ca, ra, 4, 1, ra->nb[1], (size_t) n_lo * 4);
        ggml_tensor * si = ggml_silu(ca, lo);
        ggml_tensor * g  = ggml_mul_mat(ca, w2, si);
        ggml_tensor * io = ggml_sigmoid(ca, in);   // a later reader of the inject rows
        ggml_cgraph * gr = ggml_new_graph(ca);
        ggml_build_forward_expand(gr, g);
        if (variant == 0) ggml_build_forward_expand(gr, ggml_scale(ca, si, 1.0f));   // second SILU reader: no fusion
        ggml_build_forward_expand(gr, io);
        ggml_backend_buffer_t ba = ggml_backend_alloc_ctx_tensors(ca, be);
        ggml_backend_tensor_set(x, xf.data(), 0, xf.size() * 4);
        ggml_backend_graph_compute(be, gr);
        out[variant].resize(ggml_nelements(g)); ggml_backend_tensor_get(g, out[variant].data(), 0, out[variant].size() * 4);
        inj[variant].resize(4); ggml_backend_tensor_get(io, inj[variant].data(), 0, 16);
        ggml_backend_buffer_free(ba); ggml_backend_buffer_free(bw); ggml_free(cw); ggml_free(ca);
    }
    const bool same = memcmp(out[0].data(), out[1].data(), out[0].size() * 4) == 0 && memcmp(inj[0].data(), inj[1].data(), 16) == 0;
    double sr = 0, md = 0; for (size_t i = 0; i < out[0].size(); i++) { sr += (double) out[0][i] * out[0][i]; md = std::max(md, (double) std::fabs(out[0][i] - out[1][i])); }
    if (!same) printf("    max |diff| %.3g, out %g %g / %g %g, inject %g / %g\n", md, out[0][0], out[0][1], out[1][0], out[1][1], inj[0][0], inj[1][0]);
    printf("%sXSILU K1=%d n_lo=%d M2=%d nth=%d  rms=%.3g  %s\n", g_g64 ? "[q4_g64] " : "", K1, n_lo, M2, nth, std::sqrt(sr / out[0].size()), same ? "bit-identical OK" : "DIFFERENT FAIL");
    ggml_backend_free(be);
    return same ? 0 : 1;
}

// prefill MoE gate + up + SwiGLU in the builder's node order (up, gate, SwiGLU(gate, up)), T tokens with skewed expert loads:
// stock path on plain weights vs sdot weights (GGML_FUSE_GLU_PP=1: one fused node, kern_p groups)
static int run_glu_pp(int K, int M, int E, int n_used, int T, int nth) {
    ggml_backend_t be = ggml_backend_cpu_init(); ggml_backend_cpu_set_n_threads(be, nth);
    ggml_backend_buffer_type_t bs = ggml_backend_cpu_sdot_buffer_type();
    const size_t rows = (size_t) M * E;
    const ggml_type WTG = g_nv ? GGML_TYPE_NVFP4 : g_nl ? GGML_TYPE_IQ4_NL : g_fp4 ? GGML_TYPE_MXFP4 : g_g64 ? GGML_TYPE_Q4_G64 : GGML_TYPE_Q4_0;
    std::vector<float> wf((size_t) K * rows); std::vector<uint8_t> wq[2];
    for (int v = 0; v < 2; v++) { for (auto & x : wf) x = frand(); wq[v].resize(ggml_row_size(WTG, K) * rows); ggml_quantize_chunk(WTG, wf.data(), wq[v].data(), 0, rows, K, nullptr); }
    std::vector<float> xf((size_t) K * T); for (auto & v : xf) v = frand() * 3.f;
    std::vector<int32_t> ids((size_t) n_used * T);
    for (int t = 0; t < T; t++) {   // skewed: low expert ids far more likely, so loads range from 1 to many tokens
        std::vector<int> used;
        while ((int) used.size() < n_used) {
            const double u = (frand() + 1.0) * 0.5; int e = (int) (E * u * u * u); e = e < 0 ? 0 : e >= E ? E - 1 : e;
            if (std::find(used.begin(), used.end(), e) == used.end()) used.push_back(e);
        }
        for (int s = 0; s < n_used; s++) ids[(size_t) t * n_used + s] = used[s];
    }
    std::vector<float> out[2];
    for (int variant = 0; variant < 2; variant++) {
        ggml_init_params ip = { 1 << 20, nullptr, true };
        ggml_context * cw = ggml_init(ip), * ca = ggml_init(ip);
        ggml_tensor * wg = ggml_new_tensor_3d(cw, WTG, K, M, E), * wu = ggml_new_tensor_3d(cw, WTG, K, M, E);
        ggml_backend_buffer_t bw = variant ? ggml_backend_alloc_ctx_tensors_from_buft(cw, bs) : ggml_backend_alloc_ctx_tensors_from_buft(cw, ggml_backend_cpu_buffer_type());
        ggml_backend_tensor_set(wg, wq[0].data(), 0, wq[0].size()); ggml_backend_tensor_set(wu, wq[1].data(), 0, wq[1].size());
        ggml_tensor * x = ggml_new_tensor_3d(ca, GGML_TYPE_F32, K, 1, T);
        ggml_tensor * id = ggml_new_tensor_2d(ca, GGML_TYPE_I32, n_used, T);
        ggml_tensor * up = ggml_mul_mat_id(ca, wu, x, id);
        ggml_tensor * gt = ggml_mul_mat_id(ca, wg, x, id);
        ggml_tensor * o = mk_glu(ca, gt, up);
        ggml_cgraph * g = ggml_new_graph(ca); ggml_build_forward_expand(g, o);
        ggml_backend_buffer_t ba = ggml_backend_alloc_ctx_tensors(ca, be);
        ggml_backend_tensor_set(x, xf.data(), 0, xf.size() * 4);
        ggml_backend_tensor_set(id, ids.data(), 0, ids.size() * 4);
        ggml_backend_graph_compute(be, g);
        out[variant].resize(ggml_nelements(o)); ggml_backend_tensor_get(o, out[variant].data(), 0, out[variant].size() * 4);
        ggml_backend_buffer_free(ba); ggml_backend_buffer_free(bw); ggml_free(cw); ggml_free(ca);
    }
    double se = 0, sr = 0;
    for (size_t i = 0; i < out[0].size(); i++) { double d = out[0][i] - out[1][i]; se += d * d; sr += (double) out[0][i] * out[0][i]; }
    const double rel = std::sqrt(se / (sr + 1e-30));
    printf("clamp %g %sGLU prefill K=%d M=%d E=%d used=%d T=%d nth=%d  rel_rms_err=%.2e  %s\n", g_clamp, g_nv ? "[nvfp4] " : g_nl ? "[iq4_nl] " : g_fp4 ? "[mxfp4] " : g_g64 ? "[q4_g64] " : "", K, M, E, n_used, T, nth, rel, rel < 1e-2 ? "OK" : "FAIL");
    ggml_backend_free(be);
    return rel < 1e-2 ? 0 : 1;
}

// prefill dense gate + up + SwiGLU (shared expert) in the builder's order, T tokens: stock vs sdot (one fused kern_p node)
static int run_glu_dense_pp(int K, int M, int T, int nth) {
    ggml_backend_t be = ggml_backend_cpu_init(); ggml_backend_cpu_set_n_threads(be, nth);
    ggml_backend_buffer_type_t bs = ggml_backend_cpu_sdot_buffer_type();
    const ggml_type WTG = g_nv ? GGML_TYPE_NVFP4 : g_nl ? GGML_TYPE_IQ4_NL : g_fp4 ? GGML_TYPE_MXFP4 : g_g64 ? GGML_TYPE_Q4_G64 : GGML_TYPE_Q4_0;
    std::vector<float> wf((size_t) K * M); std::vector<uint8_t> wq[2];
    for (int v = 0; v < 2; v++) { for (auto & x : wf) x = frand(); wq[v].resize(ggml_row_size(WTG, K) * M); ggml_quantize_chunk(WTG, wf.data(), wq[v].data(), 0, M, K, nullptr); }
    std::vector<float> xf((size_t) K * T); for (auto & v : xf) v = frand() * 3.f;
    std::vector<float> out[2];
    for (int variant = 0; variant < 2; variant++) {
        ggml_init_params ip = { 1 << 20, nullptr, true };
        ggml_context * cw = ggml_init(ip), * ca = ggml_init(ip);
        ggml_tensor * wg = ggml_new_tensor_2d(cw, WTG, K, M), * wu = ggml_new_tensor_2d(cw, WTG, K, M);
        ggml_backend_buffer_t bw = variant ? ggml_backend_alloc_ctx_tensors_from_buft(cw, bs) : ggml_backend_alloc_ctx_tensors_from_buft(cw, ggml_backend_cpu_buffer_type());
        ggml_backend_tensor_set(wg, wq[0].data(), 0, wq[0].size()); ggml_backend_tensor_set(wu, wq[1].data(), 0, wq[1].size());
        ggml_tensor * x = ggml_new_tensor_2d(ca, GGML_TYPE_F32, K, T);
        ggml_tensor * up = ggml_mul_mat(ca, wu, x);
        ggml_tensor * gt = ggml_mul_mat(ca, wg, x);
        ggml_tensor * o = mk_glu(ca, gt, up);
        ggml_cgraph * g = ggml_new_graph(ca); ggml_build_forward_expand(g, o);
        ggml_backend_buffer_t ba = ggml_backend_alloc_ctx_tensors(ca, be);
        ggml_backend_tensor_set(x, xf.data(), 0, xf.size() * 4);
        ggml_backend_graph_compute(be, g);
        out[variant].resize(ggml_nelements(o)); ggml_backend_tensor_get(o, out[variant].data(), 0, out[variant].size() * 4);
        ggml_backend_buffer_free(ba); ggml_backend_buffer_free(bw); ggml_free(cw); ggml_free(ca);
    }
    double se = 0, sr = 0;
    for (size_t i = 0; i < out[0].size(); i++) { double d = out[0][i] - out[1][i]; se += d * d; sr += (double) out[0][i] * out[0][i]; }
    const double rel = std::sqrt(se / (sr + 1e-30));
    printf("%sGLU dense prefill K=%d M=%d T=%d nth=%d  rel_rms_err=%.2e  %s\n", g_g64 ? "[q4_g64] " : "", K, M, T, nth, rel, rel < 1e-2 ? "OK" : "FAIL");
    ggml_backend_free(be);
    return rel < 1e-2 ? 0 : 1;
}

// MoE top-k: ARGSORT read through a first-k view (partial sort, GGML_ARGSORT_TOPK) vs a reference sort with the same tie rule
static int run_topk(int ne0, int nr, int k, int nth) {
    ggml_backend_t be = ggml_backend_cpu_init(); ggml_backend_cpu_set_n_threads(be, nth);
    ggml_init_params ip = { 1 << 20, nullptr, true };
    ggml_context * c = ggml_init(ip);
    ggml_tensor * x = ggml_new_tensor_2d(c, GGML_TYPE_F32, ne0, nr);
    ggml_tensor * o = ggml_cont(c, ggml_argsort_top_k(c, x, k));
    ggml_cgraph * g = ggml_new_graph(c); ggml_build_forward_expand(g, o);
    ggml_backend_buffer_t b = ggml_backend_alloc_ctx_tensors(c, be);
    std::vector<float> xf((size_t) ne0 * nr);
    for (size_t i = 0; i < xf.size(); i++) xf[i] = (i % 7 == 0) ? 0.25f : frand();   // ties included
    ggml_backend_tensor_set(x, xf.data(), 0, xf.size() * 4);
    ggml_backend_graph_compute(be, g);
    std::vector<int32_t> got((size_t) k * nr); ggml_backend_tensor_get(o, got.data(), 0, got.size() * 4);
    int bad = 0;
    for (int r = 0; r < nr; r++) {
        std::vector<int> idx(ne0); for (int j = 0; j < ne0; j++) idx[j] = j;
        const float * xr = &xf[(size_t) r * ne0];
        std::sort(idx.begin(), idx.end(), [&](int a, int b2) { return xr[a] != xr[b2] ? xr[a] > xr[b2] : a < b2; });
        for (int j = 0; j < k; j++) bad += got[(size_t) r * k + j] != idx[j];
    }
    printf("top-k ne0=%d rows=%d k=%d nth=%d  mismatches=%d  %s\n", ne0, nr, k, nth, bad, bad ? "FAIL" : "OK");
    ggml_backend_buffer_free(b); ggml_free(c); ggml_backend_free(be);
    return bad ? 1 : 0;
}

// a view of the first Mv rows of a dense SDOT weight (LLAMA_MTP_VOCAB: the draft head over a vocab prefix) against those rows of the
// full product on plain CPU weights
static int run_view(int K, int M, int Mv, int T, int nth, ggml_type WT) {
    ggml_backend_t be = ggml_backend_cpu_init(); ggml_backend_cpu_set_n_threads(be, nth);
    std::vector<float> wf((size_t) K * M); for (auto & v : wf) v = frand();
    std::vector<uint8_t> wq(ggml_row_size(WT, K) * M);
    ggml_quantize_chunk(WT, wf.data(), wq.data(), 0, M, K, nullptr);
    std::vector<float> xf((size_t) K * T); for (auto & v : xf) v = frand() * 3.f;
    std::vector<float> out[2];
    for (int variant = 0; variant < 2; variant++) {
        ggml_init_params ip = { 1 << 20, nullptr, true };
        ggml_context * cw = ggml_init(ip), * ca = ggml_init(ip);
        ggml_tensor * w = ggml_new_tensor_2d(cw, WT, K, M);
        ggml_backend_buffer_t bw = ggml_backend_alloc_ctx_tensors_from_buft(cw, variant ? ggml_backend_cpu_sdot_buffer_type() : ggml_backend_cpu_buffer_type());
        ggml_backend_tensor_set(w, wq.data(), 0, wq.size());
        ggml_tensor * wv = ggml_view_2d(ca, w, K, Mv, w->nb[1], 0); wv->buffer = w->buffer; wv->extra = w->extra;
        ggml_tensor * x = ggml_new_tensor_2d(ca, GGML_TYPE_F32, K, T);
        ggml_tensor * o = ggml_mul_mat(ca, variant ? wv : w, x);
        ggml_cgraph * g = ggml_new_graph(ca); ggml_build_forward_expand(g, o);
        ggml_backend_buffer_t ba = ggml_backend_alloc_ctx_tensors(ca, be);
        ggml_backend_tensor_set(x, xf.data(), 0, xf.size() * 4);
        ggml_backend_graph_compute(be, g);
        out[variant].resize(ggml_nelements(o)); ggml_backend_tensor_get(o, out[variant].data(), 0, out[variant].size() * 4);
        if (variant) out[1].resize((size_t) Mv * T);
        if (getenv("SDOT_VIEW_DBG")) { int nn = 0; for (float v : out[variant]) nn += !std::isfinite(v); printf("  variant %d: %zu outputs, %d non-finite, first %g\n", variant, out[variant].size(), nn, out[variant][0]); }
        ggml_backend_buffer_free(ba); ggml_backend_buffer_free(bw); ggml_free(ca); ggml_free(cw);
    }
    double se = 0, sr = 0;
    for (int t = 0; t < T; t++) for (int r = 0; r < Mv; r++) { const double a = out[1][(size_t) t * Mv + r], b = out[0][(size_t) t * M + r]; se += (a - b) * (a - b); sr += b * b; }
    const double rel = std::sqrt(se / (sr + 1e-30));
    printf("row-prefix view %s K=%d M=%d rows %d T=%d nth=%d: rel_rms %.2e %s\n", ggml_type_name(WT), K, M, Mv, T, nth, rel, rel < 1e-2 ? "OK" : "FAIL");
    ggml_backend_free(be);
    return rel < 1e-2 ? 0 : 1;
}

// ggml_top_k on vocabulary-sized rows (sampling): the selected set vs a reference (the op leaves the order unspecified)
static int run_topk_vocab(int ne0, int nr, int k, int nth) {
    ggml_backend_t be = ggml_backend_cpu_init(); ggml_backend_cpu_set_n_threads(be, nth);
    ggml_init_params ip = { 1 << 20, nullptr, true };
    ggml_context * c = ggml_init(ip);
    ggml_tensor * x = ggml_new_tensor_2d(c, GGML_TYPE_F32, ne0, nr);
    ggml_tensor * o = ggml_top_k(c, x, k);
    ggml_cgraph * g = ggml_new_graph(c); ggml_build_forward_expand(g, o);
    ggml_backend_buffer_t b = ggml_backend_alloc_ctx_tensors(c, be);
    std::vector<float> xf((size_t) ne0 * nr); for (auto & v : xf) v = frand() * 10.f;
    ggml_backend_tensor_set(x, xf.data(), 0, xf.size() * 4);
    ggml_backend_graph_compute(be, g);
    std::vector<int32_t> got((size_t) k * nr); ggml_backend_tensor_get(o, got.data(), 0, got.size() * 4);
    int bad = 0;
    for (int r = 0; r < nr; r++) {
        const float * xr = &xf[(size_t) r * ne0];
        std::vector<int> idx(ne0); for (int j = 0; j < ne0; j++) idx[j] = j;
        std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b2) { return xr[a] > xr[b2]; });
        std::vector<int> ref(idx.begin(), idx.begin() + k), gt(got.begin() + (size_t) r * k, got.begin() + (size_t) (r + 1) * k);
        std::sort(ref.begin(), ref.end()); std::sort(gt.begin(), gt.end());
        bad += ref != gt;
    }
    printf("top_k vocab ne0=%d rows=%d k=%d nth=%d  %s\n", ne0, nr, k, nth, bad ? "FAIL" : "OK");
    ggml_backend_buffer_free(b); ggml_free(c); ggml_backend_free(be);
    return bad ? 1 : 0;
}

// batching of independent decode matmuls (GGML_BATCH): graph with a node jumped over (a2, a3), a GLU triple, an f32 GEMV, a MoE
// one-token matmul and a matmul that depends on a jumped node; gallocr reuses intermediate buffers. Reference: stock weights, 1 thread.
static int run_batch(int nth, int K) {
    const int MA = 256, MB = 64, MG = 512, MF = 128, E = 8, U = 4;
    std::vector<std::vector<float>> wf(7);
    const int dims[7][3] = { {K, MA, 1}, {K, MB, 1}, {K, MG, 1}, {K, MG, 1}, {K, MF, 1}, {MA, 64, 1}, {K, 128, E} };
    for (int i = 0; i < 7; i++) { wf[i].resize((size_t) dims[i][0] * dims[i][1] * dims[i][2]); for (auto & v : wf[i]) v = frand(); }
    std::vector<float> xf(K); for (auto & v : xf) v = frand() * 2.f;
    std::vector<int32_t> ids = {5, 1, 7, 2};
    std::vector<std::vector<float>> out[2];
    for (int variant = 0; variant < 2; variant++) {
        ggml_backend_t be = ggml_backend_cpu_init(); ggml_backend_cpu_set_n_threads(be, variant ? nth : 1);
        ggml_init_params ip = { 1 << 20, nullptr, true };
        ggml_context * cw = ggml_init(ip), * cf = ggml_init(ip), * ca = ggml_init(ip);
        ggml_tensor * W[7];
        for (int i = 0; i < 7; i++) W[i] = i == 4 ? ggml_new_tensor_2d(cf, GGML_TYPE_F32, K, MF) : ggml_new_tensor_3d(cw, GGML_TYPE_Q4_0, dims[i][0], dims[i][1], dims[i][2]);
        ggml_backend_buffer_t bw = ggml_backend_alloc_ctx_tensors_from_buft(cw, variant ? ggml_backend_cpu_sdot_buffer_type() : ggml_backend_cpu_buffer_type());
        ggml_backend_buffer_t bf = ggml_backend_alloc_ctx_tensors_from_buft(cf, ggml_backend_cpu_buffer_type());
        for (int i = 0; i < 7; i++) {
            if (i == 4) { ggml_backend_tensor_set(W[i], wf[i].data(), 0, wf[i].size() * 4); continue; }
            std::vector<uint8_t> q(ggml_row_size(GGML_TYPE_Q4_0, dims[i][0]) * dims[i][1] * dims[i][2]);
            ggml_quantize_chunk(GGML_TYPE_Q4_0, wf[i].data(), q.data(), 0, (int64_t) dims[i][1] * dims[i][2], dims[i][0], nullptr);
            ggml_backend_tensor_set(W[i], q.data(), 0, q.size());
        }
        ggml_tensor * x = ggml_new_tensor_2d(ca, GGML_TYPE_F32, K, 1); ggml_set_input(x);
        ggml_tensor * id = ggml_new_tensor_2d(ca, GGML_TYPE_I32, U, 1); ggml_set_input(id);
        ggml_tensor * a  = ggml_mul_mat(ca, W[0], x);
        ggml_tensor * a3 = ggml_silu(ca, ggml_scale(ca, a, 0.5f));
        ggml_tensor * b  = ggml_mul_mat(ca, W[1], x);
        ggml_tensor * y  = ggml_swiglu_split(ca, ggml_mul_mat(ca, W[2], x), ggml_mul_mat(ca, W[3], x));
        ggml_tensor * f  = ggml_mul_mat(ca, W[4], x);
        ggml_tensor * c  = ggml_mul_mat(ca, W[5], a3);
        ggml_tensor * m  = ggml_mul_mat_id(ca, W[6], ggml_reshape_3d(ca, x, K, 1, 1), id);
        ggml_tensor * outs[6] = { ggml_scale(ca, b, 1.0f), ggml_scale(ca, y, 1.0f), ggml_scale(ca, f, 1.0f), ggml_scale(ca, c, 1.0f), ggml_scale(ca, m, 1.0f), ggml_scale(ca, a3, 1.0f) };
        ggml_cgraph * g = ggml_new_graph(ca);
        ggml_build_forward_expand(g, a3); ggml_build_forward_expand(g, b); ggml_build_forward_expand(g, y); ggml_build_forward_expand(g, f);
        ggml_build_forward_expand(g, c); ggml_build_forward_expand(g, m);
        for (auto * o : outs) { ggml_set_output(o); ggml_build_forward_expand(g, o); }
        ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
        ggml_gallocr_alloc_graph(ga, g);
        ggml_backend_tensor_set(x, xf.data(), 0, xf.size() * 4); ggml_backend_tensor_set(id, ids.data(), 0, ids.size() * 4);
        ggml_backend_graph_compute(be, g);
        for (auto * o : outs) { std::vector<float> v(ggml_nelements(o)); ggml_backend_tensor_get(o, v.data(), 0, v.size() * 4); out[variant].push_back(v); }
        ggml_gallocr_free(ga); ggml_backend_buffer_free(bw); ggml_backend_buffer_free(bf); ggml_free(cw); ggml_free(cf); ggml_free(ca); ggml_backend_free(be);
    }
    int bad = 0; const char * nm[6] = {"b", "swiglu", "f32", "c(dep)", "moe", "a3"};
    for (int k = 0; k < 6; k++) {
        double se = 0, sr = 0; for (size_t i = 0; i < out[0][k].size(); i++) { double d = out[0][k][i] - out[1][k][i]; se += d * d; sr += (double) out[0][k][i] * out[0][k][i]; }
        const double rel = std::sqrt(se / (sr + 1e-30)); const bool ok = rel < 1e-2;
        printf("BATCH K=%d nth=%d %-7s rel_rms_err=%.2e %s\n", K, nth, nm[k], rel, ok ? "OK" : "FAIL"); bad += !ok;
    }
    return bad;
}

int main() {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    int bad = 0;
    const bool sk_only = getenv("SDOT_TEST_SK_ONLY") != nullptr;   // only the stream-K shapes (the full suite takes 15+ min in qemu)
    if (getenv("SDOT_TEST_BATCH_ONLY")) {
        std::vector<int> nths = {4, 8, 12}; if (getenv("SDOT_TEST_BIG")) { nths.push_back(24); nths.push_back(48); }   // 24 / 48 natively only
        for (int rep = 0; rep < (getenv("SDOT_TEST_BIG") ? 20 : 3); rep++) for (int nth : nths) for (int K : {512, 2048}) bad += run_batch(nth, K);
        printf(bad ? "FAILED %d\n" : "ALL OK\n", bad);
        return bad != 0;
    }
    if (getenv("SDOT_TEST_KM_ONLY")) {   // blocked multi-token kernel: dense 2..131 tokens, ragged M, bf16; MoE verification + prefill
        for (int nth : {4, 12}) {
            for (int T : {2, 3, 4, 5, 7, 8, 9, 13, 16, 19, 40}) { bad += run(false, 512, 96, 0, 0, T, nth); bad += run(false, 256, 260, 0, 0, T, nth); }
            for (int T : {2, 5, 8, 16}) { bad += run(false, 512, 100, 0, 0, T, nth); bad += run(false, 4096, 64, 0, 0, T, nth); }   // token-split: ragged tile, shared records
            bad += run(false, 2048, 512, 0, 0, 131, nth); bad += run(false, 8192, 64, 0, 0, 3, nth);
            g_bf16 = true; for (int T : {2, 5, 9, 19}) bad += run(false, 512, 128, 0, 0, T, nth); g_bf16 = false;
            g_q6 = true; for (int T : {3, 8}) bad += run(false, 256, 260, 0, 0, T, nth); g_q6 = false;
            for (int bc = 0; bc < 2; bc++) { g_bcast = bc; for (int T : {2, 3, 4, 5, 8}) { bad += run(true, 512, 256, 6, 4, T, nth); bad += run(true, 256, 64, 8, 8, T, nth); } }
            g_bcast = false;
            for (int T : {9, 37, 64}) bad += run(true, 256, 64, 8, 2, T, nth);
        }
        printf(bad ? "FAILED %d\n" : "ALL OK\n", bad);
        return bad != 0;
    }
    if (getenv("SDOT_TEST_G1_ONLY")) {   // dense prefill with few tiles: one thread group over all tiles (GGML_SDOT_G1)
        for (int gg = 0; gg < 2; gg++) {
            g_g64 = gg;
            for (int nth : {8, 12}) for (int T : {64, 131, 200}) { bad += run(false, 512, 260, 0, 0, T, nth); bad += run(false, 256, 100, 0, 0, T, nth); }
            bad += run(false, 512, 260, 0, 0, 512, 48);   // the model's case: 17 tiles x 64 token blocks, 48 threads (one group)
            bad += run(false, 256, 100, 0, 0, 515, 48);
        }
        g_g64 = false;
        printf(bad ? "FAILED %d\n" : "ALL OK\n", bad);
        return bad != 0;
    }
    if (getenv("SDOT_TEST_XSILU_ONLY")) {   // fused SCALE -> SILU -> MUL_MAT (decode hc mix), q4_0 and q4_g64
        const bool big = getenv("SDOT_TEST_BIG") != nullptr;   // model shapes (K1 8192, M2 8192, 48 threads): natively only
        for (int gg = 0; gg < 2; gg++) {
            g_g64 = gg;
            for (int nth : {2, 4}) { bad += run_xsilu(1024, 256, 512, nth); bad += run_xsilu(2048, 128, 1024, nth); }
            if (big) for (int nth : {12, 24, 48}) bad += run_xsilu(8192, 256, 8192, nth);
        }
        g_g64 = false;
        printf(bad ? "FAILED %d\n" : "ALL OK\n", bad);
        return bad != 0;
    }
    if (getenv("SDOT_TEST_SKT")) {   // stream-K over 2..4 tokens: q4_0, q4_g64, bf16; ragged M, tiles spanning threads, K up to 8192
        for (int ty = 0; ty < 3; ty++) {
            g_g64 = ty == 1; g_bf16 = ty == 2;
            for (int T : {2, 3, 4}) for (int nth : {4, 8}) {
                bad += run(false, 512, 96, 0, 0, T, nth); bad += run(false, 2048, 260, 0, 0, T, nth); bad += run(false, 8192, 64, 0, 0, T, nth);
            }
            bad += run(false, 2048, 100, 0, 0, 5, 8);   // 5 tokens: previous paths
        }
        g_g64 = g_bf16 = false;
        printf(bad ? "FAILED %d\n" : "ALL OK\n", bad);
        return bad != 0;
    }
    if (getenv("SDOT_TEST_K12")) {   // 12-token prefill kernel (three 8-token groups per pass pair): dense, ragged M, MoE; q4_0 and q4_g64
        for (int gg = 0; gg < 2; gg++) {
            g_g64 = gg;
            for (int T : {24, 31, 48, 131}) { bad += run(false, 512, 96, 0, 0, T, 1); bad += run(false, 256, 100, 0, 0, T, 2); }
            bad += run(false, 1024, 64, 0, 0, 96, 4); bad += run(false, 4096, 32, 0, 0, 48, 2);   // K chunks (KC 32 blocks)
            bad += run(true, 256, 64, 4, 4, 48, 2);   // every expert sees all 48 tokens
            g_bcast = true; bad += run(true, 512, 64, 4, 3, 40, 1); g_bcast = false;
        }
        g_g64 = false;
        printf(bad ? "FAILED %d\n" : "ALL OK\n", bad);
        return bad != 0;
    }
    if (getenv("SDOT_TEST_VIEW")) {
        for (int nth : {1, 8}) for (int T : {1, 2, 4}) { bad += run_view(256, 1024, 512, T, nth, GGML_TYPE_Q4_0); bad += run_view(512, 768, 256, T, nth, GGML_TYPE_Q4_0); }
        bad += run_view(256, 1024, 512, 1, 8, GGML_TYPE_Q8_0); bad += run_view(256, 1024, 512, 9, 8, GGML_TYPE_Q4_0);
        printf(bad ? "FAILURES: %d\n" : "ALL OK\n", bad); return bad ? 1 : 0;
    }
    if (getenv("SDOT_TEST_X8")) {   // byte copies of dense matrices for many tokens (GGML_SDOT_X8=1), and byte experts (=3)
        const bool all = atoi(getenv("SDOT_TEST_X8")) != 2;   // 2: only the experts of mxfp4 and q4_g64
        for (int k = 0; all && k < 2; k++) { g_bf16 = k == 0; g_q8 = k == 1; for (int nth : {1, 4, 8}) for (int T : {9, 12, 13, 37}) { bad += run(false, 512, 128, 0, 0, T, nth); bad += run(false, 2560, 384, 0, 0, T, nth); } } g_bf16 = g_q8 = false;
        g_nv = true; for (int bc = 0; all && bc < 2; bc++) { g_bcast = bc; for (int T : {1, 4, 40, 200}) bad += run(true, 2560, 640, 24, 8, T, 8); } g_nv = false; for (int k = 0; k < 2; k++) { g_fp4 = k == 0; g_g64 = k == 1; for (int bc = 0; bc < 2; bc++) { g_bcast = bc; for (int T : {1, 40}) bad += run(true, 768, 256, 24, 8, T, 8); } } g_fp4 = g_g64 = g_bcast = false; printf(bad ? "FAILED %d\n" : "ALL OK\n", bad); return bad != 0;
    }
    if (getenv("SDOT_TEST_Q8")) {   // q8_0 weights on SDOT int8 tiles (MTP head), dense, decode and verify sizes
        g_q8 = true;
        for (int nth : {4, 8}) for (int T : {1, 2, 3, 4, 5, 9}) { bad += run(false, 256, 64, 0, 0, T, nth); bad += run(false, 512, 260, 0, 0, T, nth); bad += run(false, 1024, 64, 0, 0, T, nth); }
        g_q8 = false;
        printf(bad ? "FAILURES: %d\n" : "ALL OK\n", bad); return bad ? 1 : 0;
    }
    if (getenv("SDOT_TEST_TOPK")) {
        bad += run_topk(256, 512, 8, 8); bad += run_topk(256, 37, 8, 5); bad += run_topk(128, 64, 6, 3); bad += run_topk(256, 1, 8, 1);
        bad += run_topk_vocab(248320, 1, 40, 8); bad += run_topk_vocab(248320, 3, 8, 8); bad += run_topk_vocab(100000, 1, 1, 5); bad += run_topk_vocab(248320, 2, 40, 1);
        printf(bad ? "FAILURES: %d\n" : "ALL OK\n", bad); return bad ? 1 : 0;
    }
    if (getenv("SDOT_TEST_GLUPP")) {   // prefill gate + up + SwiGLU fused node (needs GGML_SDOT_Q4=1 for the PK path)
        const bool quick = getenv("SDOT_TEST_QUICK") != nullptr;
        for (int g = 0; g < 2; g++) { g_g64 = g;
            for (int nth : quick ? std::vector<int>{8} : std::vector<int>{4, 12, 48})
                for (int T : quick ? std::vector<int>{9, 40} : std::vector<int>{9, 33, 130, 512}) {
                    bad += run_glu_pp(256, 64, 16, 4, T, nth);
                    if (!quick) bad += run_glu_pp(2048, 512, 64, 8, T, nth);
                    bad += run_glu_dense_pp(256, 64, T, nth);
                    bad += run_glu_dense_pp(2048, 80, T, nth);   // cut along K with GGML_SDOT_PK_KC=8 / 16
                    if (!quick) bad += run_glu_dense_pp(2048, 512, T, nth);
                } }
        g_g64 = false;
        printf(bad ? "FAILURES: %d\n" : "ALL OK\n", bad); return bad ? 1 : 0;
    }
    if (getenv("SDOT_TEST_PK")) {   // prefill GEMM v2 (kern_p): dense 8..600 tokens (balanced 4..12-token groups), ragged M, odd tile
        // counts, K chunks; MoE with ragged per-expert counts and ne11 = 1 / n_used; q4_0 and q4_g64 (run with GGML_SDOT_PK_KC=4 too)
        const bool quick = getenv("SDOT_TEST_QUICK") != nullptr;
        for (int gg = 0; gg < 2; gg++) {
            g_g64 = gg;
            for (int T : {8, 13, 24, 25, 37, 131}) { bad += run(false, 512, 96, 0, 0, T, 1); bad += run(false, 256, 100, 0, 0, T, 4); }
            bad += run(false, 256, 260, 0, 0, 64, 4);    // 17 tiles, last one 4 rows (one group over all threads)
            bad += run(false, 1024, 48, 0, 0, 29, 8);    // 3 tiles: odd tile count per group, idle threads
            bad += run(false, 4096, 32, 0, 0, 40, 2);    // long K
            if (!quick) { bad += run(false, 2048, 512, 0, 0, 600, 12); bad += run(false, 512, 2048, 0, 0, 97, 12); }
            bad += run(true, 256, 64, 4, 4, 48, 2);      // every expert sees all 48 tokens
            bad += run(true, 512, 96, 16, 4, 37, 4);     // ragged per-expert counts, 6 tiles
            g_bcast = true; bad += run(true, 512, 64, 8, 3, 40, 1); bad += run(true, 256, 32, 32, 8, 70, 8); g_bcast = false;
            if (!quick) { g_bcast = true; bad += run(true, 2048, 512, 64, 8, 512, 12); g_bcast = false; bad += run(true, 512, 2048, 64, 8, 256, 12); }
        }
        g_g64 = false;
        printf(bad ? "FAILED %d\n" : "ALL OK\n", bad);
        return bad != 0;
    }
    if (getenv("SDOT_TEST_SMOKE")) {   // emulator-sized: 8-token kernel, blocked kernel, remainder, MoE; q4_0 and q4_g64
        for (int gg = 0; gg < 2; gg++) {
            g_g64 = gg;
            for (int T : {3, 8, 19}) bad += run(false, 512, 96, 0, 0, T, 1);
            bad += run(false, 256, 260, 0, 0, 9, 2);
            g_bcast = true; bad += run(true, 256, 64, 8, 2, 37, 2); g_bcast = false;
            bad += run(true, 512, 64, 8, 4, 5, 1);
            bad += run(false, 2048, 64, 0, 0, 1, 4);   // stream-K decode (4 threads)
            bad += run(true, 512, 64, 8, 4, 1, 4);     // MoE decode (private records)
            bad += run_glu(false, 1024, 64, 0, 0, 4);
            g_bcast = true; bad += run_glu(true, 512, 64, 8, 4, 4); g_bcast = false;
            bad += run_xsilu(1024, 256, 512, 4);
            bad += run_xsilu(512, 128, 64, 2);
        }
        g_g64 = false;
        printf(bad ? "FAILED %d\n" : "ALL OK\n", bad);
        return bad != 0;
    }
    if (getenv("SDOT_TEST_CMGQ_ONLY")) {   // one token, long inputs: the row that the threads of a CMG quantize together (16+ threads)
        for (int nth : {16, 48}) {
            if (nth > 16 && getenv("SDOT_TEST_QUICK")) continue;
            for (int rep = 0; rep < 2; rep++) {
                g_q8 = true;
                for (auto km : {std::pair<int, int>{2048, 512}, {2048, 260}, {4096, 64}, {5120, 1280}, {2304, 1024}, {8192, 256}}) bad += run(false, km.first, km.second, 0, 0, 1, nth);
                bad += run(false, 2048, 256, 8, 0, 1, nth); bad += run(false, 4096, 128, 8, 0, 1, nth);   // a matrix per group
                for (float lim : {0.0f, 10.0f}) { g_clamp = lim; bad += run_glu(false, 2048, 256, 0, 0, nth); bad += run_glu(false, 5120, 2304, 0, 0, nth); }
                g_clamp = 0; g_q8 = false;
                g_g64 = true; bad += run(false, 2048, 512, 0, 0, 1, nth); bad += run(false, 4160, 96, 0, 0, 1, nth); g_g64 = false;
                g_fp4 = true; g_bcast = true; g_clamp = 10; bad += run_glu(true, 2048, 256, 8, 6, nth); g_clamp = 0; g_bcast = false; g_fp4 = false;
            }
        }
        printf(bad ? "FAILED %d\n" : "ALL OK\n", bad); return bad != 0;
    }
    if (getenv("SDOT_TEST_WIDE")) {   // 4-bit matrices of a dense model for one token: wide, tiles that do not divide by the threads (GGML_SDOT_SKALL, GGML_RA)
        g_g64 = true;
        for (int nth : {16, 48}) for (int rep = 0; rep < 2; rep++) {
            for (auto km : {std::pair<int, int>{19968, 416}, {6656, 1024}, {4096, 832}, {6656, 256}, {6656, 1000}}) bad += run(false, km.first, km.second, 0, 0, 1, nth);
            bad += run_glu(false, 6656, 1248, 0, 0, nth);
        }
        g_g64 = false; printf(bad ? "FAILED %d\n" : "ALL OK\n", bad); return bad != 0;
    }
    if (getenv("SDOT_TEST_G256")) {   // prompts on 4-bit weights with one scale per 256 (GGML_SDOT_PK_G256=1), and weights without that
        g_g64 = true;
        for (int s = 1; s >= 0; s--) for (int nth : {1, 4, 12}) { g_same256 = s;
            for (int T : {8, 13, 24, 25, 64}) { bad += run(false, 512, 96, 0, 0, T, nth); bad += run(false, 1024, 100, 0, 0, T, nth); }
            bad += run(false, 6656, 48, 0, 0, 29, nth); }
        g_same256 = g_g64 = false; printf(bad ? "FAILED %d\n" : "ALL OK\n", bad); return bad != 0;
    }
    if (getenv("SDOT_TEST_GRP_ONLY")) {   // q8_0, one matrix per group (DeepSeek V4.x attn_output_a); SDOT_TEST_GRP_BF16=1: bf16 (its DSpark drafter)
        if (getenv("SDOT_TEST_GRP_BF16")) g_bf16 = true; else g_q8 = true;
        for (int nth : getenv("SDOT_TEST_QUICK") ? std::vector<int>{1, 4} : std::vector<int>{1, 4, 12, 48}) for (int T : {1, 2, 3, 5, 9, 40}) { bad += run(false, 256, 64, 4, 0, T, nth); bad += run(false, 512, 128, 8, 0, T, nth); if (nth > 4) bad += run(false, 4096, 1024, 8, 0, T, nth); }
        g_q8 = g_bf16 = false; printf(bad ? "FAILED %d\n" : "ALL OK\n", bad); return bad != 0;
    }
    if (getenv("SDOT_TEST_NL_ONLY")) {   // iq4_nl and q8_0 experts (Inkling 2 Mini)
        const char * tk = getenv("SDOT_TEST_NL_K"); if (tk) { g_nl = atoi(tk) == 0; g_nv = atoi(tk) == 2; g_q8 = !g_nl && !g_nv; for (int T : {1, 3, 9, 37}) for (int bc = 0; bc < 2; bc++) { g_bcast = bc; bad += run(true, 512, 256, 24, 8, T, 4); } g_nl = g_q8 = g_bcast = false; printf(bad ? "FAILED %d\n" : "ALL OK\n", bad); return bad != 0; }
        for (int k = 0; k < 2; k++) { g_nl = k == 0; g_q8 = k == 1;
            for (int nth : {1, 4, 12, 48}) { if (getenv("SDOT_TEST_QUICK") && nth > 4) continue;
                for (int bc = 0; bc < 2; bc++) { g_bcast = bc;
                    for (int T : {1, 2, 3, 5, 8}) { bad += run(true, 512, 256, 24, 8, T, nth); bad += run(true, 256, 128, 20, 10, T, nth); }
                    for (int T : {9, 37, 64}) { bad += run(true, 256, 64, 18, 2, T, nth); bad += run(true, 1152, 256, 20, 8, T, nth); } } } }
        g_nl = g_q8 = g_bcast = false; printf(bad ? "FAILED %d\n" : "ALL OK\n", bad); return bad != 0;
    }
    if (getenv("SDOT_TEST_FP4_ONLY")) {   // mxfp4 experts (table lookup, byte exponents): decode, few tokens, prefill
        g_q8 = true;   // few rows (24: NemoChonk decay / step matrices)
        if (!getenv("SDOT_TEST_GLU_ONLY"))
        for (int nth : {1, 4, 12, 48}) for (int T : {1, 2, 4, 9, 40}) { if (getenv("SDOT_TEST_QUICK") && nth > 4) continue; bad += run(false, 1024, 24, 0, 0, T, nth); bad += run(false, 1024, 72, 0, 0, T, nth); }
        g_q8 = false;
        g_fp4 = true;
        const bool quick = getenv("SDOT_TEST_QUICK") != nullptr;
        for (int nth : {1, 4, 12, 48}) {
            if (quick && nth > 4) continue;
            const bool glu_only = getenv("SDOT_TEST_GLU_ONLY") != nullptr;   // the fused gate + up step alone (4+ threads)
            if (glu_only && nth < 4) continue;
            for (int bc = 0; bc < 2 && !glu_only; bc++) {
                g_bcast = bc;
                for (int T : {1, 2, 3, 5, 8}) { bad += run(true, 512, 256, 16, 8, T, nth); bad += run(true, 256, 128, 12, 10, T, nth); }
                for (int T : {9, 37, 64}) { bad += run(true, 256, 64, 8, 2, T, nth); bad += run(true, 1024, 256, 16, 10, T, nth); }
            }
            for (float lim : {0.0f, 10.0f}) {
                g_clamp = lim;
                if (nth % 4 == 0 || nth == 1) for (int T : {4, 9, 37}) bad += run_glu_pp(256, 64, 16, 4, T, nth);
                for (int bc = 0; bc < 2; bc++) { g_bcast = bc; bad += run_glu(true, 1024, 256, 16, 8, nth); bad += run_glu(true, 512, 64, 8, 4, nth); }
            }
            g_clamp = 0; g_bcast = false;
        }
        g_fp4 = false;
        printf(bad ? "FAILED %d\n" : "ALL OK\n", bad);
        return bad != 0;
    }
    if (getenv("SDOT_TEST_G64_ONLY")) {   // q4_g64 tiles (pairs of 32-blocks, per-64 activation records) on every path
        g_g64 = true;
        const bool quick = getenv("SDOT_TEST_QUICK") != nullptr;   // qemu: 1 and 4 threads, stream-K at 4
        for (int nth : {1, 4, 12}) {
            if (quick && nth == 12) continue;
            for (int T : {1, 2, 3, 5, 8, 9, 19, 40, 131}) { bad += run(false, 512, 96, 0, 0, T, nth); bad += run(false, 256, 260, 0, 0, T, nth); }
            for (int T : {2, 5, 16}) { bad += run(false, 512, 100, 0, 0, T, nth); bad += run(false, 4096, 64, 0, 0, T, nth); }   // token split
            for (int T : {3, 5}) bad += run(false, 4096, 128, 0, 0, T, nth);   // shared records
            for (int bc = 0; bc < 2; bc++) {
                g_bcast = bc;
                for (int T : {1, 2, 3, 5, 8}) { bad += run(true, 512, 256, 16, 8, T, nth); bad += run(true, 256, 64, 8, 4, T, nth); }
                for (int T : {9, 37, 64}) bad += run(true, 256, 64, 8, 2, T, nth);
            }
            g_bcast = false;
        }
        for (int nth : {4, 12, 24})   // stream-K decode: segments start on even blocks
            if (!quick || nth == 4) for (auto km : {std::pair<int, int>{2048, 512}, {8192, 260}, {2048, 64}, {4096, 260}, {1024, 48 * 16}, {2048, 100}})
                bad += run(false, km.first, km.second, 0, 0, 1, nth);
        g_g64 = false;
        printf(bad ? "FAILED %d\n" : "ALL OK\n", bad);
        return bad != 0;
    }
    if (getenv("SDOT_TEST_GLU_ONLY")) {   // fused gate/up/SwiGLU nodes (run with GGML_FUSE_GLU=1 GGML_FUSE_DEBUG=1)
        for (int gg = 0; gg < 2; gg++) {   // q4_0, then q4_g64
          g_g64 = gg;
          for (int nth : {4, 8, 12, 24}) {
            for (auto km : {std::pair<int, int>{2048, 512}, {512, 2048}, {1024, 64}, {4096, 256}}) bad += run_glu(false, km.first, km.second, 0, 0, nth);
            for (int bc = 0; bc < 2; bc++) { g_bcast = bc; bad += run_glu(true, 1024, 256, 16, 8, nth); bad += run_glu(true, 512, 512, 16, 4, nth); bad += run_glu(true, 2048, 32, 8, 3, nth); }
            g_bcast = false;
          }
        }
        g_g64 = false;
        printf(bad ? "FAILED %d\n" : "ALL OK\n", bad);
        return bad != 0;
    }
    if (getenv("SDOT_TEST_MOE_ONLY")) {   // MoE decode / verification shapes only (GGML_SDOT_MOEPF check)
        for (int nth : {4, 12})
            for (int bc = 0; bc < 2; bc++) {
                g_bcast = bc;
                for (int T : {1, 2}) { bad += run(true, 1024, 256, 16, 8, T, nth); bad += run(true, 512, 512, 16, 4, T, nth); }
            }
        printf(bad ? "FAILED %d\n" : "ALL OK\n", bad);
        return bad != 0;
    }
    if (!sk_only)
    for (int nth : {1, 8}) {
        for (int T : {1, 3, 8, 19, 40}) bad += run(false, 512, 96, 0, 0, T, nth);
        for (int T : {1, 2, 3, 9}) bad += run(false, 512, 260, 0, 0, T, nth);
        for (int T : {1, 5, 37}) bad += run(true, 256, 64, 8, 2, T, nth);
    }
    if (sk_only) goto sk_section;
    // few-token paths (decode and speculative verification, barrier-free): dense T up to 8, MoE up to 8 tokens
    for (int nth : {1, 8, 48}) {
        for (int T : {2, 3, 4, 5, 6, 7, 8, 9}) { bad += run(false, 2048, 512, 0, 0, T, nth); bad += run(false, 512, 260, 0, 0, T, nth); }
        for (int T : {3, 5}) bad += run(false, 4096, 128, 0, 0, T, nth);   // T*nb > 512: shared path
        for (int bc = 0; bc < 2; bc++) {
            g_bcast = bc;
            for (int T : {1, 2, 3, 4, 5, 6, 8, 9}) { bad += run(true, 512, 256, 16, 8, T, nth); bad += run(true, 256, 64, 8, 4, T, nth); }
        }
        g_bcast = false;
    }
    for (int nth : {8, 24, 48})
        for (int M : {32, 48, 96, 512, 100, 260})
            for (int T : {19, 64, 131}) bad += run(false, 512, M, 0, 0, T, nth);
    g_bf16 = true;
    for (int nth : {1, 8, 48}) {
        for (int T : {1, 2, 3, 8, 19, 131}) { bad += run(false, 2048, 512, 0, 0, T, nth); bad += run(false, 2048, 128, 0, 0, T, nth); }
        for (int T : {1, 9, 40}) bad += run(false, 256, 260, 0, 0, T, nth);
    }
    g_bf16 = false; g_q6 = true;
    for (int nth : {1, 8, 48})
        for (int T : {1, 2, 9}) { bad += run(false, 2048, 512, 0, 0, T, nth); bad += run(false, 256, 260, 0, 0, T, nth); }
    g_q6 = false;
sk_section:
    // single-token (decode) shapes for stream-K (GGML_SPLITK=1): tile counts that do not divide by the 12 threads of a CMG, tiles
    // fewer than threads, ragged M, K up to 8192 (private records with nb = 256), bf16 / q6_K row streams (512 B per block)
    for (int nth : {4, 12, 24, 48}) {
        for (auto km : {std::pair<int, int>{2048, 512}, {8192, 260}, {2048, 64}, {4096, 2048}, {2048, 100}, {4096, 260}, {1024, 48 * 16}, {512, 2048}, {8192, 64}})
            bad += run(false, km.first, km.second, 0, 0, 1, nth);
        g_bf16 = true;
        for (auto km : {std::pair<int, int>{2048, 128}, {2048, 512}, {4096, 260}}) bad += run(false, km.first, km.second, 0, 0, 1, nth);
        g_bf16 = false; g_q6 = true;
        for (auto km : {std::pair<int, int>{2048, 512}, {4096, 260}}) bad += run(false, km.first, km.second, 0, 0, 1, nth);
        g_q6 = false;
    }
    printf(bad ? "FAILED %d\n" : "ALL OK\n", bad);
    return bad != 0;
}

// Stage 3 mixer half node (internal op ggml_internal_sdot_mixer: hc mix -> in_proj + beta/alpha -> conv + SiLU + q/k L2 -> gated
// delta rule -> gated RMS norm -> ssm_out -> hc combine) against a reference: the hc mix op and the matmuls as graph nodes (the same
// SDOT kernels and activation quantization), the rest in scalar double precision. Checks the new streams and both updated states,
// for several tokens in a row (the states carry over), at several thread counts. MIXER_BENCH=reps times the node.
// MIXER_SMALL=1: sizes for the emulator.
#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "../../ggml/src/ggml-cpu/sdot/sdot.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static uint64_t xs = 88172645463325252ull;
static inline float frand(float sd) {
    xs ^= xs << 13; xs ^= xs >> 7; xs ^= xs << 17;
    return sd * 3.4641f * ((float) (xs >> 40) / 16777216.0f - 0.5f);
}
static ggml_type env_type(const char * n) {   // weights of the node: q4_g64 (default) or 8: q8_0
    return getenv(n) && atoi(getenv(n)) == 8 ? GGML_TYPE_Q8_0 : GGML_TYPE_Q4_G64;
}
static std::vector<uint8_t> rand_q(ggml_type t, int64_t rows, int64_t ncol, float sd) {
    std::vector<float> f(ncol);
    const size_t rb = ggml_row_size(t, ncol);
    std::vector<uint8_t> v(rb * rows);
    for (int64_t r = 0; r < rows; r++) { for (auto & x : f) x = frand(sd); ggml_quantize_chunk(t, f.data(), v.data() + r * rb, 0, 1, ncol, nullptr); }
    return v;
}
static double rel_rms(const float * a, const float * b, size_t n) {
    double se = 0, sr = 0;
    for (size_t i = 0; i < n; i++) { const double d = (double) a[i] - b[i]; se += d * d; sr += (double) b[i] * b[i]; }
    return std::sqrt(se / (sr + 1e-30));
}

static int run(int64_t E, int64_t hc, int64_t n_lo, int64_t Hk, int64_t Hv, int64_t S, bool ba_q, std::vector<int> nths, int reps) {
    const int64_t n_qkv = (2 * Hk + Hv) * S, n_z = Hv * S, Kd = Hv * S, dc = 4;
    ggml_backend_buffer_type_t bs = ggml_backend_cpu_sdot_buffer_type();
    const ggml_type WT = env_type("MIXER_WT");
    ggml_init_params ipw = { 32 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * cw = ggml_init(ipw), * cf = ggml_init(ipw);
    ggml_tensor * wd = ggml_new_tensor_2d(cw, WT, hc * E, n_lo + hc), * wu = ggml_new_tensor_2d(cw, WT, n_lo, hc * E);
    ggml_tensor * wq = ggml_new_tensor_2d(cw, WT, E, n_qkv + n_z), * wo = ggml_new_tensor_2d(cw, WT, Kd, E);
    ggml_tensor * wba = ba_q ? ggml_new_tensor_2d(cw, WT, E, 2 * Hv) : ggml_new_tensor_2d(cf, GGML_TYPE_F32, E, 2 * Hv);
    ggml_tensor * wn = ggml_new_tensor_2d(cf, GGML_TYPE_F32, E, hc), * dt = ggml_new_tensor_1d(cf, GGML_TYPE_F32, Hv), * A = ggml_new_tensor_1d(cf, GGML_TYPE_F32, Hv);
    ggml_tensor * cwt = ggml_new_tensor_2d(cf, GGML_TYPE_F32, dc, n_qkv), * nw = ggml_new_tensor_1d(cf, GGML_TYPE_F32, S);
    ggml_backend_buffer_t bw = ggml_backend_alloc_ctx_tensors_from_buft(cw, bs), bf = ggml_backend_alloc_ctx_tensors_from_buft(cf, ggml_backend_cpu_buffer_type());
    auto setq = [&](ggml_tensor * t, float s) { auto q = rand_q(WT, ggml_nrows(t), t->ne[0], s); ggml_backend_tensor_set(t, q.data(), 0, q.size()); };
    auto setf = [&](ggml_tensor * t, float m, float sd) { std::vector<float> v(ggml_nelements(t)); for (auto & x : v) x = m + frand(sd); ggml_backend_tensor_set(t, v.data(), 0, v.size() * 4); return v; };
    setq(wd, 0.05f); setq(wu, 0.05f); setq(wq, 0.05f); setq(wo, 0.05f);
    if (ba_q) setq(wba, 0.05f); else setf(wba, 0.f, 0.05f);
    setf(wn, 1.f, 0.1f);
    const std::vector<float> dtv = setf(dt, 0.f, 0.5f), cwv = setf(cwt, 0.f, 0.3f), nwv = setf(nw, 1.f, 0.1f);
    std::vector<float> Av(Hv); for (auto & a : Av) a = -std::exp(frand(0.5f)); ggml_backend_tensor_set(A, Av.data(), 0, Hv * 4);
    std::vector<float> ba_host;   // F32 beta/alpha weights, for the reference (the quantized ones go through a graph matmul)
    const float eps = 1e-6f;
    const int ntok = 3;
    std::vector<std::vector<float>> xin(ntok, std::vector<float>(E * hc));
    for (auto & v : xin) for (auto & f : v) f = frand(1.0f);
    std::vector<float> cs0((dc - 1) * n_qkv), ss0(S * S * Hv);
    for (auto & f : cs0) f = frand(0.5f);
    for (auto & f : ss0) f = frand(0.05f);
    int bad = 0;
    for (int nth : nths) {
        ggml_backend_t be = ggml_backend_cpu_init(); ggml_backend_cpu_set_n_threads(be, nth);
        ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        ggml_init_params ip = { (size_t) 256 << 20, nullptr, false };
        ggml_context * c = ggml_init(ip);
        ggml_tensor * x = ggml_new_tensor_3d(c, GGML_TYPE_F32, E, hc, 1);
        ggml_tensor * cs = ggml_new_tensor_1d(c, GGML_TYPE_F32, (dc - 1) * n_qkv), * ss = ggml_new_tensor_1d(c, GGML_TYPE_F32, S * S * Hv);
        memcpy(cs->data, cs0.data(), cs0.size() * 4); memcpy(ss->data, ss0.data(), ss0.size() * 4);
        // reference part 1: hc mix, in_proj, beta/alpha as graph nodes
        ggml_tensor * a4[4] = { x, wn, wd, wu };
        ggml_tensor * hm = ggml_custom_4d(c, GGML_TYPE_F32, E + hc, 1, 1, 1, a4, 4, nullptr, GGML_N_TASKS_MAX, (void *) GGML_SDOT_HC_MIX_OP_ID);
        hm->op_params[GGML_INTERNAL_OP_PARAMS] = (int32_t) hc; hm->op_params[GGML_INTERNAL_OP_PARAMS + 1] = (int32_t) n_lo;
        memcpy(&hm->op_params[GGML_INTERNAL_OP_PARAMS + 2], &eps, 4);
        ggml_tensor * mixed = ggml_view_2d(c, hm, E, 1, hm->nb[1], 0);
        ggml_tensor * qkvz = ggml_mul_mat(c, wq, mixed), * ba = ggml_mul_mat(c, wba, mixed);
        ggml_cgraph * g1 = ggml_new_graph(c); ggml_build_forward_expand(g1, qkvz); ggml_build_forward_expand(g1, ba);
        // reference part 2: ssm_out of the gated norm output
        ggml_tensor * on = ggml_new_tensor_2d(c, GGML_TYPE_F32, Kd, 1);
        ggml_tensor * yo = ggml_mul_mat(c, wo, on);
        ggml_cgraph * g2 = ggml_new_graph(c); ggml_build_forward_expand(g2, yo);
        // the node
        ggml_tensor * a8[8] = { x, wd, wu, wq, wba, wo, cs, ss };
        ggml_tensor * mn = ggml_custom_4d(c, GGML_TYPE_F32, E, hc, 1, 1, a8, 8, nullptr, GGML_N_TASKS_MAX, (void *) GGML_SDOT_MIXER_OP_ID);
        mn->op_params[GGML_INTERNAL_OP_PARAMS] = (int32_t) Hk; mn->op_params[GGML_INTERNAL_OP_PARAMS + 1] = (int32_t) Hv;
        mn->op_params[GGML_INTERNAL_OP_PARAMS + 2] = (int32_t) S; memcpy(&mn->op_params[GGML_INTERNAL_OP_PARAMS + 3], &eps, 4);
        static ggml_sdot_mixer_extra ex; ex = { wn, dt, A, cwt, nw };
        const uintptr_t ep = (uintptr_t) &ex; memcpy(&mn->op_params[GGML_INTERNAL_OP_PARAMS + 4], &ep, sizeof(ep));
        if (!ggml_backend_dev_supports_op(cpu, hm)) { printf("hc mix reference not supported\nFAILED\n"); return 1; }
        if (!ggml_backend_dev_supports_op(cpu, mn)) { printf("mixer E=%lld: supports_op NO\nFAILED\n", (long long) E); return 1; }
        ggml_cgraph * go = ggml_new_graph(c); ggml_build_forward_expand(go, mn);
        // reference 2: the model's separate nodes (as build_layer_attn_linear builds them for one token), own copies of the states
        ggml_tensor * gcs = ggml_new_tensor_1d(c, GGML_TYPE_F32, (dc - 1) * n_qkv), * gss = ggml_new_tensor_1d(c, GGML_TYPE_F32, S * S * Hv);
        memcpy(gcs->data, cs0.data(), cs0.size() * 4); memcpy(gss->data, ss0.data(), ss0.size() * 4);
        ggml_tensor * gout = nullptr, * gnew = nullptr, * gconv_store = nullptr, * gconv_src = nullptr, * gconv_silu = nullptr, * gdn_o = nullptr;
        {
            auto internal = [&](const char * id, ggml_tensor ** args, int n, int64_t ne0, int64_t ne1) {
                return ggml_custom_4d(c, GGML_TYPE_F32, ne0, ne1, 1, 1, args, n, nullptr, GGML_N_TASKS_MAX, (void *) id); };
            ggml_tensor * gq = ggml_view_2d(c, qkvz, n_qkv, 1, qkvz->nb[1], 0);
            ggml_tensor * gz = ggml_view_2d(c, qkvz, n_z, 1, qkvz->nb[1], n_qkv * sizeof(float));
            ggml_tensor * ga3[3] = { ba, dt, A };
            ggml_tensor * gates = internal("ggml_internal_gdn_gates", ga3, 3, 2 * Hv, 1);
            ggml_tensor * beta = ggml_view_4d(c, gates, 1, Hv, 1, 1, 4, 4 * Hv, 4 * Hv, 0);
            ggml_tensor * gate = ggml_view_4d(c, gates, 1, Hv, 1, 1, 4, 4 * Hv, 4 * Hv, 4 * Hv);
            ggml_tensor * st = ggml_reshape_3d(c, gcs, dc - 1, n_qkv, 1);
            ggml_tensor * cin = ggml_concat(c, st, ggml_transpose(c, ggml_reshape_3d(c, gq, n_qkv, 1, 1)), 0);
            gconv_src = cin;
            gconv_store = ggml_cpy(c, ggml_view_2d(c, cin, dc - 1, n_qkv, cin->nb[1], cin->nb[0]), ggml_reshape_2d(c, gcs, dc - 1, n_qkv));
            ggml_tensor * conv = ggml_silu(c, ggml_ssm_conv(c, cin, cwt));
            gconv_silu = conv;
            ggml_tensor * a1[1] = { conv };
            ggml_tensor * qk = internal("ggml_internal_gdn_qk_l2", a1, 1, 2 * Hk * S, 1);
            qk->op_params[GGML_INTERNAL_OP_PARAMS] = (int32_t) Hk; qk->op_params[GGML_INTERNAL_OP_PARAMS + 1] = (int32_t) S;
            memcpy(&qk->op_params[GGML_INTERNAL_OP_PARAMS + 2], &eps, 4);
            ggml_tensor * q4 = ggml_view_4d(c, qk, S, Hk, 1, 1, 4 * S, 4 * S * Hk, 4 * 2 * S * Hk, 0);
            ggml_tensor * k4 = ggml_view_4d(c, qk, S, Hk, 1, 1, 4 * S, 4 * S * Hk, 4 * 2 * S * Hk, 4 * S * Hk);
            ggml_tensor * v4 = ggml_view_4d(c, conv, S, Hv, 1, 1, 4 * S, conv->nb[1], conv->nb[1], 4 * 2 * S * Hk);
            ggml_tensor * s4 = ggml_reshape_4d(c, gss, S, S, Hv, 1);
            ggml_tensor * r = ggml_gated_delta_net_ext(c, q4, k4, v4, gate, beta, s4, nullptr, nullptr, nullptr, nullptr, false);
            ggml_tensor * o = ggml_view_2d(c, r, S, Hv, 4 * S, 0);
            gdn_o = o;
            gnew = ggml_cpy(c, ggml_view_1d(c, r, S * S * Hv, 4 * S * Hv), gss);
            ggml_tensor * o2 = ggml_cont(c, o);
            ggml_tensor * z2 = ggml_view_2d(c, gz, S, Hv, 4 * S, 0);
            ggml_tensor * a3[3] = { o2, nw, z2 };
            ggml_tensor * ng = internal("ggml_internal_gdn_norm_gate", a3, 3, S, Hv);
            memcpy(&ng->op_params[GGML_INTERNAL_OP_PARAMS], &eps, 4);
            ggml_tensor * y = ggml_mul_mat(c, wo, ggml_reshape_2d(c, ng, Kd, 1));
            ggml_tensor * inj = ggml_view_2d(c, hm, hc, 1, hm->nb[1], E * sizeof(float));
            gout = ggml_dsv4_hc_post_x(c, y, x, inj, 2.0f, 1.0f / (float) hc, nullptr, nullptr);
        }
        ggml_cgraph * g3 = ggml_new_graph_custom(c, 4096, false);
        ggml_build_forward_expand(g3, gout); ggml_build_forward_expand(g3, gconv_store); ggml_build_forward_expand(g3, gnew);

        if (!ba_q) { ba_host.resize(E * 2 * Hv); memcpy(ba_host.data(), wba->data, ba_host.size() * 4); }
        std::vector<double> rcs(cs0.begin(), cs0.end()), rss(ss0.begin(), ss0.end());
        double worst = 0;
        for (int t = 0; t < ntok; t++) {
            memcpy(x->data, xin[t].data(), E * hc * 4);
            ggml_backend_graph_compute(be, g1);
            const float * hmv = (const float *) hm->data, * qz = (const float *) qkvz->data, * bav = (const float *) ba->data;
            // conv + silu + l2
            std::vector<double> cv(n_qkv);
            for (int64_t ch = 0; ch < n_qkv; ch++) {
                double acc = qz[ch] * (double) cwv[ch * dc + dc - 1];
                for (int64_t j = 0; j < dc - 1; j++) acc += rcs[ch * (dc - 1) + j] * cwv[ch * dc + j];
                for (int64_t j = 0; j + 1 < dc - 1; j++) rcs[ch * (dc - 1) + j] = rcs[ch * (dc - 1) + j + 1];
                rcs[ch * (dc - 1) + dc - 2] = qz[ch];
                cv[ch] = acc / (1.0 + std::exp(-acc));
            }
            for (int64_t u = 0; u < 2 * Hk; u++) {
                double s2 = 0; for (int64_t i = 0; i < S; i++) s2 += cv[u * S + i] * cv[u * S + i];
                const double sc = 1.0 / std::sqrt(s2 + eps);
                for (int64_t i = 0; i < S; i++) cv[u * S + i] *= sc;
            }
            // gated delta rule
            std::vector<double> o(Kd);
            for (int64_t h = 0; h < Hv; h++) {
                const int64_t kh = h % Hk;
                const double * q = &cv[kh * S], * k = &cv[(Hk + kh) * S], * v = &cv[2 * Hk * S + h * S];
                const double beta = 1.0 / (1.0 + std::exp(-(double) bav[h]));
                const double xa = (double) bav[Hv + h] + dtv[h];
                const double gq = std::exp(((xa > 20.0) ? xa : std::log1p(std::exp(xa))) * Av[h]);
                double kq = 0; for (int64_t i = 0; i < S; i++) kq += k[i] * q[i];
                for (int64_t j = 0; j < S; j++) {
                    double * row = &rss[h * S * S + j * S];
                    double kS = 0, qS = 0; for (int64_t i = 0; i < S; i++) { kS += row[i] * k[i]; qS += row[i] * q[i]; }
                    const double delta = (v[j] - gq * kS) * beta;
                    o[h * S + j] = (gq * qS + delta * kq) / std::sqrt((double) S);
                    for (int64_t i = 0; i < S; i++) row[i] = gq * row[i] + delta * k[i];
                }
            }
            // gated rms norm -> ssm_out input
            float * onv = (float *) on->data;
            for (int64_t h = 0; h < Hv; h++) {
                double s2 = 0; for (int64_t i = 0; i < S; i++) s2 += o[h * S + i] * o[h * S + i];
                const double sc = 1.0 / std::sqrt(s2 / S + eps);
                for (int64_t i = 0; i < S; i++) onv[h * S + i] = (float) (o[h * S + i] * sc * nwv[i] / (1.0 + std::exp(-(double) qz[n_qkv + h * S + i])));
            }
            ggml_backend_graph_compute(be, g2);
            std::vector<float> ref(E * hc);
            const float * yv = (const float *) yo->data;
            for (int64_t q = 0; q < hc; q++) {
                const double pv = 2.0 / (1.0 + std::exp(-(double) hmv[E + q] / (double) hc));
                for (int64_t i = 0; i < E; i++) ref[q * E + i] = (float) (xin[t][q * E + i] + yv[i] * pv);
            }
            // the node (x still holds token t's streams; cs, ss carry the node's own states)
            ggml_backend_graph_compute(be, go);
            ggml_backend_graph_compute(be, g3);
            {
                const double e3 = rel_rms((const float *) gout->data, (const float *) mn->data, E * hc);
                std::vector<float> dn(E * hc), dg(E * hc);
                for (int64_t i = 0; i < E * hc; i++) { dn[i] = ((const float *) mn->data)[i] - xin[t][i]; dg[i] = ((const float *) gout->data)[i] - xin[t][i]; }
                std::vector<float> cvf(cv.begin(), cv.end()), of(o.begin(), o.end());
                // conv + silu before the L2 of q/k: compare v channels only (the graph's conv output is pre-L2)
                const double ev = rel_rms((const float *) gconv_silu->data + 2 * Hk * S, cvf.data() + 2 * Hk * S, Hv * S);
                const double eo = rel_rms((const float *) gdn_o->data, of.data(), Kd);
                printf("  token %d vs separate graph nodes: streams %.2e, block output %.2e, conv state %.2e, recurrent state %.2e | v after conv %.2e, delta-rule out %.2e\n", t, e3,
                       rel_rms(dn.data(), dg.data(), dg.size()), rel_rms((const float *) cs->data, (const float *) gcs->data, cs0.size()),
                       rel_rms((const float *) ss->data, (const float *) gss->data, ss0.size()), ev, eo);
                worst = std::max(worst, rel_rms(dn.data(), dg.data(), dg.size()));
            }
            std::vector<float> rcsf(rcs.begin(), rcs.end()), rssf(rss.begin(), rss.end());
            const double e_out = rel_rms((const float *) mn->data, ref.data(), ref.size());
            const double e_cs = rel_rms((const float *) cs->data, rcsf.data(), rcsf.size()), e_ss = rel_rms((const float *) ss->data, rssf.data(), rssf.size());
            // delta of the streams (the block output), which the residual would otherwise hide
            std::vector<float> d_node(E * hc), d_ref(E * hc);
            for (int64_t i = 0; i < E * hc; i++) { d_node[i] = ((const float *) mn->data)[i] - xin[t][i]; d_ref[i] = ref[i] - xin[t][i]; }
            const double e_blk = rel_rms(d_node.data(), d_ref.data(), d_ref.size());
            printf("  token %d: rel_rms streams %.2e, block output %.2e, conv state %.2e, recurrent state %.2e\n", t, e_out, e_blk, e_cs, e_ss);
            worst = std::max(worst, std::max(std::max(e_blk, e_cs), e_ss));
        }
        const bool ok = worst < 2e-4;
        printf("mixer E=%lld hc=%lld n_lo=%lld Hk=%lld Hv=%lld S=%lld beta/alpha %s nth=%d: worst %.2e %s\n", (long long) E, (long long) hc, (long long) n_lo,
               (long long) Hk, (long long) Hv, (long long) S, ba_q ? "q4_g64" : "F32", nth, worst, ok ? "OK" : "FAIL");
        fflush(stdout);
        bad += !ok;
        // NS sequences with one token each in one node, against the one-token node run on each sequence: 2 steps, streams and both states
        // must be identical bit for bit
        for (int NS : { 2, 3, 4, 6 }) {
            ggml_tensor * xm = ggml_new_tensor_3d(c, GGML_TYPE_F32, E, hc, NS);
            ggml_tensor * csm = ggml_new_tensor_2d(c, GGML_TYPE_F32, (dc - 1) * n_qkv, NS), * ssm = ggml_new_tensor_2d(c, GGML_TYPE_F32, S * S * Hv, NS);
            for (int64_t i = 0; i < ggml_nelements(csm); i++) ((float *) csm->data)[i] = frand(0.5f);
            for (int64_t i = 0; i < ggml_nelements(ssm); i++) ((float *) ssm->data)[i] = frand(0.05f);
            std::vector<float> c1((const float *) csm->data, (const float *) csm->data + ggml_nelements(csm)), s1((const float *) ssm->data, (const float *) ssm->data + ggml_nelements(ssm));
            ggml_tensor * am[8] = { xm, wd, wu, wq, wba, wo, csm, ssm };
            ggml_tensor * nm = ggml_custom_4d(c, GGML_TYPE_F32, E, hc, NS, 1, am, 8, nullptr, GGML_N_TASKS_MAX, (void *) GGML_SDOT_MIXER_OP_ID);
            for (int k = GGML_INTERNAL_OP_PARAMS; k < GGML_INTERNAL_OP_PARAMS + 6; k++) nm->op_params[k] = mn->op_params[k];
            if (!ggml_backend_dev_supports_op(cpu, nm)) { printf("mixer NS=%d: supports_op NO  FAIL\n", NS); bad++; continue; }
            ggml_cgraph * gm = ggml_new_graph(c); ggml_build_forward_expand(gm, nm);
            bool same = true;
            for (int step = 0; step < 2; step++) {
                for (int64_t i = 0; i < ggml_nelements(xm); i++) ((float *) xm->data)[i] = frand(1.0f);
                ggml_backend_graph_compute(be, gm);
                for (int q = 0; q < NS; q++) {
                    memcpy(x->data, (const char *) xm->data + q * xm->nb[2], E * hc * 4);
                    memcpy(cs->data, c1.data() + q * cs0.size(), cs0.size() * 4); memcpy(ss->data, s1.data() + q * ss0.size(), ss0.size() * 4);
                    ggml_backend_graph_compute(be, go);
                    same = same && !memcmp(mn->data, (const char *) nm->data + q * nm->nb[2], E * hc * 4) && !memcmp(cs->data, (const char *) csm->data + q * csm->nb[1], cs0.size() * 4) &&
                           !memcmp(ss->data, (const char *) ssm->data + q * ssm->nb[1], ss0.size() * 4);
                    memcpy(c1.data() + q * cs0.size(), cs->data, cs0.size() * 4); memcpy(s1.data() + q * ss0.size(), ss->data, ss0.size() * 4);
                }
            }
            printf("mixer NS=%d sequences in one node, nth=%d: %s\n", NS, nth, same ? "identical to one at a time OK" : "FAIL (differs)");
            fflush(stdout);
            bad += !same;
            if (reps > 0 && nth == nths.back()) {
                for (int i = 0; i < 10; i++) ggml_backend_graph_compute(be, gm);
                const int64_t t0 = ggml_time_us();
                for (int i = 0; i < reps; i++) ggml_backend_graph_compute(be, gm);
                printf("MIXER_BENCH NS=%d nth=%d: %.1f us per call\n", NS, nth, (double) (ggml_time_us() - t0) / reps); fflush(stdout);
            }
        }
        if (reps > 0 && nth == nths.back()) {
            for (int i = 0; i < 20; i++) ggml_backend_graph_compute(be, go);
            ggml_sdot_engine_prof(nth, 1);
            const int64_t t0 = ggml_time_us();
            for (int i = 0; i < reps; i++) ggml_backend_graph_compute(be, go);
            printf("MIXER_BENCH nth=%d: %.1f us per call (one graph launch; weights hot in L2 where they fit)\n", nth, (double) (ggml_time_us() - t0) / reps);
            fflush(stdout);
            ggml_sdot_engine_prof(nth, 0); fflush(stdout);
        }
        ggml_free(c); ggml_backend_free(be);
    }
    ggml_backend_buffer_free(bw); ggml_backend_buffer_free(bf); ggml_free(cw); ggml_free(cf);
    return bad;
}

// MIXER_RP=1: the replay node (ggml_internal_sdot_mixer_rp, 1..4 tokens, rollback by replay) against the one-token node run token
// by token: a verify-like sequence of ubatches, each first accepting some of the previous ubatch's tokens (rep_n), outputs of every
// token, the committed recurrent state and the conv window compared after every ubatch
static int run_rp(int64_t E, int64_t hc, int64_t n_lo, int64_t Hk, int64_t Hv, int64_t S, bool ba_q, std::vector<int> nths) {
    const int64_t n_qkv = (2 * Hk + Hv) * S, n_z = Hv * S, Kd = Hv * S, dc = 4, ncv = dc - 1, n_pend = 8, head = 1;
    ggml_backend_buffer_type_t bs = ggml_backend_cpu_sdot_buffer_type();
    const ggml_type WT = env_type("MIXER_WT");
    ggml_init_params ipw = { 32 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * cw = ggml_init(ipw), * cf = ggml_init(ipw);
    ggml_tensor * wd = ggml_new_tensor_2d(cw, WT, hc * E, n_lo + hc), * wu = ggml_new_tensor_2d(cw, WT, n_lo, hc * E);
    ggml_tensor * wq = ggml_new_tensor_2d(cw, WT, E, n_qkv + n_z), * wo = ggml_new_tensor_2d(cw, WT, Kd, E);
    ggml_tensor * wba = ba_q ? ggml_new_tensor_2d(cw, WT, E, 2 * Hv) : ggml_new_tensor_2d(cf, GGML_TYPE_F32, E, 2 * Hv);
    ggml_tensor * wn = ggml_new_tensor_2d(cf, GGML_TYPE_F32, E, hc), * dt = ggml_new_tensor_1d(cf, GGML_TYPE_F32, Hv), * A = ggml_new_tensor_1d(cf, GGML_TYPE_F32, Hv);
    ggml_tensor * cwt = ggml_new_tensor_2d(cf, GGML_TYPE_F32, dc, n_qkv), * nw = ggml_new_tensor_1d(cf, GGML_TYPE_F32, S);
    ggml_backend_buffer_t bw = ggml_backend_alloc_ctx_tensors_from_buft(cw, bs), bf = ggml_backend_alloc_ctx_tensors_from_buft(cf, ggml_backend_cpu_buffer_type());
    auto setq = [&](ggml_tensor * t, float sc) { auto q = rand_q(WT, ggml_nrows(t), t->ne[0], sc); ggml_backend_tensor_set(t, q.data(), 0, q.size()); };
    auto setf = [&](ggml_tensor * t, float m, float sd) { std::vector<float> v(ggml_nelements(t)); for (auto & x : v) x = m + frand(sd); ggml_backend_tensor_set(t, v.data(), 0, v.size() * 4); };
    setq(wd, 0.05f); setq(wu, 0.05f); setq(wq, 0.05f); setq(wo, 0.05f);
    if (ba_q) setq(wba, 0.05f); else setf(wba, 0.f, 0.05f);
    setf(wn, 1.f, 0.1f); setf(dt, 0.f, 0.5f); setf(cwt, 0.f, 0.3f); setf(nw, 1.f, 0.1f);
    std::vector<float> Av(Hv); for (auto & a : Av) a = -std::exp(frand(0.5f)); ggml_backend_tensor_set(A, Av.data(), 0, Hv * 4);
    const float eps = 1e-6f;
    std::vector<float> cs0(ncv * n_qkv), ss0(S * S * Hv);
    for (auto & f : cs0) f = frand(0.5f);
    for (auto & f : ss0) f = frand(0.05f);
    // ubatches: {tokens, tokens of the previous ubatch accepted}
    const std::vector<std::pair<int, int>> steps = { {1, 0}, {3, 0}, {3, 2}, {2, 3}, {4, 0}, {1, 4}, {2, 0}, {1, 1}, {4, 0}, {4, 4}, {3, 1}, {8, 2}, {8, 8}, {5, 3}, {7, 5}, {6, 1}, {1, 6} };
    std::vector<std::vector<std::vector<float>>> xs_(steps.size());
    for (size_t i = 0; i < steps.size(); i++) { xs_[i].resize(steps[i].first, std::vector<float>(E * hc)); for (auto & v : xs_[i]) for (auto & f : v) f = frand(1.0f); }
    int bad = 0;
    for (int nth : nths) {
        ggml_backend_t be = ggml_backend_cpu_init(); ggml_backend_cpu_set_n_threads(be, nth);
        ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        ggml_init_params ip = { (size_t) 256 << 20, nullptr, false };
        ggml_context * c = ggml_init(ip);
        // reference: the one-token node on its own (window-layout) states
        ggml_tensor * x1 = ggml_new_tensor_3d(c, GGML_TYPE_F32, E, hc, 1);
        ggml_tensor * rcs = ggml_new_tensor_1d(c, GGML_TYPE_F32, ncv * n_qkv), * rss = ggml_new_tensor_1d(c, GGML_TYPE_F32, S * S * Hv);
        ggml_tensor * a8[8] = { x1, wd, wu, wq, wba, wo, rcs, rss };
        ggml_tensor * mn = ggml_custom_4d(c, GGML_TYPE_F32, E, hc, 1, 1, a8, 8, nullptr, GGML_N_TASKS_MAX, (void *) GGML_SDOT_MIXER_OP_ID);
        mn->op_params[GGML_INTERNAL_OP_PARAMS] = (int32_t) Hk; mn->op_params[GGML_INTERNAL_OP_PARAMS + 1] = (int32_t) Hv;
        mn->op_params[GGML_INTERNAL_OP_PARAMS + 2] = (int32_t) S; memcpy(&mn->op_params[GGML_INTERNAL_OP_PARAMS + 3], &eps, 4);
        static ggml_sdot_mixer_extra ex1; ex1 = { wn, dt, A, cwt, nw };
        const uintptr_t ep1 = (uintptr_t) &ex1; memcpy(&mn->op_params[GGML_INTERNAL_OP_PARAMS + 4], &ep1, sizeof(ep1));
        ggml_cgraph * g1 = ggml_new_graph(c); ggml_build_forward_expand(g1, mn);
        // the replay node's cell: history [window | pending], state, pending k (src) and the pending v / gate+beta caches (2 cells)
        ggml_tensor * hist = ggml_new_tensor_1d(c, GGML_TYPE_F32, n_qkv * (ncv + n_pend)), * ss = ggml_new_tensor_1d(c, GGML_TYPE_F32, S * S * Hv);
        ggml_tensor * repn = ggml_new_tensor_1d(c, GGML_TYPE_I32, 1), * pk = ggml_new_tensor_2d(c, GGML_TYPE_F32, S * Hk * n_pend, 2);
        ggml_tensor * spv = ggml_new_tensor_2d(c, GGML_TYPE_F32, S * Hv * n_pend, 2), * spgb = ggml_new_tensor_2d(c, GGML_TYPE_F32, Hv * 2 * n_pend, 2);
        memset(hist->data, 0, ggml_nbytes(hist)); memset(pk->data, 0, ggml_nbytes(pk)); memset(spv->data, 0, ggml_nbytes(spv)); memset(spgb->data, 0, ggml_nbytes(spgb));
        for (int64_t j = 0; j < ncv; j++) for (int64_t ch = 0; ch < n_qkv; ch++) ((float *) hist->data)[j * n_qkv + ch] = cs0[ch * ncv + j];
        memcpy(ss->data, ss0.data(), ss0.size() * 4);
        static ggml_sdot_mixer_rp_extra exr; exr = { wn, dt, A, cwt, nw, pk, spv, spgb, 0 };
        ggml_tensor * xT[9] = {}, * nodes[9] = {}; ggml_cgraph * gT[9] = {};
        for (int T = 1; T <= 8; T++) {
            xT[T] = ggml_new_tensor_3d(c, GGML_TYPE_F32, E, hc, T);
            ggml_tensor * a9[9] = { xT[T], wd, wu, wq, wba, wo, hist, ss, repn };
            ggml_tensor * n = ggml_custom_4d(c, GGML_TYPE_F32, E, hc, T, 1, a9, 9, nullptr, GGML_N_TASKS_MAX, (void *) GGML_SDOT_MIXER_RP_OP_ID);
            memcpy(n->op_params + GGML_INTERNAL_OP_PARAMS, mn->op_params + GGML_INTERNAL_OP_PARAMS, 4 * sizeof(int32_t));
            const uintptr_t ep = (uintptr_t) &exr; memcpy(&n->op_params[GGML_INTERNAL_OP_PARAMS + 4], &ep, sizeof(ep));
            n->op_params[GGML_INTERNAL_OP_PARAMS + 6] = (int32_t) n_pend; n->op_params[GGML_INTERNAL_OP_PARAMS + 7] = (int32_t) head;
            if (!ggml_backend_dev_supports_op(cpu, n)) { printf("mixer_rp T=%d: supports_op NO\nFAILED\n", T); return 1; }
            nodes[T] = n; gT[T] = ggml_new_graph(c); ggml_build_forward_expand(gT[T], n);
        }
        // reference states: committed (window layout) and the last kept ubatch's tokens
        std::vector<float> ccs = cs0, css = ss0; std::vector<std::vector<float>> pend; bool kept = false;
        auto ref_run = [&](const std::vector<float> & xv) { memcpy(x1->data, xv.data(), E * hc * 4); ggml_backend_graph_compute(be, g1); };
        double worst = 0;
        for (size_t si = 0; si < steps.size(); si++) {
            const int T = steps[si].first, acc = kept ? steps[si].second : 0;
            // reference: accept acc of the pending tokens into the committed state
            memcpy(rcs->data, ccs.data(), ccs.size() * 4); memcpy(rss->data, css.data(), css.size() * 4);
            for (int t = 0; t < acc; t++) ref_run(pend[t]);
            memcpy(ccs.data(), rcs->data, ccs.size() * 4); memcpy(css.data(), rss->data, css.size() * 4);
            std::vector<std::vector<float>> rout(T, std::vector<float>(E * hc));
            for (int t = 0; t < T; t++) { ref_run(xs_[si][t]); memcpy(rout[t].data(), mn->data, E * hc * 4); }
            const bool keep = T >= 2 && T <= n_pend;
            if (!keep) { memcpy(ccs.data(), rcs->data, ccs.size() * 4); memcpy(css.data(), rss->data, css.size() * 4); }
            // the replay node
            ((int32_t *) repn->data)[0] = acc;
            for (int t = 0; t < T; t++) memcpy((float *) xT[T]->data + t * E * hc, xs_[si][t].data(), E * hc * 4);
            ggml_backend_graph_compute(be, gT[T]);
            double eo = 0;
            for (int t = 0; t < T; t++) {
                std::vector<float> dn(E * hc), dr(E * hc);
                for (int64_t i = 0; i < E * hc; i++) { dn[i] = ((const float *) nodes[T]->data)[t * E * hc + i] - xs_[si][t][i]; dr[i] = rout[t][i] - xs_[si][t][i]; }
                eo = std::max(eo, rel_rms(dn.data(), dr.data(), dr.size()));
            }
            std::vector<float> win(ncv * n_qkv);
            for (int64_t j = 0; j < ncv; j++) for (int64_t ch = 0; ch < n_qkv; ch++) win[ch * ncv + j] = ((const float *) hist->data)[j * n_qkv + ch];
            const double ew = rel_rms(win.data(), ccs.data(), ccs.size()), es = rel_rms((const float *) ss->data, css.data(), css.size());
            printf("  ubatch %zu: %d tokens, %d accepted (%s): block outputs %.2e, conv window %.2e, committed state %.2e\n", si, T, acc, keep ? "kept" : "committed", eo, ew, es);
            worst = std::max(worst, std::max(eo, std::max(ew, es)));
            kept = keep; pend = xs_[si];
        }
        // several users at once (NQ sequences of L tokens, different numbers of tokens to replay) against one after the other
        const std::vector<std::pair<int, int>> mq = { {2, 1}, {3, 1}, {4, 2}, {8, 1}, {2, 4}, {6, 3}, {12, 1} };
        for (const auto & ql : mq) { const int NQ = ql.first, L = ql.second; const int64_t row = n_qkv * (ncv + n_pend), sr = S * S * Hv; ggml_init_params iq = { (size_t) 512 << 20, nullptr, false }; ggml_context * d = ggml_init(iq);
            auto mk = [&](int nq, int hd, ggml_sdot_mixer_rp_extra * ee, ggml_tensor ** o) {   // o: x, hist, state, rep_n, pk, pv, pg, node
                o[0] = ggml_new_tensor_3d(d, GGML_TYPE_F32, E, hc, nq * L); o[1] = ggml_new_tensor_2d(d, GGML_TYPE_F32, row, nq); o[2] = ggml_new_tensor_2d(d, GGML_TYPE_F32, sr, nq); o[3] = ggml_new_tensor_1d(d, GGML_TYPE_I32, nq);
                o[4] = ggml_new_tensor_2d(d, GGML_TYPE_F32, S * Hk * n_pend, hd + nq); o[5] = ggml_new_tensor_2d(d, GGML_TYPE_F32, S * Hv * n_pend, hd + nq); o[6] = ggml_new_tensor_2d(d, GGML_TYPE_F32, Hv * 2 * n_pend, hd + nq); *ee = { wn, dt, A, cwt, nw, o[4], o[5], o[6], 0 };
                ggml_tensor * a9[9] = { o[0], wd, wu, wq, wba, wo, o[1], o[2], o[3] }; ggml_tensor * n = o[7] = ggml_custom_4d(d, GGML_TYPE_F32, E, hc, nq * L, 1, a9, 9, nullptr, GGML_N_TASKS_MAX, (void *) GGML_SDOT_MIXER_RP_OP_ID);
                memcpy(n->op_params + GGML_INTERNAL_OP_PARAMS, mn->op_params + GGML_INTERNAL_OP_PARAMS, 4 * sizeof(int32_t)); const uintptr_t ep = (uintptr_t) ee; memcpy(&n->op_params[GGML_INTERNAL_OP_PARAMS + 4], &ep, sizeof(ep));
                n->op_params[GGML_INTERNAL_OP_PARAMS + 6] = (int32_t) n_pend; n->op_params[GGML_INTERNAL_OP_PARAMS + 7] = hd; return ggml_backend_dev_supports_op(cpu, n); };
            static ggml_sdot_mixer_rp_extra eq, e1; ggml_tensor * q[8], * u[8]; if (!mk(NQ, 1, &eq, q) || !mk(1, 0, &e1, u)) { printf("mixer_rp %d sequences of %d: supports_op NO\nFAILED\n", NQ, L); return 1; }
            for (int k = 0; k < 7; k++) if (k != 3) for (int64_t i = 0; i < ggml_nelements(q[k]); i++) ((float *) q[k]->data)[i] = k == 2 ? frand(0.05f) : k == 6 ? -std::fabs(frand(0.3f)) : frand(0.2f); for (int i = 0; i < NQ; i++) ((int32_t *) q[3]->data)[i] = (i * 3 + 1) % (n_pend + 1);
            std::vector<std::vector<float>> want(7); auto part = [&](int k, int i) { return (float *) q[k]->data + (size_t) (k >= 4 ? i + 1 : i) * (ggml_nelements(q[k]) / (k >= 4 ? NQ + 1 : NQ)); }; ggml_cgraph * gq_ = ggml_new_graph(d), * gu = ggml_new_graph(d); ggml_build_forward_expand(gq_, q[7]); ggml_build_forward_expand(gu, u[7]);
            for (int i = 0; i < NQ; i++) { for (int k = 0; k < 7; k++) if (k != 3) memcpy(u[k]->data, part(k, i), ggml_nbytes(u[k])); ((int32_t *) u[3]->data)[0] = ((int32_t *) q[3]->data)[i]; ggml_backend_graph_compute(be, gu);
                for (int k : { 1, 2, 4, 5, 6 }) want[k].insert(want[k].end(), (float *) u[k]->data, (float *) u[k]->data + ggml_nelements(u[k])); want[0].insert(want[0].end(), (float *) u[7]->data, (float *) u[7]->data + ggml_nelements(u[7])); }
            ggml_backend_graph_compute(be, gq_); double e = rel_rms((float *) q[7]->data, want[0].data(), want[0].size()); for (int k : { 1, 2, 4, 5, 6 }) e = std::max(e, rel_rms(part(k, 0), want[k].data(), want[k].size()));
            printf("  %d sequences of %d tokens at once against one by one: %.2e %s\n", NQ, L, e, e < 2e-3 ? "OK" : "FAIL"); bad += !(e < 2e-3);   // (0 with GGML_HC_NT_SHARE=0; else the sums of squares are added in another order, and now and then an 8-bit value rounds the other way) ggml_free(d); }
        const bool ok = worst < 2e-4;
        printf("mixer_rp E=%lld hc=%lld Hk=%lld Hv=%lld beta/alpha %s nth=%d: worst %.2e %s\n", (long long) E, (long long) hc, (long long) Hk, (long long) Hv,
               ba_q ? "q4_g64" : "F32", nth, worst, ok ? "OK" : "FAIL");
        fflush(stdout);
        bad += !ok;
        ggml_free(c); ggml_backend_free(be);
    }
    ggml_backend_buffer_free(bw); ggml_backend_buffer_free(bf); ggml_free(cw); ggml_free(cf);
    return bad;
}

int main() {
    ggml_time_init();
    const int reps = getenv("MIXER_BENCH") ? atoi(getenv("MIXER_BENCH")) : 0;
    int bad = 0;
    if (getenv("MIXER_RP")) {
        if (getenv("MIXER_RP_SHAPE")) {   // E,Hk,Hv,nth
            int e, hk, hv, nt; if (sscanf(getenv("MIXER_RP_SHAPE"), "%d,%d,%d,%d", &e, &hk, &hv, &nt) == 4) bad += run_rp(e, 4, 256, hk, hv, 128, true, {nt});
        } else if (getenv("MIXER_SMALL")) { bad += run_rp(256, 4, 64, 2, 4, 128, false, {1, 8}); bad += run_rp(256, 4, 64, 2, 8, 128, true, {6}); }
        else { bad += run_rp(2048, 4, 256, 16, 32, 128, true, {1, 12, 48}); }
        printf(bad ? "FAILED %d\n" : "ALL OK\n", bad);
        return bad != 0;
    }
    if (getenv("MIXER_SMALL")) {
        bad += run(256, 4, 64, 2, 4, 128, false, {1, 4, 8}, 0);
        bad += run(512, 2, 128, 1, 2, 128, false, {8}, 0);
        bad += run(256, 4, 64, 2, 8, 128, true, {6}, 0);
    } else {   // the model's shapes
        bad += run(2048, 4, 256, 16, 32, 128, true, {1, 12, 48}, reps);
        bad += run(2048, 4, 256, 16, 32, 128, false, {48}, 0);
    }
    printf(bad ? "FAILED %d\n" : "ALL OK\n", bad);
    return bad != 0;
}

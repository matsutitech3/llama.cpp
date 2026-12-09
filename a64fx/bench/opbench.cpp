// opbench: achieved bandwidth / throughput of every matmul weight shape in a GGUF, on the
// ggml-cpu backend, at decode (n=1) and prefill (n=512) batch sizes. No model is loaded:
// the GGUF is read for metadata only and synthetic tensors of the same type and shape are
// benchmarked, so it runs on one node even when the whole model does not fit.
//
//   opbench -m model.gguf [-t 48] [-n 1,512] [--repack 0|1] [--touch main|threads]
//           [--reps 20] [--filter substr] [--inventory]
//
// Method (handoff sec. 3): each shape is judged by achieved GB/s (decode) against the
// measured streaming ceiling from bw, and by achieved TOPS (prefill) against peak.
// Cold-cache: each graph holds K distinct copies of the weight (>= 256 MiB in total) so
// no copy is reused from L2 before the stream evicts it, as in a real token.
// Placement: --touch threads first-touches each copy in 1/nthreads slices by the OpenMP
// thread that later computes those rows (ggml splits decode rows statically by thread).

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"

#include <omp.h>
#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <tuple>
#include <vector>

struct shape_group {
    ggml_type   type;
    int64_t     ne0, ne1, ne2;
    bool        moe;
    int         count = 0;          // tensors with this shape (= calls per token)
    std::string example;
};

static std::vector<int> parse_list(const char * s) {
    std::vector<int> v;
    for (const char * p = s; *p;) { v.push_back(atoi(p)); const char * c = strchr(p, ','); if (!c) break; p = c + 1; }
    return v;
}

static bool is_matmul_weight(const ggml_tensor * t) {
    const std::string n = t->name;
    if (n.size() < 7 || n.compare(n.size() - 7, 7, ".weight") != 0) return false;
    if (n == "token_embd.weight" || n == "per_layer_token_embd.weight") return false; // gathers, not matmuls
    if (ggml_n_dims(t) < 2) return false;
    if (t->ne[0] < 256 || t->ne[0] % 32 != 0 || t->ne[1] < 8) return false;            // conv kernels, norms
    return true;
}

static uint32_t gguf_u32(const gguf_context * g, const std::string & key, uint32_t def) {
    const int64_t k = gguf_find_key(g, key.c_str());
    if (k < 0) return def;
    switch (gguf_get_kv_type(g, k)) {
        case GGUF_TYPE_UINT32: return gguf_get_val_u32(g, k);
        case GGUF_TYPE_INT32:  return (uint32_t) gguf_get_val_i32(g, k);
        case GGUF_TYPE_UINT64: return (uint32_t) gguf_get_val_u64(g, k);
        default: return def;
    }
}

// fill a host image of a quantized tensor: quantize a seed block of rows, then tile it
static std::vector<uint8_t> make_image(ggml_type type, int64_t ne0, int64_t nrows, std::mt19937 & rng) {
    const size_t row_bytes = ggml_row_size(type, ne0);
    const int64_t seed_rows = std::min<int64_t>(nrows, 64);
    std::vector<float> f(seed_rows * ne0);
    std::normal_distribution<float> nd(0.f, 0.02f);
    for (auto & x : f) x = nd(rng);
    std::vector<uint8_t> seed(seed_rows * row_bytes);
    if (type == GGML_TYPE_F32) memcpy(seed.data(), f.data(), seed.size());
    else ggml_quantize_chunk(type, f.data(), seed.data(), 0, seed_rows, ne0, nullptr);
    std::vector<uint8_t> img(nrows * row_bytes);
    for (int64_t r = 0; r < nrows; r += seed_rows) {
        const int64_t m = std::min(seed_rows, nrows - r);
        memcpy(img.data() + r * row_bytes, seed.data(), m * row_bytes);
    }
    return img;
}

static void first_touch_threads(void * base, size_t size, int nthr) {
    const size_t page = 4096;
#pragma omp parallel num_threads(nthr)
    {
        const int t = omp_get_thread_num();
        const size_t lo = size * t / nthr, hi = size * (t + 1) / nthr;
        volatile uint8_t * p = (volatile uint8_t *) base;
        for (size_t i = lo; i < hi; i += page) p[i] = 0;
    }
}

int main(int argc, char ** argv) {
    const char * model = nullptr;
    std::vector<int> threads = { omp_get_max_threads() };
    std::vector<int> ntoks   = { 1, 512 };
    int repack = 1, reps = 20;
    std::string touch = "threads", filter;
    bool inventory_only = false, as_q4_0 = false;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() { if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", a.c_str()); exit(1); } return argv[++i]; };
        if (a == "-m") model = next();
        else if (a == "-t") threads = parse_list(next());
        else if (a == "-n") ntoks = parse_list(next());
        else if (a == "--repack") repack = atoi(next());
        else if (a == "--touch") touch = next();
        else if (a == "--reps") reps = atoi(next());
        else if (a == "--filter") filter = next();
        else if (a == "--inventory") inventory_only = true;
        else if (a == "--as-q4_0") as_q4_0 = true;   // header-only GGUF of another quant: treat iq4_xs/q4_K/q5_K/q8_0 weights as q4_0 (q6_K lm_head kept)
        else { fprintf(stderr, "unknown arg %s\n", a.c_str()); return 1; }
    }
    if (!model) { fprintf(stderr, "usage: opbench -m model.gguf [...]\n"); return 1; }

    // ---- metadata only
    ggml_context * meta = nullptr;
    gguf_init_params gp = { /*no_alloc*/ true, &meta };
    gguf_context * g = gguf_init_from_file(model, gp);
    if (!g) { fprintf(stderr, "cannot read %s\n", model); return 1; }
    const std::string arch = gguf_get_val_str(g, gguf_find_key(g, "general.architecture"));
    const uint32_t n_used = gguf_u32(g, arch + ".expert_used_count", 8);

    std::map<std::tuple<int, int64_t, int64_t, int64_t>, shape_group> groups;
    size_t bytes_total = 0, bytes_mm = 0, bytes_exp = 0, bytes_tab = 0, bytes_emb = 0;
    for (ggml_tensor * t = ggml_get_first_tensor(meta); t; t = ggml_get_next_tensor(meta, t)) {
        const size_t nb = ggml_nbytes(t);
        bytes_total += nb;
        const std::string n = t->name;
        if (n == "per_layer_token_embd.weight") {
            bytes_tab += nb;
            const int64_t id = gguf_find_tensor(g, t->name);
            printf("# PLE table %s type=%s ne=[%" PRId64 ",%" PRId64 "] bytes=%zu file_offset=%zu row_bytes=%zu\n",
                   t->name, ggml_type_name(t->type), t->ne[0], t->ne[1], nb,
                   gguf_get_data_offset(g) + gguf_get_tensor_offset(g, id), ggml_row_size(t->type, t->ne[0]));
            continue;
        }
        if (n == "token_embd.weight") { bytes_emb += nb; continue; }
        if (!is_matmul_weight(t)) continue;
        const bool moe = t->ne[2] > 1;
        bytes_mm += nb; if (moe) bytes_exp += nb;
        ggml_type ty_eff = t->type;
        if (as_q4_0 && (ty_eff == GGML_TYPE_IQ4_XS || ty_eff == GGML_TYPE_Q4_K || ty_eff == GGML_TYPE_Q5_K || ty_eff == GGML_TYPE_Q8_0) && t->ne[0] % 32 == 0) ty_eff = GGML_TYPE_Q4_0;
        auto key = std::make_tuple((int) ty_eff, t->ne[0], t->ne[1], t->ne[2]);
        auto & sg = groups[key];
        if (sg.count == 0) { sg.type = ty_eff; sg.ne0 = t->ne[0]; sg.ne1 = t->ne[1]; sg.ne2 = t->ne[2]; sg.moe = moe; sg.example = n; }
        sg.count++;
    }
    // per-token streamed weight bytes (decode, one sequence): dense + n_used/n_expert of experts
    double stream = 0;
    for (auto & [k, sg] : groups) {
        const double nb = (double) ggml_row_size(sg.type, sg.ne0) * sg.ne1 * sg.ne2;
        stream += sg.count * (sg.moe ? nb * std::min<double>(n_used, sg.ne2) / sg.ne2 : nb);
    }
    printf("# arch=%s tensors_total=%.2f GiB matmul=%.2f GiB (experts %.2f) tok_embd=%.2f GiB PLE_table=%.2f GiB\n",
           arch.c_str(), bytes_total / 1073741824.0, bytes_mm / 1073741824.0, bytes_exp / 1073741824.0,
           bytes_emb / 1073741824.0, bytes_tab / 1073741824.0);
    printf("# HBM-resident if PLE table stays on SSD: %.2f GiB; decode matmul stream per token: %.1f MB (n_used=%u)\n",
           (bytes_total - bytes_tab) / 1073741824.0, stream / 1e6, n_used);
    // dump hparams useful for the KV/state budget
    for (int64_t k = 0; k < gguf_get_n_kv(g); k++) {
        const std::string key = gguf_get_key(g, k);
        if (key.rfind(arch + ".", 0) != 0) continue;
        const auto ty = gguf_get_kv_type(g, k);
        if (ty == GGUF_TYPE_UINT32 || ty == GGUF_TYPE_INT32) printf("# kv %s = %u\n", key.c_str(), gguf_u32(g, key, 0));
        else if (ty == GGUF_TYPE_ARRAY) printf("# kv %s = array[%zu]\n", key.c_str(), gguf_get_arr_n(g, k));
    }
    printf("# shape groups (type ne0 x ne1 x ne2, calls/token, example):\n");
    for (auto & [k, sg] : groups)
        printf("#   %-6s %6" PRId64 " x %6" PRId64 " x %4" PRId64 "  x%-3d %s\n", ggml_type_name(sg.type), sg.ne0, sg.ne1, sg.ne2, sg.count, sg.example.c_str());
    fflush(stdout);
    if (inventory_only) return 0;

    // ---- backend and buffer types
    ggml_backend_t be = ggml_backend_cpu_init();
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    std::vector<ggml_backend_buffer_type_t> bufts;
    if (repack) {
        auto get_extra = (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_extra_bufts");
        if (get_extra) for (auto ** p = get_extra(dev); p && *p; p++) bufts.push_back(*p);
    }
    bufts.push_back(ggml_backend_dev_buffer_type(dev));

    std::mt19937 rng(1234);
    printf("weight,type,ne0,ne1,ne2,calls_per_token,n_tokens,threads,buft,touch,copies,us_per_call,GBps,TOPS,bytes_per_call\n");

    for (auto & [k, sg] : groups) {
        if (!filter.empty() && sg.example.find(filter) == std::string::npos) continue;
        const size_t w_bytes = ggml_row_size(sg.type, sg.ne0) * sg.ne1 * sg.ne2;
        const int copies = (int) std::max<size_t>(1, std::min<size_t>(64, (256ull << 20) / w_bytes + 1));

        for (int nt : ntoks) {
            // weights: `copies` tensors of the same shape in one context
            ggml_init_params wp = { ggml_tensor_overhead() * (copies + 4), nullptr, true };
            ggml_context * cw = ggml_init(wp);
            std::vector<ggml_tensor *> W(copies);
            for (int c = 0; c < copies; c++) W[c] = sg.moe ? ggml_new_tensor_3d(cw, sg.type, sg.ne0, sg.ne1, sg.ne2)
                                                           : ggml_new_tensor_2d(cw, sg.type, sg.ne0, sg.ne1);
            // inputs and ops
            ggml_init_params ip = { ggml_tensor_overhead() * (4 * copies + 8) + ggml_graph_overhead_custom(4 * copies + 8, false), nullptr, true };
            ggml_context * ci = ggml_init(ip);
            ggml_tensor * x   = sg.moe ? ggml_new_tensor_3d(ci, GGML_TYPE_F32, sg.ne0, 1, nt) : ggml_new_tensor_2d(ci, GGML_TYPE_F32, sg.ne0, nt);
            ggml_tensor * ids = sg.moe ? ggml_new_tensor_2d(ci, GGML_TYPE_I32, n_used, nt) : nullptr;
            ggml_cgraph * gf = ggml_new_graph_custom(ci, 4 * copies + 8, false);
            std::vector<ggml_tensor *> outs;
            for (int c = 0; c < copies; c++) {
                ggml_tensor * y = sg.moe ? ggml_mul_mat_id(ci, W[c], x, ids) : ggml_mul_mat(ci, W[c], x);
                outs.push_back(y);
                ggml_build_forward_expand(gf, y);
            }
            // pick the first buffer type the CPU device accepts for this op (llama.cpp's rule)
            ggml_backend_buffer_type_t buft = bufts.back();
            for (auto * bt : bufts) {
                ggml_backend_buffer_t dummy = ggml_backend_buft_alloc_buffer(bt, 0);
                W[0]->buffer = dummy;
                const bool ok = ggml_backend_dev_supports_op(dev, outs[0]);
                W[0]->buffer = nullptr;
                ggml_backend_buffer_free(dummy);
                if (ok) { buft = bt; break; }
            }
            ggml_backend_buffer_t bw = ggml_backend_alloc_ctx_tensors_from_buft(cw, buft);
            ggml_backend_buffer_t bi = ggml_backend_alloc_ctx_tensors(ci, be);
            if (!bw || !bi) { fprintf(stderr, "alloc failed for %s\n", sg.example.c_str()); return 1; }
            if (touch == "threads" && ggml_backend_buffer_is_host(bw))
                first_touch_threads(ggml_backend_buffer_get_base(bw), ggml_backend_buffer_get_size(bw), threads[0]);

            const std::vector<uint8_t> img = make_image(sg.type, sg.ne0, sg.ne1 * sg.ne2, rng);
            for (int c = 0; c < copies; c++) ggml_backend_tensor_set(W[c], img.data(), 0, img.size());
            std::vector<float> xv(ggml_nelements(x));
            std::normal_distribution<float> nd(0.f, 1.f);
            for (auto & v : xv) v = nd(rng);
            ggml_backend_tensor_set(x, xv.data(), 0, xv.size() * sizeof(float));
            double experts_touched = 0;
            if (ids) {
                std::vector<int32_t> iv(n_used * nt);
                std::vector<char> seen(sg.ne2, 0);
                for (int t = 0; t < nt; t++) {
                    std::vector<int32_t> perm(sg.ne2);
                    for (int e = 0; e < sg.ne2; e++) perm[e] = e;
                    std::shuffle(perm.begin(), perm.end(), rng);
                    for (uint32_t u = 0; u < n_used; u++) { iv[t * n_used + u] = perm[u]; seen[perm[u]] = 1; }
                }
                for (char s : seen) experts_touched += s;
                ggml_backend_tensor_set(ids, iv.data(), 0, iv.size() * sizeof(int32_t));
            }
            const double bytes = sg.moe ? (double) w_bytes * experts_touched / sg.ne2 : (double) w_bytes;
            const double macs  = (double) sg.ne0 * sg.ne1 * nt * (sg.moe ? n_used : 1);

            for (int th : threads) {
                ggml_backend_cpu_set_n_threads(be, th);
                ggml_backend_graph_compute(be, gf); // warm-up (also builds q8 activation buffers)
                std::vector<double> ts;
                const int rounds = std::max(3, reps / copies + 1);
                for (int r = 0; r < rounds; r++) {
                    const int64_t t0 = ggml_time_us();
                    ggml_backend_graph_compute(be, gf);
                    ts.push_back((ggml_time_us() - t0) / (double) copies);
                }
                std::sort(ts.begin(), ts.end());
                const double us = ts[ts.size() / 2];
                printf("%s,%s,%" PRId64 ",%" PRId64 ",%" PRId64 ",%d,%d,%d,%s,%s,%d,%.2f,%.1f,%.3f,%.0f\n",
                       sg.example.c_str(), ggml_type_name(sg.type), sg.ne0, sg.ne1, sg.ne2, sg.count, nt, th,
                       ggml_backend_buft_name(buft), touch.c_str(), copies, us, bytes / us / 1e3,
                       2.0 * macs / us / 1e6, bytes);
                fflush(stdout);
            }
            ggml_backend_buffer_free(bw);
            ggml_backend_buffer_free(bi);
            ggml_free(cw);
            ggml_free(ci);
        }
    }
    ggml_backend_free(be);
    gguf_free(g);
    ggml_free(meta);
    return 0;
}

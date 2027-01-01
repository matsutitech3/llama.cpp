// A GGUF with some tensors taken from another file of the same model, or written in another format.
//   gguf-mix BASE.gguf OUT.gguf [-from DONOR.gguf REGEX] [-to TYPE REGEX] ...      the first rule that matches a tensor's name holds
// -loop FIRST PERIOD TIMES: a looped transformer that is written out as separate layers (qwen4exp): the later passes' tensors are left out and "qwen4exp.loop" tells
//   the loader. Tensors that are written in another format get the mean of the copies (each was quantized by itself), all others have to be the same bytes
// -from: the donor's tensor as it is (its type, its bytes). -to: the base's values, quantized to TYPE (q8_0, ...). All others are copied.
#include "ggml.h"
#include "gguf.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <regex>
#include <string>
#include <vector>
struct file { gguf_context * g = nullptr; ggml_context * c = nullptr; FILE * f = nullptr; size_t base = 0; };
static file open_gguf(const char * p) { file r; gguf_init_params ip = { true, &r.c }; r.g = gguf_init_from_file(p, ip); r.f = r.g ? fopen(p, "rb") : nullptr; if (!r.f) { fprintf(stderr, "cannot read %s\n", p); exit(1); } r.base = gguf_get_data_offset(r.g); return r; }
struct rule { int donor; ggml_type to; std::regex re; };
int main(int argc, char ** argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s BASE OUT [-from DONOR REGEX] [-to TYPE REGEX] ...\n", argv[0]); return 1; }
    std::vector<file> fs = { open_gguf(argv[1]) }; std::vector<rule> rules; int loop[3] = { 0, 0, 1 };
    for (int i = 3; i + 2 < argc; i += 3) {
        if (!strcmp(argv[i], "-loop")) { if (i + 3 >= argc) return 1; for (int k = 0; k < 3; k++) loop[k] = atoi(argv[i + 1 + k]); i++; }
        else if (!strcmp(argv[i], "-from")) { fs.push_back(open_gguf(argv[i + 1])); rules.push_back({ (int) fs.size() - 1, GGML_TYPE_COUNT, std::regex(argv[i + 2]) }); }
        else if (!strcmp(argv[i], "-to")) { int t = 0; while (t < GGML_TYPE_COUNT && !(ggml_type_name((ggml_type) t) && !strcmp(ggml_type_name((ggml_type) t), argv[i + 1]))) t++; if (t == GGML_TYPE_COUNT) { fprintf(stderr, "no type %s\n", argv[i + 1]); return 1; } rules.push_back({ 0, (ggml_type) t, std::regex(argv[i + 2]) }); }
        else { fprintf(stderr, "what is %s\n", argv[i]); return 1; }
    }
    gguf_context * o = gguf_init_empty(); gguf_set_kv(o, fs[0].g); if (loop[2] > 1) gguf_set_arr_data(o, "qwen4exp.loop", GGUF_TYPE_INT32, loop, 3);
    const int l0 = loop[0], lp = loop[1], lt = loop[2]; int dropped = 0; double dn = 0, ds = 0;
    struct job { int src; ggml_type to; const ggml_tensor * t; int64_t id; std::vector<int64_t> twins; };   // twins: may be quantized differently (Q4_K_M: more bits in some layers)
    std::vector<job> js; const int64_t nt = gguf_get_n_tensors(fs[0].g); std::vector<ggml_tensor> ts((size_t) nt); double by[2] = {}; int changed = 0;
    for (int64_t i = 0; i < nt; i++) {
        const char * n = gguf_get_tensor_name(fs[0].g, i); const ggml_tensor * t = ggml_get_tensor(fs[0].c, n); job j = { 0, t->type, t, i, {} };
        { int il = -1, at = 0; if (sscanf(n, "blk.%d.%n", &il, &at) == 1 && at > 0 && lt > 1) {
            if (il >= l0 + lp && il < l0 + lp * lt) { dropped++; js.push_back({ -1, t->type, t, i, {} }); continue; }
            if (il >= l0 && il < l0 + lp) for (int k = 1; k < lt; k++) { const int64_t id = gguf_find_tensor(fs[0].g, ("blk." + std::to_string(il + k * lp) + "." + (n + at)).c_str()); const ggml_tensor * d = id < 0 ? nullptr : ggml_get_tensor(fs[0].c, gguf_get_tensor_name(fs[0].g, id)); if (!d || !ggml_are_same_shape(d, t)) { fprintf(stderr, "%s: no twin in pass %d\n", n, k); return 1; } j.twins.push_back(id); } } }
        for (auto & r : rules) if (std::regex_search(n, r.re)) {
            if (r.donor) { const int64_t id = gguf_find_tensor(fs[r.donor].g, n); const ggml_tensor * d = id < 0 ? nullptr : ggml_get_tensor(fs[r.donor].c, n); if (!d || !ggml_are_same_shape(d, t)) { fprintf(stderr, "%s: not in the donor with this shape\n", n); return 1; } j = { r.donor, d->type, d, id, {} }; }
            else if (t->ne[0] % ggml_blck_size(r.to) == 0 && (ggml_is_quantized(t->type) || t->type == GGML_TYPE_F16 || t->type == GGML_TYPE_BF16)) j.to = r.to;
            break; }
        ggml_tensor & x = ts[(size_t) i]; x = *j.t; x.type = j.to; x.nb[0] = ggml_type_size(j.to); x.nb[1] = ggml_row_size(j.to, x.ne[0]); x.nb[2] = x.nb[1] * x.ne[1]; x.nb[3] = x.nb[2] * x.ne[2]; x.data = nullptr; x.buffer = nullptr;
        if (j.src || j.to != t->type) { changed++; by[0] += ggml_nbytes(t); by[1] += ggml_nbytes(&x); }
        gguf_add_tensor(o, &x); js.push_back(j);
    }
    FILE * out = fopen(argv[2], "wb"); if (!out) { fprintf(stderr, "cannot write %s\n", argv[2]); return 1; }
    std::vector<uint8_t> meta(gguf_get_meta_size(o)); gguf_get_meta_data(o, meta.data()); size_t pos = 0; auto put = [&](const void * p, size_t n) { if (fwrite(p, 1, n, out) != n) { fprintf(stderr, "write error\n"); exit(1); } pos += n; };
    put(meta.data(), meta.size()); std::vector<uint8_t> buf, q; std::vector<float> v; const std::vector<uint8_t> zero(4096);
    int64_t io = -1;
    for (int64_t i = 0; i < nt; i++) {
        const job & j = js[(size_t) i]; if (j.src < 0) continue; io++; file & s = fs[(size_t) j.src]; const size_t at = meta.size() + gguf_get_tensor_offset(o, io); while (pos < at) put(zero.data(), std::min(zero.size(), at - pos));
        const int64_t K = j.t->ne[0], R = ggml_nrows(j.t); const size_t rs = ggml_row_size(j.t->type, K); if (fseeko(s.f, (off_t) (s.base + gguf_get_tensor_offset(s.g, j.id)), SEEK_SET)) return 1;
        const int64_t step = std::max<int64_t>(1, (int64_t) (64u << 20) / (int64_t) std::max(rs, (size_t) K * 4 / 8));
        for (int64_t r = 0; r < R; r += step) {
            const int64_t n = std::min(step, R - r); buf.resize(rs * (size_t) n); if (fread(buf.data(), 1, buf.size(), s.f) != buf.size()) { fprintf(stderr, "read error in %s\n", j.t->name); return 1; }
            std::vector<std::vector<uint8_t>> tw; for (int64_t id : j.twins) { const size_t ds_ = ggml_row_size(gguf_get_tensor_type(s.g, id), K); tw.emplace_back(ds_ * (size_t) n); if (fseeko(s.f, (off_t) (s.base + gguf_get_tensor_offset(s.g, id) + ds_ * (size_t) r), SEEK_SET) || fread(tw.back().data(), 1, tw.back().size(), s.f) != tw.back().size()) { fprintf(stderr, "read error in a twin of %s\n", j.t->name); return 1; } }
            if (!tw.empty() && fseeko(s.f, (off_t) (s.base + gguf_get_tensor_offset(s.g, j.id) + rs * (size_t) (r + n)), SEEK_SET)) return 1;
            if (j.to == j.t->type) { for (auto & b : tw) if (b != buf) { fprintf(stderr, "%s: the passes differ: give it a -to rule\n", j.t->name); return 1; } put(buf.data(), buf.size()); continue; }
            const size_t qs = ggml_row_size(j.to, K); q.resize(qs * (size_t) n); v.resize((size_t) (n * K));
            auto row = [&](ggml_type t, const uint8_t * p, float * f) { if (t == GGML_TYPE_F16) ggml_fp16_to_fp32_row((const ggml_fp16_t *) p, f, K); else if (t == GGML_TYPE_BF16) ggml_bf16_to_fp32_row((const ggml_bf16_t *) p, f, K); else ggml_get_type_traits(t)->to_float(p, f, K); };
            auto wt = [&](ggml_type t) { return t == j.t->type ? 1.0f : std::exp2(2.0f * 8.0f * ((float) ggml_row_size(t, K) - (float) rs) / (float) K); };   // the rounding error's variance falls by 4 per bit
#pragma omp parallel for reduction(+ : dn, ds)
            for (int64_t a = 0; a < n; a++) { float * f = v.data() + a * K; row(j.t->type, buf.data() + rs * (size_t) a, f);
                if (!tw.empty()) { std::vector<float> g((size_t) K), m(f, f + K); float ws = 1; for (size_t u = 0; u < tw.size(); u++) { const auto & b = tw[u]; const ggml_type bt = gguf_get_tensor_type(s.g, j.twins[u]); const float w = wt(bt); ws += w; row(bt, b.data() + b.size() / (size_t) n * (size_t) a, g.data()); for (int64_t k = 0; k < K; k++) { const double e = g[(size_t) k] - f[k]; dn += e * e; ds += (double) f[k] * f[k]; m[(size_t) k] += w * g[(size_t) k]; } }
                    for (int64_t k = 0; k < K; k++) f[k] = m[(size_t) k] / ws; }
                ggml_quantize_chunk(j.to, f, q.data() + qs * (size_t) a, 0, 1, K, nullptr); }
            put(q.data(), q.size());
        }
    }
    if (dropped) printf("loop: %d tensors of the later passes left out; the copies that were written anew differ by %.2f %% rms\n", dropped, ds > 0 ? 100 * std::sqrt(dn / ds) : 0.0);
    fclose(out); printf("%d of %lld tensors changed, %.2f -> %.2f GB; file %.2f GB\n", changed, (long long) nt, by[0] / 1e9, by[1] / 1e9, pos / 1e9); return 0;
}

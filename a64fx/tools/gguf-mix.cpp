// A GGUF with some tensors taken from another file of the same model, or written in another format.
//   gguf-mix BASE.gguf OUT.gguf [-from DONOR.gguf REGEX] [-to TYPE REGEX] ...      the first rule that matches a tensor's name holds
// -from: the donor's tensor as it is (its type, its bytes). -to: the base's values, quantized to TYPE (q8_0, ...). All others are copied.
#include "ggml.h"
#include "gguf.h"
#include <algorithm>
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
    std::vector<file> fs = { open_gguf(argv[1]) }; std::vector<rule> rules;
    for (int i = 3; i + 2 < argc; i += 3) {
        if (!strcmp(argv[i], "-from")) { fs.push_back(open_gguf(argv[i + 1])); rules.push_back({ (int) fs.size() - 1, GGML_TYPE_COUNT, std::regex(argv[i + 2]) }); }
        else if (!strcmp(argv[i], "-to")) { int t = 0; while (t < GGML_TYPE_COUNT && !(ggml_type_name((ggml_type) t) && !strcmp(ggml_type_name((ggml_type) t), argv[i + 1]))) t++; if (t == GGML_TYPE_COUNT) { fprintf(stderr, "no type %s\n", argv[i + 1]); return 1; } rules.push_back({ 0, (ggml_type) t, std::regex(argv[i + 2]) }); }
        else { fprintf(stderr, "what is %s\n", argv[i]); return 1; }
    }
    gguf_context * o = gguf_init_empty(); gguf_set_kv(o, fs[0].g);
    struct job { int src; ggml_type to; const ggml_tensor * t; int64_t id; }; std::vector<job> js; const int64_t nt = gguf_get_n_tensors(fs[0].g); std::vector<ggml_tensor> ts((size_t) nt); double by[2] = {}; int changed = 0;
    for (int64_t i = 0; i < nt; i++) {
        const char * n = gguf_get_tensor_name(fs[0].g, i); const ggml_tensor * t = ggml_get_tensor(fs[0].c, n); job j = { 0, t->type, t, i };
        for (auto & r : rules) if (std::regex_search(n, r.re)) {
            if (r.donor) { const int64_t id = gguf_find_tensor(fs[r.donor].g, n); const ggml_tensor * d = id < 0 ? nullptr : ggml_get_tensor(fs[r.donor].c, n); if (!d || !ggml_are_same_shape(d, t)) { fprintf(stderr, "%s: not in the donor with this shape\n", n); return 1; } j = { r.donor, d->type, d, id }; }
            else if (t->ne[0] % ggml_blck_size(r.to) == 0 && (ggml_is_quantized(t->type) || t->type == GGML_TYPE_F16 || t->type == GGML_TYPE_BF16)) j.to = r.to;
            break; }
        ggml_tensor & x = ts[(size_t) i]; x = *j.t; x.type = j.to; x.nb[0] = ggml_type_size(j.to); x.nb[1] = ggml_row_size(j.to, x.ne[0]); x.nb[2] = x.nb[1] * x.ne[1]; x.nb[3] = x.nb[2] * x.ne[2]; x.data = nullptr; x.buffer = nullptr;
        if (j.src || j.to != t->type) { changed++; by[0] += ggml_nbytes(t); by[1] += ggml_nbytes(&x); }
        gguf_add_tensor(o, &x); js.push_back(j);
    }
    FILE * out = fopen(argv[2], "wb"); if (!out) { fprintf(stderr, "cannot write %s\n", argv[2]); return 1; }
    std::vector<uint8_t> meta(gguf_get_meta_size(o)); gguf_get_meta_data(o, meta.data()); size_t pos = 0; auto put = [&](const void * p, size_t n) { if (fwrite(p, 1, n, out) != n) { fprintf(stderr, "write error\n"); exit(1); } pos += n; };
    put(meta.data(), meta.size()); std::vector<uint8_t> buf, q; std::vector<float> v; const std::vector<uint8_t> zero(4096);
    for (int64_t i = 0; i < nt; i++) {
        const job & j = js[(size_t) i]; file & s = fs[(size_t) j.src]; const size_t at = meta.size() + gguf_get_tensor_offset(o, i); while (pos < at) put(zero.data(), std::min(zero.size(), at - pos));
        const int64_t K = j.t->ne[0], R = ggml_nrows(j.t); const size_t rs = ggml_row_size(j.t->type, K); if (fseeko(s.f, (off_t) (s.base + gguf_get_tensor_offset(s.g, j.id)), SEEK_SET)) return 1;
        const int64_t step = std::max<int64_t>(1, (int64_t) (64u << 20) / (int64_t) std::max(rs, (size_t) K * 4 / 8));
        for (int64_t r = 0; r < R; r += step) {
            const int64_t n = std::min(step, R - r); buf.resize(rs * (size_t) n); if (fread(buf.data(), 1, buf.size(), s.f) != buf.size()) { fprintf(stderr, "read error in %s\n", j.t->name); return 1; }
            if (j.to == j.t->type) { put(buf.data(), buf.size()); continue; }
            const size_t qs = ggml_row_size(j.to, K); q.resize(qs * (size_t) n); v.resize((size_t) (n * K));
#pragma omp parallel for
            for (int64_t a = 0; a < n; a++) { float * f = v.data() + a * K; const void * p = buf.data() + rs * (size_t) a;
                if (j.t->type == GGML_TYPE_F16) ggml_fp16_to_fp32_row((const ggml_fp16_t *) p, f, K); else if (j.t->type == GGML_TYPE_BF16) ggml_bf16_to_fp32_row((const ggml_bf16_t *) p, f, K); else ggml_get_type_traits(j.t->type)->to_float(p, f, K);
                ggml_quantize_chunk(j.to, f, q.data() + qs * (size_t) a, 0, 1, K, nullptr); }
            put(q.data(), q.size());
        }
    }
    fclose(out); printf("%d of %lld tensors changed, %.2f -> %.2f GB; file %.2f GB\n", changed, (long long) nt, by[0] / 1e9, by[1] / 1e9, pos / 1e9); return 0;
}

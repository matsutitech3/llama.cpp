// Tensor parallelism: one GGUF per node of a group.   tp-split IN.gguf OUT-PREFIX E   -> OUT-PREFIX-tp0ofE.gguf ..
// Node r holds query heads [r H / E, (r + 1) H / E) with the key / value heads they use, the same share of the rows of ffn_gate / ffn_up, and the matching COLUMNS of attn_output and ffn_down, so that
// attn_output and ffn_down give partial sums of the stream: ggml_xg_sum adds them up (two exchanges a layer). The output head by rows (general.tp_head). Everything else is on every node. Dense models with these tensor names (Muse Glimmer)
#include "ggml.h"
#include "gguf.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
static bool ends(const std::string & s, const char * e) { const size_t n = strlen(e); return s.size() >= n && s.compare(s.size() - n, n, e) == 0; }
int main(int argc, char ** argv) {
    if (argc != 4) { puts("tp-split IN OUT-PREFIX E"); return 2; }
    const int E = atoi(argv[3]); ggml_context * c = nullptr; gguf_init_params ip = { true, &c }; gguf_context * in = gguf_init_from_file(argv[1], ip); if (!in || E < 2) return 1;
    const auto die = [&](const char * w) { printf("tp-split: %s\n", w); exit(1); };
    const std::string A = gguf_get_val_str(in, gguf_find_key(in, "general.architecture")); const auto key = [&](const char * k) { return A + "." + k; };
    const auto u32 = [&](const std::string & k) { const int64_t i = gguf_find_key(in, k.c_str()); if (i < 0 || gguf_get_kv_type(in, i) != GGUF_TYPE_UINT32) die(k.c_str()); return (int64_t) gguf_get_val_u32(in, i); };
    const int64_t H = u32(key("attention.head_count")), K = u32(key("attention.head_count_kv")), F = u32(key("feed_forward_length")), D = u32(key("attention.key_length"));
    if (H % E || F % E || (K % E && E % K)) die("heads or rows do not divide"); const int64_t Kr = K >= E ? K / E : 1, Hr = H / E, Fr = F / E; if (Hr % Kr) die("query heads per key head");
    printf("%s: %ld query heads, %ld key heads, ffn %ld -> %ld, %ld, %ld on each of %d nodes\n", A.c_str(), (long) H, (long) K, (long) F, (long) Hr, (long) Kr, (long) Fr, E);
    const int64_t n = gguf_get_n_tensors(in); const size_t base = gguf_get_data_offset(in); FILE * f = fopen(argv[1], "rb"); if (!f) return 1;
    for (int r = 0; r < E; r++) {
        const std::string name = std::string(argv[2]) + "-tp" + std::to_string(r) + "of" + std::to_string(E) + ".gguf", tmp = name + ".part"; if (FILE * x = fopen(name.c_str(), "rb")) { fclose(x); printf("%s exists: not touched\n", name.c_str()); return 1; }
        gguf_context * out = gguf_init_empty(); gguf_set_kv(out, in); gguf_set_val_u32(out, key("attention.head_count").c_str(), Hr); gguf_set_val_u32(out, key("attention.head_count_kv").c_str(), Kr); gguf_set_val_u32(out, key("feed_forward_length").c_str(), Fr);
        gguf_set_val_u32(out, "general.tp_size", E); gguf_set_val_u32(out, "general.tp_rank", r); gguf_set_val_u32(out, "general.tp_head", 1);
        ggml_init_params mp = { ggml_tensor_overhead() * (n + 8), nullptr, true }; ggml_context * oc = ggml_init(mp); struct cut { int64_t r0, r1, c0, c1; }; std::vector<cut> cs; const int64_t k0 = K >= E ? r * Kr : (int64_t) r * K / E;
        for (int64_t i = 0; i < n; i++) {
            const ggml_tensor * t = ggml_get_tensor(c, gguf_get_tensor_name(in, i)); const std::string s = t->name; cut q = { 0, t->ne[1], 0, t->ne[0] };
            if (ends(s, ".attn_q.weight") || ends(s, ".attn_gate.weight")) { q.r0 = r * Hr * D; q.r1 = q.r0 + Hr * D; }
            else if (ends(s, ".attn_k.weight") || ends(s, ".attn_v.weight")) { q.r0 = k0 * D; q.r1 = q.r0 + Kr * D; }
            else if (ends(s, ".ffn_gate.weight") || ends(s, ".ffn_up.weight")) { q.r0 = r * Fr; q.r1 = q.r0 + Fr; }
            else if (ends(s, ".attn_output.weight")) { q.c0 = r * Hr * D; q.c1 = q.c0 + Hr * D; }
            else if (ends(s, ".ffn_down.weight")) { q.c0 = r * Fr; q.c1 = q.c0 + Fr; }
            else if (s == "output.weight") { const int64_t S = (t->ne[1] / E + 63) / 64 * 64; q.r0 = r * S; q.r1 = std::min(t->ne[1], q.r0 + S); if (q.r1 <= q.r0) die("too few tokens"); }   // logits: rows, gathered by ggml_xg_gather
            else if (s.find("_exps") != s.npos || ends(s, ".bias") || ends(s, ".attn_qkv.weight")) die(("no rule for " + s).c_str());
            if (q.r1 > t->ne[1] || q.c1 > t->ne[0] || q.c0 % ggml_blck_size(t->type) || q.c1 % ggml_blck_size(t->type)) die(("shape of " + s).c_str());
            int64_t ne[4] = { q.c1 - q.c0, q.r1 - q.r0, t->ne[2], t->ne[3] }; ggml_tensor * o = ggml_new_tensor(oc, t->type, ggml_n_dims(t), ne); ggml_set_name(o, t->name); gguf_add_tensor(out, o); cs.push_back(q);
        }
        if (!gguf_write_to_file(out, tmp.c_str(), true)) die("cannot write"); FILE * o = fopen(tmp.c_str(), "ab"); const size_t al = gguf_get_alignment(out); size_t pos = 0; std::vector<char> b;
        for (int64_t i = 0; i < n; i++) {
            const ggml_tensor * t = ggml_get_tensor(c, gguf_get_tensor_name(in, i)); const cut q = cs[i]; if (pos != gguf_get_tensor_offset(out, i)) die("offset"); const off_t at = (off_t) (base + gguf_get_tensor_offset(in, i));
            const size_t rs = ggml_row_size(t->type, t->ne[0]), a = ggml_row_size(t->type, q.c0), w = ggml_row_size(t->type, q.c1) - a; size_t wrote = 0; const bool whole = w == rs; const int64_t rows = t->ne[2] * t->ne[3] > 1 ? t->ne[1] * t->ne[2] * t->ne[3] : q.r1 - q.r0, step = std::max<int64_t>(1, (int64_t) ((size_t) 32 << 20) / (int64_t) rs);
            for (int64_t y = 0; y < rows; y += step) { const int64_t m = std::min(step, rows - y); b.resize(m * rs); fseeko(f, at + (off_t) ((q.r0 + y) * rs), SEEK_SET); if (fread(b.data(), 1, b.size(), f) != b.size()) die("read");
                if (!whole) for (int64_t z = 0; z < m; z++) memmove(b.data() + z * w, b.data() + z * rs + a, w); if (fwrite(b.data(), 1, m * w, o) != (size_t) m * w) die("write"); wrote += m * w; }
            const size_t pad = (al - wrote % al) % al; const std::vector<char> z(pad, 0); if (pad && fwrite(z.data(), 1, pad, o) != pad) die("write"); pos += wrote + pad;
        }
        if (fclose(o) || rename(tmp.c_str(), name.c_str())) die("write"); printf("%s: %.2f GB\n", name.c_str(), pos / 1e9); ggml_free(oc); gguf_free(out);
    }
    return 0;
}

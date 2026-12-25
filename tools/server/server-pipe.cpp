#include "server-pipe.h"

#include "common.h"
#include "log.h"
#undef die   // common.h has a macro of that name
#include "../../a64fx/tools/pipe-ring.h"

#include <list>

// what the ring has no answer to is fatal: the stages' memories would differ from here on, and with srun -K every stage then ends
#define PIPE_DIE(...) do { fprintf(stderr, "pipeline: " __VA_ARGS__); fflush(stderr); _exit(1); } while (0)

namespace {

struct setup {
    std::vector<std::string> hosts;
    std::vector<int>         cuts;
    int S = 1, s = 0, port = 29400;
    setup() {
        auto split = [](const char * v) { std::vector<std::string> r; std::stringstream ss(v ? v : ""); std::string t; while (std::getline(ss, t, ',')) if (!t.empty()) r.push_back(t); return r; };
        hosts = split(getenv("PIPE_HOSTS"));
        for (const auto & c : split(getenv("PIPE_CUTS"))) cuts.push_back(atoi(c.c_str()));
        if (hosts.size() < 2) return;
        S = (int) hosts.size();
        const char * st = getenv("PIPE_STAGE") ? getenv("PIPE_STAGE") : getenv("SLURM_PROCID");
        s = st ? atoi(st) : 0;
        if (getenv("PIPE_PORT")) port = atoi(getenv("PIPE_PORT"));
        if ((int) cuts.size() != S - 1 || s < 0 || s >= S) PIPE_DIE("%d hosts need %d PIPE_CUTS (got %zu), stage %d\n", S, S - 1, cuts.size(), s);
    }
    int l0() const { return s == 0 ? 0 : cuts[s - 1]; }
    int l1() const { return s == S - 1 ? -1 : cuts[s]; }
};
const setup & cfg() { static const setup c; return c; }

pipe_ring    ring;
pipe_weights weights;
int          n_vocab = 0, n_embd_out = 0;

void open_ring(llama_context * ctx) {
    const llama_model * model = llama_get_model(ctx);
    n_vocab    = llama_vocab_n_tokens(llama_model_get_vocab(model));
    n_embd_out = llama_model_n_embd_out(model);
    ring.open(cfg().hosts, cfg().port, cfg().s, (int) llama_n_batch(ctx), (int) llama_n_seq_max(ctx), n_embd_out, n_vocab);
}

// settings that must be the same on every stage
hdr settings(llama_context * ctx) {
    return { 12, (int32_t) llama_n_batch(ctx), (int32_t) llama_n_ctx(ctx), (int32_t) llama_n_ubatch(ctx), (int32_t) llama_n_seq_max(ctx), 1 };
}

void put(const hdr & h) { ring.tx.put(pack(std::make_pair((const void *) &h, sizeof h))); }

template <typename T> std::pair<const void *, size_t> arr(const T * p, size_t n) { return { (const void *) p, sizeof(T) * n }; }

void put_batch(int32_t n, const int32_t * seq, const int32_t * pos, const int32_t * tok, const int32_t * out, const float * rows, bool ack) {
    const hdr h = { 10, n, 0, 0, 0, ack };
    ring.tx.put(pack(arr(&h, 1), arr(seq, n), arr(pos, n), arr(tok, n), arr(out, n), arr(rows, (size_t) n * n_embd_out)), n <= 64);
}

// logits that arrived while stage 0 waited for the answer to something else
struct reply { hdr h; std::vector<char> data; };
std::deque<reply> early;

const char * next_logits(hdr & r, reply & hold) {
    if (early.empty()) return ring.read(r);
    hold = std::move(early.front()); early.pop_front(); r = hold.h; return hold.data.data();
}

// an answer that comes round the ring, behind whatever batches are in flight
hdr round_trip(const hdr & h) {
    put(h); hdr r;
    for (;;) {
        const char * p = ring.read(r);
        if (r.kind == 11)      early.push_back({ r, std::vector<char>(p, p + sizeof(int32_t) + sizeof(float) * (size_t) n_vocab) });
        else if (r.kind == 16) early.push_back({ r, {} });
        else break;
    }
    if (r.kind != h.kind) PIPE_DIE("expected the answer to message %d, got %d\n", h.kind, r.kind);
    return r;
}

bool link_submit(void *, int32_t n, const llama_token * tok, const llama_seq_id * seq, const llama_pos * pos, const int8_t * output, const float * rows, bool ack) {
    std::vector<int32_t> out(output, output + n);
    put_batch(n, seq, pos, tok, out.data(), rows, ack);
    return true;
}
bool link_collect(void *, int32_t n_out, float * (*dst)(void *, int32_t), void * ud) {
    hdr r; reply hold;
    if (n_out == 0) {
        next_logits(r, hold);
        if (r.kind != 16) PIPE_DIE("expected the end of a batch, got message %d\n", r.kind);
    }
    for (int32_t i = 0; i < n_out; i++) {
        const char * p = next_logits(r, hold);
        if (r.kind != 11) PIPE_DIE("expected logits, got message %d\n", r.kind);
        int32_t idx; memcpy(&idx, p, sizeof idx);
        memcpy(dst(ud, idx), p + sizeof idx, sizeof(float) * n_vocab);
    }
    return true;
}
void link_memory(void *, llama_pipe_mem_op op, llama_seq_id seq, llama_seq_id seq2, llama_pos p0, llama_pos p1) {
    put({ 13, seq2, p0, p1, seq, (int32_t) op });
}
bool link_state(void *, bool load, uint64_t id, llama_seq_id seq, uint32_t flags) {
    const hdr h = { load ? 15 : 14, (int32_t) flags, (int32_t) (uint32_t) (id >> 32), (int32_t) (uint32_t) id, seq, 1 };
    if (!load) { put(h); return true; }
    return round_trip(h).pad != 0;
}

}

int server_stages::in_flight() {
    static const int G = !enabled() ? 1 : getenv("PIPE_GROUPS") ? std::max(1, atoi(getenv("PIPE_GROUPS"))) : cfg().S;
    return G;
}
bool server_stages::enabled()   { return cfg().S > 1; }
bool server_stages::is_worker() { return cfg().s > 0; }

void server_stages::configure(common_params & params) {
    if (!enabled()) return;
    params.pipe_layer_begin = cfg().l0();
    params.pipe_layer_end   = cfg().l1();
    auto off = [&](bool & v, const char * name) { if (v) { LOG_WRN("pipeline: %s is not supported, off\n", name); v = false; } };
    off(params.sampling.backend_sampling, "backend sampling");   // the first stage has no logits in its graph
    off(params.ctx_shift, "context shift");
    params.fit_params    = false;
    params.n_cache_reuse = 0;
    params.sleep_idle_seconds = -1;
    if (params.speculative.has_dft() || params.embedding) PIPE_DIE("no speculative decoding and no embeddings in a pipeline\n");
    params.speculative.types = { COMMON_SPECULATIVE_TYPE_NONE };
    if (in_flight() > 1) setenv("LLAMA_GRAPH_CACHE", "8", 0);    // groups of users alternate on a stage: a graph for each
    if (is_worker()) params.warmup = false;                      // takes the previous stage's rows as input
    if (params.tensor_buft_overrides.empty() || params.tensor_buft_overrides.front().pattern == nullptr) {
        llama_model_params mp = llama_model_default_params();
        weights.apply(mp, cfg().l0(), cfg().l1());               // only this stage's layers are repacked and kept in memory
        if (!weights.ov.empty()) { params.tensor_buft_overrides = weights.ov; params.load_mode = mp.load_mode; }
    }
}

bool server_stages::attach(llama_context * ctx) {
    open_ring(ctx);
    if (round_trip(settings(ctx)).pad == 0) { LOG_ERR("pipeline: the stages run with different settings (context, batch, slots)\n"); return false; }
    const llama_pipe_link link = { nullptr, link_submit, link_collect, link_memory, link_state };
    llama_set_pipe_link(ctx, &link);
    llama_pipe_set_async(ctx, in_flight() > 1);
    atexit([] { put({ 3, 0, 0, 0, 0, 0 }); ring.tx.finish(); });   // end the other stages
    LOG_INF("pipeline: %d stages connected, this one runs layers [0, %d)\n", cfg().S, cfg().l1());
    return true;
}

int server_stages::worker(common_params & params) {
    configure(params);
    common_init_result_ptr init = common_init_from_params(params);
    llama_context * ctx = init->context();
    if (!ctx) PIPE_DIE("stage %d: model or context failed\n", cfg().s);
    llama_memory_t mem = llama_get_memory(ctx);
    const bool last = cfg().s == cfg().S - 1;
    open_ring(ctx);
    LOG_INF("pipeline: stage %d of %d, layers [%d, %d)\n", cfg().s, cfg().S, cfg().l0(), cfg().l1());

    // this stage's part of checkpoints and cached prompts, by id; stage 0 does not say when it drops one, so the oldest go first
    struct kept { uint64_t id; std::vector<uint8_t> data; };
    std::list<kept> states; size_t states_size = 0;
    const size_t states_max = (size_t) (getenv("PIPE_STATE_MIB") ? atoll(getenv("PIPE_STATE_MIB")) : 4096) << 20;

    llama_batch_ext * b = llama_batch_ext_init(ctx);
    std::vector<int32_t> ints; std::vector<float> rows; size_t n_batches = 0, n_tokens = 0, n_lost = 0; double t_comp = 0;
    for (;;) {
        hdr h; const char * p = ring.read(h);
        if (h.kind == 3) { if (!last) put(h); break; }
        if (h.kind == 10) {
            const int32_t n = h.n;
            ints.assign((const int32_t *) p, (const int32_t *) p + 4 * (size_t) n);
            const int32_t * seq = ints.data(), * pos = seq + n, * tok = pos + n, * out = tok + n;
            const float * in = (const float *) (p + 4 * sizeof(int32_t) * (size_t) n);
            llama_batch_ext_clear(b);
            for (int32_t i = 0; i < n; i++) {
                const int idx = llama_batch_ext_add_token(b, seq[i], tok[i]);
                const llama_pos q = pos[i]; llama_batch_ext_set_pos(b, idx, &q);
                const llama_embd e = { in + (size_t) i * n_embd_out, 1, (size_t) n_embd_out }; llama_batch_ext_set_embd_state(b, idx, e);
                // outputs are the last stage's; the stages between pass every row on
                if (last && out[i]) llama_batch_ext_set_output_logits(b, idx, true);
            }
            const double t0 = now_ms();
            const int ret = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b);
            if (ret != 0) PIPE_DIE("stage %d: decode of %d tokens failed (%d)\n", cfg().s, n, ret);
            llama_synchronize(ctx);
            t_comp += now_ms() - t0; n_batches++; n_tokens += n;
            if (!last) {
                rows.resize((size_t) n * n_embd_out);
                for (int32_t i = 0; i < n; i++) memcpy(rows.data() + (size_t) i * n_embd_out, llama_get_embeddings_nextn_ith(ctx, i), sizeof(float) * n_embd_out);
                put_batch(n, seq, pos, tok, out, rows.data(), h.pad != 0);
            } else {
                if (h.pad && std::none_of(out, out + n, [](int32_t o) { return o != 0; })) put({ 16, 0, 0, 0, 0, 0 });
                for (int32_t i = 0; i < n; i++) if (out[i]) {
                    const hdr r = { 11, 1, 0, 0, seq[i], 0 };
                    ring.tx.put(pack(arr(&r, 1), arr(&i, 1), arr(llama_get_logits_ith(ctx, i), n_vocab)), true);
                }
            }
            continue;
        }
        const uint64_t id = ((uint64_t) (uint32_t) h.pos0 << 32) | (uint32_t) h.step;
        switch (h.kind) {
            case 12: { const hdr me = settings(ctx); h.pad = h.pad && memcmp(&h, &me, sizeof(int32_t) * 5) == 0; put(h); break; }
            case 13: {
                bool ok = true;
                switch ((llama_pipe_mem_op) h.pad) {
                    case LLAMA_PIPE_MEM_CLEAR: llama_memory_clear(mem, h.pos0 != 0); break;
                    case LLAMA_PIPE_MEM_RM:    ok = llama_memory_seq_rm(mem, h.seq, h.pos0, h.step); break;
                    case LLAMA_PIPE_MEM_CP:    llama_memory_seq_cp(mem, h.seq, h.n, h.pos0, h.step); break;
                    case LLAMA_PIPE_MEM_KEEP:  llama_memory_seq_keep(mem, h.seq); break;
                }
                // stage 0 could, this stage could not: the memories differ now
                if (!ok) PIPE_DIE("stage %d: cannot remove [%d, %d) of sequence %d\n", cfg().s, h.pos0, h.step, h.seq);
                if (!last) put(h);
                break;
            }
            case 14: {
                kept k; k.id = id; k.data.resize(llama_state_seq_get_size_ext(ctx, h.seq, h.n));
                if (!k.data.empty() && llama_state_seq_get_data_ext(ctx, k.data.data(), k.data.size(), h.seq, h.n) == k.data.size()) {
                    states_size += k.data.size(); states.push_back(std::move(k));
                    while (states_size > states_max && !states.empty()) { states_size -= states.front().data.size(); states.pop_front(); n_lost++; }
                }
                if (!last) put(h);
                break;
            }
            case 15: {
                auto it = std::find_if(states.begin(), states.end(), [&](const kept & k) { return k.id == id; });
                bool ok = h.pad && it != states.end();
                if (ok) { ok = llama_state_seq_set_data_ext(ctx, it->data.data(), it->data.size(), h.seq, h.n) == it->data.size(); states.splice(states.end(), states, it); }
                h.pad = ok; put(h);
                break;
            }
            default: PIPE_DIE("stage %d: unknown message %d\n", cfg().s, h.kind);
        }
    }
    ring.tx.finish();
    LOG_INF("pipeline: stage %d ends: %zu batches, %zu tokens, compute %.1f s, %zu states kept (%.1f MiB), %zu dropped\n",
            cfg().s, n_batches, n_tokens, t_comp / 1e3, states.size(), states_size / 1048576.0, n_lost);
    llama_batch_ext_free(b);
    ring.close_fds();
    return 0;
}

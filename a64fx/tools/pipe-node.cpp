// pipe-node: one pipeline stage per process, stages on different nodes, the residual stream between them over TCP
// (PIPELINE-PLAN.md, P2). Stage s runs the main layers [cut[s-1], cut[s]) in a context whose memory holds those layers only.
// Stage 0 drives: it sends the prompt in n_batch chunks (each goes on as soon as it is done, so the stages overlap in
// prefill), then decodes greedily; the last stage makes the logits and sends the chosen token back to stage 0 (a ring).
//
//   pipe-node MODEL CUTS [n_prompt=2048] [n_gen=32] [threads=48] [n_batch=1024] [prompt.txt]
//   env: PIPE_STAGE (default SLURM_PROCID), PIPE_HOSTS=h0,h1,... (one per stage), PIPE_PORT (default 29400)
//   CUTS "-" (or no PIPE_HOSTS): the whole model in one process, the reference
// Output (last stage, or the single process): one line per generated token "TOK step id hash" (hash: FNV-1a of the logits'
// bits), so a pipelined run and the reference can be compared line by line, then timings.
#include "llama.h"

#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static void die(const char * m) { perror(m); exit(1); }

static void send_all(int fd, const void * p, size_t n) {
    const char * c = (const char *) p;
    while (n) { ssize_t k = send(fd, c, n, 0); if (k <= 0) die("send"); c += k; n -= (size_t) k; }
}
static void recv_all(int fd, void * p, size_t n) {
    char * c = (char *) p;
    while (n) { ssize_t k = recv(fd, c, n, MSG_WAITALL); if (k <= 0) die("recv"); c += k; n -= (size_t) k; }
}
static void tune(int fd) {
    int one = 1; setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
    int buf = 64 << 20; setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &buf, sizeof buf); setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &buf, sizeof buf);
}
static int listen_on(int port) {
    int fd = socket(AF_INET, SOCK_STREAM, 0); if (fd < 0) die("socket");
    int one = 1; setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    sockaddr_in a{}; a.sin_family = AF_INET; a.sin_addr.s_addr = INADDR_ANY; a.sin_port = htons(port);
    if (bind(fd, (sockaddr *) &a, sizeof a) != 0) die("bind");
    if (listen(fd, 4) != 0) die("listen");
    return fd;
}
static int connect_to(const std::string & host, int port) {
    for (int t = 0; t < 600; t++) {
        addrinfo hints{}, * res = nullptr; hints.ai_family = AF_INET; hints.ai_socktype = SOCK_STREAM;
        if (getaddrinfo(host.c_str(), std::to_string(port).c_str(), &hints, &res) == 0) {
            int fd = socket(AF_INET, SOCK_STREAM, 0);
            if (connect(fd, res->ai_addr, res->ai_addrlen) == 0) { freeaddrinfo(res); tune(fd); return fd; }
            close(fd); freeaddrinfo(res);
        }
        usleep(500000);
    }
    fprintf(stderr, "connect to %s:%d failed\n", host.c_str(), port); exit(1);
}

struct hdr { int32_t kind, n, pos0, step; };

// sends in a thread of its own, in order: the stage goes on to its next chunk while the last one is on the wire
// (PIPE_ASYNC=0: send inline). dsP3 over the nodes' Ethernet names: 135 MB at 0.07 GB/s, 2 s of 5.6 s, inline
struct sender {
    int fd = -1; bool async = true;
    std::mutex mu; std::condition_variable cv; std::deque<std::vector<char>> q; bool stop = false; std::thread th;
    double t_busy = 0; size_t bytes = 0;
    void start(int f) {
        fd = f; async = !(getenv("PIPE_ASYNC") && atoi(getenv("PIPE_ASYNC")) == 0);
        if (async) th = std::thread([this] { loop(); });
    }
    void loop() {
        for (;;) {
            std::vector<char> m;
            { std::unique_lock<std::mutex> l(mu); cv.wait(l, [&] { return stop || !q.empty(); }); if (q.empty()) return; m = std::move(q.front()); q.pop_front(); }
            const double t0 = now_ms(); send_all(fd, m.data(), m.size()); t_busy += now_ms() - t0; bytes += m.size();
            { std::lock_guard<std::mutex> l(mu); cv.notify_all(); }
        }
    }
    void put(std::vector<char> && m) {
        if (!async) { const double t0 = now_ms(); send_all(fd, m.data(), m.size()); t_busy += now_ms() - t0; bytes += m.size(); return; }
        std::unique_lock<std::mutex> l(mu);
        cv.wait(l, [&] { return q.size() < 2; });   // at most two messages in flight: bounded memory, still overlapped
        q.push_back(std::move(m)); cv.notify_all();
    }
    void finish() {
        if (!async || !th.joinable()) return;
        { std::lock_guard<std::mutex> l(mu); stop = true; cv.notify_all(); }
        th.join();
    }
};
template <typename... A> static std::vector<char> pack(const A &... parts) {
    std::vector<char> m;
    auto add = [&](const void * p, size_t n) { m.insert(m.end(), (const char *) p, (const char *) p + n); };
    (add(parts.first, parts.second), ...);
    return m;
}   // kind 1: batch (tokens, then rows if the receiver is not stage 0); 2: token; 3: end

static uint64_t fnv(const float * x, size_t n) {
    uint64_t h = 1469598103934665603ull; const unsigned char * b = (const unsigned char *) x;
    for (size_t i = 0; i < n * sizeof(float); i++) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}

int main(int argc, char ** argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s MODEL CUTS [n_prompt] [n_gen] [threads] [n_batch] [prompt.txt]\n", argv[0]); return 1; }
    std::vector<int> cuts;
    if (strcmp(argv[2], "-") != 0) { std::stringstream ss(argv[2]); std::string t; while (std::getline(ss, t, ',')) if (!t.empty()) cuts.push_back(atoi(t.c_str())); }
    const int n_prompt = argc > 3 ? atoi(argv[3]) : 2048;
    const int n_gen    = argc > 4 ? atoi(argv[4]) : 32;
    const int threads  = argc > 5 ? atoi(argv[5]) : 48;
    const int n_batch  = argc > 6 ? atoi(argv[6]) : 1024;
    const char * ppath = argc > 7 ? argv[7] : nullptr;

    std::vector<std::string> hosts;
    if (const char * h = getenv("PIPE_HOSTS")) { std::stringstream ss(h); std::string t; while (std::getline(ss, t, ',')) if (!t.empty()) hosts.push_back(t); }
    const int S = cuts.empty() || hosts.empty() ? 1 : (int) cuts.size() + 1;
    if (S > 1 && (int) hosts.size() != S) { fprintf(stderr, "PIPE_HOSTS has %zu hosts for %d stages\n", hosts.size(), S); return 1; }
    const int s = S == 1 ? 0 : atoi(getenv("PIPE_STAGE") ? getenv("PIPE_STAGE") : (getenv("SLURM_PROCID") ? getenv("SLURM_PROCID") : "0"));
    const int port = getenv("PIPE_PORT") ? atoi(getenv("PIPE_PORT")) : 29400;
    const bool first = s == 0, last = s == S - 1;

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "model load failed\n"); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    const int n_embd_out = llama_model_n_embd_out(model);

    std::vector<llama_token> prompt;
    if (ppath) {
        std::ifstream f(ppath); std::stringstream b; b << f.rdbuf(); std::string text = b.str();
        prompt.resize(text.size() + 16);
        int n = llama_tokenize(vocab, text.c_str(), (int) text.size(), prompt.data(), (int) prompt.size(), true, false);
        prompt.resize(std::max(0, std::min(n, n_prompt)));
    }
    if ((int) prompt.size() < n_prompt) { srand(1234); while ((int) prompt.size() < n_prompt) prompt.push_back(1000 + rand() % (n_vocab - 2000)); }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_prompt + n_gen + 16; cp.n_batch = n_batch; cp.n_ubatch = n_batch;
    cp.n_threads = threads; cp.n_threads_batch = threads; cp.n_seq_max = 1;
    if (S > 1) { cp.pipe_layer_begin = s == 0 ? 0 : cuts[s - 1]; cp.pipe_layer_end = last ? -1 : cuts[s]; }
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "context failed\n"); return 1; }
    llama_batch_ext * b = llama_batch_ext_init(ctx);

    // ring: listen on port+s, connect to the next stage, accept the previous one
    int up = -1, down = -1; sender tx;
    if (S > 1) {
        int lfd = listen_on(port + s);
        down = connect_to(hosts[(s + 1) % S], port + (s + 1) % S);
        up = accept(lfd, nullptr, nullptr); if (up < 0) die("accept"); tune(up); close(lfd);
        tx.start(down);
        fprintf(stderr, "stage %d/%d on %s: layers [%d, %d), ring up\n", s, S, hosts[s].c_str(), cp.pipe_layer_begin, cp.pipe_layer_end);
    }

    double t_comp = 0, t_wait = 0, t_send = 0; size_t bytes_out = 0;
    std::vector<float> rows; std::vector<llama_token> tok;
    // one batch through this stage: decode, then pass it on (rows to the next stage, or the greedy token back to stage 0)
    auto step = [&](const hdr & h, const llama_token * toks, const float * in_rows) -> llama_token {
        llama_batch_ext_clear(b);
        for (int i = 0; i < h.n; i++) {
            const int idx = llama_batch_ext_add_token(b, 0, toks[i]);
            const llama_pos p = h.pos0 + i; llama_batch_ext_set_pos(b, idx, &p);
            if (in_rows) { llama_embd e = { in_rows + (size_t) i * n_embd_out, 1, (size_t) n_embd_out }; llama_batch_ext_set_embd_state(b, idx, e); }
            if (i == h.n - 1) llama_batch_ext_set_output_logits(b, idx, true);
        }
        double t0 = now_ms();
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b) != 0) { fprintf(stderr, "stage %d decode failed\n", s); exit(1); }
        t_comp += now_ms() - t0;
        if (!last) {
            rows.resize((size_t) h.n * n_embd_out);
            for (int i = 0; i < h.n; i++) memcpy(rows.data() + (size_t) i * n_embd_out, llama_get_embeddings_nextn_ith(ctx, i), sizeof(float) * n_embd_out);
            t0 = now_ms();
            tx.put(pack(std::make_pair((const void *) &h, sizeof h), std::make_pair((const void *) toks, sizeof(int32_t) * h.n),
                        std::make_pair((const void *) rows.data(), sizeof(float) * rows.size())));
            t_send += now_ms() - t0; bytes_out += sizeof(float) * rows.size();   // t_send: time the stage was held up by sending
            return -1;
        }
        const float * lg = llama_get_logits_ith(ctx, h.n - 1);
        const llama_token t = (llama_token) (std::max_element(lg, lg + n_vocab) - lg);
        if (h.step < -1) return t;   // a prompt chunk before the last: nothing to report or send back
        printf("TOK %d %d %016llx\n", h.step, t, (unsigned long long) fnv(lg, n_vocab));
        if (S > 1) { hdr r = { 2, 1, 0, h.step }; tx.put(pack(std::make_pair((const void *) &r, sizeof r), std::make_pair((const void *) &t, sizeof t))); }
        return t;
    };

    const double T0 = now_ms(); double t_pp = 0, t_tg = 0;
    if (first) {
        // prompt chunks go out back to back; the stages overlap. The prompt's last chunk is step -1 (its token: the first)
        llama_token t = -1;
        for (int p = 0; p < n_prompt; p += n_batch) {
            const int n = std::min(n_batch, n_prompt - p);
            hdr h = { 1, n, p, p + n >= n_prompt ? -1 : -2 };
            t = step(h, prompt.data() + p, nullptr);
        }
        auto wait_tok = [&]() { hdr r; double t0 = now_ms(); recv_all(up, &r, sizeof r); llama_token x; recv_all(up, &x, sizeof x); t_wait += now_ms() - t0; return x; };
        if (S > 1) t = wait_tok();
        t_pp = now_ms() - T0;
        const double T1 = now_ms();
        for (int g = 0; g < n_gen; g++) {
            hdr h = { 1, 1, n_prompt + g, g };
            llama_token nt = step(h, &t, nullptr);
            t = S > 1 ? wait_tok() : nt;
        }
        t_tg = now_ms() - T1;
        if (S > 1) { hdr e = { 3, 0, 0, 0 }; tx.put(pack(std::make_pair((const void *) &e, sizeof e))); }
        printf("RESULT stages %d: prefill %d tokens %.1f ms (%.1f tok/s, end to end), decode %.2f ms/token (end to end, %d tokens)\n",
               S, n_prompt, t_pp, n_prompt * 1000.0 / t_pp, t_tg / std::max(1, n_gen), n_gen);
    } else {
        for (;;) {
            hdr h; double t0 = now_ms(); recv_all(up, &h, sizeof h);
            if (h.kind == 3) { if (!last) tx.put(pack(std::make_pair((const void *) &h, sizeof h))); break; }
            tok.resize(h.n); recv_all(up, tok.data(), sizeof(int32_t) * h.n);
            rows.resize((size_t) h.n * n_embd_out); recv_all(up, rows.data(), sizeof(float) * rows.size());
            t_wait += now_ms() - t0;
            std::vector<float> in(rows);   // step() reuses rows for the output
            step(h, tok.data(), in.data());
        }
    }
    tx.finish();
    fprintf(stderr, "STAGE %d: compute %.1f ms, wait %.1f ms, held up by send %.1f ms; link busy %.1f ms for %.1f MB (%.2f GB/s)%s\n",
            s, t_comp, t_wait, t_send, tx.t_busy, tx.bytes / 1e6, tx.t_busy > 0 ? tx.bytes / 1e6 / tx.t_busy : 0.0, tx.async ? "" : ", inline sends");
    fflush(stdout);
    llama_batch_ext_free(b); llama_free(ctx); llama_model_free(model);
    if (up >= 0) close(up);
    if (down >= 0) close(down);
    return 0;
}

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
#include "../../common/topk-prefilter.h"
#include "llama.h"

#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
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
#ifdef PIPE_RDMA
#include <infiniband/verbs.h>
#endif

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

struct hdr { int32_t kind, n, pos0, step, seq, pad; };   // seq: the sequence (PIPE_SEQS concurrent ones)

// sends in a thread of its own, in order: the stage goes on to its next chunk while the last one is on the wire
// (PIPE_ASYNC=0: send inline). dsP3 over the nodes' Ethernet names: 135 MB at 0.07 GB/s, 2 s of 5.6 s, inline
#ifdef PIPE_RDMA
struct vlink;
static vlink * g_vdown = nullptr;
static void vsend(const std::vector<char> & m);
#endif
struct sender {
    int fd = -1; bool async = true;
    std::mutex mu; std::condition_variable cv; std::deque<std::vector<char>> q; bool stop = false, busy = false; std::thread th;
    double t_busy = 0; size_t bytes = 0;
    void start(int f) {
        fd = f; async = !(getenv("PIPE_ASYNC") && atoi(getenv("PIPE_ASYNC")) == 0);
        if (async) th = std::thread([this] { loop(); });
    }
    void loop() {
        for (;;) {
            std::vector<char> m;
            { std::unique_lock<std::mutex> l(mu); cv.wait(l, [&] { return stop || !q.empty(); }); if (q.empty()) return; m = std::move(q.front()); q.pop_front(); busy = true; }
            const double t0 = now_ms(); out(m); t_busy += now_ms() - t0; bytes += m.size();
            { std::lock_guard<std::mutex> l(mu); busy = false; cv.notify_all(); }
        }
    }
    void out(const std::vector<char> & m) {
#ifdef PIPE_RDMA
        if (g_vdown) { vsend(m); return; }
#endif
        send_all(fd, m.data(), m.size());
    }
    void put(std::vector<char> && m, bool decode = false) {
        if (!async) { const double t0 = now_ms(); out(m); t_busy += now_ms() - t0; bytes += m.size(); return; }
        std::unique_lock<std::mutex> l(mu);
        // decode: a group of 8 sequences passes 256 KB of rows and went through the thread (p019: P=32 waited 2.4 ms per step with
        // no stage busy); now inline whatever its size. PIPE_INLINE=0: by size only, as before
        static const bool inl = !(getenv("PIPE_INLINE") && atoi(getenv("PIPE_INLINE")) == 0);
        if (m.size() < (256u << 10) || (decode && inl)) {
            // a decode step's message (one row, or a token): sent from this thread once the queue is drained. p006: through the
            // thread, decode was 33.6 ms/token against 20.1 on one node; the thread competes for a core with the 48 compute
            // threads at every hop, and a hop then waits for a scheduler tick
            cv.wait(l, [&] { return q.empty() && !busy; });
            const double t0 = now_ms(); out(m); t_busy += now_ms() - t0; bytes += m.size();
            return;
        }
        cv.wait(l, [&] { return q.size() < 2; });   // at most two messages in flight: bounded memory, still overlapped
        q.push_back(std::move(m)); cv.notify_all();
    }
    void finish() {
        if (!async || !th.joinable()) return;
        { std::lock_guard<std::mutex> l(mu); stop = true; cv.notify_all(); }
        th.join();
    }
};
#ifdef PIPE_RDMA
// One ring edge over InfiniBand verbs (PIPE_LINK=verbs, the default where libibverbs is linked): an RC queue pair, the
// messages as RDMA SENDs into two pre-posted receive buffers on the far side (rnr_retry 7: a send waits for a posted buffer
// instead of failing). The queue pair numbers are swapped over the TCP connection of the same edge. p005: the nodes' IPoIB
// addresses accept no TCP connection, and TCP over their Ethernet names ran at 0.03-0.07 GB/s; perftest gives 11.8 GB/s
struct vlink {
    ibv_context * ctx = nullptr; ibv_pd * pd = nullptr; ibv_cq * cq = nullptr; ibv_qp * qp = nullptr;
    ibv_mr * mr = nullptr; char * buf = nullptr; size_t slot = 0; int nslot = 2; bool recv_side = false;
    struct wire { uint32_t qpn, psn; uint16_t lid; uint8_t pad[6]; };
    bool init(int tcp_fd, bool is_recv, size_t max_msg, int slots = 2) {
        nslot = slots; recv_side = is_recv; slot = (max_msg + 4095) & ~(size_t) 4095;
        int n = 0; ibv_device ** dl = ibv_get_device_list(&n);
        if (!dl || n == 0) return false;
        int k = 0; if (const char * dn = getenv("GGML_RDMA_DEV")) for (int i = 0; i < n; i++) if (!strcmp(ibv_get_device_name(dl[i]), dn)) k = i;
        ctx = ibv_open_device(dl[k]); ibv_free_device_list(dl);
        if (!ctx || !(pd = ibv_alloc_pd(ctx))) return false;
        const int port = getenv("GGML_RDMA_PORT") ? atoi(getenv("GGML_RDMA_PORT")) : 1;
        ibv_port_attr pa; if (ibv_query_port(ctx, port, &pa)) return false;
        if (posix_memalign((void **) &buf, 4096, slot * nslot) != 0) return false;
        mr = ibv_reg_mr(pd, buf, slot * nslot, IBV_ACCESS_LOCAL_WRITE);
        cq = ibv_create_cq(ctx, std::max(64, nslot + 16), nullptr, nullptr, 0);
        if (!mr || !cq) { fprintf(stderr, "verbs: reg_mr/create_cq failed (%s)\n", strerror(errno)); return false; }
        ibv_qp_init_attr qa{}; qa.send_cq = cq; qa.recv_cq = cq; qa.qp_type = IBV_QPT_RC;
        qa.cap.max_send_wr = 16; qa.cap.max_recv_wr = std::max(16, nslot + 2); qa.cap.max_send_sge = 1; qa.cap.max_recv_sge = 1;
        if (!(qp = ibv_create_qp(pd, &qa))) return false;
        ibv_qp_attr a{}; a.qp_state = IBV_QPS_INIT; a.pkey_index = 0; a.port_num = port; a.qp_access_flags = 0;
        if (ibv_modify_qp(qp, &a, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS)) return false;
        if (recv_side) for (int i = 0; i < nslot; i++) if (!post_recv(i)) return false;
        wire me{}, peer{}; me.qpn = qp->qp_num; me.psn = (uint32_t) (lrand48() & 0xffffff); me.lid = pa.lid;
        send_all(tcp_fd, &me, sizeof me); recv_all(tcp_fd, &peer, sizeof peer);
        a = {}; a.qp_state = IBV_QPS_RTR; a.path_mtu = pa.active_mtu; a.dest_qp_num = peer.qpn; a.rq_psn = peer.psn;
        a.max_dest_rd_atomic = 1; a.min_rnr_timer = 1; a.ah_attr.dlid = peer.lid; a.ah_attr.port_num = port;
        if (ibv_modify_qp(qp, &a, IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
                          IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER)) return false;
        a = {}; a.qp_state = IBV_QPS_RTS; a.timeout = 14; a.retry_cnt = 7; a.rnr_retry = 7; a.sq_psn = me.psn; a.max_rd_atomic = 1;
        if (ibv_modify_qp(qp, &a, IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN |
                          IBV_QP_MAX_QP_RD_ATOMIC)) return false;
        char b = 1; send_all(tcp_fd, &b, 1); recv_all(tcp_fd, &b, 1);   // both ends at RTS before the first send
        return true;
    }
    bool post_recv(int i) {
        ibv_sge sg = { (uintptr_t) (buf + (size_t) i * slot), (uint32_t) slot, mr->lkey };
        ibv_recv_wr wr{}, * bad = nullptr; wr.wr_id = (uint64_t) i; wr.sg_list = &sg; wr.num_sge = 1;
        return ibv_post_recv(qp, &wr, &bad) == 0;
    }
    ibv_wc poll1() {
        ibv_wc wc{};
        for (;;) {
            const int r = ibv_poll_cq(cq, 1, &wc);
            if (r < 0) { fprintf(stderr, "verbs: poll_cq failed\n"); exit(1); }
            if (r == 1) {
                if (wc.status != IBV_WC_SUCCESS) { fprintf(stderr, "verbs: completion error %s\n", ibv_wc_status_str(wc.status)); exit(1); }
                return wc;
            }
        }
    }
    int sidx = 0;
    void send(const std::vector<char> & m) {   // one message, from one of two registered slots (the sender thread's)
        if (m.size() > slot) { fprintf(stderr, "verbs: message of %zu bytes > slot %zu\n", m.size(), slot); exit(1); }
        char * d = buf + (size_t) sidx * slot; memcpy(d, m.data(), m.size());
        ibv_sge sg = { (uintptr_t) d, (uint32_t) m.size(), mr->lkey };
        ibv_send_wr wr{}, * bad = nullptr; wr.wr_id = (uint64_t) sidx; wr.sg_list = &sg; wr.num_sge = 1;
        wr.opcode = IBV_WR_SEND; wr.send_flags = IBV_SEND_SIGNALED;
        if (ibv_post_send(qp, &wr, &bad)) { fprintf(stderr, "verbs: post_send failed\n"); exit(1); }
        poll1();   // completed: the slot can be reused (two slots would allow one more in flight; the sender thread overlaps already)
    }
    void recv(std::vector<char> & m) {
        const ibv_wc wc = poll1();
        const int i = (int) wc.wr_id;
        m.assign(buf + (size_t) i * slot, buf + (size_t) i * slot + wc.byte_len);
        if (!post_recv(i)) { fprintf(stderr, "verbs: post_recv failed\n"); exit(1); }
    }
};
static vlink * g_vup = nullptr;
static void vsend(const std::vector<char> & m) { g_vdown->send(m); }
#endif

template <typename... A> static std::vector<char> pack(const A &... parts) {
    std::vector<char> m;
    auto add = [&](const void * p, size_t n) { m.insert(m.end(), (const char *) p, (const char *) p + n); };
    (add(parts.first, parts.second), ...);
    return m;
}   // kind 1: batch (tokens, then rows if the receiver is not stage 0); 2: token; 3: end; 4: decode group (seq[n], pos[n], tok[n],
    // then rows): one token of each of n sequences in one llama_process call; 5: the group's tokens back to stage 0 (seq[n], tok[n])

// logits hash for the equality check: FNV-1a over 64-bit words. p012: the byte-wise version cost 4.6 ms per token over the 248k
// logits, on the last stage, which made that stage the decode bottleneck (busy 99% vs 36-42% for the others)
// p013: still 1.48 ms per token with the hash and std::max_element (one serial multiply chain). Now 8 independent lanes, folded
// at the end, and a 16-lane argmax (first index of the maximum, as max_element)
static uint64_t fnv(const float * x, size_t n) {
    const uint64_t B = 1469598103934665603ull, Pm = 1099511628211ull;
    const uint64_t * w = (const uint64_t *) x; const size_t nw = n / 2;
    uint64_t h[8]; for (int l = 0; l < 8; l++) h[l] = B ^ (uint64_t) l;
    size_t i = 0;
    for (; i + 8 <= nw; i += 8) for (int l = 0; l < 8; l++) { h[l] ^= w[i + l]; h[l] *= Pm; }
    for (; i < nw; i++) { h[0] ^= w[i]; h[0] *= Pm; }
    if (n & 1) { uint32_t t; memcpy(&t, x + n - 1, 4); h[1] ^= t; h[1] *= Pm; }
    uint64_t r = B; for (int l = 0; l < 8; l++) { r ^= h[l]; r *= Pm; }
    return r;
}
static llama_token argmax(const float * x, int n) {
    if (n < 16) return (llama_token) (std::max_element(x, x + n) - x);
    float m[16]; for (int l = 0; l < 16; l++) m[l] = x[l];
    int i = 16;
    for (; i + 16 <= n; i += 16) for (int l = 0; l < 16; l++) m[l] = x[i + l] > m[l] ? x[i + l] : m[l];
    float mx = m[0]; for (int l = 1; l < 16; l++) mx = m[l] > mx ? m[l] : mx;
    for (; i < n; i++) mx = x[i] > mx ? x[i] : mx;
    for (int j = 0; j < n; j++) if (x[j] == mx) return j;
    return 0;
}

// Per-stage prompt cache (PIPE_CACHE=<directory on the node's SSD>): each stage keeps its own layers' state of a prompt in one file.
// A prompt counts as cached only if every stage has a valid file: stage 0 sends a probe round the ring and each stage ANDs in its
// result, so a file lost, cut short or damaged on one node means a normal prefill. Files appear by rename after fsync
struct cache_head { char magic[8]; uint64_t key, model; int32_t l0, l1, n_tok, next; uint64_t size, data_hash, head_hash; };
static uint64_t hash_bytes(const void * p, size_t n) {
    uint64_t h = fnv((const float *) p, n / 4); uint32_t t = 0; memcpy(&t, (const char *) p + n / 4 * 4, n % 4);
    return (h ^ t ^ n) * 1099511628211ull;
}
struct stage_cache {
    std::string dir; uint64_t model = 0; int l0 = 0, l1 = 0, n_tok = 0; size_t bytes = 0;
    bool on() const { return !dir.empty(); }
    std::string path(uint64_t key) const { char b[96]; snprintf(b, sizeof b, "/pipe-%016llx-%d-%d.bin", (unsigned long long) key, l0, l1); return dir + b; }
    static uint64_t hh(cache_head h) { h.head_hash = 0; return hash_bytes(&h, sizeof h); }
    // maps the file and checks everything; nullptr if anything is off. The caller unmaps len bytes
    const char * open_valid(uint64_t key, size_t & len) const {
        const int fd = open(path(key).c_str(), O_RDONLY); if (fd < 0) return nullptr;
        struct stat st; cache_head h; const char * m = nullptr;
        if (fstat(fd, &st) == 0 && (size_t) st.st_size > sizeof h) {
            len = st.st_size; void * v = mmap(nullptr, len, PROT_READ, MAP_PRIVATE | MAP_POPULATE, fd, 0); if (v != MAP_FAILED) m = (const char *) v;
        }
        close(fd); if (!m) return nullptr;
        memcpy(&h, m, sizeof h);
        if (memcmp(h.magic, "PIPEC01", 8) != 0 || h.head_hash != hh(h) || h.key != key || h.model != model || h.l0 != l0 || h.l1 != l1 || h.n_tok != n_tok ||
            h.size + sizeof h != len || h.data_hash != hash_bytes(m + sizeof h, h.size)) { munmap((void *) m, len); return nullptr; }
        return m;
    }
    bool probe(uint64_t key) const { size_t len = 0; const char * m = open_valid(key, len); if (m) munmap((void *) m, len); return m != nullptr; }
    bool load(llama_context * ctx, uint64_t key, int q, int32_t & next) {
        size_t len = 0; const char * m = open_valid(key, len); if (!m) return false;
        cache_head h; memcpy(&h, m, sizeof h); next = h.next;
        const bool ok = llama_state_seq_set_data(ctx, (const uint8_t *) m + sizeof h, h.size, q) == h.size;
        munmap((void *) m, len); if (ok) bytes += h.size; return ok;
    }
    bool save(llama_context * ctx, uint64_t key, int q, int32_t next) {
        const size_t size = llama_state_seq_get_size(ctx, q), len = size + sizeof(cache_head); if (size == 0) return false;
        const std::string fin = path(key), tmp = fin + ".tmp";
        const int fd = open(tmp.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600); if (fd < 0) return false;
        // posix_fallocate: a full disk is an error here, not a SIGBUS in the mapping
        void * v = posix_fallocate(fd, 0, len) == 0 ? mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0) : MAP_FAILED;
        bool ok = v != MAP_FAILED;
        if (ok) {
            char * m = (char *) v; ok = llama_state_seq_get_data(ctx, (uint8_t *) m + sizeof(cache_head), size, q) == size;
            cache_head h{}; memcpy(h.magic, "PIPEC01", 8); h.key = key; h.model = model; h.l0 = l0; h.l1 = l1; h.n_tok = n_tok; h.next = next; h.size = size;
            h.data_hash = hash_bytes(m + sizeof h, size); h.head_hash = hh(h); memcpy(m, &h, sizeof h);
            ok = msync(v, len, MS_SYNC) == 0 && ok; munmap(v, len);
        }
        ok = fsync(fd) == 0 && ok; close(fd);
        ok = ok && rename(tmp.c_str(), fin.c_str()) == 0;
        if (!ok) unlink(tmp.c_str());
        else { const int d = open(dir.c_str(), O_RDONLY | O_DIRECTORY); if (d >= 0) { fsync(d); close(d); } bytes += size; }
        return ok;
    }
};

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

    // groups of sequences alternate on a stage: keep a graph for each (p020: a rebuild costs 4.5 ms per 4-token call on 40 layers)
    setenv("LLAMA_GRAPH_CACHE", "8", 0);
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    // a stage holds only its own layers' weights (p015: every stage loaded and repacked all 40 layers, so P=16 and P=32 ran
    // out of memory on 4 stages). The other layers go to the plain CPU buffer type, which under mmap is a view of the file:
    // never repacked or copied, and not touched, so only page cache (reclaimable). PIPE_WEIGHTS=0: load everything, as before
    std::string skip_pat; std::vector<llama_model_tensor_buft_override> ov;
    if (S > 1 && !(getenv("PIPE_WEIGHTS") && atoi(getenv("PIPE_WEIGHTS")) == 0)) {
        const int l0 = s == 0 ? 0 : cuts[s - 1], l1 = last ? 1 << 30 : cuts[s];
        std::string alt;
        for (int il = 0; il < 64; il++) if (il < l0 || il >= l1) { if (!alt.empty()) alt += "|"; alt += std::to_string(il); }
        ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (!alt.empty() && cpu) {
            skip_pat = "!^blk\\.(" + alt + ")\\.";
            ov.push_back({ skip_pat.c_str(), ggml_backend_dev_buffer_type(cpu) });
            ov.push_back({ nullptr, nullptr });
            mp.tensor_buft_overrides = ov.data();
            mp.load_mode = LLAMA_LOAD_MODE_MMAP;
        }
    }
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
    // PIPE_SEQS=P: P sequences, each with its own prompt (the file's tokens shifted by 977 per sequence), decoded with P tokens in
    // flight on the ring, so the stages work on different sequences at once in decode too. A sequence's tokens and hashes do
    // not depend on P (each its own KV stream)
    const int P = std::max(1, getenv("PIPE_SEQS") ? atoi(getenv("PIPE_SEQS")) : 1);
    cp.n_ctx = (uint32_t) P * (n_prompt + n_gen + 16); cp.n_batch = n_batch; cp.n_ubatch = n_batch;
    // PIPE_HASH=0: no logits hash (tokens only), as in production; PIPE_UNIFIED=1: one KV buffer for all sequences
    const bool hash_on = !(getenv("PIPE_HASH") && atoi(getenv("PIPE_HASH")) == 0);
    cp.kv_unified = getenv("PIPE_UNIFIED") && atoi(getenv("PIPE_UNIFIED")) != 0;
    cp.n_threads = threads; cp.n_threads_batch = threads; cp.n_seq_max = P;
    if (S > 1) { cp.pipe_layer_begin = s == 0 ? 0 : cuts[s - 1]; cp.pipe_layer_end = last ? -1 : cuts[s]; }
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "context failed\n"); return 1; }
    llama_batch_ext * b = llama_batch_ext_init(ctx);
    {   // resident memory of this stage after load and context creation (anonymous = repacked weights, KV, buffers)
        FILE * f = fopen("/proc/self/status", "r"); char ln[256]; long an = -1, fl = -1;
        while (f && fgets(ln, sizeof ln, f)) { sscanf(ln, "RssAnon: %ld", &an); sscanf(ln, "RssFile: %ld", &fl); }
        if (f) fclose(f);
        fprintf(stderr, "MEM stage %d: RssAnon %.0f MB RssFile %.0f MB\n", s, an / 1024.0, fl / 1024.0);
    }

    const int ret_logits = getenv("PIPE_LOGITS") && S > 1 ? atoi(getenv("PIPE_LOGITS")) : 0;
    // ring: listen on port+s, connect to the next stage, accept the previous one
    int up = -1, down = -1; sender tx;
    if (S > 1) {
        int lfd = listen_on(port + s);
        down = connect_to(hosts[(s + 1) % S], port + (s + 1) % S);
        up = accept(lfd, nullptr, nullptr); if (up < 0) die("accept"); tune(up); close(lfd);
#ifdef PIPE_RDMA
        const char * lk = getenv("PIPE_LINK");
        if (!lk || strcmp(lk, "tcp") != 0) {
            // the largest message: a batch of n_batch tokens with their rows
            const size_t max_msg = sizeof(hdr) + sizeof(int32_t) * n_batch + sizeof(float) * (size_t) n_batch * n_embd_out + 64;
            // order: every stage sets up its down edge (it connected to the next stage) and then its up edge; the peer of a
            // down edge sets up the same edge as its up edge, so stage 0 starts with down and the others with up
            static vlink vd, vu;
            bool ok = true;
            // the return edge (last stage -> stage 0) carries only tokens, at most one per sequence outstanding. Stage 0 reads none
            // until all prompt chunks are out, so that edge needs a buffer per sequence: with 2, the third finished prompt blocked
            // the last stage, the ring filled up and stage 0 never got to its reads (p014, p015, p017: P >= 16 hung until the timeout)
            const size_t ret_msg = sizeof(hdr) + 2 * sizeof(int32_t) * (size_t) P + 64 + (ret_logits ? sizeof(float) * (size_t) n_vocab : 0);
            if (s == 0) { ok = vd.init(down, false, max_msg) && vu.init(up, true, ret_msg, P + 4); }
            else        { ok = vu.init(up, true, max_msg) && vd.init(down, false, last ? ret_msg : max_msg); }
            if (!ok) { fprintf(stderr, "stage %d: verbs setup failed (%s); PIPE_LINK=tcp to run over TCP\n", s, strerror(errno)); exit(1); }
            g_vdown = &vd; g_vup = &vu;
            fprintf(stderr, "stage %d: verbs ring (RC SEND, %.1f MB slots)\n", s, vd.slot / 1e6);
        }
#endif
        tx.start(down);
        fprintf(stderr, "stage %d/%d on %s: layers [%d, %d), ring up, row %zu bytes\n", s, S, hosts[s].c_str(), cp.pipe_layer_begin, cp.pipe_layer_end, sizeof(float) * (size_t) n_embd_out);
    }

    stage_cache pc;
    if (const char * d = getenv("PIPE_CACHE")) {
        pc.dir = d; mkdir(d, 0700); pc.l0 = s == 0 ? 0 : cuts[s - 1]; pc.l1 = last ? -1 : cuts[s]; pc.n_tok = n_prompt;
        // the model: size and first MB (tensor table and metadata)
        std::ifstream f(argv[1], std::ios::binary | std::ios::ate); std::vector<char> mb(1 << 20); const uint64_t sz = f.tellg();
        f.seekg(0); f.read(mb.data(), mb.size()); pc.model = hash_bytes(mb.data(), mb.size()) ^ sz;
    }
    // cache messages, header only: kind 6 save, 7 probe, 8 load, 9 clear; key in pos0 and step, pad = every stage so far succeeded
    auto cache_op = [&](hdr & h, int32_t & next) {
        const uint64_t key = ((uint64_t) (uint32_t) h.pos0 << 32) | (uint32_t) h.step;
        bool ok = true;
        if      (h.kind == 6) ok = pc.save(ctx, key, h.seq, next);
        else if (h.kind == 7) ok = h.pad && pc.probe(key);
        else if (h.kind == 8) ok = h.pad && pc.load(ctx, key, h.seq, next);
        else if (h.kind == 9) llama_memory_seq_rm(llama_get_memory(ctx), h.seq, -1, -1);
        h.pad = h.pad && ok;
    };
    // PIPE_LOGITS=1: the last stage returns each token's full logits (one message per sequence, kind 5 with n = 1), as a server on
    // stage 0 with its own samplers needs; stage 0 takes the greedy token and, PIPE_LOGITS=2, also times a usual sampler chain
    double t_comp = 0, t_wait = 0, t_send = 0; size_t bytes_out = 0;
    const double T00 = now_ms();
    // one message from the previous stage: the header, then its payload (kind 1: tokens, then rows for a stage > 0; kind 2: a token)
    std::vector<char> msg;
    auto read_msg = [&](hdr & h) -> const char * {
#ifdef PIPE_RDMA
        if (g_vup) { g_vup->recv(msg); memcpy(&h, msg.data(), sizeof h); return msg.data() + sizeof h; }
#endif
        recv_all(up, &h, sizeof h);
        const size_t rw = s > 0 ? sizeof(float) * (size_t) h.n * n_embd_out : 0;
        const size_t n = h.kind == 1 ? sizeof(int32_t) * h.n + rw : h.kind == 4 ? 3 * sizeof(int32_t) * h.n + rw :
                         h.kind == 5 ? 2 * sizeof(int32_t) * h.n + (ret_logits ? sizeof(float) * (size_t) n_vocab : 0) : h.kind == 2 ? sizeof(llama_token) : 0;
        msg.resize(n); if (n) recv_all(up, msg.data(), n);
        return msg.data();
    };
    rusage ru0{}; bool ru_set = false;
    std::vector<float> rows; std::vector<llama_token> tok; std::vector<int32_t> gseq, gpos; std::vector<llama_token> gout;
    // one batch through this stage: decode, then pass it on (rows to the next stage, or the greedy token back to stage 0).
    // kind 4 (a decode group): token i belongs to sequence seqs[i] at position poss[i]; every token has an output, and the last
    // stage leaves the group's tokens in gout and sends them back as one kind 5 message
    auto step = [&](const hdr & h, const llama_token * toks, const float * in_rows, const int32_t * seqs = nullptr, const int32_t * poss = nullptr) -> llama_token {
        const double t_prep0 = now_ms();   // batch building (and the state rows) before llama_process
        const bool multi = h.kind == 4;
        llama_batch_ext_clear(b);
        for (int i = 0; i < h.n; i++) {
            const int idx = llama_batch_ext_add_token(b, multi ? seqs[i] : h.seq, toks[i]);
            const llama_pos p = multi ? poss[i] : h.pos0 + i; llama_batch_ext_set_pos(b, idx, &p);
            if (in_rows) { llama_embd e = { in_rows + (size_t) i * n_embd_out, 1, (size_t) n_embd_out }; llama_batch_ext_set_embd_state(b, idx, e); }
            if (multi || i == h.n - 1) llama_batch_ext_set_output_logits(b, idx, true);
        }
        double t0 = now_ms();
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b) != 0) { fprintf(stderr, "stage %d decode failed\n", s); exit(1); }
        t_comp += now_ms() - t0;
        static const int plog_lv = getenv("PIPE_LOG") ? atoi(getenv("PIPE_LOG")) : 0;
        const bool plog = plog_lv > 0;
        const double t_c1 = now_ms(), t_c0 = t0;
        // page faults and preemptions over the decode phase (from the first decode step to the end)
        if (!ru_set && (h.n == 1 || multi) && h.step >= 0) { getrusage(RUSAGE_SELF, &ru0); ru_set = true; }
        const bool dlog = h.n == 1 || multi;   // a decode step (one token, or one per sequence of a group)
        if (plog && !dlog) fprintf(stderr, "STEP stage %d seq %d pos %d n %d: compute %.1f ms (at %.1f ms)\n", s, h.seq, h.pos0, h.n, now_ms() - t0, now_ms() - T00);
        if (!last) {
            rows.resize((size_t) h.n * n_embd_out);
            for (int i = 0; i < h.n; i++) memcpy(rows.data() + (size_t) i * n_embd_out, llama_get_embeddings_nextn_ith(ctx, i), sizeof(float) * n_embd_out);
            t0 = now_ms();
            if (multi) tx.put(pack(std::make_pair((const void *) &h, sizeof h), std::make_pair((const void *) seqs, sizeof(int32_t) * h.n),
                                   std::make_pair((const void *) poss, sizeof(int32_t) * h.n), std::make_pair((const void *) toks, sizeof(int32_t) * h.n),
                                   std::make_pair((const void *) rows.data(), sizeof(float) * rows.size())), true);
            else tx.put(pack(std::make_pair((const void *) &h, sizeof h), std::make_pair((const void *) toks, sizeof(int32_t) * h.n),
                        std::make_pair((const void *) rows.data(), sizeof(float) * rows.size())));
            t_send += now_ms() - t0; bytes_out += sizeof(float) * rows.size();   // t_send: time the stage was held up by sending
            // PIPE_LOG=2: one line per decode step: compute, then the stream rows out (extract + hand to the link), ms
            if (plog_lv >= 2 && dlog) fprintf(stderr, "DSTEP stage %d seq %d step %d: prep %.3f compute %.3f out %.3f at %.3f\n", s, h.seq, h.step, t_c0 - t_prep0, t_c1 - t_c0, now_ms() - t_c1, t_c0 - T00);
            return -1;
        }
        if (multi) {
            gout.resize(h.n);
            for (int i = 0; i < h.n; i++) {
                const float * lg = llama_get_logits_ith(ctx, i);
                if (ret_logits) {   // no hash or argmax here: stage 0 does them
                    hdr r = { 5, 1, 0, h.step, h.seq, 0 }; const llama_token none = -1;
                    tx.put(pack(std::make_pair((const void *) &r, sizeof r), std::make_pair((const void *) &seqs[i], sizeof(int32_t)),
                                std::make_pair((const void *) &none, sizeof none), std::make_pair((const void *) lg, sizeof(float) * n_vocab)), true);
                    continue;
                }
                gout[i] = argmax(lg, n_vocab);
                printf("TOK %d %d %d %016llx\n", seqs[i], h.step, gout[i], (unsigned long long) (hash_on ? fnv(lg, n_vocab) : 0));
            }
            if (plog_lv >= 2) fprintf(stderr, "DSTEP stage %d seq %d step %d: prep %.3f compute %.3f out %.3f at %.3f\n", s, h.seq, h.step, t_c0 - t_prep0, t_c1 - t_c0, now_ms() - t_c1, t_c0 - T00);
            if (S > 1 && !ret_logits) { hdr r = { 5, h.n, 0, h.step, h.seq, 0 };
                tx.put(pack(std::make_pair((const void *) &r, sizeof r), std::make_pair((const void *) seqs, sizeof(int32_t) * h.n), std::make_pair((const void *) gout.data(), sizeof(llama_token) * h.n))); }
            return gout[0];
        }
        const float * lg = llama_get_logits_ith(ctx, h.n - 1);
        const llama_token t = argmax(lg, n_vocab);
        if (h.step < -1) return t;   // a prompt chunk before the last: nothing to report or send back
        printf("TOK %d %d %d %016llx\n", h.seq, h.step, t, (unsigned long long) (hash_on ? fnv(lg, n_vocab) : 0));
        if (plog_lv >= 2 && dlog) fprintf(stderr, "DSTEP stage %d seq %d step %d: prep %.3f compute %.3f out %.3f at %.3f\n", s, h.seq, h.step, t_c0 - t_prep0, t_c1 - t_c0, now_ms() - t_c1, t_c0 - T00);
        if (S > 1) { hdr r = { 2, 1, 0, h.step, h.seq, 0 }; tx.put(pack(std::make_pair((const void *) &r, sizeof r), std::make_pair((const void *) &t, sizeof t))); }
        return t;
    };

    const double T0 = now_ms(); double t_pp = 0, t_tg = 0;
    if (first) {
        // prompt chunks go out back to back; the stages overlap. The prompt's last chunk is step -1 (its token: the first)
        std::vector<std::vector<llama_token>> pr(P);
        for (int q = 0; q < P; q++) {
            pr[q].resize(n_prompt);
            for (int i = 0; i < n_prompt; i++) pr[q][i] = prompt[(i + 977 * q) % n_prompt];
        }
        std::vector<llama_token> t(P, -1);
        // one cache operation for the sequences in qs, all in flight on the ring at once; ok[q] = it succeeded on every stage
        std::vector<char> hit(P, 0);
        auto ring_op = [&](int kind, const std::vector<int> & qs, std::vector<char> & okv) {
            for (int q : qs) {
                const uint64_t key = hash_bytes(pr[q].data(), sizeof(llama_token) * n_prompt);
                hdr h = { kind, 0, (int) (uint32_t) (key >> 32), (int) (uint32_t) key, q, 1 };
                cache_op(h, t[q]);
                if (S == 1) okv[q] = h.pad != 0; else tx.put(pack(std::make_pair((const void *) &h, sizeof h)));
            }
            if (S > 1) for (size_t i = 0; i < qs.size(); i++) {
                hdr r; read_msg(r); if (r.kind != kind) { fprintf(stderr, "stage 0: expected cache reply %d, got kind %d\n", kind, r.kind); exit(1); }
                okv[r.seq] = r.pad != 0;
            }
        };
        if (pc.on()) {
            std::vector<int> all(P), have, bad; for (int q = 0; q < P; q++) all[q] = q;
            const double tc0 = now_ms(); ring_op(7, all, hit); const double tc1 = now_ms();
            for (int q : all) if (hit[q]) have.push_back(q);
            ring_op(8, have, hit);
            for (int q : have) if (!hit[q]) bad.push_back(q);
            std::vector<char> dummy(P, 0); ring_op(9, bad, dummy);
            printf("CACHE %d of %d prompts restored on all stages (probe %.0f ms, load %.0f ms), %zu failed to load\n", (int) (have.size() - bad.size()), P, tc1 - tc0, now_ms() - tc1, bad.size());
        }
        for (int q = 0; q < P; q++) {
            if (hit[q]) continue;
            for (int p = 0; p < n_prompt; p += n_batch) {
                const int n = std::min(n_batch, n_prompt - p);
                hdr h = { 1, n, p, p + n >= n_prompt ? -1 : -2, q, 0 };
                const llama_token x = step(h, pr[q].data() + p, nullptr);
                if (S == 1) t[q] = x;
            }
        }
        auto wait_tok = [&](int & q, int & g) {
            hdr r; double t0 = now_ms(); const char * pl = read_msg(r); llama_token x; memcpy(&x, pl, sizeof x); t_wait += now_ms() - t0;
            q = r.seq; g = r.step; return x;
        };
        if (S > 1) for (int k = 0; k < P; k++) if (!hit[k]) { int q, g; const llama_token x = wait_tok(q, g); t[q] = x; }
        t_pp = now_ms() - T0;
        if (pc.on()) {
            std::vector<int> miss; std::vector<char> ok(P, 0); for (int q = 0; q < P; q++) if (!hit[q]) miss.push_back(q);
            const double tc = now_ms(); if (!miss.empty()) ring_op(6, miss, ok);
            int n = 0; for (int q : miss) n += ok[q];
            printf("CACHE saved %d of %zu prompts on all stages in %.0f ms\n", n, miss.size(), now_ms() - tc);
        }
        const double T1 = now_ms();
        // PIPE_GROUPS=G (default P): the P sequences go in G groups of P/G; a group's tokens go through each stage in one
        // llama_process call (kind 4), and the G groups are the steps in flight on the ring
        // default (p014): one node G=1 (all sequences in one call: 144 tok/s at P=8 vs 66 one call per token); stages G = the
        // largest divisor of P up to S (one group per stage in flight: P=8 on 4 stages, G=4 232 tok/s vs G=8 190, G=2 184)
        int Gd = 1; if (S > 1) for (int g = 1; g <= std::min(P, S); g++) if (P % g == 0) Gd = g;
        const int G = getenv("PIPE_GROUPS") ? std::max(1, std::min(P, atoi(getenv("PIPE_GROUPS")))) : Gd;
        if (P % G != 0) { fprintf(stderr, "PIPE_GROUPS %d does not divide PIPE_SEQS %d\n", G, P); exit(1); }
        const int m = P / G;
        auto group = [&](int k, int g) {   // group k's step g
            gseq.resize(m); gpos.resize(m); tok.resize(m);
            for (int j = 0; j < m; j++) { gseq[j] = k * m + j; gpos[j] = n_prompt + g; tok[j] = t[k * m + j]; }
            hdr h = { 4, m, 0, g, k, 0 };
            step(h, tok.data(), nullptr, gseq.data(), gpos.data());
            if (S == 1) for (int j = 0; j < m; j++) t[k * m + j] = gout[j];
        };
        if (m > 1) {
            if (S == 1) { for (int g = 0; g < n_gen; g++) for (int k = 0; k < G; k++) group(k, g); }
            else {
                for (int k = 0; k < G; k++) group(k, 0);
                std::vector<int> got(G, 0); double t_smp = 0, t_arg = 0; long n_smp = 0;
                llama_sampler * chain = nullptr; std::vector<llama_token_data> cand;
                if (ret_logits == 2) {
                    chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                    llama_sampler_chain_add(chain, llama_sampler_init_top_k(40)); llama_sampler_chain_add(chain, llama_sampler_init_top_p(0.95f, 1));
                    llama_sampler_chain_add(chain, llama_sampler_init_min_p(0.05f, 1)); llama_sampler_chain_add(chain, llama_sampler_init_temp(0.8f));
                    llama_sampler_chain_add(chain, llama_sampler_init_dist(1)); cand.resize(n_vocab);
                }
                for (int done = 0; ret_logits && done < P * n_gen; done++) {
                    hdr r; double t0 = now_ms(); const char * pl = read_msg(r); t_wait += now_ms() - t0;
                    if (r.kind != 5) { fprintf(stderr, "stage 0: expected logits, got kind %d\n", r.kind); exit(1); }
                    int32_t q; memcpy(&q, pl, sizeof q); const float * lg = (const float *) (pl + 2 * sizeof(int32_t));
                    const double t2 = now_ms(); t[q] = argmax(lg, n_vocab); const double t3 = now_ms(); t_arg += t3 - t2;
                    printf("TOK %d %d %d %016llx\n", q, r.step, t[q], (unsigned long long) (hash_on ? fnv(lg, n_vocab) : 0));
                    if (chain) {
                        const double t4 = now_ms();
                        // PIPE_PREFILTER=0: the whole vocabulary as candidates (p023: 0.75 ms per token)
                        static const bool pre = !(getenv("PIPE_PREFILTER") && atoi(getenv("PIPE_PREFILTER")) == 0);
                        static std::vector<int> ids; static std::vector<float> tmp; ids.clear(); size_t nc = n_vocab;
                        if (pre && topk_prefilter(lg, n_vocab, 40, ids, tmp)) { nc = ids.size(); for (size_t i = 0; i < nc; i++) cand[i] = { ids[i], lg[ids[i]], 0.0f }; }
                        else for (int i = 0; i < n_vocab; i++) cand[i] = { i, lg[i], 0.0f };
                        llama_token_data_array ca = { cand.data(), nc, -1, false }; llama_sampler_apply(chain, &ca);
                        t_smp += now_ms() - t4;
                    }
                    n_smp++;
                    if (++got[r.seq] == m) { got[r.seq] = 0; if (r.step + 1 < n_gen) group(r.seq, r.step + 1); }
                }
                if (ret_logits) fprintf(stderr, "SAMPLE stage 0: per token argmax %.3f ms, sampler chain %.3f ms\n", t_arg / std::max(1L, n_smp), t_smp / std::max(1L, n_smp));
                if (chain) llama_sampler_free(chain);
                for (int done = 0; !ret_logits && done < G * n_gen; done++) {
                    hdr r; double t0 = now_ms(); const char * pl = read_msg(r); t_wait += now_ms() - t0;
                    if (r.kind != 5) { fprintf(stderr, "stage 0: expected a group's tokens, got kind %d\n", r.kind); exit(1); }
                    const int32_t * sq = (const int32_t *) pl; const llama_token * tk = (const llama_token *) (pl + sizeof(int32_t) * r.n);
                    for (int j = 0; j < r.n; j++) t[sq[j]] = tk[j];
                    if (r.step + 1 < n_gen) group(r.seq, r.step + 1);
                }
            }
        } else if (S == 1) {
            for (int g = 0; g < n_gen; g++) for (int q = 0; q < P; q++) { hdr h = { 1, 1, n_prompt + g, g, q, 0 }; t[q] = step(h, &t[q], nullptr); }
        } else {
            // P steps in flight: each returning token goes straight back in as that sequence's next step
            for (int q = 0; q < P; q++) { hdr h = { 1, 1, n_prompt, 0, q, 0 }; step(h, &t[q], nullptr); }
            for (int done = 0; done < P * n_gen; done++) {
                int q, g; const llama_token x = wait_tok(q, g); t[q] = x;
                if (g + 1 < n_gen) { hdr h = { 1, 1, n_prompt + g + 1, g + 1, q, 0 }; step(h, &t[q], nullptr); }
            }
        }
        t_tg = now_ms() - T1;
        if (S > 1) { hdr e = { 3, 0, 0, 0, 0, 0 }; tx.put(pack(std::make_pair((const void *) &e, sizeof e))); }
        printf("RESULT stages %d, sequences %d in %d groups: prefill %d tokens %.1f ms (%.1f tok/s, end to end), decode %.2f ms per step, %.1f tok/s over the %d sequences (%d steps)\n",
               S, P, G, P * n_prompt, t_pp, P * n_prompt * 1000.0 / t_pp, t_tg / std::max(1, n_gen), P * n_gen * 1000.0 / std::max(1e-9, t_tg), P, n_gen);
    } else {
        for (;;) {
            hdr h; double t0 = now_ms(); const char * pl = read_msg(h);
            if (h.kind == 3) { if (!last) tx.put(pack(std::make_pair((const void *) &h, sizeof h))); break; }
            if (h.kind >= 6) { int32_t next = -1; cache_op(h, next); tx.put(pack(std::make_pair((const void *) &h, sizeof h))); continue; }
            const int nh = h.kind == 4 ? 3 : 1;   // int32 arrays before the rows: tok, or seq, pos, tok
            if (h.kind == 4) { gseq.assign((const int32_t *) pl, (const int32_t *) pl + h.n); gpos.assign((const int32_t *) pl + h.n, (const int32_t *) pl + 2 * h.n); }
            tok.resize(h.n); memcpy(tok.data(), pl + sizeof(int32_t) * h.n * (nh - 1), sizeof(int32_t) * h.n);
            std::vector<float> in((size_t) h.n * n_embd_out);   // step() reuses rows for the output
            memcpy(in.data(), pl + sizeof(int32_t) * h.n * nh, sizeof(float) * in.size());
            t_wait += now_ms() - t0;
            if (h.kind == 4) step(h, tok.data(), in.data(), gseq.data(), gpos.data()); else step(h, tok.data(), in.data());
        }
    }
    tx.finish();
    if (ru_set) { rusage r1; getrusage(RUSAGE_SELF, &r1);
        fprintf(stderr, "FAULTS stage %d decode: minor %ld major %ld, preempted %ld\n", s, r1.ru_minflt - ru0.ru_minflt, r1.ru_majflt - ru0.ru_majflt, r1.ru_nivcsw - ru0.ru_nivcsw); }
    if (pc.on()) fprintf(stderr, "CACHE stage %d: %.1f MB of state written or read\n", s, pc.bytes / 1e6);
    { const auto pd = llama_perf_context(ctx); fprintf(stderr, "REUSE stage %d: graphs reused %d\n", s, pd.n_reused); }
    fprintf(stderr, "STAGE %d: compute %.1f ms, wait %.1f ms, held up by send %.1f ms; link busy %.1f ms for %.1f MB (%.2f GB/s)%s\n",
            s, t_comp, t_wait, t_send, tx.t_busy, tx.bytes / 1e6, tx.t_busy > 0 ? tx.bytes / 1e6 / tx.t_busy : 0.0, tx.async ? "" : ", inline sends");
    fflush(stdout);
    llama_batch_ext_free(b); llama_free(ctx); llama_model_free(model);
    if (up >= 0) close(up);
    if (down >= 0) close(down);
    return 0;
}

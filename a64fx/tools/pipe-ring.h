#pragma once

// Pipeline ring: what a stage of a pipelined model needs apart from the model itself. Shared by pipe-node (benchmark and equality
// test) and the server front end (PIPELINE-PLAN.md, item 4).
//   sender / vlink   one ring edge each way: InfiniBand verbs (PIPE_RDMA) or TCP
//   pipe_ring        connects the stages into a ring, reads the next message
//   pipe_weights     model parameters so that a stage repacks only its own layers
//   stage_cache      prompt states of one stage on the node's SSD
//   fnv, argmax      logits hash and greedy token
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
static char * vacquire(); static void vpost(size_t n); static void vdrain();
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
    // a message written in place where it is sent from, by the computing threads: acquire(), fill, post(). Messages of put() before it have gone out first
    std::vector<char> dbuf;
    char * acquire(size_t n) {
        if (async) { std::unique_lock<std::mutex> l(mu); cv.wait(l, [&] { return q.empty() && !busy; }); }
#ifdef PIPE_RDMA
        if (g_vdown) { const double t0 = now_ms(); char * p = vacquire(); t_busy += now_ms() - t0; return p; }
#endif
        if (dbuf.size() < n) dbuf.resize(n);
        return dbuf.data();
    }
    void post(size_t n) {
        bytes += n;
#ifdef PIPE_RDMA
        if (g_vdown) { vpost(n); return; }
#endif
        send_all(fd, dbuf.data(), n);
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
        if (async && th.joinable()) { { std::lock_guard<std::mutex> l(mu); stop = true; cv.notify_all(); } th.join(); }
#ifdef PIPE_RDMA
        if (g_vdown) vdrain();
#endif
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
    struct wire { uint32_t qpn, psn; uint16_t lid; uint8_t mtu, pad[5]; };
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
        wire me{}, peer{}; me.qpn = qp->qp_num; me.psn = (uint32_t) (lrand48() & 0xffffff); me.lid = pa.lid; me.mtu = (uint8_t) pa.active_mtu;
        send_all(tcp_fd, &me, sizeof me); recv_all(tcp_fd, &peer, sizeof peer);
        a = {}; a.qp_state = IBV_QPS_RTR; a.path_mtu = peer.mtu && peer.mtu < pa.active_mtu ? (ibv_mtu) peer.mtu : pa.active_mtu; a.dest_qp_num = peer.qpn; a.rq_psn = peer.psn;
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
    int sidx = 0, out = 0;   // the next slot, sends not yet completed
    char * acquire() { while (out >= nslot) { poll1(); out--; } return buf + (size_t) sidx * slot; }   // memory of the next message: written in place, then post()
    void post(size_t n) {
        if (n > slot) { fprintf(stderr, "verbs: message of %zu bytes > slot %zu\n", n, slot); exit(1); }
        ibv_sge sg = { (uintptr_t) (buf + (size_t) sidx * slot), (uint32_t) n, mr->lkey };
        ibv_send_wr wr{}, * bad = nullptr; wr.wr_id = (uint64_t) sidx; wr.sg_list = &sg; wr.num_sge = 1;
        wr.opcode = IBV_WR_SEND; wr.send_flags = IBV_SEND_SIGNALED;
        if (ibv_post_send(qp, &wr, &bad)) { fprintf(stderr, "verbs: post_send failed\n"); exit(1); }
        out++; sidx = (sidx + 1) % nslot;
    }
    void drain() { while (out > 0) { poll1(); out--; } }
    void send(const std::vector<char> & m) {   // one message, from one of two registered slots (the sender thread's)
        if (m.size() > slot) { fprintf(stderr, "verbs: message of %zu bytes > slot %zu\n", m.size(), slot); exit(1); }
        memcpy(acquire(), m.data(), m.size()); post(m.size());
    }
    // the next message: a big one (the rows of a prompt's piece) stays in its slot, which is given back at the next call; the other slot takes the piece that follows meanwhile
    int held = -1;
    const char * recv(std::vector<char> & m) {
        if (held >= 0) { if (!post_recv(held)) { fprintf(stderr, "verbs: post_recv failed\n"); exit(1); } held = -1; }
        const ibv_wc wc = poll1();
        const int i = (int) wc.wr_id;
        if (wc.byte_len >= (1u << 20) && nslot == 2) { held = i; return buf + (size_t) i * slot; }
        m.assign(buf + (size_t) i * slot, buf + (size_t) i * slot + wc.byte_len);
        if (!post_recv(i)) { fprintf(stderr, "verbs: post_recv failed\n"); exit(1); }
        return m.data();
    }
};
static vlink * g_vup = nullptr;
static void vsend(const std::vector<char> & m) { g_vdown->send(m); }
static char * vacquire() { return g_vdown->acquire(); }
static void vpost(size_t n) { g_vdown->post(n); }
static void vdrain() { g_vdown->drain(); }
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

// Messages (hdr::kind): 1 tokens of one sequence (then rows of hidden state, unless the receiver is stage 0); 2 a token back to stage 0;
// 3 end; 4 a decode group (seq[n], pos[n], tok[n], rows); 5 its tokens back (seq[n], tok[n]), or with logits returned one message
// per sequence (seq, tok, n_vocab floats); 6-9 prompt cache save, probe, load, clear (header only)
// Server front end (tools/server/server-pipe.cpp): 10 a batch of any sequences (seq[n], pos[n], tok[n], output[n], rows); 11 the logits
// of one of its outputs back (index in the batch, n_vocab floats); 16 a batch without outputs is through (if its pad asked for it); 12 settings check, 13 memory operation, 14 / 15 save / load a
// sequence state in the stages' memory or SSD (header only; 19 starts a load on all stages, 15 brings its result), 17 drop one, 18 ids of states:
// pad 0: each stage leaves the ones it has, pad 1: drop all others; 20 ids of the checkpoints that the next saved
// state takes along
struct pipe_ring {
    int S = 1, s = 0, n_embd_out = 0, n_logits = 0, up = -1, down = -1; bool rows_in = true;   // rows_in: false: batches come without rows (the nodes of the first stage, if it has several)
    sender tx;
    std::vector<char> msg;

    // listen on port + s, connect to the next stage, accept the previous one. n_seq: sequences that can have a token on the way back;
    // n_logits: floats returned with each token (0: only the token)
    void open(const std::vector<std::string> & hosts, int port, int stage, int n_batch, int n_seq, int n_embd_out_, int n_logits_) {
        S = (int) hosts.size(); s = stage; n_embd_out = n_embd_out_; n_logits = n_logits_;
        int lfd = listen_on(port + s);
        down = connect_to(hosts[(s + 1) % S], port + (s + 1) % S);
        up = accept(lfd, nullptr, nullptr); if (up < 0) die("accept"); tune(up); close(lfd);
#ifdef PIPE_RDMA
        const char * lk = getenv("PIPE_LINK");
        if (!lk || strcmp(lk, "tcp") != 0) {
            // the largest message: a batch of n_batch tokens with their rows
            const size_t max_msg = sizeof(hdr) + 4 * sizeof(int32_t) * n_batch + sizeof(float) * (size_t) n_batch * n_embd_out + 64;
            // order: every stage sets up its down edge (it connected to the next stage) and then its up edge; the peer of a
            // down edge sets up the same edge as its up edge, so stage 0 starts with down and the others with up
            static vlink vd, vu;
            bool ok = true;
            // the return edge (last stage -> stage 0) carries only tokens, at most one per sequence outstanding. Stage 0 reads none
            // until all prompt chunks are out, so that edge needs a buffer per sequence: with 2, the third finished prompt blocked
            // the last stage, the ring filled up and stage 0 never got to its reads (p014, p015, p017: P >= 16 hung until the timeout)
            const size_t ret_msg = sizeof(hdr) + 2 * sizeof(int32_t) * (size_t) n_seq + 64 + sizeof(float) * (size_t) n_logits;
            if (s == 0) { ok = vd.init(down, false, max_msg) && vu.init(up, true, ret_msg, 2 * n_seq + 16); }
            else        { ok = vu.init(up, true, max_msg) && vd.init(down, false, s == S - 1 ? ret_msg : max_msg); }
            if (!ok) { fprintf(stderr, "stage %d: verbs setup failed (%s); PIPE_LINK=tcp to run over TCP\n", s, strerror(errno)); exit(1); }
            g_vdown = &vd; g_vup = &vu;
            fprintf(stderr, "stage %d: verbs ring (RC SEND, %.1f MB slots)\n", s, vd.slot / 1e6);
        }
#endif
        tx.start(down);
    }

    // the next message from the previous stage; the payload stays valid until the next read
    const char * read(hdr & h) {
#ifdef PIPE_RDMA
        if (g_vup) { const char * p = g_vup->recv(msg); memcpy(&h, p, sizeof h); return p + sizeof h; }
#endif
        recv_all(up, &h, sizeof h);
        const size_t rw = s > 0 && rows_in ? sizeof(float) * (size_t) h.n * n_embd_out : 0;
        const size_t n = h.kind == 1 ? sizeof(int32_t) * h.n + rw : h.kind == 4 ? 3 * sizeof(int32_t) * h.n + rw :
                         h.kind == 10 ? 4 * sizeof(int32_t) * h.n + rw : h.kind == 11 ? sizeof(int32_t) + sizeof(float) * (size_t) n_logits :
                         h.kind == 5 ? 2 * sizeof(int32_t) * h.n + sizeof(float) * (size_t) n_logits : h.kind == 2 || h.kind == 22 ? sizeof(llama_token) : h.kind == 23 || h.kind == 25 ? sizeof(llama_token) * (size_t) h.n : h.kind == 26 || h.kind == 28 ? (size_t) h.n :
                         h.kind == 18 || h.kind == 20 ? sizeof(uint64_t) * (size_t) h.n : 0;
        msg.resize(n); if (n) recv_all(up, msg.data(), n);
        return msg.data();
    }

    void close_fds() { if (up >= 0) close(up); if (down >= 0) close(down); up = down = -1; }
};

struct pipe_weights {
    std::string skip_pat; std::vector<llama_model_tensor_buft_override> ov;

    // a stage holds only its own layers' weights (p015: every stage loaded and repacked all 40 layers, so P=16 and P=32 ran
    // out of memory on 4 stages). The other layers go to the plain CPU buffer type, which under mmap is a view of the file:
    // never repacked or copied, and not touched, so only page cache (reclaimable). PIPE_WEIGHTS=0: load everything, as before
    void apply(llama_model_params & mp, int l0, int l1) {
        if (getenv("PIPE_WEIGHTS") && atoi(getenv("PIPE_WEIGHTS")) == 0) return;
        setenv("LLAMA_WARM_TOKEN_EMBD", l0 == 0 ? "1" : "0", 0);
        const bool last = l1 < 0;   // the output matrix is read by the last stage only
        if (last) l1 = getenv("LLAMA_PIPE_TRUNC") && atoi(getenv("LLAMA_PIPE_TRUNC")) > 0 ? atoi(getenv("LLAMA_PIPE_TRUNC")) : 1 << 30;
        std::string alt;
        for (int il = 0; il < 64; il++) if (il < l0 || il >= l1) { if (!alt.empty()) alt += "|"; alt += std::to_string(il); }
        ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (!alt.empty() && cpu) {
            skip_pat = "!^(blk\\.(" + alt + ")\\." + (last ? ")" : "|output\\.weight$)");
            ov.push_back({ skip_pat.c_str(), ggml_backend_dev_buffer_type(cpu) });
            ov.push_back({ nullptr, nullptr });
            mp.tensor_buft_overrides = ov.data();
            mp.load_mode = LLAMA_LOAD_MODE_MMAP;
        }
    }
};

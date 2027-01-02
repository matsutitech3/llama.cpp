// ggml-xgroup: a group of nodes that computes one graph together (expert parallelism). Every node runs the same graph on the same input;
// an engine that splits its work over the group writes its part into every other node's memory and waits for theirs.
//   GGML_XG_HOSTS=h0,h1,..  GGML_XG_RANK=r (default SLURM_PROCID)  GGML_XG_PORT (29800)  GGML_RDMA_DEV, GGML_RDMA_PORT as elsewhere
// Transport: RDMA WRITE of the data, then an inline flag on the same queue pair (RC keeps the order). bench-xchg (p040), 4 nodes: 6.7 us
// for 8 KB from each. Two slots per sender: a node sends round n + 2 only after it has all of round n + 1, which this node sends only after
// its own threads are done with round n, so a slot is never written while it is read.
#include <time.h>
#include "ggml-xgroup.h"
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <cstring>

//   GGML_XG_SHM=file: the nodes are processes of one machine and the memory is that file (tests without a network)
#include <atomic>
#include <chrono>
#include <vector>
#include <sched.h>

#if defined(GGML_USE_RDMA)
#include <fcntl.h>
#include <sys/mman.h>
#include <infiniband/verbs.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sched.h>
#include <sys/socket.h>
#include <unistd.h>

#include <string>
#include <vector>

namespace {
constexpr size_t SLOT = 256 * 1024;   // per sender and parity; the flag in its last 256 B line
#define XG_DIE(...) do { fprintf(stderr, "ggml-xgroup: " __VA_ARGS__); fflush(stderr); _exit(1); } while (0)

struct group {
    int E = 1, me = 0; char * buf = nullptr; ibv_mr * mr = nullptr; ibv_cq * cq = nullptr; uint64_t seq = 0; int open_ = 0;
    struct peer { ibv_qp * qp; uint64_t addr; uint32_t rkey; }; std::vector<peer> pr;
    char * rx(int q, uint64_t s) const { return buf + (size_t) (2 * q + (int) (s & 1)) * SLOT; }
    char * tx(uint64_t s) const { return buf + (size_t) (2 * E + (int) (s & 1)) * SLOT; }

    static void xfer(int fd, void * p, size_t n, bool out) {
        char * c = (char *) p;
        while (n) { const ssize_t r = out ? ::send(fd, c, n, MSG_NOSIGNAL) : ::recv(fd, c, n, 0); if (r <= 0) XG_DIE("a node of the group went away\n"); c += r; n -= (size_t) r; }
    }
    char * shm = nullptr; size_t shm_n = 0;
    group() {
        const char * h = getenv("GGML_XG_HOSTS"); if (!h || !*h) return;
        std::vector<std::string> hosts; { std::string s = h; size_t a = 0; for (;;) { const size_t b = s.find(',', a); hosts.push_back(s.substr(a, b == std::string::npos ? b : b - a)); if (b == std::string::npos) break; a = b + 1; } }
        const char * r = getenv("GGML_XG_RANK") ? getenv("GGML_XG_RANK") : getenv("SLURM_PROCID"); const int port = getenv("GGML_XG_PORT") ? atoi(getenv("GGML_XG_PORT")) : 29800;
        if (hosts.size() < 2) return;
        E = (int) hosts.size(); me = r ? atoi(r) : 0; if (me < 0 || me >= E || E > 16) XG_DIE("rank %d of %d\n", me, E);
        if (const char * f = getenv("GGML_XG_SHM")) {
            shm_n = SLOT * (size_t) (2 * E + 2); const int d = open(f, O_RDWR | O_CREAT, 0600); if (d < 0 || ftruncate(d, (off_t) (shm_n * E))) XG_DIE("cannot use %s\n", f);
            shm = (char *) mmap(nullptr, shm_n * E, PROT_READ | PROT_WRITE, MAP_SHARED, d, 0); if (shm == MAP_FAILED) XG_DIE("cannot map %s\n", f); close(d); buf = shm + shm_n * me; fprintf(stderr, "ggml-xgroup: node %d of %d, in %s\n", me, E, f); return;
        }
        int nd = 0; ibv_device ** dl = ibv_get_device_list(&nd); if (!dl || nd == 0) XG_DIE("no verbs device\n");
        int k = 0; if (const char * dn = getenv("GGML_RDMA_DEV")) for (int i = 0; i < nd; i++) if (!strcmp(ibv_get_device_name(dl[i]), dn)) k = i;
        const int ib = getenv("GGML_RDMA_PORT") ? atoi(getenv("GGML_RDMA_PORT")) : 1;
        ibv_context * ctx = ibv_open_device(dl[k]); ibv_pd * pd = ctx ? ibv_alloc_pd(ctx) : nullptr; ibv_port_attr pa; if (!pd || ibv_query_port(ctx, (uint8_t) ib, &pa)) XG_DIE("cannot open the verbs device\n");
        const size_t bytes = SLOT * (size_t) (2 * E + 2);
        if (posix_memalign((void **) &buf, 65536, bytes)) XG_DIE("no memory\n");
        memset(buf, 0, bytes);
        mr = ibv_reg_mr(pd, buf, bytes, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE); cq = ibv_create_cq(ctx, 64 * E, nullptr, nullptr, 0); if (!mr || !cq) XG_DIE("reg_mr / create_cq failed\n");
        const int lfd = socket(AF_INET, SOCK_STREAM, 0), one = 1; setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
        sockaddr_in sa{}; sa.sin_family = AF_INET; sa.sin_port = htons((uint16_t) (port + me)); if (bind(lfd, (sockaddr *) &sa, sizeof sa) || listen(lfd, 16)) XG_DIE("cannot listen on port %d\n", port + me);
        std::vector<int> fd(E, -1);
        for (int q = 0; q < me; q++) {
            for (int t = 0; t < 1200 && fd[q] < 0; t++) {
                addrinfo hi{}, * ai = nullptr; hi.ai_family = AF_INET; hi.ai_socktype = SOCK_STREAM;
                if (getaddrinfo(hosts[q].c_str(), std::to_string(port + q).c_str(), &hi, &ai) == 0) { const int f = socket(AF_INET, SOCK_STREAM, 0); if (connect(f, ai->ai_addr, ai->ai_addrlen) == 0) fd[q] = f; else close(f); freeaddrinfo(ai); }
                if (fd[q] < 0) usleep(500000);
            }
            if (fd[q] < 0) XG_DIE("no answer from %s\n", hosts[q].c_str());
            xfer(fd[q], &me, sizeof me, true);
        }
        for (int i = me + 1; i < E; i++) { const int f = accept(lfd, nullptr, nullptr); int q = -1; if (f < 0) XG_DIE("accept failed\n"); xfer(f, &q, sizeof q, false); if (q <= me || q >= E) XG_DIE("unexpected rank %d\n", q); fd[q] = f; }
        close(lfd); pr.resize(E);
        struct info { uint64_t addr; uint32_t rkey, qpn, psn; uint16_t lid, pad; };
        for (int q = 0; q < E; q++) if (q != me) {
            ibv_qp_init_attr qa{}; qa.send_cq = cq; qa.recv_cq = cq; qa.qp_type = IBV_QPT_RC; qa.cap.max_send_wr = 256; qa.cap.max_recv_wr = 1; qa.cap.max_send_sge = 1; qa.cap.max_recv_sge = 1; qa.cap.max_inline_data = 16;
            ibv_qp * qp = ibv_create_qp(pd, &qa); if (!qp) XG_DIE("create_qp failed\n");
            ibv_qp_attr a{}; a.qp_state = IBV_QPS_INIT; a.port_num = (uint8_t) ib; a.qp_access_flags = IBV_ACCESS_REMOTE_WRITE;
            if (ibv_modify_qp(qp, &a, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS)) XG_DIE("queue pair: init failed\n");
            info mi{ (uint64_t) (uintptr_t) buf, mr->rkey, qp->qp_num, (uint32_t) (1000 + me), pa.lid, 0 }, pi{}; xfer(fd[q], &mi, sizeof mi, true); xfer(fd[q], &pi, sizeof pi, false);
            a = {}; a.qp_state = IBV_QPS_RTR; a.path_mtu = pa.active_mtu; a.dest_qp_num = pi.qpn; a.rq_psn = pi.psn; a.max_dest_rd_atomic = 1; a.min_rnr_timer = 1; a.ah_attr.dlid = pi.lid; a.ah_attr.port_num = (uint8_t) ib;
            if (ibv_modify_qp(qp, &a, IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER)) XG_DIE("queue pair: ready to receive failed\n");
            a = {}; a.qp_state = IBV_QPS_RTS; a.timeout = (uint8_t) (getenv("GGML_XG_TIMEOUT") ? atoi(getenv("GGML_XG_TIMEOUT")) : 11); a.retry_cnt = 7; a.rnr_retry = 7; a.sq_psn = mi.psn; a.max_rd_atomic = 1;
            if (ibv_modify_qp(qp, &a, IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC)) XG_DIE("queue pair: ready to send failed\n");
            pr[q] = { qp, pi.addr, pi.rkey };
        }
        for (int q = 0; q < E; q++) if (q != me) { char b = 1; xfer(fd[q], &b, 1, true); xfer(fd[q], &b, 1, false); }   // both ends ready; the connections stay open
        fprintf(stderr, "ggml-xgroup: node %d of %d\n", me, E);
    }
    void post(size_t bytes) {
        const uint64_t s = ++seq; if (bytes > SLOT - 256) XG_DIE("%zu bytes in one exchange\n", bytes);
        if (shm) { for (int q = 0; q < E; q++) if (q != me) { char * to = shm + shm_n * q + (size_t) (2 * me + (int) (s & 1)) * SLOT; memcpy(to, tx(s), bytes); __atomic_store_n((uint64_t *) (to + SLOT - 256), s, __ATOMIC_RELEASE); } return; }
        for (int q = 0; q < E; q++) if (q != me) {
            const uint64_t to = pr[q].addr + (uint64_t) (2 * me + (int) (s & 1)) * SLOT;
            ibv_sge s1 = { (uintptr_t) tx(s), (uint32_t) bytes, mr->lkey }, s2 = { (uintptr_t) &seq, 8, 0 }; ibv_send_wr w1{}, w2{}, * bad = nullptr;
            w1.sg_list = &s1; w1.num_sge = 1; w1.opcode = IBV_WR_RDMA_WRITE; w1.wr.rdma.remote_addr = to; w1.wr.rdma.rkey = pr[q].rkey; w1.next = &w2;
            w2.sg_list = &s2; w2.num_sge = 1; w2.opcode = IBV_WR_RDMA_WRITE; w2.wr.rdma.remote_addr = to + SLOT - 256; w2.wr.rdma.rkey = pr[q].rkey; w2.send_flags = IBV_SEND_INLINE;
            if (s % 16 == 0) { w2.send_flags |= IBV_SEND_SIGNALED; open_++; }
            if (ibv_post_send(pr[q].qp, &w1, &bad)) XG_DIE("post_send failed\n");
        }
        ibv_wc wc[16];
        while (open_ > E - 1) { const int r = ibv_poll_cq(cq, 16, wc); for (int i = 0; i < r; i++) if (wc[i].status != IBV_WC_SUCCESS) XG_DIE("node lost: %s\n", ibv_wc_status_str(wc[i].status)); open_ -= r > 0 ? r : 0; }
    }
};
group & G() { static group g; return g; }
}  // namespace

extern "C" int     ggml_xg_size(void) { return G().E; }
extern "C" int     ggml_xg_rank(void) { return G().me; }
extern "C" uint64_t ggml_xg_next(void) { return G().seq + 1; }
extern "C" void *  ggml_xg_send_buf(uint64_t round) { return G().tx(round); }
extern "C" void    ggml_xg_post(size_t bytes) { G().post(bytes); }
extern "C" const void * ggml_xg_wait(int rank, uint64_t round) {
    group & g = G(); if (rank == g.me) return g.tx(round);
    const char * p = g.rx(rank, round); const volatile uint64_t * f = (const volatile uint64_t *) (p + SLOT - 256);
    // the first rounds wait for nodes that still read their weights; later a node that says nothing for minutes is gone
    const uint64_t last = round < 64 ? 1ull << 40 : 1ull << 36; timespec t0{}, t1{};
    for (uint64_t n = 1; *f != round; n++) if (n % 4096 == 0) { if (n == 4096) clock_gettime(CLOCK_MONOTONIC, &t0); sched_yield(); if (n > last) XG_DIE("node %d does not answer\n", rank); }
    if (t0.tv_sec && round > 64) { clock_gettime(CLOCK_MONOTONIC, &t1); const double ms = (t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) * 1e-6; static std::atomic<int> said{0};
        if (ms > 30 && said.load() < 40 && said.fetch_add(1) < 40) fprintf(stderr, "ggml-xgroup: round %llu: %.0f ms for node %d\n", (unsigned long long) round, ms, rank); }
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    return p;
}
#else
extern "C" int     ggml_xg_size(void) { return 1; }
extern "C" int     ggml_xg_rank(void) { return 0; }
extern "C" uint64_t ggml_xg_next(void) { return 0; }
extern "C" void *  ggml_xg_send_buf(uint64_t) { return nullptr; }
extern "C" void    ggml_xg_post(size_t) {}
extern "C" const void * ggml_xg_wait(int, uint64_t) { return nullptr; }
#endif

// --- sum over the nodes -------------------------------------------------------------------------------------------------------------------
// Copy the part out, send, wait for the others, add up in the order of the nodes (so every node gets the same bits and the nodes stay in step).
// GGML_XG_PROF=N: at exit, for sums of N tokens, per call: copy + send, wait for the slowest node, add
namespace {
struct xg_prof { const int64_t tok = getenv("GGML_XG_PROF") ? atoi(getenv("GGML_XG_PROF")) : 0; bool on = tok != 0; double t[3] = {}, mx = 0; uint64_t n = 0; std::vector<float> w;
    ~xg_prof() { print(); }
    void print() { if (on && n) { std::vector<float> v = w; size_t k = v.size(); std::sort(v.begin(), v.end()); fprintf(stderr, "XG_SUM node %d: %llu sums of %d token(s); us each: send %.2f, wait mean %.2f p50 %.2f p90 %.2f p99 %.2f max %.0f, add %.2f\n", ggml_xg_rank(), (unsigned long long) n, (int) tok, t[0] / n, t[1] / n, v[k / 2], v[k * 9 / 10], v[k * 99 / 100], mx, t[2] / n); } } };
xg_prof & P() { static xg_prof p; return p; }
double us() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
// xg_sum_mt: all threads copy and add, thread 0 sends. Two barriers per chunk; the next chunk goes out only when every thread is done with this one (the slots alternate)
struct spin { std::atomic<int> n{0}; std::atomic<unsigned> g{0}; void wait(int nth) { const unsigned x = g.load(std::memory_order_acquire); if (n.fetch_add(1, std::memory_order_acq_rel) == nth - 1) { n.store(0, std::memory_order_relaxed); g.store(x + 1, std::memory_order_release); } else for (uint64_t i = 1; g.load(std::memory_order_acquire) == x; i++) if (i % 65536 == 0) sched_yield(); } };
spin & S() { static spin s; return s; }
std::atomic<uint64_t> xg_round{0};
// one to a few tokens (decode): the first GGML_XG_T threads (8) copy and add, thread 0 sends; 16-bit floats on the wire (GGML_XG_F16, default 1) halve what is sent and read back.
// The order of the additions is that of the nodes and each node adds its own part as sent, so all nodes still get the same bits
#if defined(__aarch64__)
inline void to16(uint16_t * o, const float * x, size_t n) { size_t j = 0; for (; j + 8 <= n; j += 8) vst1q_u16(o + j, vreinterpretq_u16_f16(vcombine_f16(vcvt_f16_f32(vld1q_f32(x + j)), vcvt_f16_f32(vld1q_f32(x + j + 4))))); for (; j < n; j++) o[j] = ggml_fp32_to_fp16(x[j]); }
inline void add16(float * o, const uint16_t * const * p, int E, size_t n) {
    size_t j = 0; for (; j + 8 <= n; j += 8) {
        float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(p[0] + j)); float32x4_t a = vcvt_f32_f16(vget_low_f16(h)), b = vcvt_f32_f16(vget_high_f16(h));
        for (int k = 1; k < E; k++) { h = vreinterpretq_f16_u16(vld1q_u16(p[k] + j)); a = vaddq_f32(a, vcvt_f32_f16(vget_low_f16(h))); b = vaddq_f32(b, vcvt_f32_f16(vget_high_f16(h))); }
        vst1q_f32(o + j, a); vst1q_f32(o + j + 4, b); }
    for (; j < n; j++) { float a = ggml_fp16_to_fp32(p[0][j]); for (int k = 1; k < E; k++) a += ggml_fp16_to_fp32(p[k][j]); o[j] = a; }
}
#else
inline void to16(uint16_t * o, const float * x, size_t n) { for (size_t j = 0; j < n; j++) o[j] = ggml_fp32_to_fp16(x[j]); }
inline void add16(float * o, const uint16_t * const * p, int E, size_t n) { for (size_t j = 0; j < n; j++) { float a = ggml_fp16_to_fp32(p[0][j]); for (int k = 1; k < E; k++) a += ggml_fp16_to_fp32(p[k][j]); o[j] = a; } }
#endif
int xg_env(const char * n, int d) { const char * e = getenv(n); return e && *e ? atoi(e) : d; }
void xg_sum_few(struct ggml_tensor * dst, const struct ggml_tensor * a, int ith, int nth) {
    static const int T0 = std::max(1, xg_env("GGML_XG_T", 8)); static const bool half = xg_env("GGML_XG_F16", 1) != 0; const int T = std::min(nth, T0); if (ith >= T) return;
    const int E = ggml_xg_size(); const size_t n = (size_t) ggml_nelements(dst), CH = 61440, sz = half ? 2 : 4; const float * x = (const float *) a->data; float * y = (float *) dst->data; xg_prof & pr = P(); const bool one = pr.on && ith == 0 && dst->ne[1] == pr.tok;
    if (ith == 0) { xg_round = ggml_xg_next(); }
    if (T > 1) { S().wait(T); }
    const uint64_t r0 = xg_round;
    for (size_t i = 0, c = 0; i < n; i += CH, c++) {
        const size_t m = n - i < CH ? n - i : CH, q = (m / 128 + T) / T * 128, lo = std::min(m, q * ith), hi = std::min(m, lo + q); const uint64_t r = r0 + c; const double t0 = one ? us() : 0;
        char * tx = (char *) ggml_xg_send_buf(r); if (hi > lo) { if (half) to16((uint16_t *) tx + lo, x + i + lo, hi - lo); else memcpy((float *) tx + lo, x + i + lo, (hi - lo) * 4); }
        if (T > 1) { S().wait(T); }
        if (ith == 0) { ggml_xg_post(m * sz); }
        const double t1 = one ? us() : 0;
        const void * p[16]; for (int k = 0; k < E; k++) p[k] = k == ggml_xg_rank() ? tx : ggml_xg_wait(k, r); const double t2 = one ? us() : 0; float * o = y + i;
        if (half) { const uint16_t * h[16]; for (int k = 0; k < E; k++) h[k] = (const uint16_t *) p[k] + lo; if (hi > lo) add16(o + lo, h, E, hi - lo); }
        else { const float * p0 = (const float *) p[0], * p1 = (const float *) p[1]; for (size_t j = lo; j < hi; j++) o[j] = p0[j] + p1[j]; for (int k = 2; k < E; k++) { const float * z = (const float *) p[k]; for (size_t j = lo; j < hi; j++) o[j] += z[j]; } }
        if (T > 1) S().wait(T);
        if (one) { const double t3 = us(); pr.t[0] += t1 - t0; pr.t[1] += t2 - t1; pr.t[2] += t3 - t2; pr.n++; pr.w.push_back((float) (t2 - t1)); if (t2 - t1 > pr.mx) pr.mx = t2 - t1; if (pr.n == 20000) pr.print(); }
    }
}
// prompts: all threads; 16-bit floats halve what goes over the network and through this node's memory (four nodes: 27 MB from each of the others for 1024 tokens of 6656 floats)
void xg_sum_mt(struct ggml_tensor * dst, const struct ggml_tensor * a, int ith, int nth) {
    static const bool half = xg_env("GGML_XG_F16_PP", 1) != 0; static double T[5] = {}; static long nT = 0; const bool prof = P().on && ith == 0;
    const int E = ggml_xg_size(); const size_t n = (size_t) ggml_nelements(dst), CH = half ? 122880 : 61440, sz = half ? 2 : 4; const float * x = (const float *) a->data; float * y = (float *) dst->data;
    const double tb = prof ? us() : 0; S().wait(nth); if (ith == 0) { xg_round = ggml_xg_next(); } S().wait(nth); const uint64_t r0 = xg_round;
    for (size_t i = 0, c = 0; i < n; i += CH, c++) {
        const size_t m = n - i < CH ? n - i : CH, q = (m / 128 + nth) / nth * 128, lo = std::min(m, q * ith), hi = std::min(m, lo + q); const uint64_t r = r0 + c; const double t0 = prof ? us() : 0;
        char * tx = (char *) ggml_xg_send_buf(r); if (hi > lo) { if (half) to16((uint16_t *) tx + lo, x + i + lo, hi - lo); else memcpy((float *) tx + lo, x + i + lo, (hi - lo) * 4); }
        S().wait(nth); if (ith == 0) { ggml_xg_post(m * sz); }
        const double t1 = prof ? us() : 0; const void * p[16]; for (int k = 0; k < E; k++) p[k] = k == ggml_xg_rank() ? tx : ggml_xg_wait(k, r);
        const double t2 = prof ? us() : 0; float * o = y + i;
        if (half) { const uint16_t * h[16]; for (int k = 0; k < E; k++) h[k] = (const uint16_t *) p[k] + lo; if (hi > lo) add16(o + lo, h, E, hi - lo); }
        else { const float * p0 = (const float *) p[0], * p1 = (const float *) p[1]; for (size_t j = lo; j < hi; j++) o[j] = p0[j] + p1[j]; for (int k = 2; k < E; k++) { const float * z = (const float *) p[k]; for (size_t j = lo; j < hi; j++) o[j] += z[j]; } }
        S().wait(nth); if (prof) { const double t3 = us(); if (c == 0) { T[3] += t2 - t1; T[4] += t0 - tb; } else { T[0] += t1 - t0; T[1] += t2 - t1; T[2] += t3 - t2; } }
    }
    if (prof && ++nT % 1040 == 0) fprintf(stderr, "XG_PP node %d: %ld sums of prompts, last %zu floats; ms each: first wait for the others %.2f, start %.2f, then copy %.2f, wait %.2f, add %.2f\n", ggml_xg_rank(), nT, n, T[3] / nT / 1e3, T[4] / nT / 1e3, T[0] / nT / 1e3, T[1] / nT / 1e3, T[2] / nT / 1e3);
}
void xg_sum_f(struct ggml_tensor * dst, const struct ggml_tensor * a, int ith, int nth, void *) { if (dst->ne[1] <= 8) xg_sum_few(dst, a, ith, nth); else xg_sum_mt(dst, a, ith, nth); }
// rows cut over the nodes (logits), put together on all: a round is up to 61440 values of one row; every node makes the same number of rounds
void xg_gather_f(struct ggml_tensor * dst, int ith, int nth, void *) {
    static const int64_t CH0 = xg_env("GGML_XG_CH", 61440); const int T = std::min(nth, 12); if (ith >= T) return;
    const struct ggml_tensor * a = dst->src[0]; const int E = ggml_xg_size(), me = ggml_xg_rank(); const int64_t n = dst->ne[0], S = (n / E + 63) / 64 * 64, CH = CH0, rows = dst->ne[1];
    const auto len = [&](int r, int64_t i) { return std::max<int64_t>(0, std::min<int64_t>(CH, std::min<int64_t>(n, (r + 1) * S) - r * S - i)); };
    const auto cut = [&](int64_t m, int t) { return std::min(m, (m / 64 + T) / T * 64 * t); };
    if (ith == 0) { xg_round = ggml_xg_next(); }
    ::S().wait(T); uint64_t r = xg_round;
    for (int64_t y = 0; y < rows; y++) for (int64_t i = 0; i < S; i += CH, r++) {
        const float * x = (const float *) ((const char *) a->data + y * a->nb[1]) + i; float * o = (float *) ((char *) dst->data + y * dst->nb[1]); char * tx = (char *) ggml_xg_send_buf(r);
        const int64_t m = len(me, i), lo = cut(m, ith), hi = cut(m, ith + 1); if (hi > lo) { memcpy((float *) tx + lo, x + lo, (hi - lo) * 4); }
        ::S().wait(T); if (ith == 0) { ggml_xg_post(std::max<int64_t>(m, 1) * 4); }
        for (int q = 0; q < E; q++) { const char * p = q == me ? tx : (const char *) ggml_xg_wait(q, r); const int64_t mq = len(q, i), l = cut(mq, ith), h = cut(mq, ith + 1); if (h > l) { memcpy(o + q * S + i + l, (const float *) p + l, (h - l) * 4); } }
        ::S().wait(T);
    }
}
}  // namespace
extern "C" struct ggml_tensor * ggml_xg_gather(struct ggml_context * ctx, struct ggml_tensor * a, int64_t n) {
    GGML_ASSERT(a->type == GGML_TYPE_F32 && ggml_is_matrix(a)); return ggml_custom_4d(ctx, GGML_TYPE_F32, n, a->ne[1], 1, 1, &a, 1, xg_gather_f, GGML_N_TASKS_MAX, nullptr); }
extern "C" struct ggml_tensor * ggml_xg_sum(struct ggml_context * ctx, struct ggml_tensor * a) { GGML_ASSERT(a->type == GGML_TYPE_F32 && ggml_is_contiguous(a)); return ggml_map_custom1_inplace(ctx, a, xg_sum_f, GGML_N_TASKS_MAX, nullptr); }

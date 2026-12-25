// bench-xchg: what one exchange between the nodes of a group costs, for splitting a layer's work (experts, matrix rows) over nodes:
// every node writes its part (B bytes) into every other node's memory (RDMA WRITE, then an inline flag on the same queue pair, which keeps
// the order), and spins on the flags of the others. One thread. Also with the sum of all parts (f32), as an all-reduce needs.
//   bench-xchg [rounds=20000]     env: PIPE_HOSTS=h0,h1,..  PIPE_STAGE | SLURM_PROCID  PIPE_PORT  XCHG_NODES=n (the first n hosts)
#define PIPE_RDMA
#include "pipe-ring.h"

struct peer { ibv_qp * qp = nullptr; uint64_t addr = 0; uint32_t rkey = 0; };
struct info { uint64_t addr; uint32_t rkey, qpn, psn; uint16_t lid; uint16_t pad; };

int main(int argc, char ** argv) {
    const int rounds = argc > 1 ? atoi(argv[1]) : 20000;
    std::vector<std::string> hosts; { std::stringstream ss(getenv("PIPE_HOSTS")); std::string t; while (std::getline(ss, t, ',')) hosts.push_back(t); }
    const int me = atoi(getenv("PIPE_STAGE") ? getenv("PIPE_STAGE") : getenv("SLURM_PROCID"));
    if (getenv("XCHG_NODES")) hosts.resize(atoi(getenv("XCHG_NODES")));
    const int E = (int) hosts.size(), port = getenv("PIPE_PORT") ? atoi(getenv("PIPE_PORT")) : 29700;
    if (me >= E) return 0;
    const size_t SLOT = 1 << 20;   // per sender; the flag sits at its end
    int nd = 0; ibv_device ** dl = ibv_get_device_list(&nd); if (!dl || nd == 0) { fprintf(stderr, "no verbs device\n"); return 1; }
    ibv_context * ctx = ibv_open_device(dl[0]); ibv_pd * pd = ibv_alloc_pd(ctx); ibv_port_attr pa; ibv_query_port(ctx, 1, &pa);
    char * buf; if (posix_memalign((void **) &buf, 65536, SLOT * (E + 1))) return 1;
    memset(buf, 0, SLOT * (E + 1));   // slot q: from node q; slot E: to send
    ibv_mr * mr = ibv_reg_mr(pd, buf, SLOT * (E + 1), IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
    ibv_cq * cq = ibv_create_cq(ctx, 256, nullptr, nullptr, 0); if (!mr || !cq) { fprintf(stderr, "verbs setup failed\n"); return 1; }
    std::vector<peer> pr(E); const int lfd = listen_on(port + me); std::vector<int> fds(E, -1);
    for (int q = 0; q < me; q++) { fds[q] = connect_to(hosts[q], port + q); send_all(fds[q], &me, 4); }
    for (int k = me + 1; k < E; k++) { const int f = accept(lfd, nullptr, nullptr); tune(f); int q; recv_all(f, &q, 4); fds[q] = f; }
    for (int q = 0; q < E; q++) if (q != me) {
        ibv_qp_init_attr qa{}; qa.send_cq = cq; qa.recv_cq = cq; qa.qp_type = IBV_QPT_RC; qa.cap.max_send_wr = 256; qa.cap.max_recv_wr = 1; qa.cap.max_send_sge = 1; qa.cap.max_recv_sge = 1; qa.cap.max_inline_data = 16;
        ibv_qp * qp = ibv_create_qp(pd, &qa); if (!qp) { fprintf(stderr, "create_qp failed\n"); return 1; }
        ibv_qp_attr a{}; a.qp_state = IBV_QPS_INIT; a.port_num = 1; a.qp_access_flags = IBV_ACCESS_REMOTE_WRITE;
        if (ibv_modify_qp(qp, &a, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS)) return 1;
        info mi{ (uint64_t) buf + SLOT * me * 0, mr->rkey, qp->qp_num, (uint32_t) (1000 + me), pa.lid, 0 }, pi; send_all(fds[q], &mi, sizeof mi); recv_all(fds[q], &pi, sizeof pi);
        a = {}; a.qp_state = IBV_QPS_RTR; a.path_mtu = pa.active_mtu; a.dest_qp_num = pi.qpn; a.rq_psn = pi.psn; a.max_dest_rd_atomic = 1; a.min_rnr_timer = 1; a.ah_attr.dlid = pi.lid; a.ah_attr.port_num = 1;
        if (ibv_modify_qp(qp, &a, IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER)) return 1;
        a = {}; a.qp_state = IBV_QPS_RTS; a.timeout = 14; a.retry_cnt = 7; a.rnr_retry = 7; a.sq_psn = mi.psn; a.max_rd_atomic = 1;
        if (ibv_modify_qp(qp, &a, IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC)) return 1;
        pr[q] = { qp, pi.addr + SLOT * me, pi.rkey };   // node q's slot for me
    }
    for (int q = 0; q < E; q++) if (q != me) { char b = 1; send_all(fds[q], &b, 1); recv_all(fds[q], &b, 1); }
    uint64_t seq = 0; int out = 0; float * mine = (float *) (buf + SLOT * E); std::vector<float> sum(SLOT / 4);
    auto flag = [&](int q) { return (volatile uint64_t *) (buf + SLOT * q + SLOT - 64); };
    auto round = [&](size_t B, bool add) {
        ++seq;
        for (int q = 0; q < E; q++) if (q != me) {
            ibv_sge s1 = { (uintptr_t) mine, (uint32_t) B, mr->lkey }, s2 = { (uintptr_t) &seq, 8, 0 }; ibv_send_wr w1{}, w2{}, * bad = nullptr;
            w1.sg_list = &s1; w1.num_sge = 1; w1.opcode = IBV_WR_RDMA_WRITE; w1.wr.rdma.remote_addr = pr[q].addr; w1.wr.rdma.rkey = pr[q].rkey; w1.next = &w2;
            w2.sg_list = &s2; w2.num_sge = 1; w2.opcode = IBV_WR_RDMA_WRITE; w2.wr.rdma.remote_addr = pr[q].addr + SLOT - 64; w2.wr.rdma.rkey = pr[q].rkey; w2.send_flags = IBV_SEND_INLINE;
            if (seq % 16 == 0) { w2.send_flags |= IBV_SEND_SIGNALED; out++; }
            if (const int rc = ibv_post_send(pr[q].qp, &w1, &bad)) { fprintf(stderr, "post_send failed: %s\n", strerror(rc)); exit(1); }
        }
        for (int q = 0; q < E; q++) if (q != me) while (*flag(q) < seq) { }
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        if (add) { const size_t n = B / 4; float * d = sum.data(); memcpy(d, mine, B); for (int q = 0; q < E; q++) if (q != me) { const float * x = (const float *) (buf + SLOT * q); for (size_t i = 0; i < n; i++) d[i] += x[i]; } }
        ibv_wc wc[16]; while (out > E - 1) {   // at most two rounds of signals open: 3 x 32 requests of the 256 a queue holds
            const int r = ibv_poll_cq(cq, 16, wc); for (int i = 0; i < r; i++) if (wc[i].status != IBV_WC_SUCCESS) { fprintf(stderr, "completion: %s\n", ibv_wc_status_str(wc[i].status)); exit(1); } out -= r; }
    };
    for (size_t B : { 64, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 262144 }) for (int add = 0; add < 2; add++) {
        for (size_t i = 0; i < B / 4; i++) mine[i] = (float) (me + 1);
        std::vector<double> t; for (int r = 0; r < 200; r++) round(B, add);
        for (int r = 0; r < rounds; r++) { const double a = now_ms(); round(B, add); t.push_back((now_ms() - a) * 1e3); }
        const bool good = !add || sum[B / 4 - 1] == (float) (E * (E + 1) / 2);
        std::sort(t.begin(), t.end());
        if (me == 0) printf("XCHG %d nodes, %6zu bytes each%s: p50 %6.2f  p90 %6.2f  p99 %6.2f us%s\n", E, B, add ? " + sum" : "      ", t[t.size() / 2], t[t.size() * 9 / 10], t[t.size() * 99 / 100], good ? "" : "  WRONG SUM");
        fflush(stdout);
    }
    return 0;
}

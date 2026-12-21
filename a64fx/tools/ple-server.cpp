// PLE table server for GGML_ROWS_REMOTE (one-sided RDMA reads; no CPU work per request).
// Usage: ple-server FILE O0 LEN PORT   (O0, LEN: the PLE byte range of FILE, hex 0x... or decimal)
// Loads FILE[O0, O0+LEN) into DRAM (2 MiB aligned, touched once), registers it for remote read, then accepts clients over
// TCP: per client one RC QP, exchange (qpn, psn, lid, gid, addr, rkey, o0, len), move to RTS, done. The table is served by
// the HCA alone; this process only sleeps. Fugaku analogue: one node per BoB holds the table, clients RDMA GET over TofuD.
#include <infiniband/verbs.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

struct rr_wire { uint32_t qpn, psn; uint16_t lid; uint8_t gid[16]; uint64_t addr, o0, len; uint32_t rkey, pad; };

static ibv_context * ctx; static ibv_pd * pd; static ibv_mr * mr; static ibv_cq * cq;
static int port = 1, gidx = -1; static uint16_t lid; static ibv_gid gid; static uint64_t O0, LEN; static char * tab;

static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

static void * serve(void * arg) {
    const int s = (int) (intptr_t) arg;
    rr_wire peer{}, me{};
    if (recv(s, &peer, sizeof peer, MSG_WAITALL) != sizeof peer) { close(s); return nullptr; }
    ibv_qp_init_attr qa{}; qa.send_cq = cq; qa.recv_cq = cq; qa.qp_type = IBV_QPT_RC;
    qa.cap.max_send_wr = 1; qa.cap.max_recv_wr = 1; qa.cap.max_send_sge = 1; qa.cap.max_recv_sge = 1;
    ibv_qp * qp = ibv_create_qp(pd, &qa);
    ibv_qp_attr a{};
    a.qp_state = IBV_QPS_INIT; a.port_num = port; a.qp_access_flags = IBV_ACCESS_REMOTE_READ;
    bool ok = qp && !ibv_modify_qp(qp, &a, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS);
    me.qpn = qp ? qp->qp_num : 0; me.psn = (uint32_t) (lrand48() & 0xffffff); me.lid = lid;
    if (gidx >= 0) memcpy(me.gid, gid.raw, 16);
    me.addr = (uint64_t) (uintptr_t) tab; me.rkey = mr->rkey; me.o0 = O0; me.len = LEN;
    a = {}; a.qp_state = IBV_QPS_RTR; a.path_mtu = IBV_MTU_4096; a.dest_qp_num = peer.qpn; a.rq_psn = peer.psn;
    a.max_dest_rd_atomic = 16; a.min_rnr_timer = 12; a.ah_attr.dlid = peer.lid; a.ah_attr.port_num = port;
    if (gidx >= 0) { a.ah_attr.is_global = 1; memcpy(a.ah_attr.grh.dgid.raw, peer.gid, 16); a.ah_attr.grh.sgid_index = gidx; a.ah_attr.grh.hop_limit = 1; }
    ibv_port_attr pa; if (!ibv_query_port(ctx, port, &pa) && pa.active_mtu < a.path_mtu) a.path_mtu = pa.active_mtu;
    ok = ok && !ibv_modify_qp(qp, &a, IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
                                      IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER);
    a = {}; a.qp_state = IBV_QPS_RTS; a.timeout = 14; a.retry_cnt = 7; a.rnr_retry = 7; a.sq_psn = me.psn; a.max_rd_atomic = 16;
    ok = ok && !ibv_modify_qp(qp, &a, IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC);
    if (!ok) { fprintf(stderr, "ple-server: QP setup failed\n"); me.qpn = 0; }
    char b = 1;
    if (write(s, &me, sizeof me) != sizeof me || recv(s, &b, 1, MSG_WAITALL) != 1 || write(s, &b, 1) != 1) ok = false;
    close(s);
    static int nq = 0; __sync_fetch_and_add(&nq, 1);
    if (ok && (nq <= 4 || nq % 64 == 0)) fprintf(stderr, "ple-server: client QP %d up (%d total)\n", peer.qpn, nq);
    return nullptr;   // the QP stays up for the life of this process
}

int main(int argc, char ** argv) {
    if (argc < 5) { fprintf(stderr, "usage: %s FILE O0 LEN PORT\n", argv[0]); return 1; }
    O0 = strtoull(argv[2], nullptr, 0); LEN = strtoull(argv[3], nullptr, 0); const int tcp = atoi(argv[4]);
    const int fd = open(argv[1], O_RDONLY); if (fd < 0) { perror(argv[1]); return 1; }
    const size_t al = (LEN + (2u << 20) - 1) & ~(size_t) ((2u << 20) - 1);
    tab = (char *) mmap(nullptr, al, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (tab == MAP_FAILED) { perror("mmap"); return 1; }
    madvise(tab, al, MADV_HUGEPAGE);
    const double t0 = now(); size_t got = 0;
    while (got < LEN) { const size_t c = LEN - got < (64u << 20) ? LEN - got : (64u << 20);
        const ssize_t r = pread(fd, tab + got, c, (off_t) (O0 + got)); if (r <= 0) { perror("pread"); return 1; } got += (size_t) r; }
    close(fd);
    fprintf(stderr, "ple-server: loaded %.2f GiB in %.1f s\n", LEN / 1073741824.0, now() - t0);
    int n = 0; ibv_device ** dl = ibv_get_device_list(&n); if (!dl || !n) { fprintf(stderr, "no RDMA device\n"); return 1; }
    int k = 0; const char * dn = getenv("GGML_RDMA_DEV");
    if (dn) for (int i = 0; i < n; i++) if (!strcmp(ibv_get_device_name(dl[i]), dn)) k = i;
    ctx = ibv_open_device(dl[k]); pd = ctx ? ibv_alloc_pd(ctx) : nullptr; if (!pd) { fprintf(stderr, "cannot open device\n"); return 1; }
    if (getenv("GGML_RDMA_PORT")) port = atoi(getenv("GGML_RDMA_PORT"));
    ibv_port_attr pa; ibv_query_port(ctx, port, &pa); lid = pa.lid;
    const bool ib = pa.link_layer != IBV_LINK_LAYER_ETHERNET;
    gidx = getenv("GGML_RDMA_GID") ? atoi(getenv("GGML_RDMA_GID")) : (ib ? -1 : 3);
    if (gidx >= 0) ibv_query_gid(ctx, port, gidx, &gid);
    const double t1 = now();
    mr = ibv_reg_mr(pd, tab, LEN, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ);
    if (!mr) { perror("ibv_reg_mr"); return 1; }
    cq = ibv_create_cq(ctx, 16, nullptr, nullptr, 0);
    fprintf(stderr, "ple-server: registered in %.1f s, %s %s lid %u, port %d\n", now() - t1, ibv_get_device_name(dl[k]), ib ? "IB" : "RoCE", lid, tcp);
    const int ls = socket(AF_INET, SOCK_STREAM, 0); int one = 1; setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    sockaddr_in sa{}; sa.sin_family = AF_INET; sa.sin_port = htons((uint16_t) tcp); sa.sin_addr.s_addr = INADDR_ANY;
    if (bind(ls, (sockaddr *) &sa, sizeof sa) || listen(ls, 256)) { perror("bind/listen"); return 1; }
    fprintf(stderr, "ple-server: ready\n");
    for (;;) { const int s = accept(ls, nullptr, nullptr); if (s < 0) continue;
        pthread_t th; pthread_create(&th, nullptr, serve, (void *) (intptr_t) s); pthread_detach(th); }
}

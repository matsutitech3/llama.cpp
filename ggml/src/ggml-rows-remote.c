// Remote PLE rows over one-sided RDMA (GGML_ROWS_REMOTE="host:port").
//
// Fugaku design under test: one node per BoB keeps the PLE table in its DRAM and registers it; client nodes read rows with
// one-sided RDMA GET over TofuD (no CPU on the server side). On FX700 the same pattern runs over InfiniBand verbs
// (RDMA_READ on an RC QP); a uTofu backend can replace this file with the same entry points.
//
// Every direct PLE read already goes through ggml_io_submit / ggml_io_getevents / ggml_io_pread (ggml.c). With
// GGML_ROWS_REMOTE set, those calls land here instead of the kernel: each iocb becomes one RDMA_READ of its byte range from
// the server's copy into a registered bounce slot, copied to aio_buf when the completion is reaped. One endpoint (QP + CQ +
// bounce buffer) per AIO context (each context is used by one thread at a time, as with kernel AIO) and one per thread
// for pread. File offsets map to the server's copy: a read of the staged copy (file size == range length) is at the same
// offset, a read of the model file at (offset - range start).
#if defined(__linux__) && defined(GGML_USE_RDMA)
#include <infiniband/verbs.h>
#include <linux/aio_abi.h>
#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#define RR_SLOT 8192   // bounce bytes per request (reads are <= 8 KiB: one or two O_DIRECT blocks; the prefetch worker uses 8 KiB slots)

struct rr_wire {        // exchanged over TCP, both directions (server fills addr / rkey / o0 / len)
    uint32_t qpn, psn; uint16_t lid; uint8_t gid[16];
    uint64_t addr, o0, len; uint32_t rkey, pad;
};

struct rr_ep {
    struct ibv_cq * cq; struct ibv_qp * qp; struct ibv_mr * mr; char * bounce; int cap; int dcap;
    int * freel; int nfree;
    struct { struct iocb * cb; } * pend;   // by slot
    struct io_event * done; int ndone;     // reaped, not yet handed back (a getevents asked for fewer)
    pthread_mutex_t mu;                    // a context can be fed by several threads at once (prefill read-ahead: every
                                           // gather thread submits its share to one batch context), as kernel AIO allows
};

static int g_rr_on = -1;
static struct ibv_context * g_rr_ctx; static struct ibv_pd * g_rr_pd;
static int g_rr_port = 1, g_rr_gidx = -1, g_rr_ib = 1; static uint16_t g_rr_lid; static union ibv_gid g_rr_gid;
static uint64_t g_rr_addr, g_rr_o0, g_rr_len; static uint32_t g_rr_rkey;
static char g_rr_host[256]; static int g_rr_tcp;
static pthread_mutex_t g_rr_mx = PTHREAD_MUTEX_INITIALIZER;
static struct { unsigned long ctx; struct rr_ep * ep; } g_rr_map[512]; static int g_rr_nmap;
static struct { int fd; uint64_t size; } g_rr_fds[64]; static int g_rr_nfds;

static int rr_init(void) {
    const char * e = getenv("GGML_ROWS_REMOTE");
    if (!e || !*e) return 0;
    const char * c = strrchr(e, ':'); if (!c) { fprintf(stderr, "GGML_ROWS_REMOTE: want host:port\n"); return 0; }
    snprintf(g_rr_host, sizeof g_rr_host, "%.*s", (int) (c - e), e); g_rr_tcp = atoi(c + 1);
    int n = 0; struct ibv_device ** dl = ibv_get_device_list(&n);
    if (!dl || n == 0) { fprintf(stderr, "GGML_ROWS_REMOTE: no RDMA device\n"); return 0; }
    const char * dn = getenv("GGML_RDMA_DEV"); int k = 0;
    if (dn) for (int i = 0; i < n; i++) if (!strcmp(ibv_get_device_name(dl[i]), dn)) k = i;
    g_rr_ctx = ibv_open_device(dl[k]); ibv_free_device_list(dl);
    if (!g_rr_ctx || !(g_rr_pd = ibv_alloc_pd(g_rr_ctx))) { fprintf(stderr, "GGML_ROWS_REMOTE: cannot open device\n"); return 0; }
    if (getenv("GGML_RDMA_PORT")) g_rr_port = atoi(getenv("GGML_RDMA_PORT"));
    struct ibv_port_attr pa; if (ibv_query_port(g_rr_ctx, g_rr_port, &pa)) return 0;
    g_rr_ib = pa.link_layer != IBV_LINK_LAYER_ETHERNET; g_rr_lid = pa.lid;
    g_rr_gidx = getenv("GGML_RDMA_GID") ? atoi(getenv("GGML_RDMA_GID")) : (g_rr_ib ? -1 : 3);
    if (g_rr_gidx >= 0 && ibv_query_gid(g_rr_ctx, g_rr_port, g_rr_gidx, &g_rr_gid)) return 0;
    fprintf(stderr, "GGML_ROWS_REMOTE: PLE rows by RDMA read from %s:%d (%s, lid %u, gid index %d)\n", g_rr_host, g_rr_tcp,
            g_rr_ib ? "InfiniBand" : "RoCE", g_rr_lid, g_rr_gidx);
    return 1;
}
int ggml_rr_on(void) {
    if (g_rr_on < 0) { pthread_mutex_lock(&g_rr_mx); if (g_rr_on < 0) g_rr_on = rr_init(); pthread_mutex_unlock(&g_rr_mx); }
    return g_rr_on;
}

static int rr_xchg(struct rr_wire * mine, struct rr_wire * peer) {
    char port[16]; snprintf(port, sizeof port, "%d", g_rr_tcp);
    struct addrinfo h = { 0 }, * r = NULL; h.ai_socktype = SOCK_STREAM;
    if (getaddrinfo(g_rr_host, port, &h, &r) || !r) return -1;
    int s = -1;
    for (int t = 0; t < 600 && s < 0; t++) {   // the server may still be loading the table: retry up to ~60 s
        s = socket(r->ai_family, SOCK_STREAM, 0);
        if (connect(s, r->ai_addr, r->ai_addrlen) != 0) { close(s); s = -1; usleep(100000); }
    }
    freeaddrinfo(r); if (s < 0) return -1;
    int ok = write(s, mine, sizeof *mine) == sizeof *mine && recv(s, peer, sizeof *peer, MSG_WAITALL) == sizeof *peer;
    char b = 1; ok = ok && write(s, &b, 1) == 1 && recv(s, &b, 1, MSG_WAITALL) == 1;   // both sides at RTR before RTS traffic
    close(s); return ok ? 0 : -1;
}

#include <errno.h>
#include <sys/resource.h>
static const char * g_rr_step = "";
#define RR_QP_MAX 4096   // dsZG: max_send_wr 16384 -> ibv_create_qp EINVAL on ConnectX-5; more requests queue behind reaps
static struct rr_ep * rr_ep_new(int nr) {
    if (nr < 1) nr = 1; if (nr > 65536) nr = 65536;
    const int cap = nr < RR_QP_MAX ? nr : RR_QP_MAX;
    struct rr_ep * p = calloc(1, sizeof *p); p->cap = cap; p->dcap = nr; pthread_mutex_init(&p->mu, NULL);
    g_rr_step = "create_cq"; p->cq = ibv_create_cq(g_rr_ctx, cap + 16, NULL, NULL, 0);
    if (posix_memalign((void **) &p->bounce, 4096, (size_t) cap * RR_SLOT) != 0) p->bounce = NULL;
    if (!p->cq || !p->bounce) goto fail;
    g_rr_step = "reg_mr"; p->mr = ibv_reg_mr(g_rr_pd, p->bounce, (size_t) cap * RR_SLOT, IBV_ACCESS_LOCAL_WRITE);
    struct ibv_qp_init_attr qa = { 0 };
    qa.send_cq = p->cq; qa.recv_cq = p->cq; qa.qp_type = IBV_QPT_RC;
    qa.cap.max_send_wr = cap; qa.cap.max_recv_wr = 1; qa.cap.max_send_sge = 1; qa.cap.max_recv_sge = 1;
    if (!p->mr) goto fail;
    g_rr_step = "create_qp"; p->qp = ibv_create_qp(g_rr_pd, &qa);
    if (!p->qp) goto fail;
    g_rr_step = "modify_qp";
    struct ibv_qp_attr a = { 0 };
    a.qp_state = IBV_QPS_INIT; a.pkey_index = 0; a.port_num = g_rr_port; a.qp_access_flags = 0;
    if (ibv_modify_qp(p->qp, &a, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS)) goto fail;
    struct rr_wire me = { 0 }, peer = { 0 };
    me.qpn = p->qp->qp_num; me.psn = (uint32_t) (lrand48() & 0xffffff); me.lid = g_rr_lid;
    if (g_rr_gidx >= 0) memcpy(me.gid, g_rr_gid.raw, 16);
    g_rr_step = "exchange";
    if (rr_xchg(&me, &peer)) { fprintf(stderr, "GGML_ROWS_REMOTE: no answer from %s:%d\n", g_rr_host, g_rr_tcp); goto fail; }
    g_rr_addr = peer.addr; g_rr_rkey = peer.rkey; g_rr_o0 = peer.o0; g_rr_len = peer.len;
    memset(&a, 0, sizeof a);
    a.qp_state = IBV_QPS_RTR; a.path_mtu = IBV_MTU_4096; a.dest_qp_num = peer.qpn; a.rq_psn = peer.psn;
    a.max_dest_rd_atomic = 16; a.min_rnr_timer = 12;
    a.ah_attr.dlid = peer.lid; a.ah_attr.port_num = g_rr_port;
    if (g_rr_gidx >= 0) { a.ah_attr.is_global = 1; memcpy(a.ah_attr.grh.dgid.raw, peer.gid, 16); a.ah_attr.grh.sgid_index = g_rr_gidx; a.ah_attr.grh.hop_limit = 1; }
    struct ibv_port_attr pa; if (!ibv_query_port(g_rr_ctx, g_rr_port, &pa) && pa.active_mtu < a.path_mtu) a.path_mtu = pa.active_mtu;
    if (ibv_modify_qp(p->qp, &a, IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
                      IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER)) goto fail;
    memset(&a, 0, sizeof a);
    a.qp_state = IBV_QPS_RTS; a.timeout = 14; a.retry_cnt = 7; a.rnr_retry = 7; a.sq_psn = me.psn; a.max_rd_atomic = 16;
    if (ibv_modify_qp(p->qp, &a, IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN |
                      IBV_QP_MAX_QP_RD_ATOMIC)) goto fail;
    p->freel = malloc(sizeof(int) * cap); for (int i = 0; i < cap; i++) p->freel[i] = cap - 1 - i; p->nfree = cap;
    p->pend = calloc(cap, sizeof *p->pend); p->done = calloc(nr, sizeof *p->done);
    return p;
fail:
    {   struct rlimit rl; getrlimit(RLIMIT_MEMLOCK, &rl);
        fprintf(stderr, "GGML_ROWS_REMOTE: endpoint setup failed at %s (cap %d, errno %d %s, memlock %lld KiB); this endpoint reads locally\n",
                g_rr_step, cap, errno, strerror(errno), rl.rlim_cur == RLIM_INFINITY ? -1LL : (long long) (rl.rlim_cur / 1024)); }
    return NULL;   // leaked on failure; the caller falls back to local reads
}

static uint64_t rr_fdsize(int fd) {
    for (int i = 0; i < g_rr_nfds; i++) if (g_rr_fds[i].fd == fd) return g_rr_fds[i].size;
    struct stat st; uint64_t sz = fstat(fd, &st) == 0 ? (uint64_t) st.st_size : 0;
    pthread_mutex_lock(&g_rr_mx); if (g_rr_nfds < 64) { g_rr_fds[g_rr_nfds].fd = fd; g_rr_fds[g_rr_nfds].size = sz; g_rr_nfds++; } pthread_mutex_unlock(&g_rr_mx);
    return sz;
}
static int rr_raddr(int fd, uint64_t off, uint64_t n, uint64_t * ra) {   // remote address of [off, off+n) of fd, or -1
    const uint64_t sz = rr_fdsize(fd);
    uint64_t o = sz == g_rr_len ? off : off - g_rr_o0;
    if (sz != g_rr_len && off < g_rr_o0) return -1;
    if (o + n > g_rr_len) return -1;
    *ra = g_rr_addr + o; return 0;
}

static struct rr_ep * rr_ep_of(unsigned long ctx, int cap) {
    pthread_mutex_lock(&g_rr_mx);
    for (int i = 0; i < g_rr_nmap; i++) if (g_rr_map[i].ctx == ctx) { struct rr_ep * p = g_rr_map[i].ep; pthread_mutex_unlock(&g_rr_mx); return p; }
    pthread_mutex_unlock(&g_rr_mx);
    struct rr_ep * p = rr_ep_new(cap);
    pthread_mutex_lock(&g_rr_mx); if (g_rr_nmap < 512) { g_rr_map[g_rr_nmap].ctx = ctx; g_rr_map[g_rr_nmap].ep = p; g_rr_nmap++; } pthread_mutex_unlock(&g_rr_mx);
    return p;
}

void ggml_rr_ctx_setup(unsigned long ctx, int nr) { if (ggml_rr_on()) rr_ep_of(ctx, nr); }

static int rr_post(struct rr_ep * p, uint64_t ra, uint32_t n, int slot) {
    struct ibv_sge sg = { (uintptr_t) (p->bounce + (size_t) slot * RR_SLOT), n, p->mr->lkey };
    struct ibv_send_wr wr = { 0 }, * bad = NULL;
    wr.wr_id = (uint64_t) slot; wr.sg_list = &sg; wr.num_sge = 1; wr.opcode = IBV_WR_RDMA_READ; wr.send_flags = IBV_SEND_SIGNALED;
    wr.wr.rdma.remote_addr = ra; wr.wr.rdma.rkey = g_rr_rkey;
    return ibv_post_send(p->qp, &wr, &bad);
}

static int rr_reap(struct rr_ep * p, int want);
long ggml_rr_submit(unsigned long ctx, long n, void * cbpv) {   // -3: this context reads locally (kernel AIO)
    struct rr_ep * p = rr_ep_of(ctx, 1024); if (!p) return -3;
    struct iocb ** cbp = (struct iocb **) cbpv; long i = 0;
    pthread_mutex_lock(&p->mu);
    for (; i < n; i++) {
        if (p->nfree == 0) {   // all slots in flight: reap at least one (its data is copied out, its event buffered)
            if (p->ndone >= p->dcap || rr_reap(p, p->ndone + 1)) break;
        }
        struct iocb * cb = cbp[i]; uint64_t ra;
        if (cb->aio_nbytes > RR_SLOT || rr_raddr((int) cb->aio_fildes, (uint64_t) cb->aio_offset, cb->aio_nbytes, &ra)) break;
        const int s = p->freel[--p->nfree]; p->pend[s].cb = cb;
        if (rr_post(p, ra, (uint32_t) cb->aio_nbytes, s)) { p->freel[p->nfree++] = s; break; }
    }
    pthread_mutex_unlock(&p->mu);
    return i > 0 ? i : -1;
}

static int rr_reap(struct rr_ep * p, int want) {   // poll until `want` completions are buffered in p->done
    struct ibv_wc wc[64];
    while (p->ndone < want) {
        const int r = ibv_poll_cq(p->cq, 64, wc);
        if (r < 0) return -1;
        for (int j = 0; j < r; j++) {
            const int s = (int) wc[j].wr_id; struct iocb * cb = p->pend[s].cb;
            struct io_event * ev = &p->done[p->ndone++];
            ev->data = cb->aio_data; ev->obj = (uint64_t) (uintptr_t) cb;
            if (wc[j].status == IBV_WC_SUCCESS) { memcpy((void *) (uintptr_t) cb->aio_buf, p->bounce + (size_t) s * RR_SLOT, cb->aio_nbytes); ev->res = (int64_t) cb->aio_nbytes; }
            else { ev->res = -5; fprintf(stderr, "GGML_ROWS_REMOTE: RDMA read failed: %s\n", ibv_wc_status_str(wc[j].status)); }
            ev->res2 = 0; p->freel[p->nfree++] = s;
        }
    }
    return 0;
}

long ggml_rr_getevents(unsigned long ctx, long mn, long mx, void * evv) {
    struct rr_ep * p = rr_ep_of(ctx, 1024); if (!p) return -3;
    pthread_mutex_lock(&p->mu);
    const int inflight = (p->cap - p->nfree) + p->ndone;
    if (mn > inflight) mn = inflight;
    int bad = 0;
    if (mn < 1 && p->ndone == 0) { struct ibv_wc wc[1]; (void) wc; bad = rr_reap(p, 0); }   // non-blocking peek
    else bad = rr_reap(p, (int) mn);
    long k = 0;
    if (!bad) {
        k = p->ndone < mx ? p->ndone : mx;
        memcpy(evv, p->done, sizeof(struct io_event) * (size_t) k);
        memmove(p->done, p->done + k, sizeof(struct io_event) * (size_t) (p->ndone - k)); p->ndone -= (int) k;
    }
    pthread_mutex_unlock(&p->mu);
    return bad ? -1 : k;
}

static __thread struct rr_ep * t_rr_pread; static __thread int t_rr_pread_bad;
long ggml_rr_pread(int fd, void * buf, size_t n, long long off) {
    uint64_t ra;
    if (n > RR_SLOT || rr_raddr(fd, (uint64_t) off, n, &ra)) return -2;   // caller reads locally
    if (!t_rr_pread && !t_rr_pread_bad) { t_rr_pread = rr_ep_new(4); t_rr_pread_bad = !t_rr_pread; }
    struct rr_ep * p = t_rr_pread; if (!p) return -2;
    if (rr_post(p, ra, (uint32_t) n, 0)) return -2;
    struct ibv_wc wc; int r;
    do { r = ibv_poll_cq(p->cq, 1, &wc); } while (r == 0);
    if (r < 0 || wc.status != IBV_WC_SUCCESS) return -1;
    memcpy(buf, p->bounce, n); return (long) n;
}
#endif

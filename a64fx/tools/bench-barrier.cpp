// Barrier shoot-out on A64FX: central counter (stock ggml), per-CMG counters, flat flags, flag tree, hardware-barrier hybrid, libgomp.
//   bench-barrier probe                  : is the A64FX hardware barrier usable here? (device node, open, EL0 register access)
//   bench-barrier run [N [cpu0 [R]]]     : N threads pinned to cpu0..cpu0+N-1 (default 48, 0), R barriers per rep (default 100000)
// Environment: HWB_WFE=1 uses sevl/wfe waiting for the hardware barrier (default: polling), HWB_OFF=1 skips the hardware barrier.
// Hardware barrier = per-CMG (12 cores) blade via /dev/fujitsu_hwb (Fujitsu driver, ioctls 'F' 0..4); across CMGs it is software (4 leaders).
// Build: clang++ -O2 -mcpu=a64fx -pthread -fopenmp -std=c++17 bench-barrier.cpp -o bench-barrier
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <atomic>
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <linux/ioctl.h>
#include <omp.h>
#include <pthread.h>
#include <sched.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

typedef uint64_t u64;
struct alignas(256) Flag { std::atomic<u64> v{0}; };
struct alignas(256) Cnt  { std::atomic<int> c{0}; };

// ---- Fujitsu hwb driver uapi (include/uapi/linux/fujitsu_hpc_ioctl.h of the upstream-style driver) ----
struct fhwb_bb_ctl { uint8_t cmg, bb, unused[2]; uint32_t size; unsigned long * pemask; };
struct fhwb_bw_ctl { uint8_t bb; int8_t window; };
struct fhwb_pe_info { uint8_t cmg, ppe; };
#define FHWB_BB_ALLOC    _IOWR('F', 0x00, struct fhwb_bb_ctl)
#define FHWB_BW_ASSIGN   _IOWR('F', 0x01, struct fhwb_bw_ctl)
#define FHWB_BW_UNASSIGN _IOW ('F', 0x02, struct fhwb_bw_ctl)
#define FHWB_BB_FREE     _IOW ('F', 0x03, struct fhwb_bb_ctl)
#define FHWB_GET_PE_INFO _IOR ('F', 0x04, struct fhwb_pe_info)

#define RD_LBSY(w, x) case w: asm volatile("mrs %0, S3_3_C15_C15_" #w : "=r"(x)); break;
#define WR_BST(w, x)  case w: asm volatile("msr S3_3_C15_C15_" #w ", %0" :: "r"(x)); break;
static inline u64 hw_rd(int w) { u64 x = 0; switch (w) { RD_LBSY(0, x) RD_LBSY(1, x) RD_LBSY(2, x) RD_LBSY(3, x) } return x; }
static inline void hw_wr(int w, u64 x) { switch (w) { WR_BST(0, x) WR_BST(1, x) WR_BST(2, x) WR_BST(3, x) } }

static int N, G, CPU0, GS = 12;
static std::vector<int> grp_of, lead_of;
static std::vector<std::vector<int>> members;
static Flag arrive[128], arrive_l[16], go_grp[16], go_top, go_flat;
static Cnt c_grp[16], c_top, c_gen, c_central, c_passed;
static int hw_fd = -1, hw_ok = 0, hw_wfe = 0, hw_win[128];
static pthread_barrier_t ctl;
static std::atomic<int> slot[128];

enum Var { CENTRAL, CMGCNT, FLAT, TREE, HWBH, NVAR };
static const char * vname[NVAR] = { "central(stock)", "cmg-counters(HBAR1)", "flat-flags", "flag-tree(HBAR2)", "hwb+sw-leaders" };
static u64 ep[NVAR][128];

static inline void relax() { asm volatile("yield" ::: "memory"); }
#define SPIN(cond) while (!(cond)) relax()

static inline void hw_sync(int i) {
    const int w = hw_win[i];
    const u64 nb = (~hw_rd(w)) & 1;
    hw_wr(w, nb);
    if (hw_wfe) {
        asm volatile("sevl");
        do { asm volatile("wfe" ::: "memory"); } while ((hw_rd(w) & 1) != nb);
    } else {
        while ((hw_rd(w) & 1) != nb) relax();
    }
}

static inline void leaders_sw(int g, u64 e) {
    if (g == 0) { for (int l = 1; l < G; l++) SPIN(arrive_l[l].v.load(std::memory_order_acquire) == e); go_top.v.store(e, std::memory_order_release); }
    else        { arrive_l[g].v.store(e, std::memory_order_release); SPIN(go_top.v.load(std::memory_order_acquire) == e); }
}

static void bar(int v, int i) {
    namespace m = std;
    switch (v) {
    case CENTRAL: {
        const int np = c_passed.c.load(std::memory_order_relaxed);
        if (c_central.c.fetch_add(1, std::memory_order_seq_cst) == N - 1) {
            c_central.c.store(0, std::memory_order_relaxed); c_passed.c.fetch_add(1, std::memory_order_seq_cst); return;
        }
        while (c_passed.c.load(std::memory_order_relaxed) == np) relax();
        std::atomic_thread_fence(std::memory_order_seq_cst); return; }
    case CMGCNT: {
        const int g = grp_of[i], gs = (int) members[g].size();
        const int gen = c_gen.c.load(std::memory_order_acquire);
        if (c_grp[g].c.fetch_add(1, std::memory_order_acq_rel) == gs - 1) {
            c_grp[g].c.store(0, std::memory_order_relaxed);
            if (c_top.c.fetch_add(1, std::memory_order_acq_rel) == G - 1) {
                c_top.c.store(0, std::memory_order_relaxed); c_gen.c.store(gen + 1, std::memory_order_release); return;
            }
        }
        while (c_gen.c.load(std::memory_order_acquire) == gen) relax();
        return; }
    case FLAT: {
        const u64 e = ++ep[FLAT][i];
        if (i == 0) { for (int j = 1; j < N; j++) SPIN(arrive[j].v.load(std::memory_order_acquire) == e); go_flat.v.store(e, std::memory_order_release); }
        else        { arrive[i].v.store(e, std::memory_order_release); SPIN(go_flat.v.load(std::memory_order_acquire) == e); }
        return; }
    case TREE: {
        const u64 e = ++ep[TREE][i];
        const int g = grp_of[i], lead = lead_of[g];
        if (i != lead) { arrive[i].v.store(e, std::memory_order_release); SPIN(go_grp[g].v.load(std::memory_order_acquire) == e); return; }
        for (int mm : members[g]) if (mm != lead) SPIN(arrive[mm].v.load(std::memory_order_acquire) == e);
        leaders_sw(g, e);
        go_grp[g].v.store(e, std::memory_order_release);
        return; }
    case HWBH: {
        hw_sync(i);                                   // all members of this CMG have arrived
        if (G > 1) {
            const u64 e = ++ep[HWBH][i];
            const int g = grp_of[i];
            if (i == lead_of[g]) leaders_sw(g, e);   // 4 leaders combine in software
            hw_sync(i);                               // members wait here until their leader is through
        }
        return; }
    }
}

struct Arg { int i; };
static double res_min[NVAR + 1], res_med[NVAR + 1];
static std::atomic<int> g_fail{0};
static int R_ITERS = 100000;
static int bad_cmg_map = 0;
static std::vector<int> cmg_of;

static void pin(int cpu) {
    cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpu, &s);
    if (pthread_setaffinity_np(pthread_self(), sizeof s, &s)) { static std::atomic<int> warned{0}; if (!warned.exchange(1)) fprintf(stderr, "WARNING: cannot pin to cpu %d (continuing unpinned)\n", cpu); }
}

static void * worker(void * p) {
    const int i = ((Arg *) p)->i;
    pin(CPU0 + i);
    // hardware barrier setup (needs the thread bound to exactly one CPU)
    if (hw_fd >= 0) {
        fhwb_pe_info pi; memset(&pi, 0, sizeof pi);
        if (ioctl(hw_fd, FHWB_GET_PE_INFO, &pi) == 0) cmg_of[i] = pi.cmg;
    }
    pthread_barrier_wait(&ctl);
    static int bb_of_g[16]; static int alloc_err = 0, assign_err = 0;
    if (hw_fd >= 0) {
        const int g = grp_of[i];
        if (i == lead_of[g]) {      // leader allocates the blade for its CMG
            unsigned long mask[16]; memset(mask, 0, sizeof mask);
            for (int mm : members[g]) { const int c = CPU0 + mm; mask[c / 64] |= 1UL << (c % 64); }
            fhwb_bb_ctl bc; memset(&bc, 0, sizeof bc);
            bc.pemask = mask; bc.size = sizeof mask;
            int rc = ioctl(hw_fd, FHWB_BB_ALLOC, &bc);
            if (rc) { // retry with other size conventions
                for (uint32_t sz : { 8u, 64u, 128u }) { bc.size = sz; bc.cmg = bc.bb = 0; rc = ioctl(hw_fd, FHWB_BB_ALLOC, &bc); if (!rc) break; }
            }
            if (rc) { alloc_err = errno; bb_of_g[g] = -1; fprintf(stderr, "BB_ALLOC group %d failed: %s\n", g, strerror(errno)); }
            else bb_of_g[g] = bc.bb;
        }
    }
    pthread_barrier_wait(&ctl);
    if (hw_fd >= 0) {
        const int g = grp_of[i];
        if (bb_of_g[g] >= 0) {
            fhwb_bw_ctl wc; wc.bb = (uint8_t) bb_of_g[g]; wc.window = -1;
            if (ioctl(hw_fd, FHWB_BW_ASSIGN, &wc)) { assign_err = errno; hw_win[i] = -1; fprintf(stderr, "BW_ASSIGN thread %d failed: %s\n", i, strerror(errno)); }
            else hw_win[i] = wc.window;
        } else hw_win[i] = -1;
    }
    pthread_barrier_wait(&ctl);
    if (i == 0) {
        hw_ok = hw_fd >= 0;
        for (int t = 0; t < N && hw_ok; t++) if (hw_win[t] < 0) hw_ok = 0;
        if (hw_ok) { // group consistency
            for (int g = 0; g < G; g++) for (int mm : members[g]) if (cmg_of[mm] != cmg_of[lead_of[g]]) bad_cmg_map = 1;
            printf("HWB: assigned windows OK; cmg of thread 0/12/24/36 = %d/%d/%d/%d%s\n", cmg_of[0], N > 12 ? cmg_of[12] : -1, N > 24 ? cmg_of[24] : -1, N > 36 ? cmg_of[36] : -1,
                   bad_cmg_map ? "  WARNING: groups i/12 are not CMGs" : "");
            if (bad_cmg_map) hw_ok = 0;
        } else if (hw_fd >= 0) printf("HWB: setup failed (alloc_err=%d assign_err=%d): hardware barrier unavailable\n", alloc_err, assign_err);
    }
    pthread_barrier_wait(&ctl);

    for (int v = 0; v < NVAR; v++) {
        if (v == HWBH && !hw_ok) continue;
        // correctness: slot[j] must be in {k, k+1} after the k-th barrier
        for (int k = 1; k <= 4000; k++) {
            slot[i].store(k, std::memory_order_relaxed);
            bar(v, i);
            for (int j = 0; j < N; j++) { const int s = slot[j].load(std::memory_order_relaxed); if (s < k || s > k + 1) g_fail.fetch_add(1); }
            bar(v, i);
        }
        pthread_barrier_wait(&ctl);
        if (i == 0 && g_fail) printf("VERIFY %s FAILED (%d violations)\n", vname[v], g_fail.load());
        double rep[3];
        for (int r = 0; r < 3; r++) {
            for (int k = 0; k < 2000; k++) bar(v, i);
            pthread_barrier_wait(&ctl);
            auto t0 = std::chrono::steady_clock::now();
            for (int k = 0; k < R_ITERS; k++) bar(v, i);
            auto t1 = std::chrono::steady_clock::now();
            pthread_barrier_wait(&ctl);
            if (i == 0) rep[r] = std::chrono::duration<double, std::nano>(t1 - t0).count() / R_ITERS;
        }
        if (i == 0) {
            std::sort(rep, rep + 3);
            printf("BARRIER n=%d %-22s ns/barrier min=%8.1f med=%8.1f  verify=%s\n", N, vname[v], rep[0], rep[1], g_fail ? "FAIL" : "ok");
            fflush(stdout);
        }
    }
    if (hw_fd >= 0 && hw_win[i] >= 0) { fhwb_bw_ctl wc; wc.bb = (uint8_t) bb_of_g[grp_of[i]]; wc.window = (int8_t) hw_win[i]; ioctl(hw_fd, FHWB_BW_UNASSIGN, &wc); }
    pthread_barrier_wait(&ctl);
    if (hw_fd >= 0 && i == lead_of[grp_of[i]] && bb_of_g[grp_of[i]] >= 0) { fhwb_bb_ctl bc; memset(&bc, 0, sizeof bc); bc.bb = (uint8_t) bb_of_g[grp_of[i]]; ioctl(hw_fd, FHWB_BB_FREE, &bc); }
    return nullptr;
}

static void omp_bench() {
    double best = 1e30; int n = N;
    for (int r = 0; r < 3; r++) {
        double t0 = 0, t1 = 0;
        #pragma omp parallel num_threads(n)
        {
            for (int k = 0; k < 2000; k++) {
                #pragma omp barrier
            }
            #pragma omp barrier
            if (omp_get_thread_num() == 0) t0 = omp_get_wtime();
            for (int k = 0; k < R_ITERS; k++) {
                #pragma omp barrier
            }
            if (omp_get_thread_num() == 0) t1 = omp_get_wtime();
        }
        best = std::min(best, (t1 - t0) * 1e9 / R_ITERS);
    }
    printf("BARRIER n=%d %-22s ns/barrier min=%8.1f  (libgomp, OMP_WAIT_POLICY=%s PROC_BIND=%s)\n", n, "omp barrier", best,
           getenv("OMP_WAIT_POLICY") ? getenv("OMP_WAIT_POLICY") : "-", getenv("OMP_PROC_BIND") ? getenv("OMP_PROC_BIND") : "-");
}

static void probe() {
    struct stat st;
    printf("PROBE /dev/fujitsu_hwb: %s\n", stat("/dev/fujitsu_hwb", &st) == 0 ? "present" : "absent");
    int fd = open("/dev/fujitsu_hwb", O_RDWR);
    printf("PROBE open: %s\n", fd >= 0 ? "ok" : strerror(errno));
    if (fd >= 0) {
        pin(0);
        fhwb_pe_info pi; memset(&pi, 0, sizeof pi);
        int rc = ioctl(fd, FHWB_GET_PE_INFO, &pi);
        printf("PROBE GET_PE_INFO on cpu0: rc=%d %s cmg=%d ppe=%d\n", rc, rc ? strerror(errno) : "ok", pi.cmg, pi.ppe);
        close(fd);
    }
    // direct EL0 access to the window registers without any driver setup (expected to trap)
    pid_t c = fork();
    if (c == 0) { pin(0); volatile u64 x = hw_rd(0); (void) x; _exit(0); }
    int status = 0; waitpid(c, &status, 0);
    if (WIFSIGNALED(status)) printf("PROBE raw EL0 read of LBSY_SYNC_W0 without setup: killed by signal %d (%s) -> needs the driver\n", WTERMSIG(status), strsignal(WTERMSIG(status)));
    else printf("PROBE raw EL0 read of LBSY_SYNC_W0 without setup: no fault (exit %d) -> registers already enabled\n", WEXITSTATUS(status));
}

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    if (argc > 1 && !strcmp(argv[1], "probe")) { probe(); return 0; }
    N = argc > 2 ? atoi(argv[2]) : 48; CPU0 = argc > 3 ? atoi(argv[3]) : 0; if (argc > 4) R_ITERS = atoi(argv[4]);
    if (N < 2 || N > 120) return 1;
    alarm(300);
    if (getenv("BB_GS")) GS = atoi(getenv("BB_GS"));   // group size (12 = one CMG); smaller values only for emulator tests
    G = (N + GS - 1) / GS;
    grp_of.assign(N, 0); members.assign(G, {}); lead_of.assign(G, 0); cmg_of.assign(N, -1);
    for (int i = 0; i < N; i++) { grp_of[i] = i / GS; members[i / GS].push_back(i); }
    for (int g = 0; g < G; g++) lead_of[g] = members[g][0];
    for (int v = 0; v < NVAR; v++) for (int i = 0; i < 128; i++) ep[v][i] = (u64) (v + 1) * 1000000000ULL;
    for (int i = 0; i < 128; i++) hw_win[i] = -1;
    hw_wfe = getenv("HWB_WFE") && atoi(getenv("HWB_WFE"));
    if (!(getenv("HWB_OFF") && atoi(getenv("HWB_OFF")))) hw_fd = open("/dev/fujitsu_hwb", O_RDWR);
    printf("RUN n=%d cpu0=%d groups=%d iters=%d hwb_dev=%s wfe=%d\n", N, CPU0, G, R_ITERS, hw_fd >= 0 ? "open" : "none", hw_wfe);
    pthread_barrier_init(&ctl, nullptr, N);
    std::vector<pthread_t> th(N); std::vector<Arg> a(N);
    for (int i = 0; i < N; i++) { a[i].i = i; pthread_create(&th[i], nullptr, worker, &a[i]); }
    for (int i = 0; i < N; i++) pthread_join(th[i], nullptr);
    omp_bench();
    return g_fail ? 1 : 0;
}

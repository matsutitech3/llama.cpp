// Decode co-execution of MoE experts with the CPU (ggml_cpu_coexec, single-copy hybrid).
//
// Not compiled on its own: the host assembles the program as
//   a prefix (extensions, the CPUL_* access macros),
//   five copies of the BEGIN_CPUL_LOAD .. END_CPUL_LOAD region of gemm_cpul_kq_q8_1_dp4a.cl, one per repacked
//   type, with cpul_load renamed to cpul_load_<ggml type> (8 q8_0, 12 q4_K, 13 q5_K, 14 q6_K, 20 iq4_nl),
//   then this file.
// so the weights are decoded by exactly the code the hybrid prefill GEMMs use.
//
// One kernel serves two modes:
//   persistent = 1: launched once and kept running; the CPU hands it a job per MUL_MAT_ID through fine-grained SVM
//                   (no kernel launch per op). Work groups leave when idle for max_idle polls or when the host bumps
//                   ctl[CX_EPOCH]; the host replaces the instance every ~100 ms because Windows resets the GPU (TDR)
//                   when one kernel runs for about 2 s (m57b).
//   persistent = 0: launched per job (baseline, same code path).
//
// Job protocol. Measured on Adreno X2-90 (gpu-probe2/3): GPU atomic loads and stores on fine-grained SVM reach the CPU
// and back in 1-7 us from any work group, but atomic read-modify-writes from different work groups on the same SVM
// word are not reliable (lost updates, wrong return values), and plain loads inside a running kernel can return
// stale data (m57). So there is no shared counter at all:
//   the CPU writes the job (parameters, pairs, q8_1 activations) and then stores its tag to ctl[CX_REQ] (release);
//   every work group polls ctl[CX_REQ], reads the job with atomic loads, computes a contiguous range of tiles
//   (one tile = one pair x 4 rows, 16 lanes per row splitting K: a lane-per-row loop over all of K was latency bound
//   at ~400 us per op in m57d), writes them with atomic stores, and stores the tag to its own word
//   ctl[CX_ACK + 16 * wg] (release). The CPU waits until every work group has acknowledged.
//   ctl[CX_LIVE + 16 * wg] = launch id while the work group runs, -launch id after it left, so the CPU can tell a
//   partly exited instance from one that has not started yet.
// The activation row of a pair is staged once per work group into local memory.

#define CX_REQ     0
#define CX_EPOCH  16
#define CX_P      64
#define CX_ACK   256            // + 16 * work group
#define CX_LIVE  (256 + 16 * 64)
#define CX_LMAXK 8192           // largest ne00 (local memory staging of one q8_1 row)
#define CX_RPT   4              // rows per tile
#define CX_SPL   16             // lanes per row: each takes 1/16 of K (64 = CX_RPT * CX_SPL)

#define CX_LD(p)     atomic_load_explicit((volatile GQ atomic_int *) (p), memory_order_relaxed, memory_scope_all_svm_devices)
#define CX_LDA(p)    atomic_load_explicit((volatile GQ atomic_int *) (p), memory_order_acquire, memory_scope_all_svm_devices)
#define CX_ST(p, v)  atomic_store_explicit((volatile GQ atomic_int *) (p), (v), memory_order_relaxed, memory_scope_all_svm_devices)
#define CX_STR(p, v) atomic_store_explicit((volatile GQ atomic_int *) (p), (v), memory_order_release, memory_scope_all_svm_devices)

#ifndef cl_khr_integer_dot_product
static inline int dot_acc_sat_4x8packed_ss_int(uint a, uint b, int c) {
    const char4 x = as_char4(a), y = as_char4(b);
    return c + (int) x.s0 * (int) y.s0 + (int) x.s1 * (int) y.s1 + (int) x.s2 * (int) y.s2 + (int) x.s3 * (int) y.s3;
}
#endif

static inline int cx_dot4(const uint * q, const uint4 a) {
    int r = 0;
    r = dot_acc_sat_4x8packed_ss_int(q[0], a.x, r);
    r = dot_acc_sat_4x8packed_ss_int(q[1], a.y, r);
    r = dot_acc_sat_4x8packed_ss_int(q[2], a.z, r);
    r = dot_acc_sat_4x8packed_ss_int(q[3], a.w, r);
    return r;
}

// one output row of one expert: dot(weight row, q8_1 activation row)
#define CX_DEF_ROWDOT(T, NR, SB, BLK, SPLIT)                                                                      \
static float cx_rowdot_##T(GQ const uchar * we, uint row, uint ne00, uint s0, uint s1, __local const uint * a_row, \
                           __local const float * da, __local const float * sa) {                                  \
    const uint rr = row % (NR);                                                                                    \
    GQ const uchar * rp = we + (ulong) (row / (NR)) * (ne00 / (SB)) * (BLK);                                       \
    float acc = 0.0f;                                                                                              \
    for (uint sub = s0; sub < s1; ++sub) {                                                                         \
        uint qw[8];                                                                                                \
        float sc0, sc1, bias;                                                                                      \
        cpul_load_##T(rp + (ulong) (sub / ((SB) / 32)) * (BLK), rr, sub % ((SB) / 32), qw, &sc0, &sc1, &bias);    \
        const uint4 a0 = vload4(0, a_row + sub * 8);                                                               \
        const uint4 a1 = vload4(1, a_row + sub * 8);                                                               \
        const int lo = cx_dot4(qw, a0);                                                                            \
        const int hi = cx_dot4(qw + 4, a1);                                                                        \
        const float t = (SPLIT) ? sc0 * (float) lo + sc1 * (float) hi : sc0 * (float) (lo + hi);                  \
        acc += da[sub] * t - bias * sa[sub];                                                                       \
    }                                                                                                              \
    return acc;                                                                                                    \
}

CX_DEF_ROWDOT(8,  4,  32,  136, 0)
CX_DEF_ROWDOT(12, 8, 256, 1152, 0)
CX_DEF_ROWDOT(13, 8, 256, 1408, 0)
CX_DEF_ROWDOT(14, 8, 256, 1680, 1)
CX_DEF_ROWDOT(20, 4,  32,   72, 0)

#define CX_W_PARAMS                                                                                                 \
    GQ const uchar * w0,  GQ const uchar * w1,  GQ const uchar * w2,  GQ const uchar * w3,                         \
    GQ const uchar * w4,  GQ const uchar * w5,  GQ const uchar * w6,  GQ const uchar * w7,                         \
    GQ const uchar * w8,  GQ const uchar * w9,  GQ const uchar * w10, GQ const uchar * w11,                        \
    GQ const uchar * w12, GQ const uchar * w13, GQ const uchar * w14, GQ const uchar * w15
#define CX_W_ARGS w0, w1, w2, w3, w4, w5, w6, w7, w8, w9, w10, w11, w12, w13, w14, w15

static GQ const uchar * cx_w(int s, CX_W_PARAMS) {
    switch (s) {
        case 0:  return w0;   case 1:  return w1;   case 2:  return w2;   case 3:  return w3;
        case 4:  return w4;   case 5:  return w5;   case 6:  return w6;   case 7:  return w7;
        case 8:  return w8;   case 9:  return w9;   case 10: return w10;  case 11: return w11;
        case 12: return w12;  case 13: return w13;  case 14: return w14;  default: return w15;
    }
}

typedef struct {
    int   type, ne00, ne01, nrb, ntiles;
    GQ const uchar * w;   // slot buffer + w_off
    ulong es;             // expert stride (bytes)
} cx_job;

static cx_job cx_load_job(GQ int * ctl, CX_W_PARAMS) {
    cx_job j;
    j.type   = CX_LD(ctl + CX_P + 0);
    j.ne00   = CX_LD(ctl + CX_P + 1);
    j.ne01   = CX_LD(ctl + CX_P + 2);
    j.nrb    = CX_LD(ctl + CX_P + 5);
    j.ntiles = CX_LD(ctl + CX_P + 6);
    const ulong w_off = (ulong) (uint) CX_LD(ctl + CX_P + 8)  | ((ulong) (uint) CX_LD(ctl + CX_P + 9)  << 32);
    j.es              = (ulong) (uint) CX_LD(ctl + CX_P + 10) | ((ulong) (uint) CX_LD(ctl + CX_P + 11) << 32);
    j.w = cx_w(CX_LD(ctl + CX_P + 4), CX_W_ARGS) + w_off;
    return j;
}

__attribute__((reqd_work_group_size(64, 1, 1)))
kernel void kernel_coexec_moe(
        CX_W_PARAMS,
        GQ int         * ctl,
        GQ int         * pairs,   // int4 (expert, out offset in floats, q8_1 row, 0)
        GQ uint        * qa,      // q8_1 rows: 8 packed int8x4 words per 32-block
        GQ float       * da,      // per 32-block scale
        GQ float       * sa,      // per 32-block scale * sum(q)
        GQ float       * out,
        int start_tag,
        int persistent,
        int max_idle,
        int backoff,      // delay between idle polls (iterations), so that idle work groups do not load the fabric
        int epoch,        // work groups leave once ctl[CX_EPOCH] differs
        int launch_id,
        int diag) {       // timing diagnostics (wrong results): 1 skip all work, 2 skip activation staging, 4 skip the dot
    local int l_v;
    local volatile int l_spin;
    local uint  l_qa[CX_LMAXK / 4];
    local float l_da[CX_LMAXK / 32];
    local float l_sa[CX_LMAXK / 32];
    local float l_red[64];
    const uint lid = get_local_id(0);
    const int  wg  = get_group_id(0);
    const int  nwg = get_num_groups(0);

    if (lid == 0) {
        CX_STR(ctl + CX_LIVE + 16 * wg, launch_id);
    }
    int tag = start_tag;
    for (;;) {
        // wait for a job with a tag other than the last one
        if (lid == 0) {
            int v, spins = 0;
            for (;;) {
                if (CX_LD(ctl + CX_EPOCH) != epoch) {
                    v = -1;    // superseded or stopped by the host
                    break;
                }
                v = CX_LDA(ctl + CX_REQ);
                if (v != tag) {
                    break;
                }
                if (++spins > max_idle) {
                    v = -1;
                    break;
                }
                for (int k = 0; k < backoff; ++k) {
                    l_spin = k;
                }
            }
            l_v = v;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        const int v = l_v;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (v < 0) {
            break;
        }
        tag = v;
        const cx_job j = cx_load_job(ctl, CX_W_ARGS);
        // contiguous tile range: a work group mostly stays on one pair, so the activation row is staged rarely
        const int t0 = (int) (((long) wg * j.ntiles) / nwg);
        const int t1 = (int) (((long) (wg + 1) * j.ntiles) / nwg);
        const uint nb = (uint) j.ne00 >> 5;
        const uint r  = lid / CX_SPL;
        const uint sl = lid % CX_SPL;
        const uint s0 = sl * nb / CX_SPL;
        const uint s1 = (sl + 1) * nb / CX_SPL;
        int cur = -1, po = 0;
        GQ const uchar * we = j.w;
        for (int idx = (diag & 1) ? t1 : t0; idx < t1; ++idx) {
            const int p = idx / j.nrb;
            if (p != cur) {
                cur = p;
                const int pe = CX_LD(pairs + 4 * p + 0);
                const int pq = CX_LD(pairs + 4 * p + 2);
                po = CX_LD(pairs + 4 * p + 1);
                we = j.w + (ulong) pe * j.es;
                barrier(CLK_LOCAL_MEM_FENCE);   // previous pair's row no longer read
                for (uint i = (diag & 2) ? nb * 8 : lid; i < nb * 8; i += 64) {
                    l_qa[i] = (uint) CX_LD(qa + (ulong) pq * nb * 8 + i);
                }
                for (uint i = (diag & 2) ? nb : lid; i < nb; i += 64) {
                    l_da[i] = as_float(CX_LD(da + (ulong) pq * nb + i));
                    l_sa[i] = as_float(CX_LD(sa + (ulong) pq * nb + i));
                }
                barrier(CLK_LOCAL_MEM_FENCE);
            }
            const uint row = (uint) (idx % j.nrb) * CX_RPT + r;
            float part = 0.0f;
            if (!(diag & 4)) switch (j.type) {
                case 8:  part = cx_rowdot_8 (we, row, (uint) j.ne00, s0, s1, l_qa, l_da, l_sa); break;
                case 12: part = cx_rowdot_12(we, row, (uint) j.ne00, s0, s1, l_qa, l_da, l_sa); break;
                case 13: part = cx_rowdot_13(we, row, (uint) j.ne00, s0, s1, l_qa, l_da, l_sa); break;
                case 14: part = cx_rowdot_14(we, row, (uint) j.ne00, s0, s1, l_qa, l_da, l_sa); break;
                default: part = cx_rowdot_20(we, row, (uint) j.ne00, s0, s1, l_qa, l_da, l_sa); break;
            }
            l_red[lid] = part;
            barrier(CLK_LOCAL_MEM_FENCE);
            if (sl == 0) {
                float acc = 0.0f;
                for (uint k = 0; k < CX_SPL; ++k) {
                    acc += l_red[lid + k];
                }
                CX_ST(out + (uint) po + row, as_int(acc));
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_release, memory_scope_all_svm_devices);
        barrier(CLK_GLOBAL_MEM_FENCE);
        if (lid == 0) {
            CX_STR(ctl + CX_ACK + 16 * wg, tag);
        }
        if (!persistent) {
            break;
        }
    }
    if (lid == 0) {
        CX_STR(ctl + CX_LIVE + 16 * wg, -launch_id);
    }
}

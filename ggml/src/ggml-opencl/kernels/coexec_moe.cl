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
//                   (no kernel launch per op). Work groups exit when idle for max_idle polls or after max_jobs jobs
//                   (Windows TDR); the host relaunches on demand.
//   persistent = 0: launched per job (baseline, same code path).
//
// Job protocol (ctl is fine-grained SVM with atomics, shared with the CPU):
//   the host writes the job parameters, pairs and q8_1 activations with plain stores, resets ctl[CX_TDONE] to
//   tag << 20 and publishes the job with a release store of tag << 20 to ctl[CX_TNEXT]. Work groups claim tiles
//   (one pair x 64 rows) with fetch_add on ctl[CX_TNEXT]; the 11-bit tag in the high bits tells a claim of a newer
//   job apart, so a work group that lags behind switches jobs instead of using stale parameters. The work group
//   that completes the last tile stores the tag to ctl[CX_DONE] (release); the host spins on it (acquire).
//   ctl[CX_P + 7] (quit) published with ntiles = 0 stops a persistent instance.

#define CX_TAG_SHIFT 20
#define CX_IDX_MASK  ((1 << CX_TAG_SHIFT) - 1)
#define CX_TNEXT  0
#define CX_TDONE 16
#define CX_DONE  32
#define CX_ALIVE 48
#define CX_P     64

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
static float cx_rowdot_##T(GQ const uchar * we, uint row, uint ne00, GQ const uint * a_row,                       \
                           GQ const float * da, GQ const float * sa) {                                            \
    const uint rr = row % (NR);                                                                                    \
    const uint nb = ne00 >> 5;                                                                                     \
    GQ const uchar * rp = we + (ulong) (row / (NR)) * (ne00 / (SB)) * (BLK);                                       \
    float acc = 0.0f;                                                                                              \
    for (uint sub = 0; sub < nb; ++sub) {                                                                          \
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
    int   type, ne00, ne01, nrb, ntiles, quit;
    GQ const uchar * w;   // slot buffer + w_off
    ulong es;             // expert stride (bytes)
} cx_job;

static cx_job cx_load_job(GQ const int * ctl, CX_W_PARAMS) {
    cx_job j;
    j.type   = ctl[CX_P + 0];
    j.ne00   = ctl[CX_P + 1];
    j.ne01   = ctl[CX_P + 2];
    j.nrb    = ctl[CX_P + 5];
    j.ntiles = ctl[CX_P + 6];
    j.quit   = ctl[CX_P + 7];
    const ulong w_off = (ulong) (uint) ctl[CX_P + 8]  | ((ulong) (uint) ctl[CX_P + 9]  << 32);
    j.es              = (ulong) (uint) ctl[CX_P + 10] | ((ulong) (uint) ctl[CX_P + 11] << 32);
    j.w = cx_w(ctl[CX_P + 4], CX_W_ARGS) + w_off;
    return j;
}

__attribute__((reqd_work_group_size(64, 1, 1)))
kernel void kernel_coexec_moe(
        CX_W_PARAMS,
        GQ int         * ctl,
        GQ const int4  * pairs,   // (expert, out offset in floats, q8_1 row, 0)
        GQ const uint  * qa,      // q8_1 rows: 8 packed int8x4 words per 32-block
        GQ const float * da,      // per 32-block scale
        GQ const float * sa,      // per 32-block scale * sum(q)
        GQ float       * out,
        int start_tag,
        int persistent,
        int max_idle,
        int max_jobs) {
    local int l_v;
    const uint lid = get_local_id(0);
    volatile GQ atomic_int * tnext = (volatile GQ atomic_int *) (ctl + CX_TNEXT);
    volatile GQ atomic_int * tdone = (volatile GQ atomic_int *) (ctl + CX_TDONE);
    volatile GQ atomic_int * done  = (volatile GQ atomic_int *) (ctl + CX_DONE);
    volatile GQ atomic_int * alive = (volatile GQ atomic_int *) (ctl + CX_ALIVE);

    if (lid == 0) {
        atomic_fetch_add_explicit(alive, 1, memory_order_relaxed, memory_scope_all_svm_devices);
    }
    int tag  = start_tag;
    int jobs = 0;
    for (;;) {
        // wait for a job with a tag other than the last one
        if (lid == 0) {
            int v, spins = 0;
            for (;;) {
                v = atomic_load_explicit(tnext, memory_order_acquire, memory_scope_all_svm_devices);
                if ((v >> CX_TAG_SHIFT) != tag) {
                    break;
                }
                if (++spins > max_idle) {
                    v = -1;
                    break;
                }
            }
            l_v = v;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        const int peek = l_v;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (peek < 0) {
            break;    // idle
        }
        tag = peek >> CX_TAG_SHIFT;
        atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire, memory_scope_all_svm_devices);
        cx_job j = cx_load_job(ctl, CX_W_ARGS);
        if (j.quit) {
            break;
        }
        for (;;) {
            if (lid == 0) {
                l_v = atomic_fetch_add_explicit(tnext, 1, memory_order_acq_rel, memory_scope_all_svm_devices);
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            const int c = l_v;
            barrier(CLK_LOCAL_MEM_FENCE);
            if ((c >> CX_TAG_SHIFT) != tag) {
                // claimed into a newer job (published only after ours completed): switch to it
                tag = c >> CX_TAG_SHIFT;
                atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire, memory_scope_all_svm_devices);
                j = cx_load_job(ctl, CX_W_ARGS);
                if (j.quit) {
                    break;
                }
            }
            const int idx = c & CX_IDX_MASK;
            if (idx >= j.ntiles) {
                break;
            }
            const int  p   = idx / j.nrb;
            const uint row = (uint) (idx % j.nrb) * 64 + lid;
            if (row < (uint) j.ne01) {
                const int4 pr = pairs[p];
                const uint nb = (uint) j.ne00 >> 5;
                GQ const uchar * we = j.w + (ulong) pr.x * j.es;
                GQ const uint  * ar = qa + (ulong) pr.z * nb * 8;
                GQ const float * dr = da + (ulong) pr.z * nb;
                GQ const float * sr = sa + (ulong) pr.z * nb;
                float acc;
                switch (j.type) {
                    case 8:  acc = cx_rowdot_8 (we, row, (uint) j.ne00, ar, dr, sr); break;
                    case 12: acc = cx_rowdot_12(we, row, (uint) j.ne00, ar, dr, sr); break;
                    case 13: acc = cx_rowdot_13(we, row, (uint) j.ne00, ar, dr, sr); break;
                    case 14: acc = cx_rowdot_14(we, row, (uint) j.ne00, ar, dr, sr); break;
                    default: acc = cx_rowdot_20(we, row, (uint) j.ne00, ar, dr, sr); break;
                }
                out[(uint) pr.y + row] = acc;
            }
            atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_release, memory_scope_all_svm_devices);
            barrier(CLK_GLOBAL_MEM_FENCE);
            if (lid == 0) {
                const int d = atomic_fetch_add_explicit(tdone, 1, memory_order_acq_rel, memory_scope_all_svm_devices);
                if ((d & CX_IDX_MASK) == j.ntiles - 1) {
                    atomic_store_explicit(done, tag, memory_order_release, memory_scope_all_svm_devices);
                }
            }
        }
        if (j.quit || !persistent || ++jobs >= max_jobs) {
            break;
        }
    }
    if (lid == 0) {
        atomic_fetch_sub_explicit(alive, 1, memory_order_release, memory_scope_all_svm_devices);
    }
}

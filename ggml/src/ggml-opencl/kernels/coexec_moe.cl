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
//                   (no kernel launch per op). Work groups leave when idle for max_idle polls or when told to stop;
//                   the host replaces the instance every ~100 ms because Windows resets the GPU (TDR) when one kernel
//                   runs for about 2 s (m57b).
//   persistent = 0: launched per job (baseline, same code path).
//
// What the Adreno X2-90 does with fine-grained SVM inside a running kernel (gpu-probe2..7, m57):
//   - atomic loads/stores from any work group reach the CPU and back in ~10 us, also under full CPU memory load;
//   - each atomic load costs ~4 us (12 job words read with atomics: 11 -> 60 us per hand-off);
//   - plain loads of an address the GPU has read before can return stale data;
//   - atomic adds from different work groups on one word are unreliable.
// So:
//   - the CPU writes each job to a fresh slot of a ring (256 slots of 64 KB, CX_ARENA): header, pairs, activations,
//     with the job tag at the start and at the end. A slot is reused only every 256 jobs, after megabytes of weight
//     traffic, so the GPU reads it with plain loads; it checks both tags and falls back to atomic loads (and counts
//     it) if they do not match;
//   - the only atomic load per hand-off is the poll of ctl[CX_REQ] (the job tag, release-stored last by the CPU);
//   - work group wg computes a contiguous range of tiles (one tile = one pair x 16 rows: 4 lane groups of 4 rows, 16 lanes per group splitting K),
//     stores the results with atomic stores and acknowledges with the tag in its own word ctl[CX_ACK + 16 wg];
//   - ctl[CX_LIVE + 16 wg] = launch id while the work group runs, -launch id after it left;
//   - stop: the CPU publishes the tag with CX_STOP set (and new jobs carry the new epoch in their header, so a work group
//     that missed the stop still leaves at the next job).

#define CX_REQ     0
#define CX_ACK   256            // + 16 * work group; ctl[CX_ACK + 16 wg + 1] = 1 if this job was read on the slow path
#define CX_LIVE  (256 + 16 * 64)
#define CX_STOP  0x40000000
#define CX_SLOT  65536          // bytes per ring slot
#define CX_NSLOT 256
// slot layout (ints): 0 tag, 1 type, 2 ne00, 3 ne01, 4 npairs, 5 weight buffer, 6 nrb, 7 ntiles, 8 nrows,
//   9/10 w_off, 11/12 expert stride, 13 epoch, 14 byte offset of the trailing tag, 15 first weight row (dense jobs:
//   the GPU computes rows row0 .. row0 + ne01 of one matrix); pairs at 64 (int4 expert, out offset, row, 0); then qa
//   (nrows x nb x 8 uint), da (nrows x nb float), sa (nrows x nb float), trailing tag
#define CX_H_PAIRS 64
#define CX_LMAXK 4096           // largest ne00 (local memory staging of one q8_1 row; small, so more work groups fit)
#define CX_RPT   16             // rows per tile: 4 lane groups x 4 rows per lane
#define CX_SPL   16             // lanes per row group: each takes 1/16 of K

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

// four consecutive rows per lane: four independent dot chains (m59b: one row per lane read weights at ~7 GB/s). Four
// separate row walks rather than one walk with four rows per block: the fused form computed NaN under PoCL.
#define CX_ROWS4(T) (float4) (cx_rowdot_##T(we, wr,     (uint) ne00, s0, s1, l_qa, l_da, l_sa),                     \
                              cx_rowdot_##T(we, wr + 1, (uint) ne00, s0, s1, l_qa, l_da, l_sa),                     \
                              cx_rowdot_##T(we, wr + 2, (uint) ne00, s0, s1, l_qa, l_da, l_sa),                     \
                              cx_rowdot_##T(we, wr + 3, (uint) ne00, s0, s1, l_qa, l_da, l_sa))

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

// a job word: plain load normally, atomic load on the slow path
static inline int cx_rd(GQ const int * p, int slow) {
    return slow ? CX_LD(p) : *p;
}

__attribute__((reqd_work_group_size(64, 1, 1)))
kernel void kernel_coexec_moe(
        CX_W_PARAMS,
        GQ int         * ctl,
        GQ int         * arena,   // CX_NSLOT slots of CX_SLOT bytes
        GQ float       * out,
        int start_tag,
        int persistent,
        int max_idle,
        int backoff,      // delay between idle polls (iterations), so that idle work groups do not load the fabric
        int epoch,
        int launch_id,
        int diag) {       // timing diagnostics (wrong results): 1 skip all work, 2 skip activation staging, 4 skip the dot
    local int l_v;
    local int l_hdr[17];
    local volatile int l_spin;
    local uint  l_qa[CX_LMAXK / 4];
    local float l_da[CX_LMAXK / 32];
    local float l_sa[CX_LMAXK / 32];
    local float4 l_red[64];
    const uint lid = get_local_id(0);
    const int  wg  = get_group_id(0);
    const int  nwg = get_num_groups(0);

    if (lid == 0) {
        CX_STR(ctl + CX_LIVE + 16 * wg, launch_id);
    }
    int tag  = start_tag;
    for (;;) {
        // wait for a new doorbell value
        if (lid == 0) {
            int v, spins = 0;
            for (;;) {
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
            int slow = 0;
            if (v >= 0 && !(v & CX_STOP)) {
                // job header with plain loads; both tags must match, else read the job with atomic loads
                GQ const int * h = arena + (ulong) (v % CX_NSLOT) * (CX_SLOT / 4);
                const int tlen = h[14];
                if (h[0] != v || tlen <= 0 || tlen > CX_SLOT - 4 || h[tlen / 4] != v) {
                    slow = 1;
                }
                for (int k = 0; k < 16; ++k) {
                    l_hdr[k] = cx_rd(h + k, slow);
                }
                if (l_hdr[13] != epoch) {
                    v = -1;    // a job of a newer instance: this one was superseded
                }
            }
            l_v = v;
            l_hdr[16] = slow;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        const int v = l_v;
        if (v < 0 || (v & CX_STOP)) {
            break;
        }
        tag = v;
        const int slow   = l_hdr[16];
        const uint row0  = (uint) l_hdr[15];
        const int type   = l_hdr[1];
        const int ne00   = l_hdr[2];
        const int ne01   = l_hdr[3];
        const int nrb    = ne01 / CX_RPT;   // row tiles of one pair (the host keeps ne01 a multiple of 16)
        const int ntiles = l_hdr[4] * nrb;
        const int nrows  = l_hdr[8];
        const ulong w_off = (ulong) (uint) l_hdr[9]  | ((ulong) (uint) l_hdr[10] << 32);
        const ulong es    = (ulong) (uint) l_hdr[11] | ((ulong) (uint) l_hdr[12] << 32);
        GQ const uchar * wbase = cx_w(l_hdr[5], CX_W_ARGS) + w_off;
        barrier(CLK_LOCAL_MEM_FENCE);   // l_hdr is rewritten by the next poll

        GQ const int  * h  = arena + (ulong) (v % CX_NSLOT) * (CX_SLOT / 4);
        const uint nb = (uint) ne00 >> 5;
        GQ const int  * pr = h + CX_H_PAIRS;
        GQ const uint * qa = (GQ const uint *) (pr + 4 * 64);
        GQ const int  * da = (GQ const int *) (qa + (ulong) nrows * nb * 8);
        GQ const int  * sa = da + (ulong) nrows * nb;

        // contiguous tile range: a work group mostly stays on one pair, so the activation row is staged rarely
        const int t0 = (int) (((long) wg * ntiles) / nwg);
        const int t1 = (int) (((long) (wg + 1) * ntiles) / nwg);
        const uint r  = lid / CX_SPL;   // row group: rows 4r .. 4r+3 of the tile
        const uint sl = lid % CX_SPL;
        const uint s0 = sl * nb / CX_SPL;
        const uint s1 = (sl + 1) * nb / CX_SPL;
        int cur = -1, po = 0;
        GQ const uchar * we = wbase;
        for (int idx = (diag & 1) ? t1 : t0; idx < t1; ++idx) {
            const int p = idx / nrb;
            if (p != cur) {
                cur = p;
                const int pe = cx_rd(pr + 4 * p + 0, slow);
                const int pq = cx_rd(pr + 4 * p + 2, slow);
                po = cx_rd(pr + 4 * p + 1, slow);
                we = wbase + (ulong) pe * es;
                barrier(CLK_LOCAL_MEM_FENCE);   // previous pair's row no longer read
                for (uint i = (diag & 2) ? nb * 8 : lid; i < nb * 8; i += 64) {
                    l_qa[i] = (uint) cx_rd((GQ const int *) qa + (ulong) pq * nb * 8 + i, slow);
                }
                for (uint i = (diag & 2) ? nb : lid; i < nb; i += 64) {
                    l_da[i] = as_float(cx_rd(da + (ulong) pq * nb + i, slow));
                    l_sa[i] = as_float(cx_rd(sa + (ulong) pq * nb + i, slow));
                }
                barrier(CLK_LOCAL_MEM_FENCE);
            }
            const uint row = (uint) (idx % nrb) * CX_RPT + 4 * r;   // first of the lane's 4 output rows
            const uint wr  = row0 + row;                             // weight row
            float4 part = (float4) 0.0f;
            if (!(diag & 4)) switch (type) {
                case 8:  part = CX_ROWS4(8);  break;
                case 12: part = CX_ROWS4(12); break;
                case 13: part = CX_ROWS4(13); break;
                case 14: part = CX_ROWS4(14); break;
                default: part = CX_ROWS4(20); break;
            }
            l_red[lid] = part;
            barrier(CLK_LOCAL_MEM_FENCE);
            if (sl == 0) {
                float4 acc = (float4) 0.0f;
                for (uint k = 0; k < CX_SPL; ++k) {
                    acc += l_red[lid + k];
                }
                CX_ST(out + (uint) po + row + 0, as_int(acc.x));
                CX_ST(out + (uint) po + row + 1, as_int(acc.y));
                CX_ST(out + (uint) po + row + 2, as_int(acc.z));
                CX_ST(out + (uint) po + row + 3, as_int(acc.w));
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_release, memory_scope_all_svm_devices);
        barrier(CLK_GLOBAL_MEM_FENCE);
        if (lid == 0) {
            CX_ST(ctl + CX_ACK + 16 * wg + 1, slow);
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

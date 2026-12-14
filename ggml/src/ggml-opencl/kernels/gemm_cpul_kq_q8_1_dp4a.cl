#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_khr_subgroups : enable
#ifdef cl_khr_integer_dot_product
#pragma OPENCL EXTENSION cl_khr_integer_dot_product : enable
#endif

// Single-copy hybrid prefill GEMMs (dense and MoE) for weights that the CPU backend repacked, read in place.
// Same structure as gemm_cpul_q4_0_q8_1_dp4a.cl / gemm_moe_cpul_q4_0_q8_1_dp4a.cl; only the weight decode differs.
// Built once per weight type with -DCPUL_T=<ggml_type>:
//    8 q8_0    block_q8_0x4,   interleave 8 (aarch64 i8mm repack q8_0_4x8)
//   12 q4_K    block_q4_Kx8,   interleave 8 (aarch64 i8mm repack q4_K_8x8)
//   13 q5_K    block_q5_Kx8,   interleave 8 (aarch64 i8mm repack q5_K_8x8)
//   14 q6_K    block_q6_Kx8,   interleave 8 (aarch64 i8mm repack q6_K_8x8)
//   20 iq4_nl  block_iq4_nlx4, interleave 4 (aarch64 dotprod repack iq4_nl_4x4)
// Every type is decoded per 32-K sub-block of one row into 8 packed int8x4 words (K order) plus
//   w[k] = sc0 * q[k] (k < 16), sc1 * q[k] (k >= 16), minus bias,
// so with q8_1 activations (int8 qa, scale da, sa = da * sum(qa)) a 32-K block contributes
//   da * (sc0 * dot(q[0..15], qa) + sc1 * dot(q[16..31], qa)) - bias * sa.
// sc0 != sc1 only for q6_K (one scale per 16), bias != 0 only for q4_K/q5_K (the sub-block min).
// The code between BEGIN_CPUL_LOAD and END_CPUL_LOAD is also compiled as C by the host-side layout test,
// so it only uses scalar integer code and the CPUL_* access macros.

#ifndef CPUL_T
#error "CPUL_T must be defined"
#endif

#define GQ __global
#define CPUL_U8(p)  ((uint)*(GQ const uchar *)(p))
#define CPUL_I8(p)  ((int)*(GQ const char *)(p))
#define CPUL_U32(p) (*(GQ const uint *)(p))
#define CPUL_F16(p) ((float)*(GQ const half *)(p))
#define CPUL_CONST __constant

// BEGIN_CPUL_LOAD
#if CPUL_T == 8
#define CPUL_NR    4
#define CPUL_SB    32
#define CPUL_BLK   136
#elif CPUL_T == 12
#define CPUL_NR    8
#define CPUL_SB    256
#define CPUL_BLK   1152
#define CPUL_OFF_QS 128
#elif CPUL_T == 13
#define CPUL_NR    8
#define CPUL_SB    256
#define CPUL_BLK   1408
#define CPUL_OFF_QH 128
#define CPUL_OFF_QS 384
#elif CPUL_T == 14
#define CPUL_NR    8
#define CPUL_SB    256
#define CPUL_BLK   1680
#define CPUL_SPLIT 1
#elif CPUL_T == 20
#define CPUL_NR    4
#define CPUL_SB    32
#define CPUL_BLK   72
#else
#error "unsupported CPUL_T"
#endif

#if CPUL_T == 20
CPUL_CONST unsigned char cpul_kvalues_iq4nl[16] = {
    (unsigned char)-127, (unsigned char)-104, (unsigned char)-83, (unsigned char)-65,
    (unsigned char)-49,  (unsigned char)-35,  (unsigned char)-22, (unsigned char)-10,
    1, 13, 25, 38, 53, 69, 89, 113 };

// 4 nibbles (one per byte, bits 0-3) -> 4 int8 codebook values.
// CPUL_LUT 1 (default on the GPU): vector shuffle, the 16-entry codebook stays in registers.
// CPUL_LUT 0: indexed loads from the __constant table (divergent indices, slow on Adreno: 199 vs 251 t/s CPU prefill in m42).
#if defined(__OPENCL_VERSION__) && defined(CPUL_LUT) && CPUL_LUT == 1
static inline uint cpul_lut4(uint n) {
    const char16 kv = (char16)(-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113);
    return as_uint(shuffle(kv, as_uchar4(n)));
}
#else
static inline uint cpul_lut4(uint n) {
    return  (uint)cpul_kvalues_iq4nl[ n        & 15]        |
           ((uint)cpul_kvalues_iq4nl[(n >>  8) & 15] <<  8) |
           ((uint)cpul_kvalues_iq4nl[(n >> 16) & 15] << 16) |
           ((uint)cpul_kvalues_iq4nl[(n >> 24) & 15] << 24);
}
#endif
#endif

#if CPUL_T == 12 || CPUL_T == 13
// 6-bit scale and min of sub-block j (0..7) for row rr (0..7) of a block_q{4,5}_Kx8 (see make_block_q4_Kx8).
static inline void cpul_scale_min_k(GQ const unsigned char * scales, uint rr, uint j, uint * s, uint * m) {
    GQ const unsigned char * b = scales + (j < 4 ? j * 12 : 48 + (j - 4) * 12);
    if (rr < 4) {
        *s = CPUL_U8(b + rr)     & 63;
        *m = CPUL_U8(b + 4 + rr) & 63;
    } else {
        const uint r = rr - 4;
        *s = (CPUL_U8(b + 8 + r) & 15) | ((CPUL_U8(b + r)     >> 6) << 4);
        *m = (CPUL_U8(b + 8 + r) >> 4) | ((CPUL_U8(b + 4 + r) >> 6) << 4);
    }
}
#endif

// blk: the repacked block holding rows [rr - rr % CPUL_NR, +CPUL_NR) x the CPUL_SB-wide K range of sub-block j.
// rr: row within the group, j: 32-K sub-block within the block.
static inline void cpul_load(GQ const unsigned char * blk, uint rr, uint j, uint * qw, float * sc0, float * sc1, float * bias) {
#if CPUL_T == 8
    for (uint k = 0; k < 4; ++k) {
        GQ const unsigned char * p = blk + 8 + (k * 4 + rr) * 8;
        qw[2 * k]     = CPUL_U32(p);
        qw[2 * k + 1] = CPUL_U32(p + 4);
    }
    *sc0 = CPUL_F16(blk + rr * 2);
    *sc1 = *sc0;
    *bias = 0.0f;
    (void) j;
#elif CPUL_T == 20
    for (uint k = 0; k < 4; ++k) {
        const uint u = CPUL_U32(blk + 8 + (k * 4 + rr) * 4);
        qw[k]     = cpul_lut4(u & 0x0F0F0F0Fu);
        qw[4 + k] = cpul_lut4((u >> 4) & 0x0F0F0F0Fu);
    }
    *sc0 = CPUL_F16(blk + rr * 2);
    *sc1 = *sc0;
    *bias = 0.0f;
    (void) j;
#elif CPUL_T == 12 || CPUL_T == 13
    const uint g  = j >> 1;          // 64-K group: low nibbles = sub-block 2g, high nibbles = 2g+1
    const uint sh = (j & 1) * 4;
    for (uint k = 0; k < 4; ++k) {
        GQ const unsigned char * p = blk + CPUL_OFF_QS + ((4 * g + k) * 8 + rr) * 8;
        uint q0 = (CPUL_U32(p)     >> sh) & 0x0F0F0F0Fu;
        uint q1 = (CPUL_U32(p + 4) >> sh) & 0x0F0F0F0Fu;
#if CPUL_T == 13
        GQ const unsigned char * h = blk + CPUL_OFF_QH + (k * 8 + rr) * 8;
        q0 |= ((CPUL_U32(h)     >> j) & 0x01010101u) << 4;
        q1 |= ((CPUL_U32(h + 4) >> j) & 0x01010101u) << 4;
#endif
        qw[2 * k]     = q0;
        qw[2 * k + 1] = q1;
    }
    uint s, m;
    cpul_scale_min_k(blk + 32, rr, j, &s, &m);
    *sc0  = CPUL_F16(blk + rr * 2) * (float) s;
    *sc1  = *sc0;
    *bias = CPUL_F16(blk + 16 + rr * 2) * (float) m;
#elif CPUL_T == 14
    // block_q6_Kx8: d[8] f16 @0, scales[16][8] int8 @16, ql[1024] @144, qh[512] @1168
    const uint hh = j >> 2;          // 128-K half
    const uint t  = j & 3;           // ql +32 bytes for t odd, high nibble for t >= 2, qh bits 2t
    const uint ns = (t >> 1) * 4;
    for (uint k = 0; k < 4; ++k) {
        GQ const unsigned char * pl = blk + 144  + ((8 * hh + 4 * (t & 1) + k) * 8 + rr) * 8;
        GQ const unsigned char * ph = blk + 1168 + ((4 * hh + k) * 8 + rr) * 8;
        uint v0 = ((CPUL_U32(pl)     >> ns) & 0x0F0F0F0Fu) | (((CPUL_U32(ph)     >> (2 * t)) & 0x03030303u) << 4);
        uint v1 = ((CPUL_U32(pl + 4) >> ns) & 0x0F0F0F0Fu) | (((CPUL_U32(ph + 4) >> (2 * t)) & 0x03030303u) << 4);
        // per byte: v - 32 as int8 (no borrow across bytes)
        qw[2 * k]     = ((v0 | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
        qw[2 * k + 1] = ((v1 | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
    }
    const float d = CPUL_F16(blk + rr * 2);
    *sc0  = d * (float) CPUL_I8(blk + 16 + (2 * j)     * 8 + rr);
    *sc1  = d * (float) CPUL_I8(blk + 16 + (2 * j + 1) * 8 + rr);
    *bias = 0.0f;
#endif
}
// END_CPUL_LOAD

#define TILESIZE_N 32
#define CPUL_SUBS (CPUL_SB / 32)

inline int cpul_dot4(const uint * qw, __local const uint * a) {
    int r = 0;
    r = dot_acc_sat_4x8packed_ss_int(qw[0], a[0], r);
    r = dot_acc_sat_4x8packed_ss_int(qw[1], a[1], r);
    r = dot_acc_sat_4x8packed_ss_int(qw[2], a[2], r);
    r = dot_acc_sat_4x8packed_ss_int(qw[3], a[3], r);
    return r;
}

// one token: acc += da * (sc0 * lo + sc1 * hi) - bias * sa
#ifdef CPUL_SPLIT
#define CPUL_TOK(qw, a, sc0, sc1) ((sc0) * (float) cpul_dot4((qw), (a)) + (sc1) * (float) cpul_dot4((qw) + 4, (a) + 4))
#else
#define CPUL_TOK(qw, a, sc0, sc1) ((sc0) * (float) (cpul_dot4((qw), (a)) + cpul_dot4((qw) + 4, (a) + 4)))
#endif

// Dense: dst[N][M] = A[M][K] (repacked, shared host buffer) x B[N][K] (q8_1). 64 rows x 32 tokens per work group.
__attribute__((qcom_wave_pair_mode(1)))
kernel void kernel_gemm_cpul_kq_q8_1_dp4a(
        __global const uchar * src0,
        ulong  offset0,
        __global const uint  * src1_qa,
        __global const half  * src1_da,
        __global const half  * src1_sa,
        __global       float * dst,
        ulong  offsetd,
        int    m,
        int    n_no_padding,
        int    k
) {
    dst  = (global float *)((global char *)dst + offsetd);
    src0 = src0 + offset0;

    const uint lid = get_local_id(0);
    const uint block_id_m = get_global_id(1);
    const uint block_id_n = get_global_id(2);

    const uint row       = block_id_m * 64 + lid;
    const uint col_base  = block_id_n * TILESIZE_N;
    const bool row_valid = row < (uint)m;
    const uint rrow      = row_valid ? row : 0;
    const uint rr        = rrow % CPUL_NR;

    const uint k_u = (uint)k >> 2;
    const uint k_b = (uint)k >> 5;

    __global const uchar * rp = src0 + (ulong)(rrow / CPUL_NR) * ((uint)k / CPUL_SB) * CPUL_BLK;

    __local uint sh_qa[TILESIZE_N][8];
    __local half sh_d[TILESIZE_N];
    __local half sh_s[TILESIZE_N];

    float acc[TILESIZE_N];
    #pragma unroll
    for (int t = 0; t < TILESIZE_N; ++t) acc[t] = 0.0f;

    for (uint step = 0; step < (uint)k; step += 32) {
        const uint sub = step >> 5;

        uint qw[8];
        float sc0, sc1, bias;
        cpul_load(rp + (ulong)(sub / CPUL_SUBS) * CPUL_BLK, rr, sub % CPUL_SUBS, qw, &sc0, &sc1, &bias);

        for (uint idx = lid; idx < TILESIZE_N * 8; idx += 64) {
            const uint t = idx >> 3;
            const uint u = idx & 7;
            const uint c = col_base + t;
            sh_qa[t][u] = (c < (uint)n_no_padding) ? src1_qa[c * k_u + (step >> 2) + u] : 0u;
        }
        if (lid < TILESIZE_N) {
            const uint c = col_base + lid;
            sh_d[lid] = (c < (uint)n_no_padding) ? src1_da[c * k_b + sub] : (half)0;
            sh_s[lid] = (c < (uint)n_no_padding) ? src1_sa[c * k_b + sub] : (half)0;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        #pragma unroll
        for (int t = 0; t < TILESIZE_N; ++t) {
            acc[t] += (float)sh_d[t] * CPUL_TOK(qw, sh_qa[t], sc0, sc1) - bias * (float)sh_s[t];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (!row_valid) {
        return;
    }
    #pragma unroll
    for (int t = 0; t < TILESIZE_N; ++t) {
        const uint c = col_base + t;
        if (c < (uint)n_no_padding) dst[c * (uint)m + row] = acc[t];
    }
}

// MoE: same tiling and router bookkeeping as kernel_gemm_moe_cpul_q4_0_q8_1_dp4a.
__attribute__((qcom_wave_pair_mode(1)))
kernel void kernel_gemm_moe_cpul_kq_q8_1_dp4a(
        __global const uchar *        src0,     // experts in the CPU repack layout
        ulong                         offset0,
        ulong                         expert_stride,   // bytes per expert
        __global     uint *           src1_qa,
        __global     half *           src1_da,
        __global     half *           src1_sa,
        __global     uint *           src2,     // post-router (orig out positions)
        __global     ushort *         src2_emap,// tile -> expert id
        __write_only image1d_buffer_t dst,
        __global     int *            total_tiles,
        uint ne00,
        uint ne01,
        int  is_ragged
) {
    const uint block_id_m = get_global_id(1);
    const uint block_id_n = get_global_id(2);

    if (block_id_n >= total_tiles[0]) {
        return;
    }

    const uint lid = get_local_id(0);

    const ushort expert_id = src2_emap[block_id_n];
    const uint   row = block_id_m * 64;
    const uint   col = block_id_n * TILESIZE_N;

    const uint num_blocks = ne00 >> 5;
    const uint row_idx    = row + lid;
    const uint ne00_u     = ne00 >> 2;

    __local uint sh_qa[TILESIZE_N][8];
    __local half sh_d[TILESIZE_N];
    __local half sh_s[TILESIZE_N];

    __local uint sh_src2[TILESIZE_N];
    __local int  sh_nreal;
    if (lid < TILESIZE_N) {
        sh_src2[lid] = src2[col + lid];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid == 0) {
        int nr = TILESIZE_N;
        if (is_ragged) {
            nr = 0;
            #pragma unroll
            for (int t = 0; t < TILESIZE_N; ++t) {
                if (sh_src2[t] != 0xFFFFFFFFu) ++nr;
            }
        }
        sh_nreal = nr;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const int n_real = sh_nreal;

    const bool row_valid = row_idx < ne01;
    const uint rrow      = row_valid ? row_idx : 0;
    const uint rr        = rrow % CPUL_NR;
    __global const uchar * rp = src0 + offset0 + (ulong)expert_id * expert_stride +
                                (ulong)(rrow / CPUL_NR) * (ne00 / CPUL_SB) * CPUL_BLK;

    float acc[TILESIZE_N];
    #pragma unroll
    for (int t = 0; t < TILESIZE_N; ++t) acc[t] = 0.0f;

    for (uint step = 0; step < ne00; step += 32) {
        const uint sub = step >> 5;

        uint qw[8];
        float sc0, sc1, bias;
        cpul_load(rp + (ulong)(sub / CPUL_SUBS) * CPUL_BLK, rr, sub % CPUL_SUBS, qw, &sc0, &sc1, &bias);

        const uint vlim = (uint)n_real * 2;
        for (uint idx = lid; idx < vlim; idx += 64) {
            const uint t = idx >> 1;
            const uint h = (idx & 1) << 2;
            uint4 v = vload4(0, &src1_qa[(col + t) * ne00_u + (step >> 2) + h]);
            vstore4(v, 0, &sh_qa[t][h]);
        }
        if (lid < (uint)n_real) {
            sh_d[lid] = src1_da[(col + lid) * num_blocks + sub];
            sh_s[lid] = src1_sa[(col + lid) * num_blocks + sub];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (n_real == TILESIZE_N) {
            #pragma unroll
            for (int t = 0; t < TILESIZE_N; ++t) {
                acc[t] += (float)sh_d[t] * CPUL_TOK(qw, sh_qa[t], sc0, sc1) - bias * (float)sh_s[t];
            }
        } else {
            #pragma unroll 4
            for (int t = 0; t < n_real; ++t) {
                acc[t] += (float)sh_d[t] * CPUL_TOK(qw, sh_qa[t], sc0, sc1) - bias * (float)sh_s[t];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (row_idx >= ne01) {
        return;
    }

    __local uint out_idx[TILESIZE_N];
    if (lid < TILESIZE_N) {
        uint idx = sh_src2[lid];
        if (idx == 0xFFFFFFFF) {
            idx = sh_src2[0];
        }
        out_idx[lid] = idx * ne01;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint m_offset = row + lid;
    if (n_real == TILESIZE_N) {
        #pragma unroll
        for (int t = 1; t < TILESIZE_N; ++t) {
            write_imagef(dst, out_idx[t] + m_offset, acc[t]);
        }
        barrier(CLK_GLOBAL_MEM_FENCE);
        write_imagef(dst, out_idx[0] + m_offset, acc[0]);
    } else {
        for (int t = 0; t < n_real; ++t) {
            write_imagef(dst, out_idx[t] + m_offset, acc[t]);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Decode co-execution with the CPU (ggml_cpu_coexec): the GPU computes some of the selected experts of a MUL_MAT_ID
// for a few tokens while the CPU computes the rest, both reading the same repacked weights.

// q8_1 activations for a few rows: one work-item per 32-element block. qa: int8 x 32 per block, da = amax/127, sa = da*sum.
kernel void kernel_quant_rows_q8_1(
        __global const float * src,
        ulong  offset,       // bytes
        ulong  row_stride,   // bytes between rows of src
        int    ne0,          // elements per row (multiple of 32)
        int    nrows,
        __global uint * qa,
        __global half * da,
        __global half * sa
) {
    const int nb  = ne0 >> 5;
    const int gid = get_global_id(0);
    if (gid >= nb * nrows) {
        return;
    }
    const int r = gid / nb;
    const int b = gid % nb;
    __global const float * x = (__global const float *)((__global const char *)src + offset + (ulong) r * row_stride) + b * 32;
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
        amax = fmax(amax, fabs(x[i]));
    }
    const float d  = amax / 127.0f;
    const float id = d > 0.0f ? 1.0f / d : 0.0f;
    int sum = 0;
    for (int w = 0; w < 8; ++w) {
        uint packed = 0;
        for (int j = 0; j < 4; ++j) {
            const int q = (int) rint(x[w * 4 + j] * id);
            sum += q;
            packed |= ((uint) (q & 0xFF)) << (8 * j);
        }
        qa[(r * nb + b) * 8 + w] = packed;
    }
    da[r * nb + b] = (half) d;
    sa[r * nb + b] = (half) (d * (float) sum);
}

inline int cpul_dot4p(const uint * qw, const uint * a) {
    int r = 0;
    r = dot_acc_sat_4x8packed_ss_int(qw[0], a[0], r);
    r = dot_acc_sat_4x8packed_ss_int(qw[1], a[1], r);
    r = dot_acc_sat_4x8packed_ss_int(qw[2], a[2], r);
    r = dot_acc_sat_4x8packed_ss_int(qw[3], a[3], r);
    return r;
}

// One (expert, token) pair per work-group z, 64 rows per work-group y, one row per work-item.
// pairs[z] = (expert, dst offset in floats, q8_1 row, unused).
__attribute__((qcom_wave_pair_mode(1)))
kernel void kernel_gemv_moe_cpul_kq_q8_1(
        __global const uchar * src0,
        ulong  offset0,
        ulong  expert_stride,
        __global const uint  * qa,
        __global const half  * da,
        __global const half  * sa,
        __global const int4  * pairs,
        __global       float * dst,
        int    ne00,
        int    ne01
) {
    const uint lid = get_local_id(0);
    const uint row = get_group_id(1) * 64 + lid;
    const int4 pr  = pairs[get_group_id(2)];
    if (row >= (uint) ne01) {
        return;
    }
    const uint rr = row % CPUL_NR;
    const uint nb = (uint) ne00 >> 5;
    __global const uchar * rp = src0 + offset0 + (ulong) pr.x * expert_stride + (ulong) (row / CPUL_NR) * ((uint) ne00 / CPUL_SB) * CPUL_BLK;
    __global const uint * a_row = qa + (ulong) pr.z * nb * 8;

    float acc = 0.0f;
    for (uint sub = 0; sub < nb; ++sub) {
        uint qw[8];
        float sc0, sc1, bias;
        cpul_load(rp + (ulong) (sub / CPUL_SUBS) * CPUL_BLK, rr, sub % CPUL_SUBS, qw, &sc0, &sc1, &bias);
        uint a[8];
        const uint4 a0 = vload4(0, a_row + sub * 8);
        const uint4 a1 = vload4(1, a_row + sub * 8);
        a[0] = a0.x; a[1] = a0.y; a[2] = a0.z; a[3] = a0.w;
        a[4] = a1.x; a[5] = a1.y; a[6] = a1.z; a[7] = a1.w;
        const float d = (float) da[pr.z * nb + sub];
#ifdef CPUL_SPLIT
        const float t = sc0 * (float) cpul_dot4p(qw, a) + sc1 * (float) cpul_dot4p(qw + 4, a + 4);
#else
        const float t = sc0 * (float) (cpul_dot4p(qw, a) + cpul_dot4p(qw + 4, a + 4));
#endif
        acc += d * t - bias * (float) sa[pr.z * nb + sub];
    }
    dst[(uint) pr.y + row] = acc;
}

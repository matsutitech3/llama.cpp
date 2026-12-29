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
// Types without a CPU repack layout, read in their plain ggml layout (one row per block):
//   18 iq3_xxs, 21 iq3_s, 22 iq2_s, 23 iq4_xs. All but 23 need the codebook source (iq*_grid.cl) in front;
//   each work group copies it to local memory.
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
#define CPUL_U32H(p) as_uint(vload2(0, (GQ const ushort *)(p)))   // 2-byte aligned
#define CPUL_U16(p) ((uint)*(GQ const ushort *)(p))
#define CPUL_F16(p) ((float)*(GQ const half *)(p))
#define CPUL_CONST __constant
#define CPUL_GRID_Q __local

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
#elif CPUL_T == 23
#define CPUL_NR    1
#define CPUL_SB    256
#define CPUL_BLK   136
#elif CPUL_T == 18
#define CPUL_NR    1
#define CPUL_SB    256
#define CPUL_BLK   98
#elif CPUL_T == 21
#define CPUL_NR    1
#define CPUL_SB    256
#define CPUL_BLK   110
#elif CPUL_T == 22
#define CPUL_NR    1
#define CPUL_SB    256
#define CPUL_BLK   82
#define CPUL_SPLIT 1
#else
#error "unsupported CPUL_T"
#endif

#if CPUL_T == 20 || CPUL_T == 23
CPUL_CONST unsigned char cpul_kvalues_iq4nl[16] = {
    (unsigned char)-127, (unsigned char)-104, (unsigned char)-83, (unsigned char)-65,
    (unsigned char)-49,  (unsigned char)-35,  (unsigned char)-22, (unsigned char)-10,
    1, 13, 25, 38, 53, 69, 89, 113 };

// 4 nibbles (one per byte, bits 0-3) -> 4 int8 codebook values.
// CPUL_LUT 1 (default on the GPU): vector shuffle, the 16-entry codebook stays in registers.
// CPUL_LUT 0: indexed loads from the __constant table (divergent indices, slow on Adreno: 199 vs 251 t/s CPU prefill in m42).
// CPUL_LUT 2: degree 4 polynomial in f32, rounded; exact for all 16 codes (max error 0.434).
// CPUL_LUT 3: degree 5 polynomial in f16 on x = (n - 7.5) / 8, rounded; exact (max error 0.375).
#if defined(__OPENCL_VERSION__) && defined(CPUL_LUT) && CPUL_LUT == 1
static inline uint cpul_lut4(uint n) {
    const char16 kv = (char16)(-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113);
    return as_uint(shuffle(kv, as_uchar4(n)));
}
#elif defined(__OPENCL_VERSION__) && defined(CPUL_LUT) && CPUL_LUT == 2
static inline uint cpul_lut4(uint n) {
    const float4 x = convert_float4(as_uchar4(n));
    float4 y = fma((float4)(1.58659438e-03f), x, (float4)(3.10659493e-02f));
    y = fma(y, x, (float4)(-1.37167533e+00f));
    y = fma(y, x, (float4)(2.41727766e+01f));
    y = fma(y, x, (float4)(-1.26566609e+02f));
    return as_uint(convert_char4_rte(y));
}
#elif defined(__OPENCL_VERSION__) && defined(CPUL_LUT) && CPUL_LUT == 3
static inline uint cpul_lut4(uint n) {
    const half4 x = convert_half4(as_uchar4(n)) * (half4)(0.125h) - (half4)(0.9375h);
    half4 y = fma((half4)(4.74609375h), x, (half4)(4.44140625h));
    y = fma(y, x, (half4)(35.71875h));
    y = fma(y, x, (half4)(-7.265625h));
    y = fma(y, x, (half4)(92.9375h));
    y = fma(y, x, (half4)(-4.41796875h));
    return as_uint(convert_char4_rte(y));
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

#if CPUL_T == 18 || CPUL_T == 21 || CPUL_T == 22
// The low 4 bits of s are the signs of 4 packed magnitudes (all > 0, so no carry between bytes).
static inline uint cpul_sign4(uint g, uint s) {
    const uint m = ((s & 1) | ((s & 2) << 7) | ((s & 4) << 14) | ((s & 8) << 21)) * 0xFFu;
    return (g ^ m) + (m & 0x01010101u);
}
static inline void cpul_load_grid(GQ const unsigned char * blk, uint j, CPUL_GRID_Q const uint * grid, uint * qw, float * sc0, float * sc1, float * bias) {
    const float d = CPUL_F16(blk);
#if CPUL_T == 18
    // block_iq3_xxs: d f16 @0, 8 grid indices per sub-block @2, then per sub-block 4 x 7 sign bits (the 8th is the
    // parity) and a 4-bit scale @66
    GQ const unsigned char * q = blk + 2 + j * 8;
    GQ const unsigned char * a = blk + 66 + j * 4;
    const uint aux  = CPUL_U32H(a);
    const uint g[2] = { CPUL_U32H(q), CPUL_U32H(q + 4) };
    for (uint k = 0; k < 4; ++k) {
        uint s = (aux >> (7 * k)) & 127;
        uint p = s ^ (s >> 4);
        p ^= p >> 2;
        p ^= p >> 1;
        s |= (p & 1) << 7;
        const uint i = g[k >> 1] >> (16 * (k & 1));
        qw[2 * k]     = cpul_sign4(grid[i & 255],        s);
        qw[2 * k + 1] = cpul_sign4(grid[(i >> 8) & 255], s >> 4);
    }
    *sc0 = 0.25f * d * (float) (2 * (aux >> 28) + 1);
    *sc1 = *sc0;
#elif CPUL_T == 21 && defined(CPUL_PACKED)
    // packed iq3_s (ggml-cpu/repack.cpp): d f16 @0, scales[4] @2, 8 fields of 13 bits (index 9, signs 4) in 13 bytes per
    // sub-block @6; odd sub-blocks start at an odd byte
    GQ const unsigned char * p = blk + ((6 + 13 * j) & ~1u);
    uint w0 = CPUL_U32H(p), w1 = CPUL_U32H(p + 4), w2 = CPUL_U32H(p + 8), w3 = CPUL_U16(p + 12);
    if (j & 1) {
        w0 = (w0 >> 8) | (w1 << 24);
        w1 = (w1 >> 8) | (w2 << 24);
        w2 = (w2 >> 8) | (w3 << 24);
        w3 >>= 8;
    }
    const uint f[8] = { w0, w0 >> 13, (w0 >> 26) | (w1 << 6), w1 >> 7, (w1 >> 20) | (w2 << 12), w2 >> 1, w2 >> 14, (w2 >> 27) | (w3 << 5) };
    for (uint k = 0; k < 8; ++k) {
        qw[k] = cpul_sign4(grid[f[k] & 511], f[k] >> 9);
    }
    *sc0 = d * (float) (2 * ((CPUL_U8(blk + 2 + (j >> 1)) >> (4 * (j & 1))) & 15) + 1);
    *sc1 = *sc0;
#elif CPUL_T == 21
    // block_iq3_s: d f16 @0, qs[64] @2, qh[8] @66, signs[32] @74, scales[4] @106 (one 4-bit scale per sub-block)
    const uint qh   = CPUL_U8(blk + 66 + j);
    const uint sg   = CPUL_U32H(blk + 74 + j * 4);
    const uint g[2] = { CPUL_U32H(blk + 2 + j * 8), CPUL_U32H(blk + 6 + j * 8) };
    for (uint k = 0; k < 4; ++k) {
        const uint s = sg >> (8 * k);
        const uint i = g[k >> 1] >> (16 * (k & 1));
        qw[2 * k]     = cpul_sign4(grid[(i & 255)        | (((qh >> (2 * k))     & 1) << 8)], s);
        qw[2 * k + 1] = cpul_sign4(grid[((i >> 8) & 255) | (((qh >> (2 * k + 1)) & 1) << 8)], s >> 4);
    }
    *sc0 = d * (float) (2 * ((CPUL_U8(blk + 106 + (j >> 1)) >> (4 * (j & 1))) & 15) + 1);
    *sc1 = *sc0;
#else
    // block_iq2_s: d f16 @0, qs[32] @2, signs[32] @34, qh[8] @66, scales[8] @74 (one 4-bit scale per 16)
    const uint qh = CPUL_U8(blk + 66 + j);
    const uint sc = CPUL_U8(blk + 74 + j);
    const uint g  = CPUL_U32H(blk + 2 + j * 4);
    const uint sg = CPUL_U32H(blk + 34 + j * 4);
    for (uint k = 0; k < 4; ++k) {
        const uint i = ((g >> (8 * k)) & 255) | (((qh >> (2 * k)) & 3) << 8);
        const uint s = sg >> (8 * k);
        qw[2 * k]     = cpul_sign4(grid[2 * i],     s);
        qw[2 * k + 1] = cpul_sign4(grid[2 * i + 1], s >> 4);
    }
    *sc0 = 0.125f * d * (float) (2 * (sc & 15) + 1);
    *sc1 = 0.125f * d * (float) (2 * (sc >> 4) + 1);
#endif
    *bias = 0.0f;
}
#endif

#if CPUL_T != 18 && CPUL_T != 21 && CPUL_T != 22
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
#elif CPUL_T == 23
    // block_iq4_xs: d f16 @0, scales_h u16 @2, scales_l[4] @4, qs[128] @8
    for (uint k = 0; k < 4; ++k) {
        const uint u = CPUL_U32(blk + 8 + j * 16 + k * 4);
        qw[k]     = cpul_lut4(u & 0x0F0F0F0Fu);
        qw[4 + k] = cpul_lut4((u >> 4) & 0x0F0F0F0Fu);
    }
    const uint h  = CPUL_U8(blk + 2 + (j >> 2));
    const uint ls = ((CPUL_U8(blk + 4 + (j >> 1)) >> (4 * (j & 1))) & 15) | (((h >> (2 * (j & 3))) & 3) << 4);
    *sc0  = CPUL_F16(blk) * (float) ((int) ls - 32);
    *sc1  = *sc0;
    *bias = 0.0f;
    (void) rr;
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
#endif
// END_CPUL_LOAD

// Timing ablations (results are wrong): CPUL_ABLATE bit0 = synthetic weights (no global reads, no decode),
// bit1 = raw weight words (global reads, no decode), bit2 = skip the activation tile fill.
#ifndef CPUL_ABLATE
#define CPUL_ABLATE 0
#endif
#ifndef CPUL_PF
#define CPUL_PF 0
#endif
#if CPUL_T != 18 && CPUL_T != 21 && CPUL_T != 22
inline void cpul_load_x(GQ const unsigned char * blk, uint rr, uint sub, uint * qw, float * sc0, float * sc1, float * bias) {
#if (CPUL_ABLATE & 1)
    for (uint u = 0; u < 8; ++u) qw[u] = (rr + 1u) * 0x9e3779b1u + (sub + 1u) * 0x85ebca6bu + u * 0xc2b2ae35u;
    *sc0 = 0.015625f * (float)(1 + (sub & 3)); *sc1 = *sc0; *bias = 0.0f;
#elif (CPUL_ABLATE & 2)
    for (uint u = 0; u < 8; ++u) qw[u] = CPUL_U32(blk + 8 + ((u & 3) * 4 + rr) * 4) ^ (u * 0x01010101u);
    *sc0 = CPUL_F16(blk + rr * 2); *sc1 = *sc0; *bias = 0.0f;
    (void) sub;
#else
    cpul_load(blk, rr, sub, qw, sc0, sc1, bias);
#endif
}
#endif


// Software pipelined variant (CPUL_PF 1): the activation tile and, for iq4_nl, the raw weight words of the next
// K step are loaded into registers before the current step is computed.
#if CPUL_T == 20
inline void cpul_fetch20(GQ const unsigned char * blk, uint rr, uint * wu, float * wsc) {
    for (uint k = 0; k < 4; ++k) {
        wu[k] = CPUL_U32(blk + 8 + (k * 4 + rr) * 4);
    }
    *wsc = CPUL_F16(blk + rr * 2);
}
inline void cpul_dec20(const uint * wu, float wsc, uint * qw, float * sc0, float * sc1, float * bias) {
    for (uint k = 0; k < 4; ++k) {
        qw[k]     = cpul_lut4(wu[k] & 0x0F0F0F0Fu);
        qw[4 + k] = cpul_lut4((wu[k] >> 4) & 0x0F0F0F0Fu);
    }
    *sc0 = wsc; *sc1 = wsc; *bias = 0.0f;
}
#endif

// CPUL_LUT 4 (iq4_nl only): 64-bit entries in local memory, 4 lookups per word (one per byte), result is
// the low 32 bits = qw[k] (low nibbles) and the high 32 bits = qw[4 + k] (high nibbles).
#if CPUL_T == 20 && defined(CPUL_LUT) && CPUL_LUT == 4
#define CPUL_LUT_TAB __local ulong sh_lut[1024];
#define CPUL_LUT_FILL(lid_) \
    for (uint e_ = (lid_); e_ < 1024u; e_ += 64u) { \
        const uint j_ = e_ >> 8, b_ = e_ & 255u; \
        sh_lut[e_] = ((ulong)cpul_kvalues_iq4nl[b_ & 15u] << (8u * j_)) | ((ulong)cpul_kvalues_iq4nl[b_ >> 4] << (32u + 8u * j_)); \
    }
inline void cpul_load20_tab(GQ const unsigned char * blk, uint rr, __local const ulong * t, uint * qw, float * sc0, float * sc1, float * bias) {
    for (uint k = 0; k < 4; ++k) {
        const uint u = CPUL_U32(blk + 8 + (k * 4 + rr) * 4);
        const ulong r = t[u & 255u] | t[256u + ((u >> 8) & 255u)] | t[512u + ((u >> 16) & 255u)] | t[768u + (u >> 24)];
        qw[k]     = (uint)r;
        qw[4 + k] = (uint)(r >> 32);
    }
    *sc0 = CPUL_F16(blk + rr * 2);
    *sc1 = *sc0;
    *bias = 0.0f;
}
#define CPUL_LOAD_CALL(blk_, rr_, sub_, qw_, a_, b_, c_) cpul_load20_tab((blk_), (rr_), sh_lut, (qw_), (a_), (b_), (c_))
#elif CPUL_T == 18 || CPUL_T == 21 || CPUL_T == 22
#if CPUL_T == 18
#define CPUL_GRID_N   256u
#define CPUL_GRID_SRC iq3_xxs_grid
#elif CPUL_T == 21
#define CPUL_GRID_N   512u
#define CPUL_GRID_SRC iq3_s_grid
#else
#define CPUL_GRID_N   2048u
#define CPUL_GRID_SRC iq2_s_grid
#endif
#define CPUL_LUT_TAB __local uint sh_lut[CPUL_GRID_N];
#define CPUL_LUT_FILL(lid_) \
    for (uint e_ = (lid_); e_ < CPUL_GRID_N / 4; e_ += 64u) { \
        vstore4(vload4(e_, CPUL_GRID_SRC), e_, sh_lut); \
    }
#define CPUL_LOAD_CALL(blk_, rr_, sub_, qw_, a_, b_, c_) cpul_load_grid((blk_), (sub_), sh_lut, (qw_), (a_), (b_), (c_))
#else
#define CPUL_LUT_TAB
#define CPUL_LUT_FILL(lid_)
#define CPUL_LOAD_CALL(blk_, rr_, sub_, qw_, a_, b_, c_) cpul_load_x((blk_), (rr_), (sub_), (qw_), (a_), (b_), (c_))
#endif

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
    CPUL_LUT_TAB
    CPUL_LUT_FILL(lid)
    barrier(CLK_LOCAL_MEM_FENCE);

    float acc[TILESIZE_N];
    #pragma unroll
    for (int t = 0; t < TILESIZE_N; ++t) acc[t] = 0.0f;

#if CPUL_PF
    const uint pf_t = lid >> 1;
    const uint pf_h = (lid & 1) << 2;
    const uint pf_c = col_base + pf_t;
    const uint pf_cd = col_base + (lid & 31);
    uint4 av = (uint4)(0u);
    half  dv = (half)0, sv = (half)0;
#if CPUL_T == 20
    uint wu[4]; float wsc;
#endif
#define CPUL_PF_FETCH(step_) { \
        av = (pf_c < (uint)n_no_padding) ? vload4(0, &src1_qa[pf_c * k_u + ((step_) >> 2) + pf_h]) : (uint4)(0u); \
        dv = (pf_cd < (uint)n_no_padding) ? src1_da[pf_cd * k_b + ((step_) >> 5)] : (half)0; \
        sv = (pf_cd < (uint)n_no_padding) ? src1_sa[pf_cd * k_b + ((step_) >> 5)] : (half)0; }
    CPUL_PF_FETCH(0)
#if CPUL_T == 20
    cpul_fetch20(rp, rr, wu, &wsc);
#endif
#endif
    for (uint step = 0; step < (uint)k; step += 32) {
        const uint sub = step >> 5;

        uint qw[8];
        float sc0, sc1, bias;
#if CPUL_PF && CPUL_T == 20
        cpul_dec20(wu, wsc, qw, &sc0, &sc1, &bias);
#else
        CPUL_LOAD_CALL(rp + (ulong)(sub / CPUL_SUBS) * CPUL_BLK, rr, sub % CPUL_SUBS, qw, &sc0, &sc1, &bias);
#endif

#if CPUL_PF
        vstore4(av, 0, &sh_qa[pf_t][pf_h]);
        if (lid < TILESIZE_N) {
            sh_d[lid] = dv;
            sh_s[lid] = sv;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (step + 32 < (uint)k) {
            CPUL_PF_FETCH(step + 32)
#if CPUL_T == 20
            cpul_fetch20(rp + (ulong)((sub + 1) / CPUL_SUBS) * CPUL_BLK, rr, wu, &wsc);
#endif
        }
#else
#if !(CPUL_ABLATE & 4)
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
#endif
        barrier(CLK_LOCAL_MEM_FENCE);
#endif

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
    CPUL_LUT_TAB
    CPUL_LUT_FILL(lid)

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

#if CPUL_PF
    const uint pf_t = lid >> 1;
    const uint pf_h = (lid & 1) << 2;
    const bool pf_a = lid < (uint)n_real * 2;
    const bool pf_d = lid < (uint)n_real;
    uint4 av = (uint4)(0u);
    half  dv = (half)0, sv = (half)0;
#if CPUL_T == 20
    uint wu[4]; float wsc;
#endif
#define CPUL_PF_FETCH(step_) { \
        if (pf_a) av = vload4(0, &src1_qa[(col + pf_t) * ne00_u + ((step_) >> 2) + pf_h]); \
        if (pf_d) { dv = src1_da[(col + lid) * num_blocks + ((step_) >> 5)]; sv = src1_sa[(col + lid) * num_blocks + ((step_) >> 5)]; } }
    CPUL_PF_FETCH(0)
#if CPUL_T == 20
    cpul_fetch20(rp, rr, wu, &wsc);
#endif
#endif
    for (uint step = 0; step < ne00; step += 32) {
        const uint sub = step >> 5;

        uint qw[8];
        float sc0, sc1, bias;
#if CPUL_PF && CPUL_T == 20
        cpul_dec20(wu, wsc, qw, &sc0, &sc1, &bias);
#else
        CPUL_LOAD_CALL(rp + (ulong)(sub / CPUL_SUBS) * CPUL_BLK, rr, sub % CPUL_SUBS, qw, &sc0, &sc1, &bias);
#endif

#if CPUL_PF
        if (pf_a) vstore4(av, 0, &sh_qa[pf_t][pf_h]);
        if (pf_d) {
            sh_d[lid] = dv;
            sh_s[lid] = sv;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (step + 32 < ne00) {
            CPUL_PF_FETCH(step + 32)
#if CPUL_T == 20
            cpul_fetch20(rp + (ulong)((sub + 1) / CPUL_SUBS) * CPUL_BLK, rr, wu, &wsc);
#endif
        }
#else
#if !(CPUL_ABLATE & 4)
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
#endif
        barrier(CLK_LOCAL_MEM_FENCE);
#endif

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

#if CPUL_T == 20
// Pre-decode of iq4_nl blocks (block_iq4_nlx4, 72 B) into the block_q8_0x4 layout (136 B: 4 f16 scales, then
// interleave-8 int8 quants) so the existing q8_0 cpul GEMMs can run on them without any codebook decode.
// One work item per (block, row of the 4-row group). Block order is preserved.
kernel void kernel_cpul_predec_iq4nl(
        __global const uchar * src0,
        ulong  offset0,
        __global       uchar * dst,
        ulong  nblk
) {
    const ulong gid = get_global_id(0);
    if (gid >= nblk * 4) {
        return;
    }
    const ulong b  = gid >> 2;
    const uint  rr = (uint)(gid & 3);
    __global const uchar * s = src0 + offset0 + b * 72;
    __global       uchar * d = dst + b * 136;
    uint qw[8];
    for (uint k = 0; k < 4; ++k) {
        const uint u = CPUL_U32(s + 8 + (k * 4 + rr) * 4);
        qw[k]     = cpul_lut4(u & 0x0F0F0F0Fu);
        qw[4 + k] = cpul_lut4((u >> 4) & 0x0F0F0F0Fu);
    }
    for (uint k = 0; k < 4; ++k) {
        __global uint * o = (__global uint *)(d + 8 + (k * 4 + rr) * 8);
        o[0] = qw[2 * k];
        o[1] = qw[2 * k + 1];
    }
    *(__global ushort *)(d + rr * 2) = *(__global const ushort *)(s + rr * 2);
}
#endif

#if CPUL_T == 12
// Dense q4_K weights with unit sub-block scales (one scale per 256, INT4 QAT checkpoints): steps of 64 K, so every weight
// word is loaded once for both nibbles, no 6-bit scales, half the barriers. CPUL_UT: tokens per tile (64: half the weight reads).
#ifndef CPUL_UT
#define CPUL_UT 32
#endif
inline int cpul_dot8(const uint * qw, __local const uint * a) {
    int r = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) r = dot_acc_sat_4x8packed_ss_int(qw[i], a[i], r);
    return r;
}

__attribute__((qcom_wave_pair_mode(1)))
kernel void kernel_gemm_cpul_q4k_unit_q8_1_dp4a(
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

    const uint lid       = get_local_id(0);
    const uint row       = get_global_id(1) * 64 + lid;
    const uint col_base  = get_global_id(2) * CPUL_UT;
    const uint n         = (uint)n_no_padding;
    const bool row_valid = row < (uint)m;
    const uint rrow      = row_valid ? row : 0;
    const uint rr        = rrow & 7;
    const uint k_u       = (uint)k >> 2;
    const uint k_b       = (uint)k >> 5;
    __global const uchar * rp = src0 + (ulong)(rrow >> 3) * ((uint)k >> 8) * CPUL_BLK;

    __local uint sh_qa[CPUL_UT][16];
    __local half sh_ds[CPUL_UT][4];   // da and sa of the two 32-K blocks

    float acc[CPUL_UT];
    #pragma unroll
    for (int t = 0; t < CPUL_UT; ++t) acc[t] = 0.0f;

    for (uint step = 0; step < (uint)k; step += 64) {
        const uint g = (step >> 6) & 3;
        __global const uchar * blk = rp + (ulong)(step >> 8) * CPUL_BLK;

        uint lo[8], hi[8];
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            const uint2 q = vload2(0, (__global const uint *)(blk + CPUL_OFF_QS + ((4 * g + i) * 8 + rr) * 8));
            lo[2 * i]     = q.x & 0x0F0F0F0Fu;
            lo[2 * i + 1] = q.y & 0x0F0F0F0Fu;
            hi[2 * i]     = (q.x >> 4) & 0x0F0F0F0Fu;
            hi[2 * i + 1] = (q.y >> 4) & 0x0F0F0F0Fu;
        }
        uint s, m0, m1;
        cpul_scale_min_k(blk + 32, rr, 2 * g,     &s, &m0);
        cpul_scale_min_k(blk + 32, rr, 2 * g + 1, &s, &m1);
        const float d  = CPUL_F16(blk + rr * 2);
        const float dm = CPUL_F16(blk + 16 + rr * 2);
        const float b0 = dm * (float)m0;
        const float b1 = dm * (float)m1;

        // 4 words per work item and round
        for (uint idx = lid; idx < CPUL_UT * 4; idx += 64) {
            const uint t = idx >> 2;
            const uint u = (idx & 3) * 4;
            const uint c = col_base + t;
            vstore4(c < n ? vload4(0, &src1_qa[c * k_u + (step >> 2) + u]) : (uint4)(0u), 0, &sh_qa[t][u]);
        }
        if (lid < CPUL_UT) {
            const uint c = col_base + lid;
            const uint b = c * k_b + (step >> 5);
            const bool v = c < n;
            sh_ds[lid][0] = v ? src1_da[b]     : (half)0;
            sh_ds[lid][1] = v ? src1_da[b + 1] : (half)0;
            sh_ds[lid][2] = v ? src1_sa[b]     : (half)0;
            sh_ds[lid][3] = v ? src1_sa[b + 1] : (half)0;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        #pragma unroll
        for (int t = 0; t < CPUL_UT; ++t) {
            const float4 e = convert_float4(vload4(0, sh_ds[t]));
            acc[t] += d * (e.x * (float)cpul_dot8(lo, sh_qa[t]) + e.y * (float)cpul_dot8(hi, sh_qa[t] + 8)) - (b0 * e.z + b1 * e.w);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (!row_valid) {
        return;
    }
    #pragma unroll
    for (int t = 0; t < CPUL_UT; ++t) {
        const uint c = col_base + t;
        if (c < n) dst[c * (uint)m + row] = acc[t];
    }
}
#endif

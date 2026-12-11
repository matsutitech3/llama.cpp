#pragma OPENCL EXTENSION cl_khr_fp16 : enable

// Quantize a contiguous K-major [N, K] f32 activation buffer (K contiguous) into 32-value Q8_1 SoA blocks.
// Store int8 quants, per-block scale d, and scaled sum s = d * sum(qs); one work-item handles each block.
__kernel void kernel_quant_a_q8_1(
        __global const float * src,   // [N * K]
        __global       char  * qa,    // [N * K]
        __global       half  * da,    // [N * (K/32)]
        __global       half  * sa,    // [N * (K/32)]
        int total_blocks              // N * (K/32)
) {
    const int blk = get_global_id(0);
    if (blk >= total_blocks) {
        return;
    }

    const int base = blk * 32;

    float v[32];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        v[i] = src[base + i];
        amax = fmax(amax, fabs(v[i]));
    }

    const float d  = amax / 127.0f;
    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    int sum = 0;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        const int q = (int)rint(v[i] * id);
        qa[base + i] = (char)q;
        sum += q;
    }

    da[blk] = (half)d;
    sa[blk] = (half)(d * (float)sum);
}

// Repack SoA q4_0 (row-major blocks) into the feature-major layout read by the dp4a GEMM.
// dst_q: ushort [K/4][M], 4 nibbles per ushort in K order. dst_d: half [K/32][M].
kernel void kernel_repack_q4_0_soa_ns(
        global const uchar * src_q,
        global const half  * src_d,
        global ushort      * dst_q,
        global half        * dst_d,
        int M,
        int nb,
        int rep            // 1: K blocks once; 2: K blocks written twice (K' = 2K for the two-term activation path)
) {
    const int i = get_global_id(0);
    if (i >= M * nb) {
        return;
    }
    const int row = i / nb;
    const int b0  = i - row * nb;

    global const uint * q = (global const uint *)(src_q + (size_t)i * 16);
    for (int r = 0; r < rep; ++r) {
        const int b = b0 + r * nb;
        dst_d[(size_t)b * M + row] = src_d[i];
        for (int u = 0; u < 4; ++u) {
            const uint w = q[u];
            const uint h = w >> 4;
            const uint lo = (w & 0xFu) | (((w >> 8) & 0xFu) << 4) | (((w >> 16) & 0xFu) << 8) | (((w >> 24) & 0xFu) << 12);
            const uint hi = (h & 0xFu) | (((h >> 8) & 0xFu) << 4) | (((h >> 16) & 0xFu) << 8) | (((h >> 24) & 0xFu) << 12);
            dst_q[((size_t)b * 8 + u) * M + row]     = (ushort)lo;
            dst_q[((size_t)b * 8 + 4 + u) * M + row] = (ushort)hi;
        }
    }
}

// Two-term Q8_1 activation quantization: x ~= q1*d1 + q2*d2 with the second term quantizing the residual of the first.
// Output is laid out as a K' = 2K activation: per token, blocks [0,nb) are term 1 and [nb,2nb) are term 2, so a single
// dp4a GEMM against weights repeated twice along K yields sum(W*x1) + sum(W*x2) ~ W*x at ~14-bit activation precision.
// d is rounded to half first and the quantization is done against that rounded value, so the kernel's dequantization is
// exact. The half rounding of the "-8 * sum" correction is folded into term 2 (sa2 = S - half(sa1)).
__kernel void kernel_quant_a_q8_1_x2(
        __global const float * src,   // [N * K]
        __global       char  * qa,    // [N * 2K]
        __global       half  * da,    // [N * 2nb]
        __global       half  * sa,    // [N * 2nb]
        int total_blocks,             // N * nb
        int nb                        // K / 32
) {
    const int blk = get_global_id(0);
    if (blk >= total_blocks) {
        return;
    }
    const int tok = blk / nb;
    const int b   = blk - tok * nb;
    const int K   = nb * 32;

    float v[32];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        v[i] = src[blk * 32 + i];
        amax = fmax(amax, fabs(v[i]));
    }

    const half  d1h = (half)(amax / 127.0f);
    const float d1  = (float)d1h;
    const float id1 = (d1 > 0.0f) ? (1.0f / d1) : 0.0f;

    int   sum1 = 0;
    float rmax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        const int q = clamp((int)rint(v[i] * id1), -127, 127);
        qa[(size_t)tok * 2 * K + b * 32 + i] = (char)q;
        sum1 += q;
        v[i] -= (float)q * d1;
        rmax = fmax(rmax, fabs(v[i]));
    }

    const half  d2h = (half)(rmax / 127.0f);
    const float d2  = (float)d2h;
    const float id2 = (d2 > 0.0f) ? (1.0f / d2) : 0.0f;

    int sum2 = 0;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        const int q = clamp((int)rint(v[i] * id2), -127, 127);
        qa[(size_t)tok * 2 * K + K + b * 32 + i] = (char)q;
        sum2 += q;
    }

    const float s1  = d1 * (float)sum1;
    const half  s1h = (half)s1;
    const float S   = s1 + d2 * (float)sum2;

    const int o = tok * 2 * nb + b;
    da[o]      = d1h;
    sa[o]      = s1h;
    da[o + nb] = d2h;
    sa[o + nb] = (half)(S - (float)s1h);
}

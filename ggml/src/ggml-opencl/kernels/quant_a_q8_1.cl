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
        int nb
) {
    const int i = get_global_id(0);
    if (i >= M * nb) {
        return;
    }
    const int row = i / nb;
    const int b   = i - row * nb;

    dst_d[(size_t)b * M + row] = src_d[i];

    global const uint * q = (global const uint *)(src_q + (size_t)i * 16);
    for (int u = 0; u < 4; ++u) {
        const uint w = q[u];
        const uint h = w >> 4;
        const uint lo = (w & 0xFu) | (((w >> 8) & 0xFu) << 4) | (((w >> 16) & 0xFu) << 8) | (((w >> 24) & 0xFu) << 12);
        const uint hi = (h & 0xFu) | (((h >> 8) & 0xFu) << 4) | (((h >> 16) & 0xFu) << 8) | (((h >> 24) & 0xFu) << 12);
        dst_q[((size_t)b * 8 + u) * M + row]     = (ushort)lo;
        dst_q[((size_t)b * 8 + 4 + u) * M + row] = (ushort)hi;
    }
}

#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_khr_subgroups : enable
#ifdef cl_khr_integer_dot_product
#pragma OPENCL EXTENSION cl_khr_integer_dot_product : enable
#endif

// Same kernel as gemm_noshuffle_q4_0_q8_1_dp4a.cl, but A is read in the CPU repack layout (block_q4_0x4, interleave 8):
// per 4 rows x 32 K, 72 bytes: d[4] f16, then 8 chunks of 8 bytes (chunk = g*4 + row), nibbles xor 0x88.
// Chunk g of a row: low nibbles = K g*8..g*8+7, high nibbles = K 16+g*8..16+g*8+7.

#define TILESIZE_N 32

inline int dot8_q8a(uint8 qw, __local const uint * a) {
    int r = 0;
    r = dot_acc_sat_4x8packed_ss_int(qw.s0, a[0], r);
    r = dot_acc_sat_4x8packed_ss_int(qw.s1, a[1], r);
    r = dot_acc_sat_4x8packed_ss_int(qw.s2, a[2], r);
    r = dot_acc_sat_4x8packed_ss_int(qw.s3, a[3], r);
    r = dot_acc_sat_4x8packed_ss_int(qw.s4, a[4], r);
    r = dot_acc_sat_4x8packed_ss_int(qw.s5, a[5], r);
    r = dot_acc_sat_4x8packed_ss_int(qw.s6, a[6], r);
    r = dot_acc_sat_4x8packed_ss_int(qw.s7, a[7], r);
    return r;
}

__attribute__((qcom_wave_pair_mode(1)))
kernel void kernel_gemm_cpul_q4_0_q8_1_dp4a(
        __global const uchar * src0,       // A in CPU repack layout [M/4][K/32] x 72 B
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

    const uint row      = block_id_m * 64 + lid;
    const uint col_base = block_id_n * TILESIZE_N;
    const bool row_valid = row < (uint)m;
    const uint rrow     = row_valid ? row : 0;
    const uint rr       = rrow & 3;

    const uint k_u = (uint)k >> 2;
    const uint k_b = (uint)k >> 5;

    __global const uchar * rp = src0 + (ulong)(rrow >> 2) * k_b * 72;

    __local uint sh_qa[TILESIZE_N][8];
    __local half sh_d[TILESIZE_N];
    __local half sh_s[TILESIZE_N];

#define NGROUPS (TILESIZE_N / 4)
    float4 acc[NGROUPS];
    #pragma unroll
    for (int g = 0; g < NGROUPS; ++g) acc[g] = (float4)(0.0f);

    for (uint step = 0; step < (uint)k; step += 32) {
        const uint sub = step >> 5;

        __global const uchar * pb = rp + (ulong)sub * 72;
        const float d_w = (float)(*(__global const half *)(pb + rr * 2));
        const uint2 w0 = *(__global const uint2 *)(pb + 8  + rr * 8) ^ (uint2)(0x88888888u);
        const uint2 w1 = *(__global const uint2 *)(pb + 40 + rr * 8) ^ (uint2)(0x88888888u);
        uint8 qw;
        qw.s0 =  w0.s0       & 0x0F0F0F0Fu;
        qw.s1 =  w0.s1       & 0x0F0F0F0Fu;
        qw.s2 =  w1.s0       & 0x0F0F0F0Fu;
        qw.s3 =  w1.s1       & 0x0F0F0F0Fu;
        qw.s4 = (w0.s0 >> 4) & 0x0F0F0F0Fu;
        qw.s5 = (w0.s1 >> 4) & 0x0F0F0F0Fu;
        qw.s6 = (w1.s0 >> 4) & 0x0F0F0F0Fu;
        qw.s7 = (w1.s1 >> 4) & 0x0F0F0F0Fu;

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

#define LD4(arr, b) ((float4)((float)arr[(b)+0], (float)arr[(b)+1], (float)arr[(b)+2], (float)arr[(b)+3]))
        #pragma unroll
        for (int g = 0; g < NGROUPS; ++g) {
            const int b = g * 4;
            float4 rf;
            rf.s0 = (float)dot8_q8a(qw, sh_qa[b+0]);  rf.s1 = (float)dot8_q8a(qw, sh_qa[b+1]);
            rf.s2 = (float)dot8_q8a(qw, sh_qa[b+2]);  rf.s3 = (float)dot8_q8a(qw, sh_qa[b+3]);
            acc[g] += d_w * (LD4(sh_d, b) * rf - 8.0f * LD4(sh_s, b));
        }
#undef LD4
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (!row_valid) {
        return;
    }

    #pragma unroll
    for (int g = 0; g < NGROUPS; ++g) {
        const uint b = (uint)(g * 4);
        const float4 a = acc[g];
        const uint c0 = col_base + b;
        if (c0 + 0 < (uint)n_no_padding) dst[(c0 + 0) * (uint)m + row] = a.s0;
        if (c0 + 1 < (uint)n_no_padding) dst[(c0 + 1) * (uint)m + row] = a.s1;
        if (c0 + 2 < (uint)n_no_padding) dst[(c0 + 2) * (uint)m + row] = a.s2;
        if (c0 + 3 < (uint)n_no_padding) dst[(c0 + 3) * (uint)m + row] = a.s3;
    }
#undef NGROUPS
}

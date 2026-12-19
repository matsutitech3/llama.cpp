kernel void kernel_ssm_conv_f32_f32(
    global char * src0,
    ulong         offset0,
    global char * src1,
    ulong         offset1,
    global char * dst,
    ulong         offsetd,
    ulong         nb00,
    ulong         nb01,
    ulong         nb02,
    int           ne10,
    ulong         nb11,
    ulong         nb0,
    ulong         nb1,
    ulong         nb2
){
    src0 = src0 + offset0;
    src1 = src1 + offset1;
    dst  = dst  + offsetd;

    int ir = get_global_id(0);
    int i2 = get_global_id(1);
    int i3 = get_global_id(2);

    int nc  = ne10;

    global float * s = (global float *) (src0 + ir*nb01 + i2*nb00 + i3*nb02);
    global float * c = (global float *) (src1 + ir*nb11);
    global float * d = (global float *) (dst  + ir*nb0  + i2*nb1  + i3*nb2);

    float sumf = 0.0f;

    for (int i0 = 0; i0 < nc; ++i0) {
        sumf += s[i0] * c[i0];
    }

    d[0] = sumf;
}

kernel void kernel_ssm_conv_f32_f32_4(
    global char * src0,
    ulong         offset0,
    global char * src1,
    ulong         offset1,
    global char * dst,
    ulong         offsetd,
    ulong         nb00,
    ulong         nb01,
    ulong         nb02,
    int           ne10,
    ulong         nb11,
    ulong         nb0,
    ulong         nb1,
    ulong         nb2
) {
    src0 = src0 + offset0;
    src1 = src1 + offset1;
    dst  = dst  + offsetd;

    int ir = get_global_id(0);
    int i2 = get_global_id(1);
    int i3 = get_global_id(2);

    int nc = ne10;

    global float4 * s = (global float4 *) (src0 + ir*nb01 + i2*nb00 + i3*nb02);
    global float4 * c = (global float4 *) (src1 + ir*nb11);
    global float  * d = (global float  *) (dst  + ir*nb0  + i2*nb1  + i3*nb2);

    float sumf = 0.0f;

    for (int i0 = 0; i0 < nc/4; ++i0) {
        sumf += dot(s[i0], c[i0]);
    }

    d[0] = sumf;
}

// Tiled variant for prompt processing. src0 is [nc-1+n_t, d_inner] with tokens
// contiguous, so the one-thread-per-output kernels above read one cache line per
// lane. Here a work-group stages a 32 channel x (32+nc-1) token tile in local
// memory with coalesced loads along tokens and writes outputs coalesced along
// channels. Requires nb00 == 4, nb0 == 4 and nc <= 8.
#define SC_CH   32
#define SC_TT   32
#define SC_ROWS 8
#define SC_WMAX (SC_TT + 7)
#define SC_WPAD (SC_WMAX + 2)

__attribute__((reqd_work_group_size(SC_CH, SC_ROWS, 1)))
kernel void kernel_ssm_conv_f32_tiled(
    global char * src0,
    ulong         offset0,
    global char * src1,
    ulong         offset1,
    global char * dst,
    ulong         offsetd,
    ulong         nb01,
    ulong         nb02,
    int           ne10,
    ulong         nb11,
    ulong         nb1,
    ulong         nb2,
    int           ne01,
    int           ne1
) {
    src0 = src0 + offset0;
    src1 = src1 + offset1;
    dst  = dst  + offsetd;

    const int lx = get_local_id(0);
    const int ly = get_local_id(1);
    const int c0 = get_group_id(0) * SC_CH;
    const int t0 = get_group_id(1) * SC_TT;
    const int i3 = get_group_id(2);

    const int nc = ne10;
    const int w  = SC_TT + nc - 1;   // tile width in tokens
    const int tw = ne1 + nc - 1;     // tokens available per channel in src0

    local float tile[SC_CH * SC_WPAD];

    const int tid = ly * SC_CH + lx;
    for (int e = tid; e < SC_CH * w; e += SC_CH * SC_ROWS) {
        const int ch = e / w;
        const int tk = e - ch * w;
        float v = 0.0f;
        if (c0 + ch < ne01 && t0 + tk < tw) {
            v = *((global const float *)(src0 + (ulong)(c0 + ch) * nb01 + i3 * nb02) + (t0 + tk));
        }
        tile[ch * SC_WPAD + tk] = v;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const int c = c0 + lx;
    if (c < ne01) {
        float wgt[8];
        global const float * cw = (global const float *)(src1 + (ulong)c * nb11);
        for (int k = 0; k < nc; ++k) {
            wgt[k] = cw[k];
        }
        for (int r = ly; r < SC_TT; r += SC_ROWS) {
            const int t = t0 + r;
            if (t < ne1) {
                float sumf = 0.0f;
                for (int k = 0; k < nc; ++k) {
                    sumf += tile[lx * SC_WPAD + r + k] * wgt[k];
                }
                *((global float *)(dst + (ulong)t * nb1 + i3 * nb2) + c) = sumf;
            }
        }
    }
}

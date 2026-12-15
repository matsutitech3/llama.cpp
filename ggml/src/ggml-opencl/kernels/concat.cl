// concat is a pure copy, so the kernels are keyed by element byte size
// (1/2/4/8) rather than logical type, matching the CUDA backend.

#define KERNEL_CONCAT(SUFFIX, T)                                                     \
kernel void kernel_concat_##SUFFIX(                                                  \
    global  const char * src0,                                                       \
    ulong                offset0,                                                    \
    global  const char * src1,                                                       \
    ulong                offset1,                                                    \
    global        char * dst,                                                        \
    ulong                offsetd,                                                    \
    int             ne00,                                                            \
    int             ne01,                                                            \
    int             ne02,                                                            \
    int             ne03,                                                            \
    ulong           nb00,                                                            \
    ulong           nb01,                                                            \
    ulong           nb02,                                                            \
    ulong           nb03,                                                            \
    ulong           nb10,                                                            \
    ulong           nb11,                                                            \
    ulong           nb12,                                                            \
    ulong           nb13,                                                            \
    int             ne0,                                                             \
    ulong           nb0,                                                             \
    ulong           nb1,                                                             \
    ulong           nb2,                                                             \
    ulong           nb3,                                                             \
    int             dim                                                              \
) {                                                                                  \
    src0 = src0 + offset0;                                                           \
    src1 = src1 + offset1;                                                           \
    dst  = dst  + offsetd;                                                           \
                                                                                     \
    const int i3 = get_group_id(2);                                                  \
    const int i2 = get_group_id(1);                                                  \
    const int i1 = get_group_id(0);                                                  \
                                                                                     \
    int o[4] = {0, 0, 0, 0};                                                         \
    o[dim] = dim == 0 ? ne00 : (dim == 1 ? ne01 : (dim == 2 ? ne02 : ne03));         \
                                                                                     \
    global const T * x;                                                              \
                                                                                     \
    for (int i0 = get_local_id(0); i0 < ne0; i0 += get_local_size(0)) {              \
        if (i0 < ne00 && i1 < ne01 && i2 < ne02 && i3 < ne03) {                      \
            x = (global const T *)(src0 + (i3       )*nb03 + (i2       )*nb02 + (i1       )*nb01 + (i0       )*nb00); \
        } else {                                                                     \
            x = (global const T *)(src1 + (i3 - o[3])*nb13 + (i2 - o[2])*nb12 + (i1 - o[1])*nb11 + (i0 - o[0])*nb10); \
        }                                                                            \
                                                                                     \
        global T * y = (global T *)(dst + i3*nb3 + i2*nb2 + i1*nb1 + i0*nb0);        \
                                                                                     \
        *y = *x;                                                                     \
    }                                                                                \
}

KERNEL_CONCAT(b1, char)
KERNEL_CONCAT(b2, short)
KERNEL_CONCAT(b4, int)
KERNEL_CONCAT(b8, long)

// packed variant for the common dim==0, small-ne0 case (4-byte elements only).
kernel void kernel_concat_b4_pack(
    global  const char * src0,
    ulong                offset0,
    global  const char * src1,
    ulong                offset1,
    global        char * dst,
    ulong                offsetd,
    int             ne00,
    int             ne01,
    int             ne02,
    int             ne03,
    ulong           nb00,
    ulong           nb01,
    ulong           nb02,
    ulong           nb03,
    ulong           nb10,
    ulong           nb11,
    ulong           nb12,
    ulong           nb13,
    int             ne0,
    ulong           nb0,
    ulong           nb1,
    ulong           nb2,
    ulong           nb3,
    int             dim,
    int             ne1,
    int             ne2,
    int             ne3
) {
    src0 = src0 + offset0;
    src1 = src1 + offset1;
    dst  = dst  + offsetd;

    int lsz = get_local_size(0);
    int tpr = min(ne0, lsz);          // threads per row
    int rpw = lsz / tpr;              // rows per workgroup
    int lid = get_local_id(0);
    int row = get_group_id(0)*rpw + lid / tpr;
    int lane = lid - (lid / tpr) * tpr;

    int nrows = ne1*ne2*ne3;
    if (row >= nrows) {
        return;
    }

    int i1 = row % ne1;
    int t  = row / ne1;
    int i2 = t % ne2;
    int i3 = t / ne2;

    int o[4] = {0, 0, 0, 0};
    o[dim] = dim == 0 ? ne00 : (dim == 1 ? ne01 : (dim == 2 ? ne02 : ne03));

    for (int i0 = lane; i0 < ne0; i0 += tpr) {
        global const int * x;
        if (i0 < ne00 && i1 < ne01 && i2 < ne02 && i3 < ne03) {
            x = (global const int *)(src0 + (i3       )*nb03 + (i2       )*nb02 + (i1       )*nb01 + (i0       )*nb00);
        } else {
            x = (global const int *)(src1 + (i3 - o[3])*nb13 + (i2 - o[2])*nb12 + (i1 - o[1])*nb11 + (i0 - o[0])*nb10);
        }

        global int * y = (global int *)(dst + i3*nb3 + i2*nb2 + i1*nb1 + i0*nb0);

        *y = *x;
    }
}

// dim==0 concat whose src1 is a transposed view (contiguous along dim 1, e.g. the ssm conv input
// concat(state, transpose(x), 0)). The generic kernel walks src1 down a column with a stride of a
// whole row, which falls apart once x outgrows the caches (-ub 2048: 82 ms per call instead of 3).
// This one moves 32x32 tiles through local memory: reads run along dim 1, writes along dim 0.
// 4-byte elements; local size 32x8; group (i0 tile, i1 tile, i2 + ne2*i3).
#define CT_TILE 32
#define CT_ROWS 8
kernel void kernel_concat_b4_t1(
    global  const char * src0,
    ulong                offset0,
    global  const char * src1,
    ulong                offset1,
    global        char * dst,
    ulong                offsetd,
    int             ne00,
    int             ne01,
    int             ne02,
    ulong           nb00,
    ulong           nb01,
    ulong           nb02,
    ulong           nb03,
    ulong           nb10,
    ulong           nb11,
    ulong           nb12,
    ulong           nb13,
    int             ne0,
    int             ne1,
    int             ne2,
    ulong           nb0,
    ulong           nb1,
    ulong           nb2,
    ulong           nb3
) {
    src0 = src0 + offset0;
    src1 = src1 + offset1;
    dst  = dst  + offsetd;

    local int tile[CT_TILE][CT_TILE + 1];

    const int tx = get_local_id(0);
    const int ty = get_local_id(1);
    const int b0 = get_group_id(0) * CT_TILE;
    const int b1 = get_group_id(1) * CT_TILE;
    const int i23 = get_group_id(2);
    const int i2 = i23 % ne2;
    const int i3 = i23 / ne2;

    // load: lanes run along dim 1 (contiguous in src1)
    const int l1 = b1 + tx;
    for (int j = ty; j < CT_TILE; j += CT_ROWS) {
        const int i0 = b0 + j;
        int v = 0;
        if (i0 < ne0 && l1 < ne1) {
            global const int * x;
            if (i0 < ne00) {
                x = (global const int *)(src0 + i3*nb03 + i2*nb02 + l1*nb01 + i0*nb00);
            } else {
                x = (global const int *)(src1 + i3*nb13 + i2*nb12 + l1*nb11 + (i0 - ne00)*nb10);
            }
            v = *x;
        }
        tile[j][tx] = v;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // store: lanes run along dim 0 (contiguous in dst)
    const int s0 = b0 + tx;
    for (int j = ty; j < CT_TILE; j += CT_ROWS) {
        const int i1 = b1 + j;
        if (s0 < ne0 && i1 < ne1) {
            *(global int *)(dst + i3*nb3 + i2*nb2 + i1*nb1 + s0*nb0) = tile[tx][j];
        }
    }
}

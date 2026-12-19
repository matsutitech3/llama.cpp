#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#ifdef cl_khr_integer_dot_product
#pragma OPENCL EXTENSION cl_khr_integer_dot_product : enable
#endif

// Sparse (gathered) attention for masks that keep few cells per query.
// 1. sel_compact: mask row -> ordered list of kept cells
// 2. sel_qk:      int8 scores of the kept cells, softmax stats per head
// 3. sel_pv:      p = exp(s - max)/sum, then P*V from the f16 V cache

#define GS_MAX 8
#define SEL_WG 64

kernel void kernel_fa_sel_compact(
        global const char * mask,
        ulong               off_mask,
        ulong               mask_nb1,
        global int        * idx,      // [n_q][cap]
        global int        * cnt,      // [n_q]
        int                 n_kv,
        int                 cap,
        int                 n_q
) {
    const int q   = get_group_id(0);
    const int lid = get_local_id(0);
    if (q >= n_q) {
        return;
    }
    __local int sh_c[SEL_WG + 1];

    global const ushort4 * mrow = (global const ushort4 *)(mask + off_mask + (ulong) q*mask_nb1);
    const int n4  = n_kv / 4;
    const int per = (n4 + SEL_WG - 1) / SEL_WG;
    const int b0  = min(lid*per, n4);
    const int b1  = min(b0 + per, n4);

    int c = 0;
    for (int i = b0; i < b1; ++i) {
        const ushort4 m = mrow[i];
        c += ((m.x & 0x7C00) != 0x7C00) + ((m.y & 0x7C00) != 0x7C00) + ((m.z & 0x7C00) != 0x7C00) + ((m.w & 0x7C00) != 0x7C00);
    }
    sh_c[lid] = c;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid == 0) {
        int run = 0;
        for (int i = 0; i < SEL_WG; ++i) {
            const int t = sh_c[i];
            sh_c[i] = run;
            run += t;
        }
        sh_c[SEL_WG] = run;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    int pos = sh_c[lid];
    global int * out = idx + (size_t) q*cap;
    for (int i = b0; i < b1; ++i) {
        const ushort4 m = mrow[i];
        if ((m.x & 0x7C00) != 0x7C00) { if (pos < cap) out[pos] = 4*i + 0; ++pos; }
        if ((m.y & 0x7C00) != 0x7C00) { if (pos < cap) out[pos] = 4*i + 1; ++pos; }
        if ((m.z & 0x7C00) != 0x7C00) { if (pos < cap) out[pos] = 4*i + 2; ++pos; }
        if ((m.w & 0x7C00) != 0x7C00) { if (pos < cap) out[pos] = 4*i + 3; ++pos; }
    }
    if (lid == 0) {
        cnt[q] = sh_c[SEL_WG];
    }
}

// grid: (SEL_WG*nq, n_head_kv), local SEL_WG. One work-group per (query, KV head).
__attribute__((qcom_wave_pair_mode(1)))
kernel void kernel_fa_sel_qk(
        global const uint  * kq,        // K int8 [head_kv][n_kv][dk]
        global const half  * kd,        // K scales [head_kv][n_kv][dk/32]
        global const uint  * qq,        // Q int8 [head][nq][dk]
        global const half  * qd,        // Q scales [head][nq][dk/32]
        global const int   * idx,       // [nq][cap]
        global const int   * cnt,       // [nq]
        global const char  * mask,
        ulong                off_mask,
        ulong                mask_nb1,
        global       float * sc,        // [head_kv][nq][GS_MAX][cap]
        global       float * st,        // [head_kv][nq][GS_MAX][2]  max, sum
        float                scale,
        int                  dk,
        int                  n_kv,
        int                  nq,
        int                  gsz,
        int                  cap
) {
    const int lid     = get_local_id(0);
    const int q       = get_group_id(0);
    const int head_kv = get_group_id(1);
    const int nblk = dk / 32;
    const int nu   = dk / 4;

    __local uint  sh_q [GS_MAX][64];
    __local half  sh_qd[GS_MAX][8];
    __local float sh_m [GS_MAX][SEL_WG];
    __local float sh_l [GS_MAX][SEL_WG];

    for (int i = lid; i < GS_MAX*64; i += SEL_WG) {
        const int g = i / 64;
        const int u = i % 64;
        uint v = 0u;
        if (g < gsz && u < nu) {
            v = qq[((size_t)(head_kv*gsz + g)*nq + q)*nu + u];
        }
        sh_q[g][u] = v;
    }
    for (int i = lid; i < GS_MAX*8; i += SEL_WG) {
        const int g = i / 8;
        const int b = i % 8;
        half v = (half)0.0f;
        if (g < gsz && b < nblk) {
            v = qd[((size_t)(head_kv*gsz + g)*nq + q)*nblk + b];
        }
        sh_qd[g][b] = v;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const int n = min(cnt[q], cap);
    global const ushort * mrow = (global const ushort *)(mask + off_mask + (ulong) q*mask_nb1);
    global const int * irow = idx + (size_t) q*cap;
    global float * srow = sc + ((size_t)(head_kv*nq + q)*GS_MAX)*cap;

    float mx[GS_MAX];
    float sm[GS_MAX];
    #pragma unroll
    for (int g = 0; g < GS_MAX; ++g) {
        mx[g] = -1.0e30f;
        sm[g] = 0.0f;
    }

    for (int j = lid; j < n; j += SEL_WG) {
        const int    key   = irow[j];
        const size_t kbase = ((size_t)head_kv*n_kv + key)*nu;
        const size_t kdbas = ((size_t)head_kv*n_kv + key)*nblk;
        const float  madd  = (float) vload_half(0, (global const half *)&mrow[key]);

        float acc[GS_MAX];
        #pragma unroll
        for (int g = 0; g < GS_MAX; ++g) {
            acc[g] = 0.0f;
        }
        for (int b = 0; b < nblk; ++b) {
            const uint4 w0 = vload4(0, &kq[kbase + b*8]);
            const uint4 w1 = vload4(0, &kq[kbase + b*8 + 4]);
            const float dks = (float)kd[kdbas + b];
            #pragma unroll
            for (int g = 0; g < GS_MAX; ++g) {
                const uint4 a0 = vload4(0, &sh_q[g][b*8]);
                const uint4 a1 = vload4(0, &sh_q[g][b*8 + 4]);
                int raw = 0;
                raw = dot_acc_sat_4x8packed_ss_int(w0.s0, a0.s0, raw);
                raw = dot_acc_sat_4x8packed_ss_int(w0.s1, a0.s1, raw);
                raw = dot_acc_sat_4x8packed_ss_int(w0.s2, a0.s2, raw);
                raw = dot_acc_sat_4x8packed_ss_int(w0.s3, a0.s3, raw);
                raw = dot_acc_sat_4x8packed_ss_int(w1.s0, a1.s0, raw);
                raw = dot_acc_sat_4x8packed_ss_int(w1.s1, a1.s1, raw);
                raw = dot_acc_sat_4x8packed_ss_int(w1.s2, a1.s2, raw);
                raw = dot_acc_sat_4x8packed_ss_int(w1.s3, a1.s3, raw);
                acc[g] += dks * (float)sh_qd[g][b] * (float)raw;
            }
        }
        #pragma unroll
        for (int g = 0; g < GS_MAX; ++g) {
            if (g < gsz) {
                const float s = acc[g]*scale + madd;
                srow[(size_t)g*cap + j] = s;
                // online softmax statistics of this lane
                const float nm = fmax(mx[g], s);
                sm[g] = sm[g]*exp(mx[g] - nm) + exp(s - nm);
                mx[g] = nm;
            }
        }
    }

    #pragma unroll
    for (int g = 0; g < GS_MAX; ++g) {
        sh_m[g][lid] = mx[g];
        sh_l[g][lid] = sm[g];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < GS_MAX && lid < gsz) {
        const int g = lid;
        float m = -1.0e30f;
        for (int i = 0; i < SEL_WG; ++i) {
            m = fmax(m, sh_m[g][i]);
        }
        float l = 0.0f;
        for (int i = 0; i < SEL_WG; ++i) {
            if (sh_m[g][i] > -1.0e29f) {
                l += sh_l[g][i]*exp(sh_m[g][i] - m);
            }
        }
        global float * o = st + ((size_t)(head_kv*nq + q)*GS_MAX + g)*2;
        o[0] = m;
        o[1] = l;
    }
}

#define PV_CH 256
#define PV16_FLUSH 16

// grid: (SEL_WG*nq, n_head_kv), local SEL_WG. Lane l owns output columns 4l..4l+3.
kernel void kernel_fa_sel_pv(
        global const half  * v,         // V cache f16, byte offset off_v
        ulong                off_v,
        ulong                v_nb1,     // bytes per key row
        ulong                v_nb2,     // bytes per KV head
        global const int   * idx,
        global const int   * cnt,
        global const float * sc,
        global const float * st,
        global       float * dst,       // [n_q_total][n_head][dv], byte offset off_dst
        ulong                off_dst,
        ulong                dst_nb1,   // bytes per head row
        ulong                dst_nb2,   // bytes per query
        int                  q0,
        int                  dv,
        int                  nq,
        int                  gsz,
        int                  cap
) {
    const int lid     = get_local_id(0);
    const int q       = get_group_id(0);
    const int head_kv = get_group_id(1);

    __local float sh_p[PV_CH][GS_MAX];
    __local float sh_inv[GS_MAX];
    __local float sh_max[GS_MAX];

    const int n = min(cnt[q], cap);
    global const int * irow = idx + (size_t) q*cap;
    global const float * srow = sc + ((size_t)(head_kv*nq + q)*GS_MAX)*cap;

    if (lid < GS_MAX) {
        const float m = st[((size_t)(head_kv*nq + q)*GS_MAX + lid)*2 + 0];
        const float l = st[((size_t)(head_kv*nq + q)*GS_MAX + lid)*2 + 1];
        sh_max[lid] = m;
        sh_inv[lid] = l > 0.0f ? 1.0f/l : 0.0f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float4 acc[GS_MAX];
    #pragma unroll
    for (int g = 0; g < GS_MAX; ++g) {
        acc[g] = (float4)(0.0f);
    }

    global const char * vb = (global const char *)v + off_v + (ulong) head_kv*v_nb2;
    const int d0 = lid*4;

    for (int c0 = 0; c0 < n; c0 += PV_CH) {
        const int nc = min(PV_CH, n - c0);
        for (int i = lid; i < PV_CH*GS_MAX; i += SEL_WG) {
            const int j = i / GS_MAX;
            const int g = i % GS_MAX;
            float p = 0.0f;
            if (j < nc && g < gsz) {
                p = exp(srow[(size_t)g*cap + c0 + j] - sh_max[g]) * sh_inv[g];
            }
            sh_p[j][g] = p;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (d0 < dv) {
            for (int j = 0; j < nc; ++j) {
                const int key = irow[c0 + j];
                const float4 vv = convert_float4(vload4(0, (global const half *)(vb + (ulong) key*v_nb1) + d0));
                const float4 p0 = vload4(0, &sh_p[j][0]);
                const float4 p1 = vload4(0, &sh_p[j][4]);
                acc[0] += p0.s0*vv; acc[1] += p0.s1*vv; acc[2] += p0.s2*vv; acc[3] += p0.s3*vv;
                acc[4] += p1.s0*vv; acc[5] += p1.s1*vv; acc[6] += p1.s2*vv; acc[7] += p1.s3*vv;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (d0 < dv) {
        #pragma unroll
        for (int g = 0; g < GS_MAX; ++g) {
            if (g < gsz) {
                const int head = head_kv*gsz + g;
                global float * o = (global float *)((global char *)dst + off_dst + (ulong)(q0 + q)*dst_nb2 + (ulong) head*dst_nb1) + d0;
                vstore4(acc[g], 0, o);
            }
        }
    }
}

// Same as kernel_fa_sel_pv with half4 multiply-adds (2x ALU rate), f32 accumulation across groups of PV16_FLUSH keys.
kernel void kernel_fa_sel_pv16(
        global const half  * v,         // V cache f16, byte offset off_v
        ulong                off_v,
        ulong                v_nb1,     // bytes per key row
        ulong                v_nb2,     // bytes per KV head
        global const int   * idx,
        global const int   * cnt,
        global const float * sc,
        global const float * st,
        global       float * dst,       // [n_q_total][n_head][dv], byte offset off_dst
        ulong                off_dst,
        ulong                dst_nb1,   // bytes per head row
        ulong                dst_nb2,   // bytes per query
        int                  q0,
        int                  dv,
        int                  nq,
        int                  gsz,
        int                  cap
) {
    const int lid     = get_local_id(0);
    const int q       = get_group_id(0);
    const int head_kv = get_group_id(1);

    __local float sh_p[PV_CH][GS_MAX];
    __local float sh_inv[GS_MAX];
    __local float sh_max[GS_MAX];

    const int n = min(cnt[q], cap);
    global const int * irow = idx + (size_t) q*cap;
    global const float * srow = sc + ((size_t)(head_kv*nq + q)*GS_MAX)*cap;

    if (lid < GS_MAX) {
        const float m = st[((size_t)(head_kv*nq + q)*GS_MAX + lid)*2 + 0];
        const float l = st[((size_t)(head_kv*nq + q)*GS_MAX + lid)*2 + 1];
        sh_max[lid] = m;
        sh_inv[lid] = l > 0.0f ? 1.0f/l : 0.0f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float4 acc[GS_MAX];
    half4  hacc[GS_MAX];
    #pragma unroll
    for (int g = 0; g < GS_MAX; ++g) {
        acc[g]  = (float4)(0.0f);
        hacc[g] = (half4)((half)0.0f);
    }

    global const char * vb = (global const char *)v + off_v + (ulong) head_kv*v_nb2;
    const int d0 = lid*4;

    for (int c0 = 0; c0 < n; c0 += PV_CH) {
        const int nc = min(PV_CH, n - c0);
        for (int i = lid; i < PV_CH*GS_MAX; i += SEL_WG) {
            const int j = i / GS_MAX;
            const int g = i % GS_MAX;
            float p = 0.0f;
            if (j < nc && g < gsz) {
                p = exp(srow[(size_t)g*cap + c0 + j] - sh_max[g]) * sh_inv[g];
            }
            sh_p[j][g] = p;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (d0 < dv) {
            // half math, flushed to f32 every PV16_FLUSH keys
            for (int j0 = 0; j0 < nc; j0 += PV16_FLUSH) {
                const int je = min(nc, j0 + PV16_FLUSH);
                for (int j = j0; j < je; ++j) {
                    const int key = irow[c0 + j];
                    const half4 vv = vload4(0, (global const half *)(vb + (ulong) key*v_nb1) + d0);
                    const float4 p0 = vload4(0, &sh_p[j][0]);
                    const float4 p1 = vload4(0, &sh_p[j][4]);
                    hacc[0] = fma((half4)((half)p0.s0), vv, hacc[0]); hacc[1] = fma((half4)((half)p0.s1), vv, hacc[1]);
                    hacc[2] = fma((half4)((half)p0.s2), vv, hacc[2]); hacc[3] = fma((half4)((half)p0.s3), vv, hacc[3]);
                    hacc[4] = fma((half4)((half)p1.s0), vv, hacc[4]); hacc[5] = fma((half4)((half)p1.s1), vv, hacc[5]);
                    hacc[6] = fma((half4)((half)p1.s2), vv, hacc[6]); hacc[7] = fma((half4)((half)p1.s3), vv, hacc[7]);
                }
                #pragma unroll
                for (int g = 0; g < GS_MAX; ++g) {
                    acc[g] += convert_float4(hacc[g]);
                    hacc[g] = (half4)((half)0.0f);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (d0 < dv) {
        #pragma unroll
        for (int g = 0; g < GS_MAX; ++g) {
            if (g < gsz) {
                const int head = head_kv*gsz + g;
                global float * o = (global float *)((global char *)dst + off_dst + (ulong)(q0 + q)*dst_nb2 + (ulong) head*dst_nb1) + d0;
                vstore4(acc[g], 0, o);
            }
        }
    }
}


// Fused variant of qk + pv: one work-group per (query, KV head) walks the kept keys in chunks of SEL_WG. Lane j scores key
// c0+j for all heads of the group (int8 dp4a, as in kernel_fa_sel_qk), the chunk goes through an online softmax, and then all
// lanes accumulate P*V for their four output columns. No score buffer, no second pass over the keys.
// grid: (SEL_WG*nq, n_head_kv), local SEL_WG.
__attribute__((qcom_wave_pair_mode(1)))
kernel void kernel_fa_sel_fused(
        global const uint  * kq,        // K int8 [head_kv][n_kv][dk]
        global const half  * kd,        // K scales [head_kv][n_kv][dk/32]
        global const uint  * qq,        // Q int8 [head][nq][dk]
        global const half  * qd,        // Q scales [head][nq][dk/32]
        global const int   * idx,       // [nq][cap]
        global const int   * cnt,       // [nq]
        global const char  * mask,
        ulong                off_mask,
        ulong                mask_nb1,
        global const half  * v,         // V cache f16, byte offset off_v
        ulong                off_v,
        ulong                v_nb1,
        ulong                v_nb2,
        global       float * dst,       // [n_q_total][n_head][dv], byte offset off_dst
        ulong                off_dst,
        ulong                dst_nb1,
        ulong                dst_nb2,
        float                scale,
        int                  q0,
        int                  dk,
        int                  dv,
        int                  n_kv,
        int                  nq,
        int                  gsz,
        int                  cap
) {
    const int lid     = get_local_id(0);
    const int q       = get_group_id(0);
    const int head_kv = get_group_id(1);
    const int nblk = dk / 32;
    const int nu   = dk / 4;

    __local uint  sh_q [GS_MAX][64];
    __local half  sh_qd[GS_MAX][8];
    __local float sh_s [GS_MAX][SEL_WG];
    __local float sh_p [SEL_WG][GS_MAX];
    __local float sh_l [GS_MAX][SEL_WG];
    __local float sh_m [GS_MAX];
    __local float sh_alpha[GS_MAX];
    __local float sh_inv[GS_MAX];
    __local int   sh_key[SEL_WG];

    for (int i = lid; i < GS_MAX*64; i += SEL_WG) {
        const int g = i / 64;
        const int u = i % 64;
        uint w = 0u;
        if (g < gsz && u < nu) {
            w = qq[((size_t)(head_kv*gsz + g)*nq + q)*nu + u];
        }
        sh_q[g][u] = w;
    }
    for (int i = lid; i < GS_MAX*8; i += SEL_WG) {
        const int g = i / 8;
        const int b = i % 8;
        half w = (half)0.0f;
        if (g < gsz && b < nblk) {
            w = qd[((size_t)(head_kv*gsz + g)*nq + q)*nblk + b];
        }
        sh_qd[g][b] = w;
    }
    if (lid < GS_MAX) {
        sh_m[lid] = -1.0e30f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const int n = min(cnt[q], cap);
    global const ushort * mrow = (global const ushort *)(mask + off_mask + (ulong) q*mask_nb1);
    global const int * irow = idx + (size_t) q*cap;
    global const char * vb = (global const char *)v + off_v + (ulong) head_kv*v_nb2;
    const int d0 = lid*4;

    float4 acc[GS_MAX];
    float  lp[GS_MAX];
    #pragma unroll
    for (int g = 0; g < GS_MAX; ++g) {
        acc[g] = (float4)(0.0f);
        lp[g]  = 0.0f;
    }

    for (int c0 = 0; c0 < n; c0 += SEL_WG) {
        const int  j     = c0 + lid;
        const bool valid = j < n;
        const int  key   = valid ? irow[j] : 0;
        sh_key[lid] = key;

        float s[GS_MAX];
        #pragma unroll
        for (int g = 0; g < GS_MAX; ++g) {
            s[g] = -1.0e30f;
        }
        if (valid) {
            const size_t kbase = ((size_t)head_kv*n_kv + key)*nu;
            const size_t kdbas = ((size_t)head_kv*n_kv + key)*nblk;
            const float  madd  = (float) vload_half(0, (global const half *)&mrow[key]);
            float a[GS_MAX];
            #pragma unroll
            for (int g = 0; g < GS_MAX; ++g) {
                a[g] = 0.0f;
            }
            for (int b = 0; b < nblk; ++b) {
                const uint4 w0 = vload4(0, &kq[kbase + b*8]);
                const uint4 w1 = vload4(0, &kq[kbase + b*8 + 4]);
                const float dks = (float)kd[kdbas + b];
                #pragma unroll
                for (int g = 0; g < GS_MAX; ++g) {
                    const uint4 a0 = vload4(0, &sh_q[g][b*8]);
                    const uint4 a1 = vload4(0, &sh_q[g][b*8 + 4]);
                    int raw = 0;
                    raw = dot_acc_sat_4x8packed_ss_int(w0.s0, a0.s0, raw);
                    raw = dot_acc_sat_4x8packed_ss_int(w0.s1, a0.s1, raw);
                    raw = dot_acc_sat_4x8packed_ss_int(w0.s2, a0.s2, raw);
                    raw = dot_acc_sat_4x8packed_ss_int(w0.s3, a0.s3, raw);
                    raw = dot_acc_sat_4x8packed_ss_int(w1.s0, a1.s0, raw);
                    raw = dot_acc_sat_4x8packed_ss_int(w1.s1, a1.s1, raw);
                    raw = dot_acc_sat_4x8packed_ss_int(w1.s2, a1.s2, raw);
                    raw = dot_acc_sat_4x8packed_ss_int(w1.s3, a1.s3, raw);
                    a[g] += dks * (float)sh_qd[g][b] * (float)raw;
                }
            }
            #pragma unroll
            for (int g = 0; g < GS_MAX; ++g) {
                if (g < gsz) {
                    s[g] = a[g]*scale + madd;
                }
            }
        }
        #pragma unroll
        for (int g = 0; g < GS_MAX; ++g) {
            sh_s[g][lid] = s[g];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (lid < gsz) {
            float cm = -1.0e30f;
            for (int i = 0; i < SEL_WG; ++i) {
                cm = fmax(cm, sh_s[lid][i]);
            }
            const float mo = sh_m[lid];
            const float mn = fmax(mo, cm);
            sh_alpha[lid] = exp(mo - mn);
            sh_m[lid] = mn;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        #pragma unroll
        for (int g = 0; g < GS_MAX; ++g) {
            const float al = (g < gsz) ? sh_alpha[g] : 1.0f;
            const float p  = (valid && g < gsz) ? exp(s[g] - sh_m[g]) : 0.0f;
            sh_p[lid][g] = p;
            lp[g] = lp[g]*al + p;
            acc[g] *= al;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (d0 < dv) {
            const int nc = min(SEL_WG, n - c0);
            for (int jj = 0; jj < nc; ++jj) {
                const int kk = sh_key[jj];
                const float4 vv = convert_float4(vload4(0, (global const half *)(vb + (ulong) kk*v_nb1) + d0));
                const float4 p0 = vload4(0, &sh_p[jj][0]);
                const float4 p1 = vload4(0, &sh_p[jj][4]);
                acc[0] += p0.s0*vv; acc[1] += p0.s1*vv; acc[2] += p0.s2*vv; acc[3] += p0.s3*vv;
                acc[4] += p1.s0*vv; acc[5] += p1.s1*vv; acc[6] += p1.s2*vv; acc[7] += p1.s3*vv;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    #pragma unroll
    for (int g = 0; g < GS_MAX; ++g) {
        sh_l[g][lid] = lp[g];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < gsz) {
        float l = 0.0f;
        for (int i = 0; i < SEL_WG; ++i) {
            l += sh_l[lid][i];
        }
        sh_inv[lid] = l > 0.0f ? 1.0f/l : 0.0f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (d0 < dv) {
        #pragma unroll
        for (int g = 0; g < GS_MAX; ++g) {
            if (g < gsz) {
                const int head = head_kv*gsz + g;
                global float * o = (global float *)((global char *)dst + off_dst + (ulong)(q0 + q)*dst_nb2 + (ulong) head*dst_nb1) + d0;
                vstore4(acc[g]*sh_inv[g], 0, o);
            }
        }
    }
}

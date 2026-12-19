#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#ifdef cl_khr_subgroup_shuffle
#pragma OPENCL EXTENSION cl_khr_subgroup_shuffle : enable
#endif

kernel void kernel_lightning_indexer(
        global const char * q,
        ulong offset_q,
        global const char * k,
        ulong offset_k,
        global const char * w,
        ulong offset_w,
        global const char * mask,
        ulong offset_m,
        global float * dst,
        ulong offset_d,
        int head_size,
        int n_heads,
        int n_tokens,
        int n_keys,
        int n_masks,
        int type_k,
        ulong nbq1,
        ulong nbq2,
        ulong nbq3,
        ulong nbk2,
        ulong nbk3,
        ulong nbw1,
        ulong nbw3,
        ulong nbm1,
        ulong nbm3,
        int use_shuffle
) {
    const int tid = get_local_id(0);
    local int live_flag;
#ifdef cl_khr_subgroup_shuffle
    if (use_shuffle == 2) {
        // Tiled prefill path: one work-group = 4 keys (16 lanes each) x 8 tokens. Each lane keeps its
        // 8 strided K elements in registers and reuses them for all 8 tokens. Lane assignment and the
        // 16-lane reduction tree match the generic path below, so results are bit-identical to it.
        // Tiles whose mask is fully closed (e.g. above the causal diagonal) skip the K reads and math.
        const int l16   = tid & 15;
        const int key_t = get_group_id(0)*4 + tid/16;
        const int tok0  = get_group_id(1)*8;
        const int strm  = get_group_id(2);
        const int ntok  = min(8, n_tokens - tok0);

        global const char * mbase = mask + offset_m + (ulong) (strm % n_masks)*nbm3;
        global float * out = (global float *) ((global char *) dst + offset_d) + ((ulong) strm*n_tokens + tok0)*n_keys;

        if (tid == 0) { live_flag = 0; }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (l16 == 0 && key_t < n_keys) {
            int any = 0;
            for (int t = 0; t < ntok; ++t) {
                const float m = (float) ((global const half *) (mbase + (ulong) (tok0 + t)*nbm1))[key_t];
                any |= (m > -3.0e4f) ? 1 : 0;
            }
            if (any) { atomic_or(&live_flag, 1); }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (live_flag == 0) {
            if (l16 == 0 && key_t < n_keys) {
                for (int t = 0; t < ntok; ++t) {
                    out[(ulong) t*n_keys + key_t] = (float) ((global const half *) (mbase + (ulong) (tok0 + t)*nbm1))[key_t];
                }
            }
            return;
        }

        global const char * kp = k + offset_k + (ulong) key_t*nbk2 + (ulong) strm*nbk3;
        float kreg[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int i = l16 + 16*j;
            kreg[j] = key_t < n_keys ? (type_k == 0 ? ((global const float *) kp)[i] : (float) ((global const half *) kp)[i]) : 0.0f;
        }

        for (int t = 0; t < ntok; ++t) {
            const int token_t = tok0 + t;
            global const char * qp = q + offset_q + (ulong) token_t*nbq2 + (ulong) strm*nbq3;
            global const float * wp = (global const float *) (w + offset_w + (ulong) token_t*nbw1 + (ulong) strm*nbw3);
            float score = 0.0f;
            for (int h = 0; h < n_heads; ++h) {
                global const float * q_head = (global const float *) (qp + (ulong) h*nbq1);
                float sum = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    sum = mad(q_head[l16 + 16*j], kreg[j], sum);
                }
                sum += sub_group_shuffle_xor(sum, 8);
                sum += sub_group_shuffle_xor(sum, 4);
                sum += sub_group_shuffle_xor(sum, 2);
                sum += sub_group_shuffle_xor(sum, 1);
                score = mad(fmax(sum, 0.0f), wp[h], score);
            }
            if (l16 == 0 && key_t < n_keys) {
                out[(ulong) t*n_keys + key_t] = score + (float) ((global const half *) (mbase + (ulong) token_t*nbm1))[key_t];
            }
        }
        return;
    }
#endif
    const int lane = tid & (use_shuffle ? 3 : 15);
    const int key = use_shuffle ? get_group_id(0)*16 + tid/4 : get_group_id(0)*4 + tid/16;
    const int token = get_group_id(1);
    const int stream = get_group_id(2);

    q += offset_q + token*nbq2 + stream*nbq3;
    k += offset_k + (ulong) key*nbk2 + stream*nbk3;
    w += offset_w + token*nbw1 + stream*nbw3;
    mask += offset_m + token*nbm1 + (stream % n_masks)*nbm3;
    dst = (global float *) ((global char *) dst + offset_d);

#ifdef cl_khr_subgroup_shuffle
    if (use_shuffle) {
        // Each group of four lanes keeps one key for all query heads.
        float4 cached[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int i = 4*(lane + j*4);
            cached[j] = key < n_keys ? (type_k == 0 ? vload4(0, (global const float *) k + i) : convert_float4(vload4(0, (global const half *) k + i))) : (float4) (0.0f);
        }

        float score = 0.0f;
        for (int h = 0; h < n_heads; ++h) {
            global const float * q_head = (global const float *) (q + h*nbq1);
            float4 sum = (float4) (0.0f);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                sum = mad(vload4(0, q_head + 4*(lane + j*4)), cached[j], sum);
            }
            float value = sum.s0 + sum.s1 + sum.s2 + sum.s3;
            value += sub_group_shuffle_xor(value, 2);
            value += sub_group_shuffle_xor(value, 1);
            if (lane == 0) {
                score = mad(fmax(value, 0.0f), ((global const float *) w)[h], score);
            }
        }
        if (lane == 0 && key < n_keys) {
            dst[((ulong) stream*n_tokens + token)*n_keys + key] = score + (float) ((global const half *) mask)[key];
        }
        return;
    }
#endif

    local float sums[64];
    float score = 0.0f;
    for (int h = 0; h < n_heads; ++h) {
        global const float * q_head = (global const float *) (q + h*nbq1);
        float sum = 0.0f;
        if (key < n_keys) {
            for (int i = lane; i < head_size; i += 16) {
                float kv;
                if (type_k == 0) {
                    kv = ((global const float *) k)[i];
                } else {
                    kv = (float) ((global const half *) k)[i];
                }
                sum = mad(q_head[i], kv, sum);
            }
        }
        sums[tid] = sum;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int stride = 8; stride > 0; stride /= 2) {
            if (lane < stride) {
                sums[tid] += sums[tid + stride];
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (lane == 0) {
            score = mad(fmax(sums[tid], 0.0f), ((global const float *) w)[h], score);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (lane == 0 && key < n_keys) {
        dst[((ulong) stream*n_tokens + token)*n_keys + key] = score + (float) ((global const half *) mask)[key];
    }
}

// Register-tiled kernel for head_size 128 and 4 indexer heads (prefill). One work-group of 64 lanes computes 32 keys x 32
// tokens: each lane owns 4 keys x 4 tokens x 4 heads of accumulators and walks the 128 K dims in four chunks of 32 staged
// through local memory, so there are no cross-lane reductions. Tiles whose mask is closed everywhere only copy the mask.
kernel void kernel_lightning_indexer_reg4(
        global const char * q,
        ulong offset_q,
        global const char * k,
        ulong offset_k,
        global const char * w,
        ulong offset_w,
        global const char * mask,
        ulong offset_m,
        global float * dst,
        ulong offset_d,
        int head_size,
        int n_heads,
        int n_tokens,
        int n_keys,
        int n_masks,
        int type_k,
        ulong nbq1,
        ulong nbq2,
        ulong nbq3,
        ulong nbk2,
        ulong nbk3,
        ulong nbw1,
        ulong nbw3,
        ulong nbm1,
        ulong nbm3,
        int use_shuffle
) {
    const int tid   = get_local_id(0);
    const int key0  = get_group_id(0)*32;
    const int tok0  = get_group_id(1)*32;
    const int strm  = get_group_id(2);
    const int ntok  = min(32, n_tokens - tok0);

    global const char * mbase = mask + offset_m + (ulong) (strm % n_masks)*nbm3;
    global float * out = (global float *) ((global char *) dst + offset_d) + (ulong) strm*n_tokens*n_keys;

    local int live_flag;
    local float Ks[32*32];   // [d][key]
    local float Qs[32*128];  // [d][token*4 + head]

    if (tid == 0) { live_flag = 0; }
    barrier(CLK_LOCAL_MEM_FENCE);
    {
        const int t  = tid >> 1;
        const int kh = (tid & 1)*16;
        if (t < ntok) {
            global const half * row = (global const half *) (mbase + (ulong) (tok0 + t)*nbm1);
            int any = 0;
            for (int j = 0; j < 16; ++j) {
                const int key = key0 + kh + j;
                if (key < n_keys) { any |= ((float) row[key] > -3.0e4f) ? 1 : 0; }
            }
            if (any) { atomic_or(&live_flag, 1); }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (live_flag == 0) {
        const int t  = tid >> 1;
        const int kh = (tid & 1)*16;
        if (t < ntok) {
            global const half * row = (global const half *) (mbase + (ulong) (tok0 + t)*nbm1);
            for (int j = 0; j < 16; ++j) {
                const int key = key0 + kh + j;
                if (key < n_keys) { out[(ulong) (tok0 + t)*n_keys + key] = (float) row[key]; }
            }
        }
        return;
    }

    const int tg = tid >> 3; // token group, 4 tokens
    const int kg = tid & 7;  // key group, 4 keys
    float acc[4][4][4];      // [token][key][head]
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            #pragma unroll
            for (int h = 0; h < 4; ++h) { acc[t][kk][h] = 0.0f; }
        }
    }

    for (int dc = 0; dc < 128; dc += 32) {
        barrier(CLK_LOCAL_MEM_FENCE);
        {
            const int kr  = tid >> 1;
            const int dd  = (tid & 1)*16;
            const int key = key0 + kr;
            if (key < n_keys) {
                global const char * kp = k + offset_k + (ulong) key*nbk2 + (ulong) strm*nbk3;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float4 v = type_k == 0 ? vload4(0, (global const float *) kp + dc + dd + 4*i)
                                                 : convert_float4(vload4(0, (global const half *) kp + dc + dd + 4*i));
                    Ks[(dd + 4*i + 0)*32 + kr] = v.s0;
                    Ks[(dd + 4*i + 1)*32 + kr] = v.s1;
                    Ks[(dd + 4*i + 2)*32 + kr] = v.s2;
                    Ks[(dd + 4*i + 3)*32 + kr] = v.s3;
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 16; ++i) { Ks[(dd + i)*32 + kr] = 0.0f; }
            }
        }
        {
            const int t     = tid >> 1;
            const int dd    = (tid & 1)*16;
            const int token = tok0 + t;
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                if (token < n_tokens) {
                    global const float * qh = (global const float *) (q + offset_q + (ulong) token*nbq2 + (ulong) strm*nbq3 + (ulong) h*nbq1) + dc + dd;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float4 v = vload4(0, qh + 4*i);
                        Qs[(dd + 4*i + 0)*128 + t*4 + h] = v.s0;
                        Qs[(dd + 4*i + 1)*128 + t*4 + h] = v.s1;
                        Qs[(dd + 4*i + 2)*128 + t*4 + h] = v.s2;
                        Qs[(dd + 4*i + 3)*128 + t*4 + h] = v.s3;
                    }
                } else {
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) { Qs[(dd + i)*128 + t*4 + h] = 0.0f; }
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        for (int d = 0; d < 32; ++d) {
            const float4 kv = vload4(0, Ks + d*32 + kg*4);
            const float4 q0 = vload4(0, Qs + d*128 + tg*16);
            const float4 q1 = vload4(0, Qs + d*128 + tg*16 + 4);
            const float4 q2 = vload4(0, Qs + d*128 + tg*16 + 8);
            const float4 q3 = vload4(0, Qs + d*128 + tg*16 + 12);
            const float kk[4] = { kv.s0, kv.s1, kv.s2, kv.s3 };
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                acc[0][c][0] = mad(q0.s0, kk[c], acc[0][c][0]);
                acc[0][c][1] = mad(q0.s1, kk[c], acc[0][c][1]);
                acc[0][c][2] = mad(q0.s2, kk[c], acc[0][c][2]);
                acc[0][c][3] = mad(q0.s3, kk[c], acc[0][c][3]);
                acc[1][c][0] = mad(q1.s0, kk[c], acc[1][c][0]);
                acc[1][c][1] = mad(q1.s1, kk[c], acc[1][c][1]);
                acc[1][c][2] = mad(q1.s2, kk[c], acc[1][c][2]);
                acc[1][c][3] = mad(q1.s3, kk[c], acc[1][c][3]);
                acc[2][c][0] = mad(q2.s0, kk[c], acc[2][c][0]);
                acc[2][c][1] = mad(q2.s1, kk[c], acc[2][c][1]);
                acc[2][c][2] = mad(q2.s2, kk[c], acc[2][c][2]);
                acc[2][c][3] = mad(q2.s3, kk[c], acc[2][c][3]);
                acc[3][c][0] = mad(q3.s0, kk[c], acc[3][c][0]);
                acc[3][c][1] = mad(q3.s1, kk[c], acc[3][c][1]);
                acc[3][c][2] = mad(q3.s2, kk[c], acc[3][c][2]);
                acc[3][c][3] = mad(q3.s3, kk[c], acc[3][c][3]);
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int token = tok0 + tg*4 + t;
        if (token < n_tokens) {
            const float4 wv = vload4(0, (global const float *) (w + offset_w + (ulong) token*nbw1 + (ulong) strm*nbw3));
            global const half * row = (global const half *) (mbase + (ulong) token*nbm1);
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int key = key0 + kg*4 + c;
                if (key < n_keys) {
                    float score = 0.0f;
                    score = mad(fmax(acc[t][c][0], 0.0f), wv.s0, score);
                    score = mad(fmax(acc[t][c][1], 0.0f), wv.s1, score);
                    score = mad(fmax(acc[t][c][2], 0.0f), wv.s2, score);
                    score = mad(fmax(acc[t][c][3], 0.0f), wv.s3, score);
                    out[(ulong) token*n_keys + key] = score + (float) row[key];
                }
            }
        }
    }
}

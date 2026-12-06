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

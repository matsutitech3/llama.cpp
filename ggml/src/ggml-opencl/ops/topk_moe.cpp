#include "../cl-common.h"
#include "../ops.h"

#include <map>
#include <string>

// MoE router tail as one single-workgroup kernel: softmax -> top-k -> gather -> sum -> clamp -> divide.
// Same node pattern as the Vulkan backend's TOPK_MOE_EARLY_SOFTMAX_NORM:
//   SOFT_MAX, RESHAPE, ARGSORT, VIEW, GET_ROWS, RESHAPE, SUM_ROWS, CLAMP, DIV, RESHAPE
// The kernel writes the selected expert ids (the VIEW of the argsort) and the normalized weights (the DIV).
// Opt out with GGML_OPENCL_FUSE_TOPK_MOE=0.

namespace {

constexpr int TOPK_MOE_NODES = 10;

const char * topk_moe_src = R"CLC(
#define TOPK_MOE_MAXE 1024
kernel void kernel_topk_moe_norm(
        global const char * logits, ulong off_l,
        global char * wout, ulong off_w,
        global char * idout, ulong off_i,
        int n_expert, int n_used, float cmin, float cmax) {
    local float p[TOPK_MOE_MAXE];
    local float red[256];
    local int   sel[64];
    const int lid = get_local_id(0);
    const int nt  = get_local_size(0);
    global const float * x = (global const float *)(logits + off_l);

    float m = -INFINITY;
    for (int i = lid; i < n_expert; i += nt) { m = fmax(m, x[i]); }
    red[lid] = m;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = nt >> 1; s > 0; s >>= 1) {
        if (lid < s) { red[lid] = fmax(red[lid], red[lid + s]); }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    m = red[0];
    barrier(CLK_LOCAL_MEM_FENCE);

    float sum = 0.0f;
    for (int i = lid; i < n_expert; i += nt) { const float e = exp(x[i] - m); p[i] = e; sum += e; }
    red[lid] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = nt >> 1; s > 0; s >>= 1) {
        if (lid < s) { red[lid] += red[lid + s]; }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    sum = red[0];
    barrier(CLK_LOCAL_MEM_FENCE);

    const float inv = 1.0f / sum;
    for (int i = lid; i < n_expert; i += nt) { p[i] *= inv; }
    barrier(CLK_LOCAL_MEM_FENCE);

    // rank by value, ties to the lower index; the n_used best go to sel[rank]
    for (int i = lid; i < n_expert; i += nt) {
        const float pi = p[i];
        int r = 0;
        for (int j = 0; j < n_expert; ++j) {
            const float pj = p[j];
            r += (pj > pi) || (pj == pi && j < i);
        }
        if (r < n_used) { sel[r] = i; }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lid == 0) {
        global float * w   = (global float *)(wout + off_w);
        global int   * ids = (global int *)(idout + off_i);
        float s = 0.0f;
        for (int r = 0; r < n_used; ++r) { s += p[sel[r]]; }
        s = fmin(fmax(s, cmin), cmax);
        for (int r = 0; r < n_used; ++r) { w[r] = p[sel[r]] / s; ids[r] = sel[r]; }
    }
}
)CLC";

cl_kernel topk_moe_kernel(ggml_backend_opencl_context * backend_ctx) {
    static std::map<ggml_backend_opencl_context *, cl_kernel> cache;
    auto it = cache.find(backend_ctx);
    if (it == cache.end()) {
        cl_int err;
        cl_program prog = build_program_from_source(backend_ctx, topk_moe_src, backend_ctx->kernel_compile_opts);
        cl_kernel k = clCreateKernel(prog, "kernel_topk_moe_norm", &err);
        CL_CHECK(err);
        CL_CHECK(clReleaseProgram(prog));
        it = cache.emplace(backend_ctx, k).first;
    }
    return it->second;
}

cl_ulong tm_offset(const ggml_tensor * t) {
    return ((const ggml_tensor_extra_cl *) t->extra)->offset + t->view_offs;
}

} // namespace

bool ggml_opencl_topk_moe_can_fuse(const ggml_cgraph * cgraph, int i) {
    static const bool on = [] { const char * e = getenv("GGML_OPENCL_FUSE_TOPK_MOE"); return !e || atoi(e) != 0; }();
    if (!on || i + TOPK_MOE_NODES > cgraph->n_nodes) {
        return false;
    }
    static const enum ggml_op ops[TOPK_MOE_NODES] = {
        GGML_OP_SOFT_MAX, GGML_OP_RESHAPE,  GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
        GGML_OP_RESHAPE,  GGML_OP_SUM_ROWS, GGML_OP_CLAMP,   GGML_OP_DIV,  GGML_OP_RESHAPE };
    for (int k = 0; k < TOPK_MOE_NODES; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return false;
        }
    }
    const int outputs[2] = { i + 3, i + 9 };
    if (!ggml_can_fuse_subgraph(cgraph, i, TOPK_MOE_NODES, ops, outputs, 2)) {
        return false;
    }
    if (!ggml_check_edges(cgraph, i, {
            { 1, 0, 0 }, { 2, 0, 0 }, { 3, 0, 2 }, { 4, 0, 1 }, { 4, 1, 3 },
            { 5, 0, 4 }, { 6, 0, 5 }, { 7, 0, 6 }, { 8, 0, 5 }, { 8, 1, 7 }, { 9, 0, 8 } })) {
        return false;
    }
    const ggml_tensor * sm  = cgraph->nodes[i];
    const ggml_tensor * ids = cgraph->nodes[i + 3];
    const ggml_tensor * w   = cgraph->nodes[i + 8];
    const float * sp = (const float *) sm->op_params;
    if (sp[0] != 1.0f || sp[1] != 0.0f || sm->src[1] || sm->src[2]) {
        return false;
    }
    if (sm->type != GGML_TYPE_F32 || !ggml_is_contiguous(sm->src[0]) || sm->src[0]->type != GGML_TYPE_F32 ||
        sm->ne[1] != 1 || sm->ne[2] != 1 || sm->ne[3] != 1 || sm->ne[0] > 1024) {
        return false;
    }
    if (ids->type != GGML_TYPE_I32 || ids->nb[0] != sizeof(int) || ids->ne[1] != 1 || ids->ne[0] > 64 || ids->ne[0] < 1) {
        return false;
    }
    if (w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) || ggml_nelements(w) != ids->ne[0]) {
        return false;
    }
    // argsort must be a descending sort of the same probabilities that the gather reads
    if (ggml_get_op_params_i32(cgraph->nodes[i + 2], 0) != GGML_SORT_ORDER_DESC) {
        return false;
    }
    if (sm->src[0]->extra == nullptr || ids->extra == nullptr || w->extra == nullptr) {
        return false;
    }
    return true;
}

void ggml_opencl_topk_moe_run(ggml_backend_t backend, const ggml_cgraph * cgraph, int i) {
    auto * backend_ctx = (ggml_backend_opencl_context *) backend->context;
    cl_kernel kernel = topk_moe_kernel(backend_ctx);

    const ggml_tensor * sm  = cgraph->nodes[i];
    const ggml_tensor * ids = cgraph->nodes[i + 3];
    const ggml_tensor * w   = cgraph->nodes[i + 8];
    const ggml_tensor * cl  = cgraph->nodes[i + 7];

    const cl_mem bl = ((ggml_tensor_extra_cl *) sm->src[0]->extra)->data_device;
    const cl_mem bw = ((ggml_tensor_extra_cl *) w->extra)->data_device;
    const cl_mem bi = ((ggml_tensor_extra_cl *) ids->extra)->data_device;
    const cl_ulong ol = tm_offset(sm->src[0]);
    const cl_ulong ow = tm_offset(w);
    const cl_ulong oi = tm_offset(ids);
    const int   n_expert = (int) sm->ne[0];
    const int   n_used   = (int) ids->ne[0];
    const float cmin = ggml_get_op_params_f32(cl, 0);
    const float cmax = ggml_get_op_params_f32(cl, 1);

    cl_uint a = 0;
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &bl));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &ol));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &bw));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &ow));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &bi));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &oi));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &n_expert));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &n_used));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(float),    &cmin));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(float),    &cmax));

    size_t global[3] = { 256, 1, 1 };
    size_t local[3]  = { 256, 1, 1 };
    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global, local, w);
}

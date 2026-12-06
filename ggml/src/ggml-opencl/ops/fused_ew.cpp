#include "../cl-common.h"
#include "../ops.h"

#include <map>
#include <string>
#include <vector>

// Chains of contiguous f32 elementwise ops (scale, sigmoid, silu, softplus, add, mul) run as one kernel.
// The arithmetic is the same as in the separate kernels, only the intermediate stores are dropped.

namespace {

enum ew_kind { EW_NONE, EW_SCALE, EW_SIGMOID, EW_SILU, EW_SOFTPLUS, EW_ADD, EW_MUL };

constexpr int EW_MAX_CHAIN = 8;

ew_kind ew_node_kind(const ggml_tensor * n) {
    switch (n->op) {
        case GGML_OP_SCALE: return EW_SCALE;
        case GGML_OP_ADD:   return EW_ADD;
        case GGML_OP_MUL:   return EW_MUL;
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(n)) {
                case GGML_UNARY_OP_SIGMOID:  return EW_SIGMOID;
                case GGML_UNARY_OP_SILU:     return EW_SILU;
                case GGML_UNARY_OP_SOFTPLUS: return EW_SOFTPLUS;
                default: return EW_NONE;
            }
        default: return EW_NONE;
    }
}

bool ew_is_binary(ew_kind k) { return k == EW_ADD || k == EW_MUL; }

bool ew_f32_contig(const ggml_tensor * t) {
    return t->type == GGML_TYPE_F32 && ggml_is_contiguous(t);
}

cl_ulong ew_offset(const ggml_tensor * t) {
    return ((const ggml_tensor_extra_cl *) t->extra)->offset + t->view_offs;
}

// the side operand repeats over the trailing dims only: the leading dims match dst and the rest are 1
bool ew_side_ok(const ggml_tensor * side, const ggml_tensor * dst) {
    if (!ew_f32_contig(side) || side->extra == nullptr) {
        return false;
    }
    const int64_t n1 = ggml_nelements(side);
    if (n1 == 1) {
        return true;
    }
    if (n1 % 4 != 0 || ew_offset(side) % 16 != 0) {
        return false;
    }
    int d = 0;
    while (d < GGML_MAX_DIMS && side->ne[d] == dst->ne[d]) {
        d++;
    }
    for (int k = d; k < GGML_MAX_DIMS; ++k) {
        if (side->ne[k] != 1) {
            return false;
        }
    }
    return true;
}

// chain operand and side operand of a node; head nodes read src[0] as the chain operand
void ew_operands(const ggml_tensor * n, const ggml_tensor * prev, const ggml_tensor *& chain, const ggml_tensor *& side) {
    if (!ew_is_binary(ew_node_kind(n))) {
        chain = n->src[0];
        side  = nullptr;
    } else if (prev == nullptr || n->src[0] == prev) {
        chain = n->src[0];
        side  = n->src[1];
    } else {
        chain = n->src[1];
        side  = n->src[0];
    }
}

const char * ew_helpers = R"CLC(
inline float4 op_log1p4(float4 x) {
    const float4 y  = x / ((float4)(2.0f) + x);
    const float4 y2 = y * y;
    float4 p = (float4)(1.0f / 13.0f);
    p = p * y2 + (float4)(1.0f / 11.0f);
    p = p * y2 + (float4)(1.0f / 9.0f);
    p = p * y2 + (float4)(1.0f / 7.0f);
    p = p * y2 + (float4)(1.0f / 5.0f);
    p = p * y2 + (float4)(1.0f / 3.0f);
    p = p * y2 + (float4)(1.0f);
    const float4 s = (float4)(2.0f) * y * p;
    const float4 l = log((float4)(1.0f) + x);
    const float4 r = select(l, s, (x >= (float4)(-0.5f)) & (x <= (float4)(1.0f)));
    return select(r, x, fabs(x) < (float4)(2.5e-38f));
}
inline float4 softplus_f32_4(float4 x) {
    return select(op_log1p4(exp(x)), x, x > (float4)(20.0f));
}
)CLC";

std::string ew_source(const std::vector<ew_kind> & ops) {
    std::string s = ew_helpers;
    s += "kernel void kernel_ew_chain(global const float4 * src, ulong off_src, global float4 * dst, ulong off_dst";
    for (size_t k = 0; k < ops.size(); ++k) {
        const std::string i = std::to_string(k);
        if (ops[k] == EW_SCALE) {
            s += ", float sc" + i + ", float bi" + i;
        } else if (ew_is_binary(ops[k])) {
            s += ", global const char * sd" + i + ", ulong so" + i + ", int sn" + i;
        }
    }
    s += ") {\n";
    s += "  src = (global const float4 *)((global const char *)src + off_src);\n";
    s += "  dst = (global float4 *)((global char *)dst + off_dst);\n";
    s += "  const uint gid = get_global_id(0);\n  float4 v = src[gid];\n";
    for (size_t k = 0; k < ops.size(); ++k) {
        const std::string i = std::to_string(k);
        switch (ops[k]) {
            case EW_SCALE:    s += "  v = v * sc" + i + " + bi" + i + ";\n"; break;
            case EW_SIGMOID:  s += "  v = (float4)(1.0f) / ((float4)(1.0f) + exp(-v));\n"; break;
            case EW_SILU:     s += "  v = v / ((float4)(1.0f) + exp(-v));\n"; break;
            case EW_SOFTPLUS: s += "  v = softplus_f32_4(v);\n"; break;
            case EW_ADD:
            case EW_MUL: {
                s += "  { float4 b = sn" + i + " == 0 ? (float4)(*(global const float *)(sd" + i + " + so" + i + ")) : ((global const float4 *)(sd" + i + " + so" + i + "))[gid % sn" + i + "];\n";
                s += std::string("    v = v ") + (ops[k] == EW_ADD ? "+" : "*") + " b; }\n";
                break;
            }
            default: break;
        }
    }
    s += "  dst[gid] = v;\n}\n";
    return s;
}

std::map<std::string, cl_kernel> & ew_kernel_cache() {
    static std::map<std::string, cl_kernel> cache;
    return cache;
}

bool ew_enabled() {
    static const bool on = [] { const char * e = getenv("GGML_OPENCL_FUSE_EW"); return !e || atoi(e) != 0; }();
    return on;
}

} // namespace

int ggml_opencl_ew_chain_len(const ggml_cgraph * cgraph, int idx) {
    if (!ew_enabled()) {
        return 0;
    }
    enum ggml_op ops[EW_MAX_CHAIN];
    int len = 0;
    const ggml_tensor * prev = nullptr;
    for (int j = idx; j < cgraph->n_nodes && len < EW_MAX_CHAIN; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        const ew_kind k = ew_node_kind(n);
        if (k == EW_NONE || n->extra == nullptr || !ew_f32_contig(n) || ggml_nelements(n) % 4 != 0 || ew_offset(n) % 16 != 0) {
            break;
        }
        ops[len] = n->op;
        if (!ggml_can_fuse(cgraph, idx, ops, len + 1)) {
            break;
        }
        const ggml_tensor * chain; const ggml_tensor * side;
        ew_operands(n, prev, chain, side);
        if (chain == nullptr || chain->extra == nullptr || !ew_f32_contig(chain) || !ggml_are_same_shape(chain, n) || ew_offset(chain) % 16 != 0) {
            break;
        }
        if (side != nullptr && !ew_side_ok(side, n)) {
            break;
        }
        // when the side operand is another chain node, the chain would need that value too
        len++;
        prev = n;
    }
    // the last node may be a unary op but intermediates must not be needed outside: ggml_can_fuse checked the use counts
    return len >= 2 ? len : 0;
}

void ggml_opencl_ew_chain_run(ggml_backend_t backend, const ggml_cgraph * cgraph, int idx, int len) {
    auto * backend_ctx = (ggml_backend_opencl_context *) backend->context;

    std::vector<ew_kind> kinds;
    for (int j = 0; j < len; ++j) {
        kinds.push_back(ew_node_kind(cgraph->nodes[idx + j]));
    }
    const std::string src = ew_source(kinds);

    auto & cache = ew_kernel_cache();
    auto it = cache.find(src);
    if (it == cache.end()) {
        cl_int err;
        cl_program prog = build_program_from_source(backend_ctx, src.c_str(), backend_ctx->kernel_compile_opts);
        cl_kernel kernel = clCreateKernel(prog, "kernel_ew_chain", &err);
        CL_CHECK(err);
        CL_CHECK(clReleaseProgram(prog));
        it = cache.emplace(src, kernel).first;
    }
    cl_kernel kernel = it->second;

    const ggml_tensor * head = cgraph->nodes[idx];
    const ggml_tensor * last = cgraph->nodes[idx + len - 1];
    const ggml_tensor * chain; const ggml_tensor * side;
    ew_operands(head, nullptr, chain, side);

    cl_uint a = 0;
    const cl_ulong off_src = ew_offset(chain);
    const cl_ulong off_dst = ew_offset(last);
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &((ggml_tensor_extra_cl *) chain->extra)->data_device));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &off_src));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &((ggml_tensor_extra_cl *) last->extra)->data_device));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &off_dst));

    const ggml_tensor * prev = nullptr;
    for (int j = 0; j < len; ++j) {
        const ggml_tensor * n = cgraph->nodes[idx + j];
        if (kinds[j] == EW_SCALE) {
            const float sc = ggml_get_op_params_f32(n, 0);
            const float bi = ggml_get_op_params_f32(n, 1);
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(float), &sc));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(float), &bi));
        } else if (ew_is_binary(kinds[j])) {
            const ggml_tensor * c; const ggml_tensor * sd;
            ew_operands(n, prev, c, sd);
            const cl_ulong so = ew_offset(sd);
            const int64_t n1 = ggml_nelements(sd);
            const int sn = n1 == 1 ? 0 : (int) (n1 / 4);
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &((ggml_tensor_extra_cl *) sd->extra)->data_device));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &so));
            CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &sn));
        }
        prev = n;
    }

    size_t global[3] = { (size_t) (ggml_nelements(last) / 4), 1, 1 };
    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global, nullptr, last);
}

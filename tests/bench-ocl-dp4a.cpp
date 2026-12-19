// Adreno OpenCL int8 dot-product throughput probe (standalone). ASCII only.
// Modes: P = register-only dp4a (peak), L = + local-memory operand loads,
//        E = production-like (LDS operand, per-token int chain, cvt+fma epilogue).
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>

static const char * SRC = R"CLC(
#ifdef cl_khr_integer_dot_product
#pragma OPENCL EXTENSION cl_khr_integer_dot_product : enable
#endif
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#ifndef ROWS
#define ROWS 1
#endif
#ifndef TOK
#define TOK 32
#endif
#ifndef MODE
#define MODE 0
#endif

#ifdef WAVEPAIR
__attribute__((qcom_wave_pair_mode(1)))
#endif
kernel void kdp(global float * out, int reps, uint seed) {
    const uint lid = get_local_id(0);
    local uint sh[TOK * 8];
    for (uint i = lid; i < TOK * 8; i += 64) sh[i] = (i + seed) * 2654435761u;
    barrier(CLK_LOCAL_MEM_FENCE);

    uint qw[ROWS][8];
    for (int r = 0; r < ROWS; ++r)
        for (int u = 0; u < 8; ++u) qw[r][u] = (get_global_id(1) * 64 + lid + r * 977 + u * 131 + seed) * 2246822519u;
    uint ar[8];
    for (int u = 0; u < 8; ++u) ar[u] = (u + seed) * 3266489917u;

#if MODE == 2
    float acc[ROWS][TOK];
    for (int r = 0; r < ROWS; ++r) for (int t = 0; t < TOK; ++t) acc[r][t] = 0.0f;
    const float sc = 1.0f + (float)lid * 1e-6f;
#else
    int acc[ROWS][TOK];
    for (int r = 0; r < ROWS; ++r) for (int t = 0; t < TOK; ++t) acc[r][t] = 0;
#endif

    for (int rep = 0; rep < reps; ++rep) {
        barrier(CLK_LOCAL_MEM_FENCE);
        #pragma unroll
        for (int t = 0; t < TOK; ++t) {
            uint a[8];
#if MODE == 0
            for (int u = 0; u < 8; ++u) a[u] = ar[u];
#else
            for (int u = 0; u < 8; ++u) a[u] = sh[t * 8 + u];
#endif
            #pragma unroll
            for (int r = 0; r < ROWS; ++r) {
#if MODE == 2
                int s = 0;
                for (int u = 0; u < 8; ++u) s = dot_acc_sat_4x8packed_ss_int(qw[r][u], a[u], s);
                acc[r][t] += sc * (float)s;
#else
                int s = acc[r][t];
                for (int u = 0; u < 8; ++u) s = dot_acc_sat_4x8packed_ss_int(qw[r][u], a[u], s);
                acc[r][t] = s;
#endif
            }
        }
    }
    float o = 0.0f;
    for (int r = 0; r < ROWS; ++r) for (int t = 0; t < TOK; ++t) o += (float)acc[r][t];
    out[get_global_id(1) * 64 + lid] = o;
}

kernel void kfma32(global float * out, int reps, float x) {
    float a0 = x, a1 = x + 1, a2 = x + 2, a3 = x + 3, a4 = x + 4, a5 = x + 5, a6 = x + 6, a7 = x + 7;
    const float m = 1.0000001f, c = 1e-7f;
    for (int i = 0; i < reps; ++i) {
        a0 = fma(a0, m, c); a1 = fma(a1, m, c); a2 = fma(a2, m, c); a3 = fma(a3, m, c);
        a4 = fma(a4, m, c); a5 = fma(a5, m, c); a6 = fma(a6, m, c); a7 = fma(a7, m, c);
    }
    out[get_global_id(0)] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
}

kernel void kfma16(global float * out, int reps, float x) {
    half2 a0 = (half2)(x, x), a1 = a0 + 1, a2 = a0 + 2, a3 = a0 + 3, a4 = a0 + 4, a5 = a0 + 5, a6 = a0 + 6, a7 = a0 + 7;
    const half2 m = (half2)(1.0001h, 1.0001h), c = (half2)(1e-4h, 1e-4h);
    for (int i = 0; i < reps; ++i) {
        a0 = fma(a0, m, c); a1 = fma(a1, m, c); a2 = fma(a2, m, c); a3 = fma(a3, m, c);
        a4 = fma(a4, m, c); a5 = fma(a5, m, c); a6 = fma(a6, m, c); a7 = fma(a7, m, c);
    }
    half2 s = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
    out[get_global_id(0)] = (float)s.x + (float)s.y;
}
)CLC";

#define CK(x) do { cl_int e_ = (x); if (e_ != CL_SUCCESS) { printf("OpenCL error %d at line %d: %s\n", e_, __LINE__, #x); exit(1); } } while (0)

static cl_context ctx; static cl_device_id dev; static cl_command_queue q;

static double time_kernel(cl_kernel k, size_t gws[3], size_t lws[3], int dim, int nrun) {
    double best = 1e30;
    for (int i = 0; i < nrun; ++i) {
        cl_event ev;
        CK(clEnqueueNDRangeKernel(q, k, dim, nullptr, gws, lws, 0, nullptr, &ev));
        CK(clWaitForEvents(1, &ev));
        cl_ulong t0, t1;
        clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, 8, &t0, nullptr);
        clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, 8, &t1, nullptr);
        clReleaseEvent(ev);
        if (i >= 2) best = std::min(best, (double)(t1 - t0) * 1e-9);
    }
    return best;
}

int main(int argc, char ** argv) {
    int groups = argc > 1 ? atoi(argv[1]) : 1024;
    int reps   = argc > 2 ? atoi(argv[2]) : 2048;
    cl_uint np; clGetPlatformIDs(0, nullptr, &np);
    std::vector<cl_platform_id> ps(np); clGetPlatformIDs(np, ps.data(), nullptr);
    cl_platform_id pf = nullptr;
    for (auto p : ps) { char n[256]; clGetPlatformInfo(p, CL_PLATFORM_NAME, 256, n, nullptr); if (strstr(n, "QUALCOMM") || strstr(n, "Qualcomm")) pf = p; }
    if (!pf) pf = ps[0];
    CK(clGetDeviceIDs(pf, CL_DEVICE_TYPE_GPU, 1, &dev, nullptr));
    char name[256], ext[16384]; cl_uint cu = 0, mhz = 0; size_t lm = 0;
    clGetDeviceInfo(dev, CL_DEVICE_NAME, 256, name, nullptr);
    clGetDeviceInfo(dev, CL_DEVICE_EXTENSIONS, sizeof(ext), ext, nullptr);
    clGetDeviceInfo(dev, CL_DEVICE_MAX_COMPUTE_UNITS, 4, &cu, nullptr);
    clGetDeviceInfo(dev, CL_DEVICE_MAX_CLOCK_FREQUENCY, 4, &mhz, nullptr);
    clGetDeviceInfo(dev, CL_DEVICE_LOCAL_MEM_SIZE, sizeof(lm), &lm, nullptr);
    printf("device: %s, CU %u, max clock %u MHz, local mem %zu KB\n", name, cu, mhz, lm / 1024);
    printf("extensions of interest:\n");
    { std::string e = ext; size_t p = 0; while (p < e.size()) { size_t s = e.find(' ', p); if (s == std::string::npos) s = e.size(); std::string x = e.substr(p, s - p);
        if (x.find("dot") != std::string::npos || x.find("matrix") != std::string::npos || x.find("subgroup") != std::string::npos || x.find("qcom") != std::string::npos || x.find("int8") != std::string::npos || x.find("integer") != std::string::npos) printf("  %s\n", x.c_str()); p = s + 1; } }
    cl_int err;
    ctx = clCreateContext(nullptr, 1, &dev, nullptr, nullptr, &err); CK(err);
    cl_queue_properties qp[] = { CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0 };
    q = clCreateCommandQueueWithProperties(ctx, dev, qp, &err); CK(err);
    cl_mem out = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (size_t)groups * 64 * sizeof(float) + 1048576, nullptr, &err); CK(err);

    struct Cfg { const char * label; int mode, rows, tok; bool wp; };
    std::vector<Cfg> cfgs = {
        {"P  regs only        rows1 tok32 ", 0, 1, 32, false},
        {"P  regs only        rows1 tok32 +wavepair", 0, 1, 32, true},
        {"L  +LDS operands    rows1 tok32 ", 1, 1, 32, false},
        {"L  +LDS operands    rows1 tok32 +wavepair", 1, 1, 32, true},
        {"L  +LDS operands    rows2 tok32 +wavepair", 1, 2, 32, true},
        {"L  +LDS operands    rows4 tok16 +wavepair", 1, 4, 16, true},
        {"E  production-like  rows1 tok32 +wavepair (current kernel pattern)", 2, 1, 32, true},
        {"E  production-like  rows2 tok32 +wavepair", 2, 2, 32, true},
        {"E  production-like  rows2 tok16 +wavepair", 2, 2, 16, true},
        {"E  production-like  rows4 tok16 +wavepair", 2, 4, 16, true},
        {"E  production-like  rows4 tok8  +wavepair", 2, 4, 8, true},
    };
    printf("\ngroups %d x 64 threads, reps %d; TOPS counts 8 ops (4 MAC) per dp4a\n", groups, reps);
    for (auto & c : cfgs) {
        std::string opts = "-cl-std=CL2.0 -DROWS=" + std::to_string(c.rows) + " -DTOK=" + std::to_string(c.tok) + " -DMODE=" + std::to_string(c.mode) + (c.wp ? " -DWAVEPAIR" : "");
        cl_program prog = clCreateProgramWithSource(ctx, 1, &SRC, nullptr, &err); CK(err);
        err = clBuildProgram(prog, 1, &dev, opts.c_str(), nullptr, nullptr);
        if (err != CL_SUCCESS) { char log[8192]; clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, sizeof(log), log, nullptr); printf("%s: build failed\n%s\n", c.label, log); clReleaseProgram(prog); continue; }
        cl_kernel k = clCreateKernel(prog, "kdp", &err); CK(err);
        int r = reps; cl_uint seed = 7;
        CK(clSetKernelArg(k, 0, sizeof(cl_mem), &out)); CK(clSetKernelArg(k, 1, sizeof(int), &r)); CK(clSetKernelArg(k, 2, sizeof(cl_uint), &seed));
        size_t gws[3] = {64, (size_t)groups, 1}, lws[3] = {64, 1, 1};
        double s = time_kernel(k, gws, lws, 2, 7);
        double ops = (double)reps * c.tok * c.rows * 8 * 8 * 64.0 * groups;
        printf("%-72s %8.1f ms  %6.2f TOPS\n", c.label, s * 1e3, ops / s * 1e-12);
        clReleaseKernel(k); clReleaseProgram(prog);
    }
    {
        cl_program prog = clCreateProgramWithSource(ctx, 1, &SRC, nullptr, &err); CK(err);
        err = clBuildProgram(prog, 1, &dev, "-cl-std=CL2.0 -DROWS=1 -DTOK=32 -DMODE=0", nullptr, nullptr); CK(err);
        const char * names[2] = {"kfma32", "kfma16"}; const double fl[2] = {8.0 * 2, 8.0 * 2 * 2};
        for (int i = 0; i < 2; ++i) {
            cl_kernel k = clCreateKernel(prog, names[i], &err); CK(err);
            int r = reps * 8; float x = 0.5f;
            CK(clSetKernelArg(k, 0, sizeof(cl_mem), &out)); CK(clSetKernelArg(k, 1, sizeof(int), &r)); CK(clSetKernelArg(k, 2, sizeof(float), &x));
            size_t gws[3] = {(size_t)groups * 64, 1, 1}, lws[3] = {64, 1, 1};
            double s = time_kernel(k, gws, lws, 1, 7);
            printf("%-72s %8.1f ms  %6.2f TFLOPS\n", i == 0 ? "fp32 fma, 8 chains" : "fp16 fma (half2), 8 chains", s * 1e3, (double)r * fl[i] * 64.0 * groups / s * 1e-12);
            clReleaseKernel(k);
        }
    }
    return 0;
}

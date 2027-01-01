// link-probe: what one trip between the CPU and a GPU costs, measured through the same backend calls that llama.cpp uses.
//
// With the experts on the CPU and the rest on the GPU (-ngl 99 --n-cpu-moe N) every token crosses the link once per such layer and
// back. With whole layers on either side (-ngl N) it crosses once. This prints the cost of a crossing and what both layouts pay.
//
//   llama-link-probe [--device Vulkan0] [--layers 38]

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static double now_us() {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

static double pct(std::vector<double> v, double p) {
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, (size_t) (p * v.size()))];
}

int main(int argc, char ** argv) {
    std::string name;
    int layers = 38;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        if (a == "--device" && i + 1 < argc) {
            name = argv[++i];
        } else if (a == "--layers" && i + 1 < argc) {
            layers = atoi(argv[++i]);
        } else {
            printf("usage: %s [--device NAME] [--layers N]\n", argv[0]);
            return 1;
        }
    }
    ggml_backend_load_all();

    ggml_backend_dev_t dev = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        size_t free, total;
        ggml_backend_dev_memory(d, &free, &total);
        printf("device %s: %s, %zu of %zu MiB free\n", ggml_backend_dev_name(d), ggml_backend_dev_description(d), free >> 20, total >> 20);
        if (ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            continue;
        }
        if (name.empty() ? dev == nullptr : name == ggml_backend_dev_name(d)) {
            dev = d;
        }
    }
    if (!dev) {
        fprintf(stderr, "no such GPU device\n");
        return 1;
    }
    ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);

    ggml_init_params ip = { 64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);

    // one token of Qwen4-35B-A3B between two layers: 4 residual streams of 2048 floats
    ggml_tensor * small = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4 * 2048);
    ggml_tensor * big   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (64 << 20) / 4);
    ggml_tensor * out   = ggml_scale(ctx, small, 2.0f);
    ggml_cgraph * gf    = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    if (!buf) {
        fprintf(stderr, "allocation failed\n");
        return 1;
    }

    std::vector<float> x(ggml_nelements(small), 1.0f), y(x.size());
    std::vector<char>  h(ggml_nbytes(big), 1);

    auto trip = [&]() {
        ggml_backend_tensor_set(small, x.data(), 0, ggml_nbytes(small));
        ggml_backend_graph_compute(be, gf);
        ggml_backend_tensor_get(out, y.data(), 0, ggml_nbytes(out));
    };
    for (int i = 0; i < 50; i++) { trip(); }
    if (y[0] != 2.0f) {
        fprintf(stderr, "wrong result\n");
        return 1;
    }

    std::vector<double> rt, rt_idle, comp, up, down;
    for (int i = 0; i < 1000; i++) {
        const double t0 = now_us();
        trip();
        rt.push_back(now_us() - t0);
    }
    for (int i = 0; i < 300; i++) { // the GPU waits about 1 ms between two visits, like in a real token
        const double w = now_us();
        while (now_us() - w < 1000) {}
        const double t0 = now_us();
        trip();
        rt_idle.push_back(now_us() - t0);
    }
    for (int i = 0; i < 300; i++) {
        const double t0 = now_us();
        ggml_backend_graph_compute(be, gf);
        comp.push_back(now_us() - t0);
    }
    for (int i = 0; i < 8; i++) {
        double t0 = now_us();
        ggml_backend_tensor_set(big, h.data(), 0, h.size());
        ggml_backend_synchronize(be);
        up.push_back(h.size() / (now_us() - t0) / 1e3);
        t0 = now_us();
        ggml_backend_tensor_get(big, h.data(), 0, h.size());
        down.push_back(h.size() / (now_us() - t0) / 1e3);
    }

    const double r = median(rt_idle);
    printf("\n%s\n", ggml_backend_dev_name(dev));
    printf("round trip, back to back     : %7.0f us (90%%: %.0f)\n", median(rt), pct(rt, 0.9));
    printf("round trip, 1 ms apart       : %7.0f us (90%%: %.0f)   32 KiB up, tiny shader, 32 KiB down\n", r, pct(rt_idle, 0.9));
    printf("submit and wait only         : %7.0f us\n", median(comp));
    printf("upload / download            : %7.2f / %.2f GB/s\n", median(up), median(down));
    printf("\nlink cost per token\n");
    printf("  experts of %2d layers on the CPU: %6.1f ms -> never above %.0f tok/s, before any computing\n", layers, layers * r / 1e3, 1e6 / (layers * r));
    printf("  whole layers on each side      : %6.1f ms\n", r / 1e3);
    printf("RESULT rt_us=%.0f rt_idle_us=%.0f up_gbs=%.3f down_gbs=%.3f\n", median(rt), r, median(up), median(down));

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(be);
    return 0;
}

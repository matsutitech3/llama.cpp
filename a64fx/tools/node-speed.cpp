// Is this node as fast as the others? memory (GB/s, a[i] = b[i] + s * c[i] over 1.5 GB) and arithmetic (relative, a loop in the registers), all cores, under a second. One slow node holds up a whole pipeline
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <unistd.h>
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main() {
    const long n = 64l << 20; double * a = (double *) aligned_alloc(65536, n * 8), * b = (double *) aligned_alloc(65536, n * 8), * c = (double *) aligned_alloc(65536, n * 8); if (!a || !b || !c) return 1;
#pragma omp parallel for schedule(static)
    for (long i = 0; i < n; i++) { a[i] = 0; b[i] = 1; c[i] = 2; }
    double best = 1e9, sum = 0;
    for (int k = 0; k < 6; k++) {
        const double t = now();
#pragma omp parallel for simd schedule(static)
        for (long i = 0; i < n; i++) a[i] = b[i] + 3.0 * c[i];
        best = now() - t < best ? now() - t : best; sum += a[k];
    }
    double slow = 0; const double t0 = now();   // the slowest core counts
#pragma omp parallel reduction(max : slow) reduction(+ : sum)
    { double x[32]; for (int i = 0; i < 32; i++) x[i] = i; const double t = now(); for (long k = 0; k < 20000000; k++) for (int i = 0; i < 32; i++) x[i] = x[i] * 0.999999 + 1.0; slow = now() - t; for (int i = 0; i < 32; i++) sum += x[i]; }
    char h[64]; gethostname(h, sizeof h); for (char * p = h; *p; p++) if (*p == '.') { *p = 0; break; }
    printf("%s %.0f %.2f\n", h, 3 * n * 8 / best / 1e9, 1 / slow); return sum < 0 || t0 < 0;
}

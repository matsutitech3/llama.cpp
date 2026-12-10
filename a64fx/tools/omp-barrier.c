// OpenMP barrier latency: build with the system clang and with Fujitsu's fcc -Nclang (libfjomp) and compare, with and without FLIB_BARRIER=HARD
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char ** argv) {
    const int n = argc > 1 ? atoi(argv[1]) : 48, R = 100000;
    double best = 1e30; int seen = 0;
    for (int r = 0; r < 3; r++) {
        double t0 = 0, t1 = 0;
        #pragma omp parallel num_threads(n)
        {
            for (int k = 0; k < 2000; k++) {
                #pragma omp barrier
            }
            #pragma omp barrier
            if (omp_get_thread_num() == 0) { t0 = omp_get_wtime(); seen = omp_get_num_threads(); }
            for (int k = 0; k < R; k++) {
                #pragma omp barrier
            }
            if (omp_get_thread_num() == 0) t1 = omp_get_wtime();
        }
        const double ns = (t1 - t0) * 1e9 / R;
        if (ns < best) best = ns;
    }
    printf("OMPBAR threads=%d ns/barrier=%.1f\n", seen, best);
    return 0;
}

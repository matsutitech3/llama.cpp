// the library's own nvfp4 / iq4_nl prefill kernels (sdot.cpp compiled into this file), one core: small data, then weights, records and outputs as an expert has them
#include "../../ggml/src/ggml-cpu/sdot/sdot.cpp"
#include <random>
int main() {
    const int nb = 72; std::mt19937 rng(1); auto al = [](size_t n) { char * p = (char *) aligned_alloc(256, (n + 255) & ~(size_t) 255); memset(p, 0, n); return p; };
    const int N = 144, XP = 24;   // tiles per expert, experts
    const size_t eb = (size_t) N * nb * 288; uint8_t * W = (uint8_t *) al(eb * XP), * x = (uint8_t *) al((size_t) nb * 64 * 72); float * out = (float *) al((size_t) 72 * N * 16 * 4 * 2);
    for (size_t i = 0; i + 4 <= eb * XP; i += 4) { const uint32_t r = rng() & 0x7F7F7F7Fu; memcpy(W + i, &r, 4); }
    for (int e = 0; e < XP; e++) { uint8_t * s = W + eb * e + (size_t) N * nb * 256; for (size_t i = 0; i < (size_t) N * nb * 32; i++) s[i] = 0x2C; }   // a normal fp16 number and a normal E4M3 one
    for (int i = 0; i < nb * 72; i++) { for (int k = 0; k < 32; k++) x[i * 64 + k] = rng(); const float d = 0.01f; memcpy(x + i * 64 + 36, &d, 4); }
    uint64_t f; __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(f)); auto tick = [] { uint64_t t; __asm__ volatile("isb; mrs %0, cntvct_el0" : "=r"(t)); return t; };
    for (int md : { 5, 6, 7 }) for (int tk : { 12, 11, 10, 9, 8, 7, 6 }) {   // 6 stands for the nvfp4 panel here; six token groups per tile pair, 24 experts one after the other
        double best = 1e30; const kp_fn k = kp_get_md(md == 5 ? 5 : 7, 2, tk); double ops = 0;
        for (int rep = 0; rep < 3; rep++) { ops = 0; const uint64_t t = tick();
            for (int e = 0; e < XP; e++) { const uint8_t * wq = W + eb * e; const uint16_t * ws = (const uint16_t *) (wq + (size_t) N * nb * 256);
                for (int rt = 0; rt < N; rt += 8) { float * o[72]; for (int j = 0; j < 6 * tk; j++) o[j] = out + (size_t) j * N * 16; ops += 6 * 2.0 * 32 * 32 * nb * tk;
                    if (md == 6) nvp_item(wq, ws, rt, 2, x, o, 6 * tk, tk, nb, 16); else for (int g = 0; g < 6; g++) k(wq, ws, rt, x + (size_t) g * tk * nb * 64, o + g * tk, 0, nb, nb, 16, false, 4); } }
            best = std::min(best, (double) (tick() - t) / f); }
        printf("%s tokens %d: %6.1f GOPS, x 48 %5.2f TOPS\n", md == 5 ? "iq4_nl" : md == 6 ? "nvfp4 panel" : "nvfp4 ", tk, ops / best * 1e-9, ops / best * 48e-12); fflush(stdout);
    }
}

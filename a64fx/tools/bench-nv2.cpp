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
    for (int md : { 5, 7 }) for (int tk : { 12, 11, 10 }) for (int pf : { 0, 4 }) for (int mode = 0; mode < 4; mode++) {   // 0: one tile pair, one output; 1: all tiles of an expert, outputs spread as rows; 2: and 24 experts one after the other; 3: and 6 token groups per tile pair
        double best = 1e30; const kp_fn k = kp_get_md(md, 2, tk); double ops = 0;
        for (int rep = 0; rep < 4; rep++) {
            ops = 0; const uint64_t t = tick();
            for (int e = 0; e < (mode < 2 ? 4 : XP); e++) { const uint8_t * wq = W + (mode < 2 ? 0 : eb * e); const uint16_t * ws = (const uint16_t *) (wq + (size_t) N * nb * 256);
                for (int rt = 0; rt < N; rt += 2) for (int g = 0; g < (mode == 3 ? 6 : 1); g++) { float * o[12]; for (int j = 0; j < tk; j++) o[j] = out + (mode ? (size_t) (g * 12 + j) * N * 16 : (size_t) j * 32 - (size_t) rt * 16);
                    k(wq, ws, mode ? rt : rt, x + (mode == 3 ? (size_t) g * tk * nb * 64 : 0), o, 0, nb, nb, 16, false, pf); ops += 2.0 * 32 * 32 * nb * tk; } }
            best = std::min(best, (double) (tick() - t) / f);
        }
        printf("%s tokens %d pf %d mode %d: %6.1f GOPS, x 48 %5.2f TOPS\n", md == 5 ? "iq4_nl" : "nvfp4 ", tk, pf, mode, ops / best * 1e-9, ops / best * 48e-12); fflush(stdout);
    }
}

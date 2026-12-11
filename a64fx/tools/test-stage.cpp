// LLAMA_STAGE_DIR staging test (llama-mmap.cpp): stage, reuse, reads come from the copy, restage on model change, fallback.
// Build: g++ -O1 -std=c++17 -Isrc -Iinclude -Iggml/include a64fx/tools/test-stage.cpp src/llama-mmap.cpp src/llama-impl.cpp <build>/ggml/src/libggml-base.a -fopenmp  (x86 or native) -o test-stage
// Needs /tmp/stt/src and /tmp/stt/stage to exist.
#include "llama-mmap.h"
#include "ggml.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <string>
#include <unistd.h>
#include <sys/stat.h>
#include <utime.h>
static int check(const char * path, size_t a, size_t b, const std::vector<unsigned char> & ref, int corrupt_expect) {
    llama_file f(path, "rb");
    llama_mmap m(&f, 0, false, {{a, b}});
    const unsigned char * p = (const unsigned char *) m.addr();
    size_t bad = 0, badc = 0;
    for (size_t i = 0; i < ref.size(); i++) { if (p[i] != ref[i]) { bad++; if (i >= a && i < b) badc++; } }
    printf("  mismatches total=%zu in-range=%zu (expected in-range %s)\n", bad, badc, corrupt_expect ? ">0 (reads the copy)" : "0");
    // direct-I/O row reads (GGML_GETROWS_DIO) of the registered staged range must return what the mapping shows
    size_t dio_n = 0, dio_bad = 0, nreg = 0;
    alignas(4096) static unsigned char buf[3 * 4096];
    for (size_t i = a; i + 72 <= b; i += 4099) {
        uint64_t o; const int fd = ggml_file_range_find(p + i, &o);
        if (fd < 0) continue;
        nreg++;
        const uint64_t lo = o & ~(uint64_t) 4095, hi = (o + 72 + 4095) & ~(uint64_t) 4095;
        if (pread(fd, buf, hi - lo, (off_t) lo) != (ssize_t) (hi - lo)) { dio_bad++; continue; }
        dio_n++; if (memcmp(buf + (o - lo), p + i, 72)) dio_bad++;
    }
    printf("  direct-I/O rows: registered=%zu read=%zu mismatched=%zu\n", nreg, dio_n, dio_bad);
    const bool staged = getenv("LLAMA_STAGE_DIR") && strstr(getenv("LLAMA_STAGE_DIR"), "nonexistent") == nullptr;
    if (dio_bad || (staged && dio_n == 0)) return 0;
    return corrupt_expect ? (badc > 0 && bad == badc) : (bad == 0);
}
int main() {
    const size_t N = 64u << 20, a = (10u << 20) + 123, b = (50u << 20) + 7;
    std::vector<unsigned char> ref(N); for (size_t i = 0; i < N; i++) ref[i] = (unsigned char) (i * 2654435761u >> 13);
    FILE * fp = fopen("/tmp/stt/src/model.gguf", "wb"); fwrite(ref.data(), 1, N, fp); fclose(fp);
    int ok = 1;
    setenv("LLAMA_STAGE_DIR", "/tmp/stt/stage", 1);
    printf("1 first load (stages):\n");  ok &= check("/tmp/stt/src/model.gguf", a, b, ref, 0);
    printf("2 second load (reuses):\n"); ok &= check("/tmp/stt/src/model.gguf", a, b, ref, 0);
    std::string st = std::string("ls /tmp/stt/stage/*.bin"); FILE * l = popen(st.c_str(), "r"); char nm[512] = {0}; fgets(nm, sizeof nm, l); pclose(l); nm[strcspn(nm, "\n")] = 0;
    { FILE * c = fopen(nm, "r+b"); fseek(c, 1000, SEEK_SET); fputc(0x5A ^ ref[(a & ~(size_t) (sysconf(_SC_PAGESIZE) - 1)) + 1000], c); fclose(c); }
    printf("3 copy corrupted on purpose (proves the range is read from the copy):\n"); ok &= check("/tmp/stt/src/model.gguf", a, b, ref, 1);
    struct utimbuf ut = { 1000000000, 1000000000 }; utime("/tmp/stt/src/model.gguf", &ut);
    printf("4 model mtime changed (must restage, data correct again):\n"); ok &= check("/tmp/stt/src/model.gguf", a, b, ref, 0);
    setenv("LLAMA_STAGE_DIR", "/tmp/stt/nonexistent", 1);
    printf("5 stage dir missing (falls back to the original):\n"); ok &= check("/tmp/stt/src/model.gguf", a, b, ref, 0);
    printf(ok ? "ALL OK\n" : "FAILED\n");
    return !ok;
}

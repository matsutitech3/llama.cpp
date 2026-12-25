#pragma once

// files of the prompt cache's SSD tier: what the server (server-slot-sched.cpp) and, in the pipeline branch, the other
// stages (server-pipe.cpp) share

#include <fcntl.h>
#include <sched.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

// a helper thread inherits the one core that its creator is bound to: let it run anywhere (the kernel keeps to the job's cores)
inline void pc_unpin() {
#ifdef __linux__
    cpu_set_t all; memset(&all, 0xff, sizeof(all));
    sched_setaffinity(0, sizeof(all), &all);
#endif
}

// 64-bit hash, 8 threads over 64 MiB blocks (a 1.5 GB state in well under a second)
inline uint64_t pc_hash_seq(const uint8_t * p, size_t n, uint64_t h) {
    uint64_t a = h ^ 0x9e3779b97f4a7c15ull, b = h + 0x7f4a7c159e3779b9ull;
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        uint64_t w0, w1; memcpy(&w0, p + i, 8); memcpy(&w1, p + i + 8, 8);
        a = (a ^ w0) * 0x100000001b3ull; a ^= a >> 29;
        b = (b ^ w1) * 0xc2b2ae3d27d4eb4full; b ^= b >> 31;
    }
    for (; i < n; i++) a = (a ^ p[i]) * 0x100000001b3ull;
    return (a ^ (b * 0x165667b19e3779f9ull)) ^ (n * 0x27d4eb2f165667c5ull);
}
inline uint64_t pc_hash(const uint8_t * p, size_t n) {
    const size_t blk = 64u << 20;
    const size_t nb = (n + blk - 1) / blk;
    if (nb <= 1) return pc_hash_seq(p, n, 1);
    std::vector<uint64_t> hs(nb);
    std::vector<std::thread> th;
    const size_t nt = std::min<size_t>(8, nb);
    for (size_t t = 0; t < nt; t++) th.emplace_back([&, t] { pc_unpin(); for (size_t b = t; b < nb; b += nt) hs[b] = pc_hash_seq(p + b * blk, std::min(blk, n - b * blk), b + 1); });
    for (auto & x : th) x.join();
    return pc_hash_seq((const uint8_t *) hs.data(), hs.size() * 8, n);
}
inline uint64_t pc_hash2(const uint8_t * a, size_t na, const uint8_t * b, size_t nb) {
    return pc_hash_seq((const uint8_t *) std::array<uint64_t, 2>{ pc_hash(a, na), pc_hash(b, nb) }.data(), 16, 7);
}
inline void pc_fsync_dir(const std::string & dir) {
    const int d = open(dir.c_str(), O_RDONLY | O_DIRECTORY);
    if (d >= 0) { fsync(d); close(d); }
}

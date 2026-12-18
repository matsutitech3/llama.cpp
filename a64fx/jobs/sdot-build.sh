#!/bin/bash
#SBATCH -p fx700 -N 1 --ntasks=1 --cpus-per-task=48 --exclusive -t 00:30:00 -J sdot-build
# Build everything once; the benchmark jobs then run with SDOT_NOBUILD=1 so they never touch the shared build tree concurrently.
set -u
SRC=${SRC:-$HOME/llama-sdot}; cd $SRC
export CC=clang CXX=clang++
B=$SRC/build-sdot
cmake --build $B -j 48 --target llama-bench llama-perplexity llama-batched-bench llama-speculative-simple llama-completion llama-quantize ggml > $HOME/sdot-build6.log 2>&1 || { echo BUILD FAILED; grep -E "error" $HOME/sdot-build6.log | head; exit 1; }
# llama-server separately: a failure there (e.g. no OpenSSL headers) must not stop the benchmark builds
cmake --build $B -j 48 --target llama-server > $HOME/sdot-build-server.log 2>&1 || { echo "llama-server build failed (parts that need it skip):"; grep -E "error|Error" $HOME/sdot-build-server.log | head -5; }
for t in test-sdot test-fa test-gdn test-sync test-gemv test-moesum test-binop test-misc bench-ops test-aio test-q4g64 bench-g64 test-hcpost test-dconv test-f32gemm bench-moe-persist test-hcmix test-gdnfuse bench-kern test-ffnhalf bench-mm test-mixer; do
  clang++ -O2 -mcpu=a64fx -pthread -std=c++17 -Iggml/include a64fx/tools/$t.cpp $B/ggml/src/libggml.a $B/ggml/src/libggml-cpu.a $B/ggml/src/libggml-base.a -fopenmp -ldl -lm -o $B/$t 2>&1 | tail -3
done
clang++ -O2 -mcpu=a64fx -pthread -fopenmp -std=c++17 a64fx/tools/bench-barrier.cpp -o $B/bench-barrier 2>&1 | tail -3
clang++ -O2 -mcpu=a64fx -fopenmp -std=c++17 a64fx/tools/bench-numa.cpp -o $B/bench-numa 2>&1 | tail -3
git log --oneline -1; echo "== build done"

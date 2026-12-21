#!/bin/bash
#SBATCH -p fx700 -N 1 --ntasks=1 --cpus-per-task=48 --exclusive -t 00:30:00 -J sdot-build
# Build everything once; the benchmark jobs then run with SDOT_NOBUILD=1 so they never touch the shared build tree concurrently.
set -u
SRC=${SRC:-$HOME/llama-sdot}; cd $SRC
export CC=clang CXX=clang++
B=$SRC/build-sdot
cmake --build $B -j 48 --target llama-bench llama-perplexity llama-batched-bench llama-speculative-simple llama-completion llama-quantize ggml > $HOME/sdot-build6.log 2>&1 || { echo BUILD FAILED; grep -E "error" $HOME/sdot-build6.log | head; exit 1; }
# llama-server separately: a failure there (e.g. no OpenSSL headers) must not stop the benchmark builds
# dsVC: the first try left no llama-server (target off in this build tree, or OpenSSL): on failure, turn the server on and
# HTTPS off in the cache (only common / server rebuild) and try once more
SL=$HOME/sdot-build-server.log
if ! cmake --build $B -j 48 --target llama-server > $SL 2>&1; then
  { echo "== first try failed:"; grep -E "error|Error|No rule|unknown target" $SL | head -5; echo "== reconfigure: -DLLAMA_BUILD_SERVER=ON -DLLAMA_OPENSSL=OFF"; } > $SL.1
  cmake -B $B -DLLAMA_BUILD_SERVER=ON -DLLAMA_OPENSSL=OFF >> $SL.1 2>&1 && cmake --build $B -j 48 --target llama-server >> $SL.1 2>&1 \
    && echo "llama-server built after reconfigure" || { echo "llama-server build failed (parts that need it skip):"; grep -E "error|Error" $SL.1 | head -8; }
  cat $SL.1 >> $SL
  # the reconfigure may have touched common: rebuild the benchmark targets so they match
  cmake --build $B -j 48 --target llama-bench llama-perplexity llama-batched-bench llama-speculative-simple llama-completion llama-quantize ggml >> $HOME/sdot-build6.log 2>&1 || { echo BUILD FAILED after reconfigure; exit 1; }
fi
RDMA_LIBS=$( { [ -e /usr/lib64/libibverbs.so ] || [ -e /usr/lib/libibverbs.so ]; } && echo -libverbs )   # ggml-base links verbs when found (GGML_ROWS_REMOTE)
for t in test-sdot test-fa test-gdn test-sync test-gemv test-moesum test-binop test-misc bench-ops test-aio test-q4g64 bench-g64 test-hcpost test-dconv test-f32gemm bench-moe-persist test-hcmix test-gdnfuse bench-kern test-ffnhalf bench-mm test-mixer test-li test-rmsnorm test-topk gguf-keys; do
  clang++ -O2 -mcpu=a64fx -pthread -std=c++17 -Iggml/include a64fx/tools/$t.cpp $B/ggml/src/libggml.a $B/ggml/src/libggml-cpu.a $B/ggml/src/libggml-base.a -fopenmp -ldl -lm $RDMA_LIBS -o $B/$t 2>&1 | tail -3
done
clang++ -O2 -mcpu=a64fx -pthread -fopenmp -std=c++17 a64fx/tools/bench-barrier.cpp -o $B/bench-barrier 2>&1 | tail -3
clang++ -O2 -mcpu=a64fx -fopenmp -std=c++17 a64fx/tools/bench-numa.cpp -o $B/bench-numa 2>&1 | tail -3
clang++ -O2 -mcpu=a64fx -std=c++17 a64fx/tools/bench-dio.cpp $B/ggml/src/libggml-base.a -lpthread -ldl -lm -fopenmp $RDMA_LIBS -o $B/bench-dio 2>&1 | tail -3
[ -n "$RDMA_LIBS" ] && clang++ -O2 -mcpu=a64fx -std=c++17 a64fx/tools/ple-server.cpp -libverbs -lpthread -o $B/ple-server 2>&1 | tail -3
git log --oneline -1; echo "== build done"

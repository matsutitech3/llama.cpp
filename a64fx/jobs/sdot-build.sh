#!/bin/bash
#SBATCH -p fx700 -N 1 --ntasks=1 --cpus-per-task=48 --exclusive -t 00:30:00 -J sdot-build
# Build everything once; the benchmark jobs then run with SDOT_NOBUILD=1 so they never touch the shared build tree concurrently.
set -u
SRC=${SRC:-$HOME/llama-sdot}; cd $SRC
export CC=clang CXX=clang++
B=$SRC/build-sdot
BL=$HOME/sdot-build6-${SLURM_JOB_ID:-x}.log; SL=$HOME/sdot-build-server-${SLURM_JOB_ID:-x}.log   # per job: two lanes build at once
if [ ! -f $B/CMakeCache.txt ]; then
  # a fresh clone (pipe lane): configure with the base tree's GGML_* / LLAMA_* / build-type / flag settings
  BC=$HOME/llama-sdot/build-sdot/CMakeCache.txt
  grep -E '^(GGML_|LLAMA_|CMAKE_BUILD_TYPE|CMAKE_C_FLAGS|CMAKE_CXX_FLAGS|BUILD_SHARED_LIBS)[A-Za-z0-9_]*:[A-Z]+=' $BC 2>/dev/null \
    | sed -E 's/^([A-Za-z0-9_]+):([A-Z]+)=(.*)$/set(\1 "\3" CACHE \2 "")/' > $HOME/pipe-init-cache.cmake
  cmake -S $SRC -B $B -C $HOME/pipe-init-cache.cmake > $BL 2>&1 || { echo "CONFIGURE FAILED"; tail -n 20 $BL; exit 1; }
fi
cmake --build $B -j 48 --target llama-bench llama-perplexity llama-batched-bench llama-speculative-simple llama-completion llama-quantize ggml >> $BL 2>&1 || { echo BUILD FAILED; grep -E "error" $BL | head; exit 1; }
# llama-server separately: a failure there (e.g. no OpenSSL headers) must not stop the benchmark builds
# dsVC: the first try left no llama-server (target off in this build tree, or OpenSSL): on failure, turn the server on and
# HTTPS off in the cache (only common / server rebuild) and try once more
if ! cmake --build $B -j 48 --target llama-server > $SL 2>&1; then
  { echo "== first try failed:"; grep -E "error|Error|No rule|unknown target" $SL | head -5; echo "== reconfigure: -DLLAMA_BUILD_SERVER=ON -DLLAMA_OPENSSL=OFF"; } > $SL.1
  cmake -B $B -DLLAMA_BUILD_SERVER=ON -DLLAMA_OPENSSL=OFF >> $SL.1 2>&1 && cmake --build $B -j 48 --target llama-server >> $SL.1 2>&1 \
    && echo "llama-server built after reconfigure" || { echo "llama-server build failed (parts that need it skip):"; grep -E "error|Error" $SL.1 | head -8; }
  cat $SL.1 >> $SL
  # the reconfigure may have touched common: rebuild the benchmark targets so they match
  cmake --build $B -j 48 --target llama-bench llama-perplexity llama-batched-bench llama-speculative-simple llama-completion llama-quantize ggml >> $BL 2>&1 || { echo BUILD FAILED after reconfigure; exit 1; }
fi
RDMA_LIBS=$( { [ -e /usr/lib64/libibverbs.so ] || [ -e /usr/lib/libibverbs.so ]; } && echo -libverbs )   # ggml-base links verbs when found (GGML_ROWS_REMOTE)
for t in test-sdot test-fa test-gdn test-sync test-gemv test-moesum test-binop test-misc bench-ops test-aio test-q4g64 bench-g64 bench-scatter bench-moeop bench-k128 test-hcpost test-dconv test-f32gemm bench-moe-persist test-hcmix test-gdnfuse bench-kern bench-tok1 test-ffnhalf bench-mm test-mixer test-li test-rmsnorm test-topk gguf-keys q4k-to-g64 st-dflash test-tp; do
  clang++ -O2 -mcpu=a64fx -pthread -std=c++17 -Iggml/include -Ivendor a64fx/tools/$t.cpp $B/ggml/src/libggml.a $B/ggml/src/libggml-cpu.a $B/ggml/src/libggml-base.a -fopenmp -ldl -lm $RDMA_LIBS -o $B/$t 2>&1 | tail -3
done
clang++ -O2 -mcpu=a64fx -pthread -fopenmp -std=c++17 a64fx/tools/bench-barrier.cpp -o $B/bench-barrier 2>&1 | tail -3
clang++ -O2 -mcpu=a64fx -fopenmp -std=c++17 a64fx/tools/bench-numa.cpp -o $B/bench-numa 2>&1 | tail -3
clang++ -O2 -mcpu=a64fx -std=c++17 a64fx/tools/bench-dio.cpp $B/ggml/src/libggml-base.a -lpthread -ldl -lm -fopenmp $RDMA_LIBS -o $B/bench-dio 2>&1 | tail -3
[ -n "$RDMA_LIBS" ] && clang++ -O2 -mcpu=a64fx -std=c++17 a64fx/tools/ple-server.cpp -libverbs -lpthread -o $B/ple-server 2>&1 | tail -3
# pipeline stages in one process (a64fx-pipe): links libllama; target llama first so the archive is current
if [ -f a64fx/tools/pipe-eval.cpp ]; then
  cmake --build $B -j 48 --target llama >> $BL 2>&1
  clang++ -O2 -mcpu=a64fx -pthread -std=c++17 -Iinclude -Iggml/include a64fx/tools/pipe-eval.cpp $B/src/libllama.a $B/ggml/src/libggml.a $B/ggml/src/libggml-cpu.a $B/ggml/src/libggml-base.a -fopenmp -ldl -lm $RDMA_LIBS -o $B/pipe-eval 2>&1 | tail -3
  clang++ -O2 -mcpu=a64fx -pthread -std=c++17 -Iinclude -Iggml/include a64fx/tools/batch-nll.cpp $B/src/libllama.a $B/ggml/src/libggml.a $B/ggml/src/libggml-cpu.a $B/ggml/src/libggml-base.a -fopenmp -ldl -lm $RDMA_LIBS -o $B/batch-nll 2>&1 | tail -3
  [ -n "$RDMA_LIBS" ] && { clang++ -O2 -mcpu=a64fx -pthread -std=c++17 -Iinclude -Iggml/include a64fx/tools/bench-xchg.cpp $B/src/libllama.a $B/ggml/src/libggml.a $B/ggml/src/libggml-cpu.a $B/ggml/src/libggml-base.a -fopenmp -ldl -lm $RDMA_LIBS -o $B/bench-xchg 2>&1 | grep -v warning | tail -3; }
  clang++ -O2 -mcpu=a64fx -pthread -std=c++17 ${RDMA_LIBS:+-DPIPE_RDMA} -Iinclude -Iggml/include a64fx/tools/pipe-node.cpp $B/src/libllama.a $B/ggml/src/libggml.a $B/ggml/src/libggml-cpu.a $B/ggml/src/libggml-base.a -fopenmp -ldl -lm $RDMA_LIBS -o $B/pipe-node 2>&1 | tail -3
  clang++ -O2 -mcpu=a64fx -pthread -std=c++17 ${RDMA_LIBS:+-DPIPE_RDMA} -Iinclude -Iggml/include a64fx/tools/state-send.cpp $B/src/libllama.a $B/ggml/src/libggml.a $B/ggml/src/libggml-cpu.a $B/ggml/src/libggml-base.a -fopenmp -ldl -lm $RDMA_LIBS -o $B/state-send 2>&1 | tail -3
fi
git log --oneline -1; echo "== build done"

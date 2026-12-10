#!/bin/bash
#SBATCH -p fx700 -N 1 --ntasks=1 --cpus-per-task=48 --exclusive -t 00:15:00 -J sdot-micro -o /home/users/satoshi.matsuoka/sdot-micro-%j.log
# Unary micro-benchmark, flat path vs previous path, on the real 48-thread pool. Uses the libraries the build job produced.
set -u
SRC=${SRC:-$HOME/llama-sdot}; cd $SRC
export CC=clang CXX=clang++
B=$SRC/build-sdot
clang++ -O2 -mcpu=a64fx -pthread -std=c++17 -Iggml/include a64fx/tools/bench-unary.cpp $B/ggml/src/libggml.a $B/ggml/src/libggml-cpu.a $B/ggml/src/libggml-base.a -fopenmp -ldl -lm -o $B/bench-unary 2>&1 | tail -3
export OMP_NUM_THREADS=48 OMP_PROC_BIND=close OMP_PLACES=cores OMP_WAIT_POLICY=active
echo "== node $(hostname) commit $(git log --oneline -1)"
for f in 1 0 1; do GGML_UNARY_FLAT=$f $B/bench-unary 48 200; done
echo "== done"

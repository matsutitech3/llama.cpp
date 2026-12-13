#!/bin/bash
#SBATCH -p fx700 -N 1 --ntasks=1 --cpus-per-task=48 --exclusive -t 00:20:00
# Which bf16 / q6_K tensors does SDOT convert (names, shapes), and how many matmuls hit them.
set -u
SRC=${SRC:-$HOME/llama-sdot}; cd $SRC
export CC=clang CXX=clang++
B=$SRC/build-sdot; M=${MODEL:-$HOME/models/Qwen4-35B-A3B-Q4_G64.gguf}; [ -s "$M" ] || M=$HOME/models/Qwen4-35B-A3B-Q4_0.gguf; Q40=$HOME/models/Qwen4-35B-A3B-Q4_0.gguf
cmake --build $B -j 48 --target llama-bench ggml > $HOME/sdot-build5.log 2>&1 || { echo BUILD FAILED; grep -E "error" $HOME/sdot-build5.log | head; exit 1; }
export OMP_NUM_THREADS=48 OMP_PROC_BIND=close OMP_PLACES=cores OMP_WAIT_POLICY=active
PIN="-t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100"
GGML_SDOT_STATS=1 GGML_SDOT_Q4=1 $B/bin/llama-bench -m $M $PIN -p 512 -n 0 -ub 512 -r 1 -o csv 2>&1 | grep -E "SDOT_STATS"

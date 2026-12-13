#!/bin/bash
#SBATCH -p fx700 -N 1 --ntasks=1 --cpus-per-task=48 --exclusive -t 00:30:00 -J sdot-scale
# PART=ub:    prefill vs ubatch size (MoE tokens per expert grow with the ubatch): does MoE efficiency scale?
# PART=batch: decode with N parallel sequences (llama-batched-bench): how much does a fixed per-token overhead amortize?
#             This bounds what speculative decoding / MTP verification / multi-user batching can give.
# SDOT_NOBUILD=1: the build job already built everything.
set -u
PART=${PART:-all}
SRC=${SRC:-$HOME/llama-sdot}; cd $SRC
export CC=clang CXX=clang++
B=$SRC/build-sdot; M=${MODEL:-$HOME/models/Qwen4-35B-A3B-Q4_G64.gguf}; [ -s "$M" ] || M=$HOME/models/Qwen4-35B-A3B-Q4_0.gguf; Q40=$HOME/models/Qwen4-35B-A3B-Q4_0.gguf
if [ -z "${SDOT_NOBUILD:-}" ]; then cmake --build $B -j 48 --target llama-bench llama-batched-bench ggml > $HOME/sdot-build9.log 2>&1 || { echo BUILD FAILED; exit 1; }; fi
export OMP_NUM_THREADS=48 OMP_PROC_BIND=close OMP_PLACES=cores OMP_WAIT_POLICY=active
PIN="-t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa 1 -lzm auto --repack 1"
echo "== node $(hostname) part $PART commit $(git log --oneline -1)"
if [ $PART = ub ] || [ $PART = all ]; then
  echo "== prefill pp2048 vs ubatch (tok/s)"
  for ub in 128 512 2048; do
    GGML_SDOT_Q4=1 $B/bin/llama-bench -m $M $PIN -p 2048 -n 0 -b 2048 -ub $ub -r 2 -o csv 2>/dev/null | sed 's/"//g' | awk -F, -v u=$ub 'NR>1{print "ubatch",u,"tok/s",$(NF-1),"+-",$NF}'
  done
fi
if [ $PART = batch ] || [ $PART = all ]; then
  echo "== decode with N parallel sequences: 32 prompt + 32 generated tokens each (S_TG = aggregate tok/s)"
  GGML_SDOT_Q4=1 OMP_NUM_THREADS=48 $B/bin/llama-batched-bench -m $M -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa on -lzm auto \
     -c 2048 -b 2048 -ub 512 -npp 32 -ntg 32 -npl 1,2,4,8,16 2>&1 | grep -E "^\|" 
fi
echo "== done"

#!/bin/bash
#SBATCH -p fx700 -N 1 --ntasks=1 --cpus-per-task=48 --exclusive -t 00:30:00 -J sdot-ple
# Does the existing PLE row prefetch (madvise WILLNEED in set_input) land before the gather needs it?
# SDOT_NOBUILD=1: the build job already built everything.
set -u
SRC=${SRC:-$HOME/llama-sdot}; cd $SRC
export CC=clang CXX=clang++
B=$SRC/build-sdot; M=${MODEL:-$HOME/models/Qwen4-35B-A3B-Q4_G64.gguf}; [ -s "$M" ] || M=$HOME/models/Qwen4-35B-A3B-Q4_0.gguf; Q40=$HOME/models/Qwen4-35B-A3B-Q4_0.gguf
if [ -z "${SDOT_NOBUILD:-}" ]; then cmake --build $B -j 48 --target llama-bench ggml > $HOME/sdot-build7.log 2>&1 || { echo BUILD FAILED; exit 1; }; fi
export OMP_NUM_THREADS=48 OMP_PROC_BIND=close OMP_PLACES=cores OMP_WAIT_POLICY=active
PIN="-t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa 1 -lzm auto --repack 1"
echo "== node $(hostname) commit $(git log --oneline -1)"
dd if=$M iflag=nocache count=0 2>/dev/null
echo "== prefill (pp512, ubatch 512): prefetch issue / landing / gather start, timestamps in us"
GGML_SDOT_Q4=1 LLAMA_PREFETCH_STATS=1 GGML_GETROWS_STATS=1 $B/bin/llama-bench -m $M $PIN -p 512 -n 0 -ub 512 -r 3 -o csv 2>&1 | grep -E "PLE_PREFETCH|GETROWS_START|enabling prefetch" | head -n 20
echo "== decode (12 tokens)"
GGML_SDOT_Q4=1 LLAMA_PREFETCH_STATS=1 GGML_GETROWS_STATS=1 $B/bin/llama-bench -m $M $PIN -p 0 -n 12 -r 1 -o csv 2>&1 | grep -E "PLE_PREFETCH|GETROWS_START" | head -n 24
run() { local label=$1 kind=$2; shift 2; local a; if [ $kind = pp ]; then a="-p 512 -n 0 -ub 512"; else a="-p 0 -n 64"; fi
  env GGML_SDOT_Q4=1 "$@" $B/bin/llama-bench -m $M $PIN $a -r 3 -o csv 2>/dev/null | sed 's/"//g' | awk -F, -v l="$label" 'NR>1{print l,"tok/s",$(NF-1),"+-",$NF}'; }
echo "== same-job A/B"
run "pp512 prefetch on"  pp
run "pp512 prefetch off" pp LLAMA_PREFETCH=0
run "tg64 prefetch on"   tg
run "tg64 prefetch off"  tg LLAMA_PREFETCH=0
run "pp512 prefetch on (rerun)" pp
echo "== done"

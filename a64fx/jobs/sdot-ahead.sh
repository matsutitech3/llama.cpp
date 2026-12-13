#!/bin/bash
#SBATCH -p fx700 -N 1 --ntasks=1 --cpus-per-task=48 --exclusive -t 00:30:00 -J sdot-ahead
# PART=stats: prefetch landing vs gather start with next-ubatch lookahead (pp2048, 4 ubatches) + PLE/indexer GGUF keys
# PART=ab:    same-job A/B of lookahead vs old prefetch vs none, pp2048/pp512/tg64
# SDOT_NOBUILD=1: the build job already built everything.
set -u
PART=${PART:-all}
SRC=${SRC:-$HOME/llama-sdot}; cd $SRC
export CC=clang CXX=clang++
B=$SRC/build-sdot; M=${MODEL:-$HOME/models/Qwen4-35B-A3B-Q4_G64.gguf}; [ -s "$M" ] || M=$HOME/models/Qwen4-35B-A3B-Q4_0.gguf; Q40=$HOME/models/Qwen4-35B-A3B-Q4_0.gguf
if [ -z "${SDOT_NOBUILD:-}" ]; then cmake --build $B -j 48 --target llama-bench ggml > $HOME/sdot-build8.log 2>&1 || { echo BUILD FAILED; exit 1; }; fi
export OMP_NUM_THREADS=48 OMP_PROC_BIND=close OMP_PLACES=cores OMP_WAIT_POLICY=active
PIN="-t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa 1 -lzm auto --repack 1"
echo "== node $(hostname) part $PART commit $(git log --oneline -1)"
if [ $PART = stats ] || [ $PART = all ]; then
  echo "== gguf keys"
  python3 a64fx/tools/gguf-kv.py $M 'ple' 'indexer' 'top_k|topk' 'expert_used|block_count|full_attention'
  dd if=$M iflag=nocache count=0 2>/dev/null
  echo "== lookahead, pp2048 ubatch 512: issue / landing / gather start (us timestamps), then the 2048-token PLE gather"
  GGML_SDOT_Q4=1 LLAMA_PREFETCH_STATS=1 GGML_GETROWS_STATS=1 $B/bin/llama-bench -m $M $PIN -p 2048 -n 0 -ub 512 -r 1 -o csv 2>&1 | grep -E "PLE_PREFETCH|GETROWS_START" | head -n 20
  echo "== old behaviour (LLAMA_PREFETCH_AHEAD=0), same run"
  GGML_SDOT_Q4=1 LLAMA_PREFETCH_AHEAD=0 LLAMA_PREFETCH_STATS=1 GGML_GETROWS_STATS=1 $B/bin/llama-bench -m $M $PIN -p 2048 -n 0 -ub 512 -r 1 -o csv 2>&1 | grep -E "PLE_PREFETCH|GETROWS_START" | head -n 20
fi
if [ $PART = ab ] || [ $PART = all ]; then
  run() { local label=$1 kind=$2; shift 2; local a; case $kind in pp2048) a="-p 2048 -n 0 -ub 512";; pp) a="-p 512 -n 0 -ub 512";; *) a="-p 0 -n 64";; esac
    env GGML_SDOT_Q4=1 "$@" $B/bin/llama-bench -m $M $PIN $a -r 3 -o csv 2>/dev/null | sed 's/"//g' | awk -F, -v l="$label" 'NR>1{print l,"tok/s",$(NF-1),"+-",$NF}'; }
  echo "== same-job A/B"
  run "pp2048 lookahead"          pp2048
  run "pp2048 old (AHEAD=0)"      pp2048 LLAMA_PREFETCH_AHEAD=0
  run "pp2048 none (PREFETCH=0)"  pp2048 LLAMA_PREFETCH=0
  run "pp2048 lookahead (rerun)"  pp2048
  run "pp512 lookahead"           pp
  run "pp512 none (PREFETCH=0)"   pp LLAMA_PREFETCH=0
  run "tg64 lookahead"            tg
  run "tg64 none (PREFETCH=0)"    tg LLAMA_PREFETCH=0
fi
echo "== done"

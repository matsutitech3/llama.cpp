#!/bin/bash
#SBATCH -p fx700 -N 1 --ntasks=1 --cpus-per-task=48 --exclusive -t 00:40:00
# PART=test|speed|prof|all (default all). SDOT_NOBUILD=1 skips the build (the build job did it).
# Absolute speed differs from node to node (pp512 188-255, tg64 25-28 seen), so only compare arms inside one speed job.
set -u
PART=${PART:-all}; want() { [ "$PART" = all ] || [ "$PART" = "$1" ]; }
SRC=${SRC:-$HOME/llama-sdot}; cd $SRC
export CC=clang CXX=clang++
B=$SRC/build-sdot; M=${MODEL:-$HOME/models/Qwen4-35B-A3B-Q4_G64.gguf}; [ -s "$M" ] || M=$HOME/models/Qwen4-35B-A3B-Q4_0.gguf; Q40=$HOME/models/Qwen4-35B-A3B-Q4_0.gguf
echo "== PART=$PART node=$(hostname) commit=$(git log --oneline -1)"
if [ -z "${SDOT_NOBUILD:-}" ]; then
  cmake --build $B -j 48 --target llama-bench ggml > $HOME/sdot-build3.log 2>&1 || { echo BUILD FAILED; grep -E "error" $HOME/sdot-build3.log | head; exit 1; }
  for t in test-sdot test-fa; do
    clang++ -O2 -mcpu=a64fx -pthread -std=c++17 -Iggml/include a64fx/tools/$t.cpp $B/ggml/src/libggml.a $B/ggml/src/libggml-cpu.a $B/ggml/src/libggml-base.a -fopenmp -ldl -lm -o $B/$t 2>&1 | tail -3
  done
fi
if want test; then echo "== correctness"; GGML_SDOT_Q4=1 $B/test-sdot | grep -E "FAIL|ALL OK|FAILED"; $B/test-fa | grep -E "FAIL|ALL OK|FAILED"; fi
export OMP_NUM_THREADS=48 OMP_PROC_BIND=close OMP_PLACES=cores OMP_WAIT_POLICY=active
PIN="-t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa 1 -lzm auto --repack 1"
dd if=$M iflag=nocache count=0 2>/dev/null
# run <label> <pp|tg> [NAME=VAL ...]
run() { local label=$1 kind=$2; shift 2; local a; if [ $kind = pp ]; then a="-p 512 -n 0 -ub 512"; else a="-p 0 -n 64"; fi
  env GGML_SDOT_Q4=1 "$@" $B/bin/llama-bench -m $M $PIN $a -r 3 -o csv 2>/dev/null | sed 's/"//g' | awk -F, -v l="$label" 'NR>1{print l,"tok/s",$(NF-1),"+-",$NF}'; }
if want speed; then
  echo "== speed (same-job A/B)"
  run "B pp512"                 pp
  run "B tg64"                  tg
  run "B pp512 FA=0"            pp GGML_SDOT_FA=0
  run "B pp512 UNARYFLAT=0"     pp GGML_UNARY_FLAT=0
  run "B tg64 UNARYFLAT=0"      tg GGML_UNARY_FLAT=0
  run "B tg64 Q6=0"             tg GGML_SDOT_Q6=0
  run "B tg64 NOPRIV"           tg GGML_SDOT_NOPRIV=1
  run "B tg64 PRELOAD=0"        tg GGML_PRELOAD_TENSORS=0
  run "B tg64 (rerun)"          tg
fi
if want prof; then
  echo "== prefill profile: last two cumulative blocks (difference = 2 graphs)"
  GGML_SDOT_Q4=1 GGML_OP_PROF=2 $B/bin/llama-bench -m $M $PIN -p 512 -n 0 -ub 512 -r 6 -o csv > /dev/null 2> $HOME/sdot-prof-q.err
  awk '/=== GGML_OP_PROF/{n++} {b[n]=b[n]"\n"$0} END{for(i=n-1;i<=n;i++) if(i>0){c=split(b[i],L,"\n"); for(j=1;j<=40&&j<=c;j++) if(L[j]!="") print L[j]}}' $HOME/sdot-prof-q.err
  echo "== decode profile: last two cumulative blocks (difference = 64 graphs)"
  GGML_SDOT_Q4=1 GGML_OP_PROF=64 $B/bin/llama-bench -m $M $PIN -p 0 -n 192 -r 1 -o csv > /dev/null 2> $HOME/sdot-prof-d.err
  awk '/=== GGML_OP_PROF/{n++} {b[n]=b[n]"\n"$0} END{for(i=n-1;i<=n;i++) if(i>0){c=split(b[i],L,"\n"); for(j=1;j<=44&&j<=c;j++) if(L[j]!="") print L[j]}}' $HOME/sdot-prof-d.err
fi
echo "== done"

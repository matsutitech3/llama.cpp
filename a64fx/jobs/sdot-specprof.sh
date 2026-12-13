#!/bin/bash
#SBATCH -p fx700 -N 1 --ntasks=1 --cpus-per-task=48 --exclusive -t 00:30:00 -J sdot-specprof
# Where does a speculative verification pass (N=2..5 tokens) lose time against the 1-token decode graph?
# arms: same-tool baseline (no drafter), MTP depth 3/4/5 on code, then GGML_OP_PROF on depth 3.
# Measured so far: pass cost 64 ms (N=2), 76 ms (N=3), 89 ms (N=4) against 34.5 ms for N=1.
# SDOT_NOBUILD=1: reuse the existing binaries.
set -u
SRC=${SRC:-$HOME/llama-sdot}; cd $SRC
export CC=clang CXX=clang++
B=$SRC/build-sdot; M=${MODEL:-$HOME/models/Qwen4-35B-A3B-Q4_G64.gguf}; [ -s "$M" ] || M=$HOME/models/Qwen4-35B-A3B-Q4_0.gguf; Q40=$HOME/models/Qwen4-35B-A3B-Q4_0.gguf; D=$HOME/models/drafters
if [ -z "${SDOT_NOBUILD:-}" ]; then cmake --build $B -j 48 --target llama-speculative-simple ggml > $HOME/sdot-build11.log 2>&1 || { echo BUILD FAILED; exit 1; }; fi
export OMP_NUM_THREADS=48 OMP_PROC_BIND=close OMP_PLACES=cores OMP_WAIT_POLICY=active GGML_SDOT_Q4=1
PIN="-t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa on -lzm auto"
S=$B/bin/llama-speculative-simple; MT=$D/ggml-mtp-Qwen4-35B-A3B-Q4_0.gguf
CODE='Write a Python module that implements an LRU cache class with get, put and delete methods, full type hints, docstrings and a unittest suite.\n\n```python\n'
echo "== node $(hostname) commit $(git log --oneline -1)"
one() {  # label extra-args...
  local label=$1; shift; local out=/tmp/specprof-$$.txt
  echo "-- $label"
  $S -m $M $PIN -p "$(printf "$CODE")" -n 128 --temp 0 --top-k 1 -c 2048 "$@" > $out 2>&1; echo "exit=$?"
  grep -E "decoded|n_drafted|n_accept|accept +=|error|not supported" $out | grep -v -E "ctx_other|memory of the extra model" | head -n 8
  grep -q decoded $out || { echo "(no result line, last output:)"; tail -n 8 $out; }
}
one "baseline, no drafter"                 --spec-type none
one "mtp d3 code"   -md $MT --spec-type draft-mtp --spec-draft-n-max 3
one "mtp d4 code"   -md $MT --spec-type draft-mtp --spec-draft-n-max 4
one "mtp d5 code"   -md $MT --spec-type draft-mtp --spec-draft-n-max 5
echo "== profile, mtp d3 code: last two cumulative blocks (every 40 graphs; 'pp' keys with small ne are the verification passes)"
GGML_OP_PROF=40 $S -m $M $PIN -md $MT --spec-type draft-mtp --spec-draft-n-max 3 -p "$(printf "$CODE")" -n 160 --temp 0 --top-k 1 -c 2048 > /dev/null 2> $HOME/sdot-specprof.err
awk '/=== GGML_OP_PROF/{n++} {b[n]=b[n]"\n"$0} END{for(i=n-1;i<=n;i++) if(i>0){c=split(b[i],L,"\n"); for(j=1;j<=46&&j<=c;j++) if(L[j]!="") print L[j]}}' $HOME/sdot-specprof.err
echo "== done"

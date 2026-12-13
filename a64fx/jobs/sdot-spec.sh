#!/bin/bash
#SBATCH -p fx700 -N 1 --ntasks=1 --cpus-per-task=48 --exclusive -t 00:30:00 -J sdot-spec
# Speculative decoding on the FX700: does the post-Dec-7 MTP head / a DFlash2 drafter pay off with our SDOT target?
# PART=mtp:    ggml-org mtp Q4_0 sidecar, draft depth 1/2/3 on code, prose, json (greedy, 128 tokens) + llama-bench tg64 baseline
# PART=dflash: unsloth DFlash2 drafter (Q8_0 and Q4_K_M), code and prose
# SDOT_NOBUILD=1: the build job already built everything. Needs ~/models/drafters (run a64fx/jobs/fetch-drafters.sh on the login node first).
set -u
PART=${PART:-mtp}
SRC=${SRC:-$HOME/llama-sdot}; cd $SRC
export CC=clang CXX=clang++
B=$SRC/build-sdot; M=${MODEL:-$HOME/models/Qwen4-35B-A3B-Q4_G64.gguf}; [ -s "$M" ] || M=$HOME/models/Qwen4-35B-A3B-Q4_0.gguf; Q40=$HOME/models/Qwen4-35B-A3B-Q4_0.gguf; D=$HOME/models/drafters
if [ -z "${SDOT_NOBUILD:-}" ]; then cmake --build $B -j 48 --target llama-bench llama-speculative-simple ggml > $HOME/sdot-build10.log 2>&1 || { echo BUILD FAILED; exit 1; }; fi
export OMP_NUM_THREADS=48 OMP_PROC_BIND=close OMP_PLACES=cores OMP_WAIT_POLICY=active GGML_SDOT_Q4=1
PIN="-t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa on -lzm auto"
S=$B/bin/llama-speculative-simple
CODE='Write a Python module that implements an LRU cache class with get, put and delete methods, full type hints, docstrings and a unittest suite.\n\n```python\n'
PROSE='Explain in plain English, in about 300 words, why the sky is blue and why sunsets are red.\n\n'
JSON='Output a JSON array of 12 user records with the fields id, name, email, city and active.\n\n```json\n'
echo "== node $(hostname) part $PART commit $(git log --oneline -1)"
ls -l $D
run() {  # label prompt draft_file spec_type nmax
  local label=$1 prompt=$2 df=$3 st=$4 nmax=$5 out=/tmp/spec-$$.txt
  echo "-- $label"
  $S -m $M -md $df $PIN --spec-type $st --spec-draft-n-max $nmax -p "$(printf "$prompt")" -n 128 --temp 0 --top-k 1 -c 2048 > $out 2>&1
  echo "exit=$?"
  # log lines carry a timestamp prefix, so no ^ anchor; drop the known harmless memory-fitting warning
  grep -E "decoded|encoded|n_draft|n_drafted|n_accept|accept +=|abort|fatal|error|not supported|invalid|unknown" $out | grep -v -E "ctx_other|memory of the extra model" | head -n 12
  grep -q "decoded" $out || { echo "(no result line, last output:)"; tail -n 8 $out; }
}
if [ $PART = mtp ]; then
  echo "== baseline llama-bench tg64 (same node)"
  $B/bin/llama-bench -m $M -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa 1 -lzm auto --repack 1 -p 0 -n 64 -r 3 -o csv 2>/dev/null | sed 's/"//g' | awk -F, 'NR>1{print "tg64 baseline tok/s",$(NF-1),"+-",$NF}'
  MT=$D/ggml-mtp-Qwen4-35B-A3B-Q4_0.gguf
  run "mtp d1 code"  "$CODE"  $MT draft-mtp 1
  run "mtp d2 code"  "$CODE"  $MT draft-mtp 2
  run "mtp d3 code"  "$CODE"  $MT draft-mtp 3
  run "mtp d1 prose" "$PROSE" $MT draft-mtp 1
  run "mtp d2 prose" "$PROSE" $MT draft-mtp 2
  run "mtp d3 json"  "$JSON"  $MT draft-mtp 3
fi
if [ $PART = dflash ]; then
  run "dflash2 Q8_0 n4 code"    "$CODE"  $D/unsloth-dflash-Qwen4-35B-A3B-Q8_0.gguf   draft-dflash2 4
  run "dflash2 Q8_0 n8 code"    "$CODE"  $D/unsloth-dflash-Qwen4-35B-A3B-Q8_0.gguf   draft-dflash2 8
  run "dflash2 Q8_0 n4 prose"   "$PROSE" $D/unsloth-dflash-Qwen4-35B-A3B-Q8_0.gguf   draft-dflash2 4
  run "dflash2 Q4_K_M n4 code"  "$CODE"  $D/unsloth-dflash-Qwen4-35B-A3B-Q4_K_M.gguf draft-dflash2 4
fi
echo "== done"

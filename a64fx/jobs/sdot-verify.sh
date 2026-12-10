#!/bin/bash
#SBATCH -p fx700 -N 1 --ntasks=1 --cpus-per-task=48 --exclusive -t 00:30:00 -J sdot-verify -o /home/users/satoshi.matsuoka/sdot-verify-%j.log
# Validates the 2..8-token barrier-free paths (commit 62eb8b743). PART=test|spec|prof|bench, each on its own node.
#   test : native test-sdot + test-fa                                  expected ~3 min
#   spec : MTP code d2/d3/d4, prose d2/d3, new (MAXT=8) vs old (GGML_SDOT_PRIV_MAXT=2) (same node, same job)   expected ~10 min
#   prof : GGML_OP_PROF on MTP d3 code, last two blocks                expected ~3 min
#   bench: llama-bench tg64 + pp512, new vs old PRIV_MAXT (N=1 must not regress)   expected ~6 min
set -u
SRC=${SRC:-$HOME/llama-sdot}; cd $SRC
B=$SRC/build-sdot; M=$HOME/models/Qwen4-35B-A3B-Q4_0.gguf; D=$HOME/models/drafters; MT=$D/ggml-mtp-Qwen4-35B-A3B-Q4_0.gguf
export OMP_NUM_THREADS=48 OMP_PROC_BIND=close OMP_PLACES=cores OMP_WAIT_POLICY=active GGML_SDOT_Q4=1
PIN="-t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa on -lzm auto"
S=$B/bin/llama-speculative-simple
CODE='Write a Python module that implements an LRU cache class with get, put and delete methods, full type hints, docstrings and a unittest suite.\n\n```python\n'
PROSE='Explain in detail why the sky is blue and why sunsets are red, then discuss how this differs on Mars.'
echo "== node $(hostname) part ${PART:-spec} commit $(git log --oneline -1)"
one() {  # label prompt maxt extra-args...
  local label=$1 pr=$2 np=$3; shift 3; local out=/tmp/verify-$$.txt
  GGML_SDOT_PRIV_MAXT=$np $S -m $M $PIN -p "$(printf "$pr")" -n 128 --temp 0 --top-k 1 -c 2048 -md $MT --spec-type draft-mtp "$@" > $out 2>&1; local rc=$?
  echo "-- $label maxt=$np exit=$rc"
  grep -E "decoded|accept|error" $out | grep -v -E "ctx_other|memory of the extra model" | head -n 6
}
case ${PART:-spec} in
test)
  echo "== test-sdot"; $B/test-sdot 2>&1 | grep -vc OK | sed 's/^/non-OK lines: /'; $B/test-sdot 2>&1 | grep -v OK | head
  echo "== test-fa"; $B/test-fa 2>&1 | tail -n 3 ;;
spec)
  for np in 8 2; do
    one "code d3"  "$CODE"  $np --spec-draft-n-max 3
    one "code d2"  "$CODE"  $np --spec-draft-n-max 2
    one "code d4"  "$CODE"  $np --spec-draft-n-max 4
    one "prose d2" "$PROSE" $np --spec-draft-n-max 2
  done ;;
prof)
  GGML_OP_PROF=40 $S -m $M $PIN -md $MT --spec-type draft-mtp --spec-draft-n-max 3 -p "$(printf "$CODE")" -n 160 --temp 0 --top-k 1 -c 2048 > /dev/null 2> $HOME/sdot-verify-prof.err
  awk '/=== GGML_OP_PROF/{n++} {b[n]=b[n]"\n"$0} END{for(i=n-1;i<=n;i++) if(i>0){c=split(b[i],L,"\n"); for(j=1;j<=46&&j<=c;j++) if(L[j]!="") print L[j]}}' $HOME/sdot-verify-prof.err ;;
bench)
  for np in 8 2; do echo "-- maxt=$np"; GGML_SDOT_PRIV_MAXT=$np $B/bin/llama-bench -m $M -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa 1 -lzm auto --repack 1 -p 512 -n 64 -r 3 2>&1 | grep -E "pp512|tg64"; done ;;
esac
echo "== done"

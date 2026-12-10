#!/bin/bash
#SBATCH -p fx700 -N 1 --ntasks=1 --cpus-per-task=48 --exclusive -t 00:30:00 -J sdot-verify -o /home/users/satoshi.matsuoka/sdot-verify-%j.log
# Each PART runs on its own node (submit-verify.sh submits them as one batch after the build).
#   test   : test-sdot, test-fa, test-gdn, test-sync (native, all thread counts)                              expected ~4 min
#   dprof  : N=1 decode op profile + roofline table, all new features on                                      expected ~5 min
#   armA   : tg64+pp512, HBAR=0 TINY=0 WPF=0 (central barrier, no tiny chains, no weight prefetch)           expected ~7 min
#   armB   : tg64+pp512, HBAR=2 TINY=0 WPF=0 (flag-tree barrier only)                                        expected ~7 min
#   armC   : tg64+pp512, HBAR=2 TINY=1 WPF=0 (+ tiny-node chains on thread 0, no barriers between them)      expected ~7 min
#   armD   : tg64+pp512, HBAR=2 TINY=1 WPF=1 (+ weight prefetch by idle threads)  == the new default         expected ~7 min
#   specN  : MTP code d3/d4, prose d2 with everything on, then the N=4 verification-pass profile              expected ~12 min
#   specO  : same MTP runs with PRIV_MAXT=2 GDN=0 HBAR=0 TINY=0 WPF=0 (state before this work)               expected ~9 min
set -u
SRC=${SRC:-$HOME/llama-sdot}; cd $SRC
B=$SRC/build-sdot; M=$HOME/models/Qwen4-35B-A3B-Q4_0.gguf; D=$HOME/models/drafters; MT=$D/ggml-mtp-Qwen4-35B-A3B-Q4_0.gguf
export OMP_NUM_THREADS=48 OMP_PROC_BIND=close OMP_PLACES=cores OMP_WAIT_POLICY=active GGML_SDOT_Q4=1
PIN="-t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa on -lzm auto"
BENCH="$B/bin/llama-bench -m $M -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa 1 -lzm auto --repack 1"
S=$B/bin/llama-speculative-simple
CODE='Write a Python module that implements an LRU cache class with get, put and delete methods, full type hints, docstrings and a unittest suite.\n\n```python\n'
PROSE='Explain in detail why the sky is blue and why sunsets are red, then discuss how this differs on Mars.'
echo "== node $(hostname) part ${PART:-?} commit $(git log --oneline -1 | cut -c1-80)"
spec() {  # label prompt extra-args...   (environment comes from the caller)
  local label=$1 pr=$2; shift 2; local out=/tmp/verify-$$.txt
  $S -m $M $PIN -p "$(printf "$pr")" -n 128 --temp 0 --top-k 1 -c 2048 -md $MT --spec-type draft-mtp "$@" > $out 2>&1; local rc=$?
  echo "-- $label exit=$rc"
  grep -E "decoded|accept|error" $out | grep -v -E "ctx_other|memory of the extra model" | head -n 6
}
case ${PART:-?} in
test)
  echo "== test-sdot"; $B/test-sdot 2>&1 | grep -v OK | head -n 8; echo "(lines above are non-OK; none = pass)"
  echo "== test-fa"; $B/test-fa 2>&1 | tail -n 1
  echo "== test-gdn"; $B/test-gdn 2>&1 | grep -v " OK$" | head -n 8
  echo "== test-sync"; for cfg in "GGML_HBAR=2" "GGML_HBAR=0 GGML_TINY=0"; do echo "cfg $cfg"; env $cfg $B/test-sync 60 40 2>&1 | tail -n 6; done ;;
dprof)
  GGML_OP_PROF=64 $BENCH -p 0 -n 128 -r 1 > /dev/null 2> $HOME/sdot-dprof.err
  awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++){ if(L[j]=="") continue; if(j<=50 || L[j] ~ /roofline|category|^MUL_MAT|^FLASH|^GATED|^GET_ROWS|^elementwise|^TOTAL/) print L[j]}}' $HOME/sdot-dprof.err ;;
armA) export GGML_HBAR=0 GGML_TINY=0 GGML_WPF=0; $BENCH -p 512 -n 64 -r 3 2>&1 | grep -E "pp512|tg64" ;;
armB) export GGML_HBAR=2 GGML_TINY=0 GGML_WPF=0; $BENCH -p 512 -n 64 -r 3 2>&1 | grep -E "pp512|tg64" ;;
armC) export GGML_HBAR=2 GGML_TINY=1 GGML_WPF=0; $BENCH -p 512 -n 64 -r 3 2>&1 | grep -E "pp512|tg64" ;;
armD) export GGML_HBAR=2 GGML_TINY=1 GGML_WPF=1; $BENCH -p 512 -n 64 -r 3 2>&1 | grep -E "pp512|tg64" ;;
specN)
  spec "code d3" "$CODE" --spec-draft-n-max 3
  spec "code d4" "$CODE" --spec-draft-n-max 4
  spec "prose d2" "$PROSE" --spec-draft-n-max 2
  GGML_OP_PROF=40 $S -m $M $PIN -md $MT --spec-type draft-mtp --spec-draft-n-max 3 -p "$(printf "$CODE")" -n 160 --temp 0 --top-k 1 -c 2048 > /dev/null 2> $HOME/sdot-verify-prof.err
  awk '/=== GGML_OP_PROF/{n++; b[n]=""} {b[n]=b[n]"\n"$0} END{c=split(b[n],L,"\n"); for(j=1;j<=c;j++){ if(L[j]=="") continue; if(j<=30 || L[j] ~ /roofline|category|^MUL_MAT|^FLASH|^GATED|^GET_ROWS|^elementwise|^TOTAL/) print L[j]}}' $HOME/sdot-verify-prof.err ;;
specO)
  export GGML_SDOT_PRIV_MAXT=2 GGML_GDN_SVE=0 GGML_HBAR=0 GGML_TINY=0 GGML_WPF=0
  spec "code d3" "$CODE" --spec-draft-n-max 3
  spec "code d4" "$CODE" --spec-draft-n-max 4
  spec "prose d2" "$PROSE" --spec-draft-n-max 2 ;;
*) echo "PART must be one of test dprof armA armB armC armD specN specO" ;;
esac
echo "== done"

#!/bin/bash
#SBATCH -p fx700 -N 1 --ntasks=1 --cpus-per-task=48 --exclusive -t 01:30:00
# Quality: perplexity (16 chunks x 512) for stock, SDOT with bf16 weights in int8 (default), SDOT with bf16 kept stock, SDOT with stock flash attention.
set -u
SRC=${SRC:-$HOME/llama-sdot}; cd $SRC
export CC=clang CXX=clang++
B=$SRC/build-sdot; M=${MODEL:-$HOME/models/Qwen4-35B-A3B-Q4_G64.gguf}; [ -s "$M" ] || M=$HOME/models/Qwen4-35B-A3B-Q4_0.gguf; Q40=$HOME/models/Qwen4-35B-A3B-Q4_0.gguf
[ -n "${SDOT_NOBUILD:-}" ] || cmake --build $B -j 48 --target llama-perplexity ggml > $HOME/sdot-build4.log 2>&1 || { echo BUILD FAILED; grep -E "error" $HOME/sdot-build4.log | head; exit 1; }
export OMP_NUM_THREADS=48 OMP_PROC_BIND=close OMP_PLACES=cores OMP_WAIT_POLICY=active
PIN="-t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100"
cat README.md docs/*.md 2>/dev/null | head -c 600000 > $HOME/ppl.txt
KL=/tmp/kl-base-$$.bin; KR=/tmp/kl-repack-$$.bin
K() { env GGML_SDOT_STATS=1 "$@" 2>&1 | grep -E "SDOT_STATS|Mean +KLD|RMS Δp|Same top p" | sed 's/^[^A-Za-z]*//' | tr '\n' ';'; echo; }
# CTX/CHUNKS env override the context (default 512 x 8); -b = CTX: one sequence per batch (default n_batch 2048 packs 4 sequences, which the SVE flash-attention path declines)
PP="$B/bin/llama-perplexity -m $M -f $HOME/ppl.txt -c ${CTX:-512} -b ${CTX:-512} --chunks ${CHUNKS:-8} $PIN -fa on -lzm auto"
echo "== references: stock -nr (base1), stock repack no SDOT (base2)"
env $PP -nr --kl-divergence-base $KL 2>&1 | grep -E "Final estimate" | tail -1
env $PP --repack --kl-divergence-base $KR 2>&1 | grep -E "Final estimate" | tail -1
echo "G repack vs base1 (noise floor):        $(K $PP --repack --kl-divergence --kl-divergence-base $KL)"
echo "B sdot all vs base1:                    $(K GGML_SDOT_Q4=1 $PP --repack --kl-divergence --kl-divergence-base $KL)"
echo "B sdot all vs base2 (repack):           $(K GGML_SDOT_Q4=1 $PP --repack --kl-divergence --kl-divergence-base $KR)"
echo "C bf16 stock vs base2:                  $(K GGML_SDOT_Q4=1 GGML_SDOT_BF16=0 $PP --repack --kl-divergence --kl-divergence-base $KR)"
echo "D q6_K stock vs base2:                  $(K GGML_SDOT_Q4=1 GGML_SDOT_Q6=0 $PP --repack --kl-divergence --kl-divergence-base $KR)"
echo "E stock FA vs base2:                    $(K GGML_SDOT_Q4=1 GGML_SDOT_FA=0 $PP --repack --kl-divergence --kl-divergence-base $KR)"
echo "F bf16+q6+FA stock vs base2:            $(K GGML_SDOT_Q4=1 GGML_SDOT_BF16=0 GGML_SDOT_Q6=0 GGML_SDOT_FA=0 $PP --repack --kl-divergence --kl-divergence-base $KR)"
rm -f $KL $KR
echo "== done"

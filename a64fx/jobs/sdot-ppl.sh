#!/bin/bash
#SBATCH -p fx700 -N 1 --ntasks=1 --cpus-per-task=48 --exclusive -t 01:30:00 -o /home/users/satoshi.matsuoka/sdot-ppl-%j.log
# Quality: perplexity (16 chunks x 512) for stock, SDOT with bf16 weights in int8 (default), SDOT with bf16 kept stock, SDOT with stock flash attention.
set -u
SRC=${SRC:-$HOME/llama-sdot}; cd $SRC
export CC=clang CXX=clang++
B=$SRC/build-sdot; M=$HOME/models/Qwen4-35B-A3B-Q4_0.gguf
cmake --build $B -j 48 --target llama-perplexity ggml > $HOME/sdot-build4.log 2>&1 || { echo BUILD FAILED; grep -E "error" $HOME/sdot-build4.log | head; exit 1; }
export OMP_NUM_THREADS=48 OMP_PROC_BIND=close OMP_PLACES=cores OMP_WAIT_POLICY=active
PIN="-t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100"
cat README.md docs/*.md 2>/dev/null | head -c 600000 > $HOME/ppl.txt
KL=/tmp/kl-base-$$.bin
K() { env GGML_SDOT_STATS=1 "$@" 2>&1 | grep -E "SDOT_STATS|Mean +KLD|RMS Δp|Same top p" | sed 's/^[^A-Za-z]*//' | tr '\n' ';'; echo; }
PP="$B/bin/llama-perplexity -m $M -f $HOME/ppl.txt -c 512 --chunks 8 $PIN -fa on -lzm auto"
echo "== reference logits (stock, no SDOT)"
env $PP -nr --kl-divergence-base $KL 2>&1 | grep -E "Final estimate" | tail -1
echo "A stock:                 $(K $PP -nr --kl-divergence --kl-divergence-base $KL)"
echo "B sdot all (bf16/q6 int8, SVE FA): $(K GGML_SDOT_Q4=1 $PP --repack --kl-divergence --kl-divergence-base $KL)"
echo "C sdot, bf16 stock:      $(K GGML_SDOT_Q4=1 GGML_SDOT_BF16=0 $PP --repack --kl-divergence --kl-divergence-base $KL)"
echo "D sdot, q6_K stock:      $(K GGML_SDOT_Q4=1 GGML_SDOT_Q6=0 $PP --repack --kl-divergence --kl-divergence-base $KL)"
echo "E sdot, stock FA:        $(K GGML_SDOT_Q4=1 GGML_SDOT_FA=0 $PP --repack --kl-divergence --kl-divergence-base $KL)"
echo "F sdot, bf16+q6 stock:   $(K GGML_SDOT_Q4=1 GGML_SDOT_BF16=0 GGML_SDOT_Q6=0 $PP --repack --kl-divergence --kl-divergence-base $KL)"
echo "G repack only, no SDOT:  $(K $PP --repack --kl-divergence --kl-divergence-base $KL)"
echo "H sdot, NOPRIV:          $(K GGML_SDOT_Q4=1 GGML_SDOT_NOPRIV=1 $PP --repack --kl-divergence --kl-divergence-base $KL)"
echo "I sdot, ub 128:          $(K GGML_SDOT_Q4=1 $PP -ub 128 --repack --kl-divergence --kl-divergence-base $KL)"
rm -f $KL
echo "== done"

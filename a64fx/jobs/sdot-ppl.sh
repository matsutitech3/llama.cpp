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
P() { $B/bin/llama-perplexity -m $M -f $HOME/ppl.txt -c 512 --chunks 16 $PIN -fa on -lzm auto "$@" 2>&1 | grep -E "Final estimate" | tail -1; }
echo "A stock:                 $(P -nr)"
echo "B sdot (bf16 -> int8):   $(GGML_SDOT_Q4=1 P --repack)"
echo "C sdot, bf16 stock:      $(GGML_SDOT_Q4=1 GGML_SDOT_BF16=0 P --repack)"
echo "D sdot, stock FA:        $(GGML_SDOT_Q4=1 GGML_SDOT_FA=0 P --repack)"
echo "== done"

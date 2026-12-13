#!/bin/bash
#SBATCH -p fx700 -N 1 --ntasks=1 --cpus-per-task=48 --exclusive -t 02:00:00
# Quality check (perplexity A vs B), hparams, and decode + prefill op profiles for the SDOT build.
set -u
SRC=${SRC:-$HOME/llama-sdot}; cd $SRC
export CC=clang CXX=clang++
B=$SRC/build-sdot; M=${MODEL:-$HOME/models/Qwen4-35B-A3B-Q4_G64.gguf}; [ -s "$M" ] || M=$HOME/models/Qwen4-35B-A3B-Q4_0.gguf; Q40=$HOME/models/Qwen4-35B-A3B-Q4_0.gguf
cmake --build $B -j 48 --target llama-bench llama-completion llama-perplexity ggml > $HOME/sdot-build2.log 2>&1 || { echo BUILD FAILED; grep -E "error" $HOME/sdot-build2.log | head; exit 1; }
export OMP_NUM_THREADS=48 OMP_PROC_BIND=close OMP_PLACES=cores OMP_WAIT_POLICY=active
PIN="-t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100"
drop() { dd if=$M iflag=nocache count=0 2>/dev/null; }
cat README.md docs/*.md 2>/dev/null | head -c 600000 > $HOME/ppl.txt; wc -c $HOME/ppl.txt
echo "== model hparams"
GGML_SDOT_Q4=1 $B/bin/llama-completion -m $M -t 48 -p hi -n 1 -no-cnv --repack -lzm auto 2>&1 | grep -E "n_head|n_embd|n_ff|n_expert|n_ctx_train|n_layer|ssm|swa|n_rot|rope|head" | head -30
echo "== perplexity A (stock, repack off) vs B (SDOT), 16 chunks x 512"
drop; $B/bin/llama-perplexity -m $M -f $HOME/ppl.txt -c 512 --chunks 16 $PIN -fa on -nr -lzm auto 2>&1 | grep -E "Final estimate|PPL" | tail -2 | sed 's/^/A /'
GGML_SDOT_Q4=1 $B/bin/llama-perplexity -m $M -f $HOME/ppl.txt -c 512 --chunks 16 $PIN -fa on --repack -lzm auto 2>&1 | grep -E "Final estimate|PPL" | tail -2 | sed 's/^/B /'
blocks() { awk '/=== GGML_OP_PROF/{n++} {b[n]=b[n]"\n"$0} END{for(i=n-1;i<=n;i++) if(i>0){c=split(b[i],L,"\n"); for(j=1;j<=26&&j<=c;j++) if(L[j]!="") print L[j]}}' $1; }
echo "== prefill profile B: last two cumulative blocks (difference = 2 graphs)"
GGML_SDOT_Q4=1 GGML_OP_PROF=2 $B/bin/llama-bench -m $M $PIN -fa 1 -lzm auto --repack 1 -p 512 -n 0 -ub 512 -r 6 -o csv > /dev/null 2> $HOME/sdot-prof-pp.err
blocks $HOME/sdot-prof-pp.err
echo "== decode profile B (tg, depth 0): last two cumulative blocks"
GGML_SDOT_Q4=1 GGML_OP_PROF=64 $B/bin/llama-bench -m $M $PIN -fa 1 -lzm auto --repack 1 -p 0 -n 64 -r 4 -o csv 2>$HOME/sdot-prof-tg.err | sed 's/"//g' | awk -F, 'NR>1{print "B tg64 tok/s",$(NF-1),"+-",$NF}'
blocks $HOME/sdot-prof-tg.err
echo "== done"

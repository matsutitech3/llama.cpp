#!/bin/bash
#SBATCH -p fx700 -N 1 --ntasks=1 --cpus-per-task=48 --exclusive -t 00:40:00 -o /home/users/satoshi.matsuoka/sdot-quick-%j.log
# Fast loop: rebuild, correctness test, SDOT-only pp512/tg64 and prefill profile (no stock arm).
set -u
SRC=${SRC:-$HOME/llama-sdot}; cd $SRC
export CC=clang CXX=clang++
B=$SRC/build-sdot; M=$HOME/models/Qwen4-35B-A3B-Q4_0.gguf
cmake --build $B -j 48 --target llama-bench ggml > $HOME/sdot-build3.log 2>&1 || { echo BUILD FAILED; grep -E "error" $HOME/sdot-build3.log | head; exit 1; }
clang++ -O2 -mcpu=a64fx -pthread -std=c++17 -Iggml/include a64fx/tools/test-sdot.cpp $B/ggml/src/libggml.a $B/ggml/src/libggml-cpu.a $B/ggml/src/libggml-base.a -fopenmp -ldl -lm -o $B/test-sdot 2>&1 | tail -3
clang++ -O2 -mcpu=a64fx -pthread -std=c++17 -Iggml/include a64fx/tools/test-fa.cpp $B/ggml/src/libggml.a $B/ggml/src/libggml-cpu.a $B/ggml/src/libggml-base.a -fopenmp -ldl -lm -o $B/test-fa 2>&1 | tail -3
echo "== correctness"; GGML_SDOT_Q4=1 $B/test-sdot | grep -E "FAIL|ALL OK|FAILED"; $B/test-fa | grep -E "FAIL|ALL OK|FAILED"
export OMP_NUM_THREADS=48 OMP_PROC_BIND=close OMP_PLACES=cores OMP_WAIT_POLICY=active
PIN="-t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa 1 -lzm auto --repack 1"
dd if=$M iflag=nocache count=0 2>/dev/null
GGML_SDOT_Q4=1 $B/bin/llama-bench -m $M $PIN -p 512 -n 0 -ub 512 -r 3 -o csv 2>/dev/null | sed 's/"//g' | awk -F, 'NR>1{print "B pp512 tok/s",$(NF-1),"+-",$NF}'
GGML_SDOT_Q4=1 $B/bin/llama-bench -m $M $PIN -p 0 -n 64 -r 3 -o csv 2>/dev/null | sed 's/"//g' | awk -F, 'NR>1{print "B tg64 tok/s",$(NF-1),"+-",$NF}'
GGML_SDOT_FA=0 GGML_SDOT_Q4=1 $B/bin/llama-bench -m $M $PIN -p 512 -n 0 -ub 512 -r 3 -o csv 2>/dev/null | sed 's/"//g' | awk -F, 'NR>1{print "B pp512 FA=0 tok/s",$(NF-1),"+-",$NF}'
GGML_HBAR=1 GGML_SDOT_Q4=1 $B/bin/llama-bench -m $M $PIN -p 512 -n 0 -ub 512 -r 3 -o csv 2>/dev/null | sed 's/"//g' | awk -F, 'NR>1{print "B pp512 HBAR tok/s",$(NF-1),"+-",$NF}'
GGML_HBAR=1 GGML_SDOT_Q4=1 $B/bin/llama-bench -m $M $PIN -p 0 -n 64 -r 3 -o csv 2>/dev/null | sed 's/"//g' | awk -F, 'NR>1{print "B tg64 HBAR tok/s",$(NF-1),"+-",$NF}'
echo "== prefill profile: last two cumulative blocks (difference = 2 graphs)"
GGML_SDOT_Q4=1 GGML_OP_PROF=2 $B/bin/llama-bench -m $M $PIN -p 512 -n 0 -ub 512 -r 6 -o csv > /dev/null 2> $HOME/sdot-prof-q.err
awk '/=== GGML_OP_PROF/{n++} {b[n]=b[n]"\n"$0} END{for(i=n-1;i<=n;i++) if(i>0){c=split(b[i],L,"\n"); for(j=1;j<=26&&j<=c;j++) if(L[j]!="") print L[j]}}' $HOME/sdot-prof-q.err
GGML_SDOT_NOPRIV=1 GGML_SDOT_Q4=1 $B/bin/llama-bench -m $M $PIN -p 0 -n 64 -r 3 -o csv 2>/dev/null | sed 's/"//g' | awk -F, 'NR>1{print "B tg64 NOPRIV tok/s",$(NF-1),"+-",$NF}'
GGML_SDOT_Q6=0 GGML_SDOT_Q4=1 $B/bin/llama-bench -m $M $PIN -p 0 -n 64 -r 3 -o csv 2>/dev/null | sed 's/"//g' | awk -F, 'NR>1{print "B tg64 Q6=0 tok/s",$(NF-1),"+-",$NF}'
GGML_SDOT_Q6=1 GGML_SDOT_Q4=1 $B/bin/llama-bench -m $M $PIN -p 0 -n 64 -r 3 -o csv 2>/dev/null | sed 's/"//g' | awk -F, 'NR>1{print "B tg64 Q6=1 (rerun) tok/s",$(NF-1),"+-",$NF}'
echo "== decode profile: last two cumulative blocks (difference = 64 graphs)"
GGML_SDOT_Q4=1 GGML_OP_PROF=64 $B/bin/llama-bench -m $M $PIN -p 0 -n 192 -r 1 -o csv > /dev/null 2> $HOME/sdot-prof-d.err
awk '/=== GGML_OP_PROF/{n++} {b[n]=b[n]"\n"$0} END{for(i=n-1;i<=n;i++) if(i>0){c=split(b[i],L,"\n"); for(j=1;j<=30&&j<=c;j++) if(L[j]!="") print L[j]}}' $HOME/sdot-prof-d.err
echo "== done"

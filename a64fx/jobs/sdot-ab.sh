#!/bin/bash
#SBATCH -p fx700 -N 1 --ntasks=1 --cpus-per-task=48 --exclusive -t 01:30:00
set -u
SRC=${SRC:-$HOME/llama-sdot}; cd $SRC
export CC=clang CXX=clang++
B=$SRC/build-sdot; M=${MODEL:-$HOME/models/Qwen4-35B-A3B-Q4_G64.gguf}; [ -s "$M" ] || M=$HOME/models/Qwen4-35B-A3B-Q4_0.gguf; Q40=$HOME/models/Qwen4-35B-A3B-Q4_0.gguf
OMP=ON; cmake -S . -B $B -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8.2-a+fp16+sve -DGGML_OPENMP=ON -DBUILD_SHARED_LIBS=OFF -DGGML_CPU_SDOT_SVE512=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF > $HOME/sdot-cfg.log 2>&1 || { OMP=OFF; cmake -S . -B $B -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8.2-a+fp16+sve -DGGML_OPENMP=OFF -DBUILD_SHARED_LIBS=OFF -DGGML_CPU_SDOT_SVE512=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF > $HOME/sdot-cfg.log 2>&1; }
echo "openmp=$OMP"
cmake --build $B -j 48 --target llama-bench llama-completion ggml > $HOME/sdot-build.log 2>&1 || { echo BUILD FAILED; grep -E "error" $HOME/sdot-build.log | head -20; exit 1; }
clang++ -O2 -mcpu=a64fx -pthread -std=c++17 -Iggml/include a64fx/tools/test-sdot.cpp $B/ggml/src/libggml.a $B/ggml/src/libggml-cpu.a $B/ggml/src/libggml-base.a -fopenmp -ldl -lm -o $B/test-sdot 2>&1 | tail -3
echo "== correctness (real SVE-512)"; GGML_SDOT_Q4=1 $B/test-sdot | tail -20
export OMP_NUM_THREADS=48 OMP_PROC_BIND=close OMP_PLACES=cores OMP_WAIT_POLICY=active
PIN="-t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa 1 -lzm auto"
drop() { dd if=$M iflag=nocache count=0 2>/dev/null; }
echo "== A: stock (repack 0)  pp512 / tg64 d0 / tg64 d8192"
drop; $B/bin/llama-bench -m $M $PIN --repack 0 -p 512 -n 0 -ub 512 -r 3 -o csv 2>/dev/null | sed 's/"//g' | awk -F, 'NR>1{print "A pp512 tok/s",$(NF-1),"+-",$NF}'
$B/bin/llama-bench -m $M $PIN --repack 0 -p 0 -n 64 -r 3 -o csv 2>/dev/null | sed 's/"//g' | awk -F, 'NR>1{print "A tg64 tok/s",$(NF-1),"+-",$NF}'
echo "== B: GGML_SDOT_Q4=1 (repack 1 so extra buffers are on)"
drop; GGML_SDOT_Q4=1 $B/bin/llama-bench -m $M $PIN --repack 1 -p 512 -n 0 -ub 512 -r 3 -o csv 2>$HOME/sdot-B.err | sed 's/"//g' | awk -F, 'NR>1{print "B pp512 tok/s",$(NF-1),"+-",$NF}'
GGML_SDOT_Q4=1 $B/bin/llama-bench -m $M $PIN --repack 1 -p 0 -n 64 -r 3 -o csv 2>>$HOME/sdot-B.err | sed 's/"//g' | awk -F, 'NR>1{print "B tg64 tok/s",$(NF-1),"+-",$NF}'
grep -m3 -i "CPU_SDOT\|sdot" $HOME/sdot-B.err
echo "== output check (greedy 48 tokens, same binary)"
P="The three largest cities in Japan by population are"
drop; $B/bin/llama-completion -m $M -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 -nr -lzm auto -p "$P" -n 48 --temp 0 -no-cnv 2>/dev/null | tail -c 400 > $HOME/out-A.txt
GGML_SDOT_Q4=1 $B/bin/llama-completion -m $M -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --repack -lzm auto -p "$P" -n 48 --temp 0 -no-cnv 2>/dev/null | tail -c 400 > $HOME/out-B.txt
echo "--- A"; cat $HOME/out-A.txt; echo; echo "--- B"; cat $HOME/out-B.txt; echo
echo "== profile B prefill (last two blocks)"
GGML_SDOT_Q4=1 GGML_OP_PROF=2 $B/bin/llama-bench -m $M $PIN --repack 1 -p 512 -n 0 -ub 512 -r 5 -o csv > /dev/null 2> $HOME/sdot-prof.err
awk '/=== GGML_OP_PROF/{n++} {b[n]=b[n]"\n"$0} END{for(i=n-1;i<=n;i++) if(i>0) print b[i]}' $HOME/sdot-prof.err | grep -vE '^\s*$' | head -28
echo "== done"

#!/bin/bash
#SBATCH -p ai-l40s -N 1 --ntasks=1 --cpus-per-task=16 --gres=gpu:1 -t 01:00:00 -J pipe-verify
# Parts on an L40S node (GPU-PREFILL-PLAN.md; asked for by the user 12-29 08:35): prompts on GPUs, answers on A64FX. The log goes the way of the other parts.
#   gpA : what the node has (driver, compilers, networks), a CUDA build of this branch in build-cuda, Qwen4 IQ4_NL: prompt and answer speed by length        ~40 min the first time
#   gpS : hand-over: Qwen4 prompts read here, answers on one A64FX node (part pgA of sdot-verify.sh in the same entry; they meet in ~/gpl-rdv/$RDV): networks, tokens, times, chat API   ~25 min
set -u
SRC=${SRC:-$HOME/llama-pipe}; cd "$SRC" || exit 1
exec > "$HOME/sdot-verify-$SLURM_JOB_ID.log" 2>&1   # where the loop looks for a part's log
echo "== node $(hostname) part $PART commit $(git log --oneline -1 | cut -c1-100)"
for f in /etc/profile.d/modules.sh /etc/profile.d/lmod.sh /usr/share/modules/init/bash /usr/share/Modules/init/bash; do [ -f $f ] && . $f && break; done
type module > /dev/null 2>&1 && { module load system/ai-l40s 2>&1 | tail -n 1; C=$(module -t avail 2>&1 | grep -iE "^cuda|/cuda|cuda/" | sort -V | tail -n 1); C=${C%(default)}; [ -n "$C" ] && module load "$C" 2>&1 | tail -n 1; }
for d in /usr/local/cuda /opt/cuda; do command -v nvcc > /dev/null || { [ -x $d/bin/nvcc ] && export PATH=$d/bin:$PATH; }; done
B=$SRC/build-cuda
build() {
  command -v nvcc > /dev/null || { echo "no nvcc: nothing built"; return 1; }
  [ -f $B/CMakeCache.txt ] || cmake -S . -B $B -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DBUILD_SHARED_LIBS=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF > $B.log 2>&1 || { echo "configure failed"; tail -n 15 $B.log; return 1; }
  cmake --build $B -j ${SLURM_CPUS_PER_TASK:-16} --target llama-bench llama-server llama-perplexity llama-completion >> $B.log 2>&1 || { echo "build failed"; grep -E "error|Error" $B.log | tail -n 12; return 1; }
}
bn() {   # label, model, bench arguments
  local lab=$1 x=$2; shift 2; timeout -s KILL 900 $B/bin/llama-bench -m $x -ngl 99 -fa 1 "$@" -o jsonl 2> /tmp/gpv-$$.e | python3 -c "
import sys, json
for l in sys.stdin:
    if l.startswith('{'):
        j = json.loads(l); print('   $lab: prompt %d, generated %d, depth %d, ub %d: %.1f tok/s (+- %.1f)' % (j['n_prompt'], j['n_gen'], j['n_depth'], j['n_ubatch'], j['avg_ts'], j['stddev_ts']), flush=True)" | grep . || { echo "   $lab: failed"; tail -n 5 /tmp/gpv-$$.e | cut -c1-220; }; }
Q=$HOME/models/Qwen4-35B-A3B-IQ4_NL.gguf
case $PART in
gpA)
  echo "== the node"; nvidia-smi --query-gpu=name,memory.total,driver_version,pcie.link.gen.max,pcie.link.width.max,power.limit --format=csv; nvidia-smi topo -m 2>/dev/null | head -n 14 | cut -c1-150; lscpu | grep -E "Model name|^CPU\(s\)|NUMA node\(s\)"; free -g | sed -n 2p; df -h /tmp /scr 2>/dev/null
  ip -br link | awk '{print $1, $2}'; for d in /sys/class/infiniband/*/ports/1/rate; do echo "$d $(cat $d)"; done; for i in /sys/class/net/*/speed; do echo "$i $(cat $i 2>/dev/null)"; done; ip -4 -br addr | awk '{print $1}' | tr '\n' ' '; echo
  echo "== tools"; type module > /dev/null 2>&1 && module -t avail 2>&1 | grep -iE "cuda|gcc|cmake|nvhpc" | head -n 20; command -v nvcc cmake gcc g++; nvcc --version 2>/dev/null | tail -n 2; gcc --version | head -n 1; cmake --version | head -n 1
  echo "== build"; t0=$SECONDS; build || exit 1; echo "   $((SECONDS - t0)) s"
  echo "== Qwen4 on one L40S"; bn warm $Q -p 512 -n 8 -r 1; for ub in 1024 2048 4096; do bn IQ4_NL $Q -p 2048,8192 -n 0 -r 2 -b $ub -ub $ub; done; bn IQ4_NL $Q -p 512 -n 64 -r 3 -b 2048 -ub 2048; for p in 32768 131072; do bn IQ4_NL $Q -p $p -n 0 -r 1 -b 2048 -ub 2048; done
  nvidia-smi --query-gpu=memory.used,power.draw --format=csv ;;
gpS)
  build || exit 1; T=a64fx/tools; R=$HOME/gpl-rdv/${RDV:-x}; umask 077; mkdir -p $R; L=/dev/shm/$USER-pd-$$; [ -w /dev/shm ] || L=/tmp/$USER-pd-$$; mkdir -p $L
  V=; [ -e /usr/include/infiniband/verbs.h ] && V="-DPIPE_RDMA"; g++ -O2 -std=c++17 $V -Iinclude -Iggml/include $T/state-send.cpp $B/ggml/src/libggml-base.a -fopenmp -lpthread -ldl -lm ${V:+-libverbs} -o $B/state-send 2>&1 | grep -E "error|cannot find" | head -n 5; echo "   state-send: $([ -x $B/state-send ] && echo built || echo missing), verbs headers: ${V:-none}"
  head -c 16 /dev/urandom | od -An -tx1 | tr -d ' \n' > $R/key; hostname -I | tr ' ' '\n' | grep -F . | paste -sd, > $R/gpu.ips; export PD_KEY=$(cat $R/key) CHAT_KW='{ "enable_thinking": false }'; touch $R/gpu
  env LLAMA_API_KEY=$PD_KEY $B/bin/llama-server -m $Q -ngl 99 -fa on -c 98304 -b 2048 -ub 2048 -np 2 --kv-unified --cache-ram 0 --jinja --slot-save-path $L/ --host 127.0.0.1 --port 18091 > $L/p.log 2>&1 & PA=$!
  UP=http://127.0.0.1:18091; for i in $(seq 600); do [ "$(curl --noproxy '*' -s -m 5 -o /dev/null -w '%{http_code}' $UP/health)" = 200 ] && break; kill -0 $PA 2>/dev/null || break; sleep 1; done; [ "$i" -ge 600 ] || kill -0 $PA 2>/dev/null || { echo "== no server here"; tail -n 8 $L/p.log | cut -c1-200; }
  echo "   GPU memory with the server up: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | head -n 1)"
  for i in $(seq 2400); do [ -e $R/d ] && break; sleep 1; done; [ -e $R/d ] || { echo "== the answering node did not come"; touch $R/stop; kill $PA; rm -rf $L; exit 1; }
  echo "== networks (1 GB file; the way to each address of the answering node over TCP, then each InfiniBand port of this node)"; head -c 1073741824 /dev/zero > $L/z.bin; HD=; best=0; n=0
  for a in $(tr ',' ' ' < $R/d.ips); do n=$((n + 1)); timeout 5 bash -c "exec 3<> /dev/tcp/$a/18096" 2>/dev/null || { echo "   address $n: no TCP connection"; continue; }
    t0=$(date +%s.%N); if PIPE_LINK=tcp timeout 60 $B/state-send send $a 18096 $L/z.bin; then g=$(echo "$t0 $(date +%s.%N)" | awk '{printf "%.2f", 1.073741824 / ($2 - $1)}'); echo "   address $n: $g GB/s over TCP"; else g=0.01; echo "   address $n: connects, but 1 GB takes more than 60 s"; fi; awk "BEGIN{exit !($g > $best)}" && { best=$g; HD=$a; }; done
  [ -n "$HD" ] || { echo "== the answering node cannot be reached from here"; touch $R/stop; kill $PA; rm -rf $L; exit 1; }
  export PD_SEND=$B/state-send PIPE_LINK=tcp; PT=18096; bv=0
  [ -n "$V" ] && for d in /sys/class/infiniband/*; do k=${d##*/}; grep -q ACTIVE $d/ports/1/state || { echo "   $k: not active"; continue; }; t0=$(date +%s.%N)
    if GGML_RDMA_DEV=$k PIPE_LINK=verbs timeout -s KILL 20 $B/state-send send $HD 18095 $L/z.bin > $L/v.log 2>&1; then g=$(echo "$t0 $(date +%s.%N)" | awk '{printf "%.2f", 1.073741824 / ($2 - $1)}'); echo "   $k ($(cat $d/ports/1/link_layer), $(cut -d' ' -f1 $d/ports/1/rate) Gb/s): $g GB/s over verbs"
      awk "BEGIN{exit !($g > $bv && $g > $best)}" && { bv=$g; export GGML_RDMA_DEV=$k PIPE_LINK=verbs; PT=18095; }; else echo "   $k ($(cat $d/ports/1/link_layer)): $(tail -n 1 $L/v.log | cut -c1-120), no way over verbs"; fi; done; rm -f $L/z.bin
  UD=http://$HD:18091; echo "== hand-over over $PIPE_LINK"; timeout -s KILL 1500 python3 $T/pd-test.py run $UP $UD $HD $PT $L x 2048,8192,32768,65536 128 2>&1 | tail -n 5 | cut -c1-420
  python3 $T/pd-router.py 18092 $UP $UD $HD $PT $L 2> $L/router.log & RR=$!; sleep 4; for w in 3000 12000; do timeout -s KILL 700 python3 $T/pd-chat-test.py "L40S" http://127.0.0.1:18092 $w 128 2>&1 | cut -c1-200; done; timeout -s KILL 900 python3 $T/pd-chat-test.py "one node" $UD 12000 128 2>&1 | cut -c1-200
  sed 's/^/   /' $L/router.log | cut -c1-200 | tail -n 14; kill $RR; touch $R/stop; grep -hiE "error|failed" $L/p.log | tail -n 5 | cut -c1-200; kill $PA; wait $PA 2>/dev/null; rm -rf $L ;;
esac
rm -f /tmp/gpv-$$.e; echo "== done"

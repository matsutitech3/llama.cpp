#!/bin/bash
#SBATCH -p ai-l40s -N 1 --ntasks=1 --cpus-per-task=16 --gres=gpu:1 -t 01:00:00 -J pipe-verify
# Parts on an L40S node (GPU-PREFILL-PLAN.md; asked for by the user 12-29 08:35): prompts on GPUs, answers on A64FX. The log goes the way of the other parts.
#   gpA : what the node has (driver, compilers, networks), a CUDA build of this branch in build-cuda, Qwen4 IQ4_NL: prompt and answer speed by length        ~40 min the first time
#   gpS : hand-over: Qwen4 prompts read here, answers on one A64FX node (part pgS of sdot-verify.sh in the same entry; they meet in ~/gpl-rdv/$RDV): networks, tokens, times, chat API   ~25 min
#   gpQ : quality of handed-over states (pd-quality.py), with pgQ@1; gpP / pgP@1: the A64FX with the card's weights (IQ4_NL)                                                                                       ~20 min
#   gpT / gpU / gpV / gpW : the deployment load test with one L40S in front of single answering nodes, with pgT@4 (very mixed), pgU@4 (one full window, uniform), pgV@8 (very mixed), pgW@8 (uniform), pgR@8 (very mixed, 2 answers per node: 30 - 50 tok/s per user)   ~60 - 90 min
#   gpB@2 / gpC@8 : prompt speed of Mistral 5 Nano (MXFP4) on two cards and of DeepSeek V4.1 Flash (MXFP4 experts) on eight                              ~25 / ~60 min
#   gpN@2 : hand-over of Mistral from two cards to a pipeline of four A64FX nodes (pgN@4), one state file per stage (LLAMA_STATE_CUTS), without and with the MTP head     ~40 min
#   gpK : why Qwen4 on the L40S is less accurate than on the A64FX (p092 gpQ: nll 0.92 for handed-over states, 1.43 for its own answers, against 0.81): KL against this node's CPU, one graph switch
#         off at a time; the backend's own op tests; the first tensors that differ                                                                               ~40 min
#   gpF@2 / gpG@8 : the cards of Mistral / DeepSeek one after another (batch = ubatch, gpB / gpC) against several ubatches on their way at once (-b a multiple of -ub: llama.cpp's own pipeline)   ~20 / ~40 min
set -u
SRC=${SRC:-$HOME/llama-pipe}; cd "$SRC" || exit 1
exec > "$HOME/sdot-verify-$SLURM_JOB_ID.log" 2>&1   # where the loop looks for a part's log
echo "== node $(hostname) part $PART commit $(git log --oneline -1 | cut -c1-100)"
for f in /etc/profile.d/modules.sh /etc/profile.d/lmod.sh /usr/share/modules/init/bash /usr/share/Modules/init/bash; do [ -f $f ] && . $f && break; done
type module > /dev/null 2>&1 && { module load system/ai-l40s 2>&1 | tail -n 1; C=$(module -t avail 2>&1 | grep -iE "^cuda|/cuda|cuda/" | sort -V | tail -n 1); C=${C%(default)}; [ -n "$C" ] && module load "$C" 2>&1 | tail -n 1; }
for d in /usr/local/cuda /opt/cuda; do command -v nvcc > /dev/null || { [ -x $d/bin/nvcc ] && export PATH=$d/bin:$PATH; }; done
B=$SRC/build-cuda; P1=$((20000 + SLURM_JOB_ID % 5000 * 2)); P2=$((P1 + 1))   # several parts can run on one node, a card each
build() { ( flock 9; build1 ) 9> $SRC/build-cuda.lock; }   # several parts at once share one build
build1() {
  command -v nvcc > /dev/null || { echo "no nvcc: nothing built"; return 1; }
  [ -f $B/CMakeCache.txt ] || cmake -S . -B $B -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DBUILD_SHARED_LIBS=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF > $B.log 2>&1 || { echo "configure failed"; tail -n 15 $B.log; return 1; }
  cmake --build $B -j ${SLURM_CPUS_PER_TASK:-16} --target llama-bench llama-server llama-perplexity llama-completion >> $B.log 2>&1 || { echo "build failed"; grep -E "error|Error" $B.log | tail -n 12; return 1; }
  V=; [ -e /usr/include/infiniband/verbs.h ] && V="-DPIPE_RDMA"; g++ -O2 -std=c++17 $V -Iinclude -Iggml/include a64fx/tools/state-send.cpp $B/ggml/src/libggml-base.a -fopenmp -lpthread -ldl -lm ${V:+-libverbs} -o $B/state-send 2>&1 | grep -E "error|cannot find" | head -n 5; echo "   state-send: $([ -x $B/state-send ] && echo built || echo missing), verbs headers: ${V:-none}"
}
bn() {   # label, model, bench arguments
  local lab=$1 x=$2; shift 2; timeout -s KILL ${BT:-900} $B/bin/llama-bench -m $x -ngl 99 -fa 1 "$@" -o jsonl 2> /tmp/gpv-$$.e | python3 -c "
import sys, json
for l in sys.stdin:
    if l.startswith('{'):
        j = json.loads(l); print('   $lab: prompt %d, generated %d, depth %d, ub %d: %.1f tok/s (+- %.1f)' % (j['n_prompt'], j['n_gen'], j['n_depth'], j['n_ubatch'], j['avg_ts'], j['stddev_ts']), flush=True)" | grep . || { echo "   $lab: failed"; tail -n 5 /tmp/gpv-$$.e | cut -c1-220; }; }
QNL=$HOME/models/Qwen4-35B-A3B-IQ4_NL.gguf; QG=$HOME/models/Qwen4-35B-A3B-Q4_G64.gguf; Q41=$HOME/models/Qwen4-35B-A3B-Q4_G64-in-Q4_1.gguf   # the A64FX's own weights in a type CUDA has (g64-to-q41.cpp, lossless)
Q=$QNL; [ -s $Q41 ] && [ $PART != gpP ] && Q=$Q41; case $PART in gp[PQRSTUVW]) echo "   weights on the card: $(basename $Q)" ;; esac
case $PART in
gpA)
  echo "== the node"; nvidia-smi --query-gpu=name,memory.total,driver_version,pcie.link.gen.max,pcie.link.width.max,power.limit --format=csv; nvidia-smi topo -m 2>/dev/null | head -n 14 | cut -c1-150; lscpu | grep -E "Model name|^CPU\(s\)|NUMA node\(s\)"; free -g | sed -n 2p; df -h /tmp /scr 2>/dev/null
  ip -br link | awk '{print $1, $2}'; for d in /sys/class/infiniband/*/ports/1/rate; do echo "$d $(cat $d)"; done; for i in /sys/class/net/*/speed; do echo "$i $(cat $i 2>/dev/null)"; done; ip -4 -br addr | awk '{print $1}' | tr '\n' ' '; echo
  echo "== tools"; type module > /dev/null 2>&1 && module -t avail 2>&1 | grep -iE "cuda|gcc|cmake|nvhpc" | head -n 20; command -v nvcc cmake gcc g++; nvcc --version 2>/dev/null | tail -n 2; gcc --version | head -n 1; cmake --version | head -n 1
  echo "== build"; t0=$SECONDS; build || exit 1; echo "   $((SECONDS - t0)) s"
  echo "== Qwen4 on one L40S"; bn warm $Q -p 512 -n 8 -r 1; for ub in 1024 2048 4096; do bn IQ4_NL $Q -p 2048,8192 -n 0 -r 2 -b $ub -ub $ub; done; bn IQ4_NL $Q -p 512 -n 64 -r 3 -b 2048 -ub 2048; for p in 32768 131072; do bn IQ4_NL $Q -p $p -n 0 -r 1 -b 2048 -ub 2048; done
  nvidia-smi --query-gpu=memory.used,power.draw --format=csv ;;
gpX)   # Qwen4: the A64FX's weights on the card. Converts the file once (23 GB, every value compared), then speed and perplexity against IQ4_NL                                              ~35 min
  build || exit 1; if [ ! -s $Q41 ]; then F=$(df -Pk $HOME/models | awk 'NR==2{print $4}'); [ "$F" -gt 60000000 ] || { echo "no room"; exit 1; }
    G="$B/ggml/src/libggml.a $B/ggml/src/libggml-cpu.a $(find $B -name libggml-cuda.a) $B/ggml/src/libggml-base.a"; mkdir -p $B/x86c; g++ -O2 -std=c++17 -Iggml/include a64fx/tools/g64-to-q41.cpp $B/ggml/src/libggml-base.a -fopenmp -lpthread -ldl -lm $([ -e /usr/include/infiniband/verbs.h ] && echo -libverbs) -o $B/g64-to-q41 2>&1 | grep -E "error|undefined" | head -n 5
    t0=$SECONDS; $B/g64-to-q41 $QG $Q41 || exit 1; echo "   converted in $((SECONDS - t0)) s"; fi; ls -la $QG $QNL $Q41 | awk '{print "   " $5, $9}' | sed "s|$HOME/||"
  D=/tmp/$USER-gpx-$$; mkdir -p $D; cat docs/*.md docs/*/*.md README.md 2>/dev/null | head -c 400000 > $D/t.txt; head -c 60000 $D/t.txt > $D/s.txt
  for m in $QNL $Q41; do n=$(basename $m .gguf); echo "== $n"; bn $n $m -p 512 -n 32 -r 1; bn $n $m -p 2048,8192,32768 -n 0 -r 2 -b 2048 -ub 2048; bn $n $m -p 131072 -n 0 -r 1 -b 2048 -ub 2048
    for a in "s.txt -c 512 --chunks 2" "t.txt -c 512 --chunks 40" "t.txt -c 4096 --chunks 8"; do echo "   $n, $a: $(timeout -s KILL 900 $B/bin/llama-perplexity -m $m -f $D/$a -ngl 99 -fa on -b 2048 -ub 512 2>&1 | grep -aoE "PPL = .*" | head -n 1)"; done; done; rm -rf $D ;;
gpM)   # Muse Glimmer 1.5 30B (dense): the A64FX's G64 weights as Q4_1 on one card: speed by length and batch, perplexity                                               ~25 min
  build || exit 1; G=$HOME/models/muse-glimmer15/Muse-Glimmer-1.5-30B-INT4-Q4_G64.gguf; O=${G%.gguf}-in-Q4_1.gguf
  if [ ! -s $O ]; then [ -x $B/g64-to-q41 ] || g++ -O2 -std=c++17 -Iggml/include a64fx/tools/g64-to-q41.cpp $B/ggml/src/libggml-base.a -fopenmp -lpthread -ldl -lm $([ -e /usr/include/infiniband/verbs.h ] && echo -libverbs) -o $B/g64-to-q41 2>&1 | grep -E "error|undefined" | head -n 5; t0=$SECONDS; $B/g64-to-q41 $G $O | sed "s|$HOME/||" || exit 1; echo "   converted in $((SECONDS - t0)) s"; fi
  bn Muse $O -p 512 -n 32 -r 1; for u in 1024 2048 4096; do bn Muse $O -p 8192 -n 0 -r 2 -b $u -ub $u; done; bn Muse $O -p 2048,32768 -n 0 -r 1 -b 2048 -ub 2048; bn Muse $O -p 131072 -n 0 -r 1 -b 2048 -ub 2048
  D=/tmp/$USER-gpm-$$; mkdir -p $D; cat docs/*.md docs/*/*.md README.md 2>/dev/null | head -c 60000 > $D/s.txt; echo "   perplexity, 2 x 512 (A64FX: 7.09 - 7.11): $(timeout -s KILL 900 $B/bin/llama-perplexity -m $O -f $D/s.txt -ngl 99 -fa on -c 512 -b 2048 -ub 512 --chunks 2 2>&1 | grep -aoE "PPL = .*" | head -n 1)"; rm -rf $D ;;
gpS)
  build || exit 1; T=a64fx/tools; R=$HOME/gpl-rdv/${RDV:-x}; umask 077; mkdir -p $R; L=/tmp/$USER-pd-$$; mkdir -p $L
  head -c 16 /dev/urandom | od -An -tx1 | tr -d ' \n' > $R/key; hostname -I | tr ' ' '\n' | grep -F . | paste -sd, > $R/gpu.ips; export PD_KEY=$(cat $R/key) CHAT_KW='{ "enable_thinking": false }'; touch $R/gpu
  env LLAMA_API_KEY=$PD_KEY $B/bin/llama-server -m $Q -ngl 99 -fa on -c 98304 -b 2048 -ub 2048 -np 2 --kv-unified --cache-ram 0 --jinja --slot-save-path $L/ --host 127.0.0.1 --port $P1 > $L/p.log 2>&1 & PA=$!
  UP=http://127.0.0.1:$P1; for i in $(seq 600); do [ "$(curl --noproxy '*' -s -m 5 -o /dev/null -w '%{http_code}' $UP/health)" = 200 ] && break; kill -0 $PA 2>/dev/null || break; sleep 1; done; [ "$i" -ge 600 ] || kill -0 $PA 2>/dev/null || { echo "== no server here"; tail -n 8 $L/p.log | cut -c1-200; }
  echo "   GPU memory with the server up: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | head -n 1)"
  for i in $(seq 2400); do [ -e $R/d ] && break; sleep 1; done; [ -e $R/d ] || { echo "== the answering node did not come"; touch $R/stop; kill $PA; rm -rf $L; exit 1; }
  echo "== networks (1 GB file; the way to each address of the answering node over TCP, then each InfiniBand port of this node)"; head -c 1073741824 /dev/zero > $L/z.bin; HD=; best=0; n=0
  for a in $(tr ',' ' ' < $R/d.ips); do n=$((n + 1)); timeout 5 bash -c "exec 3<> /dev/tcp/$a/18096" 2>/dev/null || { echo "   address $n: no TCP connection"; continue; }
    t0=$(date +%s.%N); if PIPE_LINK=tcp timeout 60 $B/state-send send $a 18096 $L/z.bin; then g=$(echo "$t0 $(date +%s.%N)" | awk '{printf "%.2f", 1.073741824 / ($2 - $1)}'); echo "   address $n: $g GB/s over TCP"; else g=0.01; echo "   address $n: connects, but 1 GB takes more than 60 s"; fi; awk "BEGIN{exit !($g > $best)}" && { best=$g; HD=$a; }; done
  [ -n "$HD" ] || { echo "== the answering node cannot be reached from here"; touch $R/stop; kill $PA; rm -rf $L; exit 1; }
  export PD_SEND=$B/state-send PIPE_LINK=tcp; PT=18096; bv=0
  for d in /sys/class/infiniband/*; do k=${d##*/}; grep -q ACTIVE $d/ports/1/state || { echo "   $k: not active"; continue; }; t0=$(date +%s.%N)
    if GGML_RDMA_DEV=$k PIPE_LINK=verbs timeout -s KILL 20 $B/state-send send $HD 18095 $L/z.bin > $L/v.log 2>&1; then g=$(echo "$t0 $(date +%s.%N)" | awk '{printf "%.2f", 1.073741824 / ($2 - $1)}'); echo "   $k ($(cat $d/ports/1/link_layer), $(cut -d' ' -f1 $d/ports/1/rate) Gb/s): $g GB/s over verbs"
      awk "BEGIN{exit !($g > $bv && $g > $best)}" && { bv=$g; export GGML_RDMA_DEV=$k PIPE_LINK=verbs; PT=18095; }; else echo "   $k ($(cat $d/ports/1/link_layer)): $(tail -n 1 $L/v.log | cut -c1-120), no way over verbs"; fi; done; rm -f $L/z.bin
  UD=http://$HD:18091; echo "== hand-over over $PIPE_LINK"; timeout -s KILL 1500 python3 $T/pd-test.py run $UP $UD $HD $PT $L x 2048,8192,32768,65536 128 2>&1 | tail -n 5 | cut -c1-420
  python3 $T/pd-router.py $P2 $UP $UD $HD $PT $L 2> $L/router.log & RR=$!; sleep 4; for w in 3000 12000; do timeout -s KILL 700 python3 $T/pd-chat-test.py "L40S" http://127.0.0.1:$P2 $w 128 2>&1 | cut -c1-200; done; timeout -s KILL 900 python3 $T/pd-chat-test.py "one node" $UD 12000 128 2>&1 | cut -c1-200
  sed 's/^/   /' $L/router.log | cut -c1-200 | tail -n 14; kill $RR; touch $R/stop; grep -hiE "error|failed" $L/p.log | tail -n 5 | cut -c1-200; kill $PA; wait $PA 2>/dev/null; rm -rf $L ;;
gp[PQRTUVW])   # files in /tmp: /dev/shm is emptied when another job of the account ends on the node (p090)
  T=a64fx/tools; R=$HOME/gpl-rdv/${RDV:-x}; umask 077; mkdir -p $R; build || { touch $R/gpu $R/stop; exit 1; }; L=/tmp/$USER-pd-$$; C=/tmp/$USER-pdc-$$; mkdir -p $L $C; [ -x $B/state-send ] || { echo "no state-send"; touch $R/gpu $R/stop; exit 1; }
  head -c 16 /dev/urandom | od -An -tx1 | tr -d ' \n' > $R/key; hostname -I | tr ' ' '\n' | grep -F . | paste -sd, > $R/gpu.ips; export PD_KEY=$(cat $R/key) CHAT_KW='{ "enable_thinking": false }' PD_SEND=$B/state-send PIPE_LINK=verbs; touch $R/gpu
  for d in /sys/class/infiniband/*; do grep -q ACTIVE $d/ports/1/state && grep -q InfiniBand $d/ports/1/link_layer && { export GGML_RDMA_DEV=${d##*/}; break; }; done
  NPP=4; CP=524288; [ $PART = gpR ] && { NPP=8; CP=655360; }; SC=1; case $PART in gp[PQ]) true ;; *) false ;; esac && { NPP=1; CP=40960; SC=0; }
  env LLAMA_CACHE_DISK=$C LLAMA_CACHE_DISK_MIB=400000 LLAMA_SLOT_CACHE=$SC LLAMA_API_KEY=$PD_KEY $B/bin/llama-server -m $Q -ngl 99 -fa on -c $CP -b 2048 -ub 2048 -np $NPP --kv-unified --cache-ram 1 --ctx-checkpoints 4 --jinja --slot-save-path $L/ --host 127.0.0.1 --port $P1 > $L/p.log 2>&1 & PA=$!
  UP=http://127.0.0.1:$P1; for i in $(seq 600); do [ "$(curl --noproxy '*' -s -m 5 -o /dev/null -w '%{http_code}' $UP/health)" = 200 ] && break; kill -0 $PA 2>/dev/null || break; sleep 1; done; kill -0 $PA 2>/dev/null || { echo "== no server here"; tail -n 8 $L/p.log | cut -c1-200; touch $R/stop; rm -rf $L $C; exit 1; }
  echo "   GPU memory with the server up (-c $CP, $NPP prompts at once): $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | head -n 1)"
  for i in $(seq 5400); do [ -e $R/d ] && break; sleep 1; done; [ -e $R/d ] || { echo "== the answering nodes did not come"; touch $R/stop; kill $PA; rm -rf $L $C; exit 1; }
  HS=$(cat $R/d.hosts); ND=$(tr ',' '\n' < $R/d.hosts | grep -c .); W=$(cat $R/d.window); UDS=$(for h in ${HS//,/ }; do echo http://$h:18091; done | paste -sd,); echo "   $ND answering nodes, window $W"
  if [ $PART = gpQ ] || [ $PART = gpP ]; then timeout -s KILL 3000 python3 $T/pd-quality.py $UP $UDS $HS 18095 $L 2048,8192,32768 4 96 2>&1 | tail -n 20 | cut -c1-300
  else US=1,2,4,8,16,32,64; [ $ND -ge 8 ] && US=1,4,8,16,32,64,128; case $PART in gpU|gpW) LV=9,0 ;; *) LV=3 ;; esac
    GB=$(cat $R/d.gb); PD_TPS=${PD_TPS:-31} PD_PASS=${PD_PASS:-6.2,4.6,0.025} PD_LONG=0 PD_CACHE_GB=$((GB * 9 / 10)) PD_KB=30 python3 $T/pd-router.py $P2 $UP $UDS $HS 18095 $L 2> $L/router.log & RR=$!; sleep 5; timeout -s KILL 300 python3 $T/pd-chat-test.py "hand-over check" http://127.0.0.1:$P2 3000 32 2>&1 | cut -c1-200
    if grep -q "not used" $L/router.log; then echo "== the hand-over fails, no load test"; grep "not used" $L/router.log | head -n 2 | cut -c1-240
    else nvidia-smi --query-gpu=power.draw,utilization.gpu --format=csv,noheader,nounits -l 5 > $L/pw & NV=$!
      PD_JSON=$L/j timeout -s KILL 6000 python3 $T/pd-load.py "L40S+${ND}x1" http://127.0.0.1:$P2 $US 8000 512 $W $LV 2>&1 | stdbuf -oL cut -c1-420; kill $NV
      awk -F', ' '{p += $1; u += $2; if ($1 > m) m = $1; n++} END{if (n) printf "   GPU over the whole test: %.0f W on average, %.0f W at most, busy %.0f%%\n", p / n, m, u / n}' $L/pw
      grep "through P" $L/router.log | grep -v "ready\|expected" | sed 's/,//g' | awk '{for (i = 1; i < NF; i++) {if ($i == "of") n += $(i + 1); if ($i == "waited" && $(i + 1) != "for") w += $(i + 1); if ($i == "read") r += $(i + 1); if ($i == "saved") s += $(i + 1); if ($i == "moved") m += $(i + 1); if ($i == "D") d += $(i + 1); if ($i == "loaded") l += $(i + 1)} k++} END{if (k) printf "   %d prompts through the GPU, %.0f tokens each; seconds each: waited %.2f, read %.2f, saved %.2f, moved %.2f, waited for a node %.2f, loaded %.2f\n", k, n / k, w / k, r / k, s / k, m / k, d / k, l / k}'
      echo "   read by the answering side itself: $(grep -c "reads them itself" $L/router.log)"; grep -E "not used|no tokens" $L/router.log | cut -c10-200 | sort | uniq -c | sort -rn | head -n 4; sed 's/^/J /' $L/j; fi; kill $RR; fi
  touch $R/stop; grep -hiE "error|failed" $L/p.log | cut -c1-180 | sort | uniq -c | sort -rn | head -n 5; kill $PA; wait $PA 2>/dev/null; rm -rf $L $C ;;
gpB|gpC)
  build || exit 1; export BT=2700; NG=$(nvidia-smi -L | wc -l); if [ $PART = gpB ]; then MM=$HOME/models/nemochonk/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf; LB="Mistral, $NG x L40S"; else MM=$(ls $HOME/models/deepseek41/*-00001-of-00008.gguf | head -n 1); LB="DeepSeek V4.1 Flash, $NG x L40S"; fi
  echo "== $LB"; (while sleep 10; do nvidia-smi --query-gpu=memory.used,power.draw,utilization.gpu --format=csv,noheader,nounits | awk -F', ' '{m += $1; p += $2; u += $3} END{print m, p, u / NR}'; done) > /tmp/gpw-$$ & W=$!
  t0=$SECONDS; bn "$LB" $MM -p 2048 -n 16 -r 1 -b 2048 -ub 2048; echo "   $((SECONDS - t0)) s with loading"; bn "$LB" $MM -p 2048,8192,32768 -n 0 -r 1 -b 2048 -ub 2048; bn "$LB" $MM -p 8192 -n 0 -r 1 -b 4096 -ub 4096; bn "$LB" $MM -p 131072 -n 0 -r 1 -b 2048 -ub 2048
  kill $W; sort -n /tmp/gpw-$$ | tail -n 1 | awk '{printf "   most memory in use on all cards: %.1f GB\n", $1 / 1024}'; sort -k2n /tmp/gpw-$$ | tail -n 1 | awk '{printf "   most power: %.0f W\n", $2}'; rm -f /tmp/gpw-$$ ;;
gpN)
  T=a64fx/tools; R=$HOME/gpl-rdv/${RDV:-x}; umask 077; mkdir -p $R; build || { touch $R/gpu $R/stop; exit 1; }; L=/tmp/$USER-pd-$$; mkdir -p $L; MM=$HOME/models/nemochonk/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf
  head -c 16 /dev/urandom | od -An -tx1 | tr -d ' \n' > $R/key; hostname -I | tr ' ' '\n' | grep -F . | paste -sd, > $R/gpu.ips; export PD_KEY=$(cat $R/key) CHAT_KW='{ "reasoning_effort": "low" }' PD_SEND=$B/state-send PIPE_LINK=verbs; touch $R/gpu
  for d in /sys/class/infiniband/*; do grep -q ACTIVE $d/ports/1/state && grep -q InfiniBand $d/ports/1/link_layer && { export GGML_RDMA_DEV=${d##*/}; break; }; done
  env LLAMA_STATE_CUTS=11,22,33 LLAMA_API_KEY=$PD_KEY $B/bin/llama-server -m $MM -ngl 99 -fa on -c 131072 -b 2048 -ub 2048 -np 2 --kv-unified --cache-ram 0 --jinja --slot-save-path $L/ --host 127.0.0.1 --port $P1 > $L/p.log 2>&1 & PA=$!
  UP=http://127.0.0.1:$P1; for i in $(seq 1200); do [ "$(curl --noproxy '*' -s -m 5 -o /dev/null -w '%{http_code}' $UP/health)" = 200 ] && break; kill -0 $PA 2>/dev/null || break; sleep 1; done; kill -0 $PA 2>/dev/null || { echo "== no server here"; tail -n 8 $L/p.log | cut -c1-200; touch $R/stop; rm -rf $L; exit 1; }
  echo "   GPU memory with the server up: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | paste -sd' ')"
  for a in none mtp; do for i in $(seq 5400); do [ -e $R/d-$a ] || [ -e $R/gone ] && break; sleep 1; done; [ -e $R/d-$a ] || { echo "== the answering nodes did not come ($a)"; break; }
    HS=$(cat $R/d.hosts); UD=http://${HS%%+*}:18091; echo "== answers by a pipeline of $(echo $HS | tr '+' '\n' | wc -l) nodes, drafts: $a"; python3 $T/pd-router.py $P2 $UP $UD $HS 18095 $L 2> $L/router.log & RR=$!; sleep 4
    for w in 3000 12000 24000; do timeout -s KILL 900 python3 $T/pd-chat-test.py "2 x L40S, $a" http://127.0.0.1:$P2 $w 200 2>&1 | tail -n 5 | cut -c1-200; done; [ $a = none ] && timeout -s KILL 1200 python3 $T/pd-chat-test.py "4 nodes, $a" $UD 12000 200 2>&1 | tail -n 5 | cut -c1-200
    grep -E "through P|not used" $L/router.log | cut -c1-200 | sed 's/^/   /' | tail -n 9; kill $RR; touch $R/next-$a; done
  touch $R/stop; grep -hiE "error|failed" $L/p.log | tail -n 5 | cut -c1-200; kill $PA; wait $PA 2>/dev/null; rm -rf $L ;;
gpY)   # Muse read on one L40S, answered by four A64FX nodes with tensor parallelism (pgY@4): LLAMA_STATE_TP=4, a state with each node's heads; without and with drafts                 ~45 min
  T=a64fx/tools; R=$HOME/gpl-rdv/${RDV:-x}; umask 077; mkdir -p $R; build || { touch $R/gpu $R/stop; exit 1; }; L=/tmp/$USER-pd-$$; mkdir -p $L; G=$HOME/models/muse-glimmer15/Muse-Glimmer-1.5-30B-INT4-Q4_G64.gguf; MM=${G%.gguf}-in-Q4_1.gguf
  if [ ! -s $MM ]; then g++ -O2 -std=c++17 -Iggml/include a64fx/tools/g64-to-q41.cpp $B/ggml/src/libggml-base.a -fopenmp -lpthread -ldl -lm $([ -e /usr/include/infiniband/verbs.h ] && echo -libverbs) -o $B/g64-to-q41-$$ && $B/g64-to-q41-$$ $G $MM | sed "s|$HOME/||"; rm -f $B/g64-to-q41-$$; fi; [ -s $MM ] || { touch $R/gpu $R/stop; exit 1; }
  head -c 16 /dev/urandom | od -An -tx1 | tr -d ' \n' > $R/key; hostname -I | tr ' ' '\n' | grep -F . | paste -sd, > $R/gpu.ips; export PD_KEY=$(cat $R/key) PD_SEND=$B/state-send PIPE_LINK=verbs; touch $R/gpu
  for d in /sys/class/infiniband/*; do grep -q ACTIVE $d/ports/1/state && grep -q InfiniBand $d/ports/1/link_layer && { export GGML_RDMA_DEV=${d##*/}; break; }; done
  env LLAMA_STATE_TP=4 LLAMA_API_KEY=$PD_KEY $B/bin/llama-server -m $MM -ngl 99 -fa on -c 249088 -b 2048 -ub 2048 -np 1 --cache-ram 0 --jinja --slot-save-path $L/ --host 127.0.0.1 --port $P1 > $L/p.log 2>&1 & PA=$!
  UP=http://127.0.0.1:$P1; for i in $(seq 1200); do [ "$(curl --noproxy '*' -s -m 5 -o /dev/null -w '%{http_code}' $UP/health)" = 200 ] && break; kill -0 $PA 2>/dev/null || break; sleep 1; done; kill -0 $PA 2>/dev/null || { echo "== no server here"; tail -n 8 $L/p.log | cut -c1-200; touch $R/stop; rm -rf $L; exit 1; }
  echo "   GPU memory with the server up: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | paste -sd' ')"
  for a in none drafts; do for i in $(seq 5400); do [ -e $R/d-$a ] || [ -e $R/gone ] && break; sleep 1; done; [ -e $R/d-$a ] || { echo "== the answering nodes did not come ($a)"; break; }
    HS=$(cat $R/d.hosts); UD=http://${HS%%+*}:18091; echo "== answers by a tensor-parallel group of $(echo $HS | tr '+' '\n' | wc -l) nodes, drafts: $a"; python3 $T/pd-router.py $P2 $UP $UD $HS 18095 $L 2> $L/router.log & RR=$!; sleep 4
    for w in 3000 24000 50000; do timeout -s KILL 900 python3 $T/pd-chat-test.py "L40S + 4, $a" http://127.0.0.1:$P2 $w 200 2>&1 | tail -n 5 | cut -c1-200; done; [ $a = none ] && timeout -s KILL 1200 python3 $T/pd-chat-test.py "4 nodes, $a" $UD 3000 200 2>&1 | tail -n 5 | cut -c1-200
    grep -E "through P|not used" $L/router.log | cut -c1-200 | sed 's/^/   /' | tail -n 9; kill $RR; touch $R/next-$a; done
  touch $R/stop; grep -hiE "error|failed" $L/p.log | tail -n 5 | cut -c1-200; kill $PA; wait $PA 2>/dev/null; rm -rf $L ;;
gpZ)   # Inkling 2 Mini (NVFP4) read on one L40S, answered by four A64FX nodes with tensor parallelism (pgZ@4), no drafts; first the card's speed                                 ~40 min
  T=a64fx/tools; R=$HOME/gpl-rdv/${RDV:-x}; umask 077; mkdir -p $R; build || { touch $R/gpu $R/stop; exit 1; }; L=/tmp/$USER-pd-$$; mkdir -p $L; MM=$HOME/models/inkling2-mini/Inkling-2-Mini-NVFP4.gguf; [ -s $MM ] || { touch $R/gpu $R/stop; exit 1; }
  bn Inkling $MM -p 512 -n 32 -r 1; for u in 1024 2048 4096; do bn Inkling $MM -p 8192 -n 0 -r 2 -b $u -ub $u; done; bn Inkling $MM -p 32768 -n 0 -r 1 -b 2048 -ub 2048; bn Inkling $MM -p 131072 -n 0 -r 1 -b 2048 -ub 2048
  head -c 16 /dev/urandom | od -An -tx1 | tr -d ' \n' > $R/key; hostname -I | tr ' ' '\n' | grep -F . | paste -sd, > $R/gpu.ips; export PD_KEY=$(cat $R/key) PD_SEND=$B/state-send PIPE_LINK=verbs; touch $R/gpu
  for d in /sys/class/infiniband/*; do grep -q ACTIVE $d/ports/1/state && grep -q InfiniBand $d/ports/1/link_layer && { export GGML_RDMA_DEV=${d##*/}; break; }; done
  env LLAMA_STATE_TP=4 LLAMA_API_KEY=$PD_KEY $B/bin/llama-server -m $MM -ngl 99 -fa on -c 249088 -b 2048 -ub 2048 -np 1 --cache-ram 0 --jinja --slot-save-path $L/ --host 127.0.0.1 --port $P1 > $L/p.log 2>&1 & PA=$!
  UP=http://127.0.0.1:$P1; for i in $(seq 1200); do [ "$(curl --noproxy '*' -s -m 5 -o /dev/null -w '%{http_code}' $UP/health)" = 200 ] && break; kill -0 $PA 2>/dev/null || break; sleep 1; done; kill -0 $PA 2>/dev/null || { echo "== no server here"; tail -n 8 $L/p.log | cut -c1-200; touch $R/stop; rm -rf $L; exit 1; }
  echo "   GPU memory with the server up: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | paste -sd' ')"
  for a in none; do for i in $(seq 5400); do [ -e $R/d-$a ] || [ -e $R/gone ] && break; sleep 1; done; [ -e $R/d-$a ] || { echo "== the answering nodes did not come ($a)"; break; }
    HS=$(cat $R/d.hosts); UD=http://${HS%%+*}:18091; echo "== answers by a tensor-parallel group of $(echo $HS | tr '+' '\n' | wc -l) nodes, drafts: $a"; python3 $T/pd-router.py $P2 $UP $UD $HS 18095 $L 2> $L/router.log & RR=$!; sleep 4
    for w in 3000 24000 50000; do timeout -s KILL 900 python3 $T/pd-chat-test.py "L40S + 4, $a" http://127.0.0.1:$P2 $w 200 2>&1 | tail -n 5 | cut -c1-200; done; [ $a = none ] && timeout -s KILL 1200 python3 $T/pd-chat-test.py "4 nodes, $a" $UD 3000 200 2>&1 | tail -n 5 | cut -c1-200
    grep -E "through P|not used" $L/router.log | cut -c1-200 | sed 's/^/   /' | tail -n 9; kill $RR; touch $R/next-$a; done
  touch $R/stop; grep -hiE "error|failed" $L/p.log | tail -n 5 | cut -c1-200; kill $PA; wait $PA 2>/dev/null; rm -rf $L ;;
gpI)   # deployment load test, Muse: one L40S in front of one tensor-parallel group of four nodes (pgI@4), 4 full windows of 249088, prompt caches on SSD on both sides   ~70 min
  T=a64fx/tools; R=$HOME/gpl-rdv/${RDV:-x}; umask 077; mkdir -p $R; build || { touch $R/gpu $R/stop; exit 1; }; L=/tmp/$USER-pd-$$; C=/tmp/$USER-pdc-$$; mkdir -p $L $C; G=$HOME/models/muse-glimmer15/Muse-Glimmer-1.5-30B-INT4-Q4_G64.gguf; MM=${G%.gguf}-in-Q4_1.gguf
  if [ ! -s $MM ]; then g++ -O2 -std=c++17 -Iggml/include a64fx/tools/g64-to-q41.cpp $B/ggml/src/libggml-base.a -fopenmp -lpthread -ldl -lm $([ -e /usr/include/infiniband/verbs.h ] && echo -libverbs) -o $B/g64-to-q41-$$ && $B/g64-to-q41-$$ $G $MM | sed "s|$HOME/||"; rm -f $B/g64-to-q41-$$; fi; [ -s $MM ] || { touch $R/gpu $R/stop; exit 1; }
  head -c 16 /dev/urandom | od -An -tx1 | tr -d ' \n' > $R/key; hostname -I | tr ' ' '\n' | grep -F . | paste -sd, > $R/gpu.ips; export PD_KEY=$(cat $R/key) CHAT_KW='{ "enable_thinking": false }' PD_SEND=$B/state-send PIPE_LINK=verbs; touch $R/gpu
  for d in /sys/class/infiniband/*; do grep -q ACTIVE $d/ports/1/state && grep -q InfiniBand $d/ports/1/link_layer && { export GGML_RDMA_DEV=${d##*/}; break; }; done
  env LLAMA_CACHE_DISK=$C LLAMA_CACHE_DISK_MIB=400000 LLAMA_SLOT_CACHE=1 LLAMA_STATE_TP=4 LLAMA_API_KEY=$PD_KEY $B/bin/llama-server -m $MM -ngl 99 -fa on -c 996352 -b 2048 -ub 2048 -np 4 --kv-unified --cache-ram 1 --ctx-checkpoints 4 --jinja --slot-save-path $L/ --host 127.0.0.1 --port $P1 > $L/p.log 2>&1 & PA=$!
  UP=http://127.0.0.1:$P1; for i in $(seq 1200); do [ "$(curl --noproxy '*' -s -m 5 -o /dev/null -w '%{http_code}' $UP/health)" = 200 ] && break; kill -0 $PA 2>/dev/null || break; sleep 1; done; kill -0 $PA 2>/dev/null || { echo "== no server here"; tail -n 8 $L/p.log | cut -c1-200; touch $R/stop; rm -rf $L; exit 1; }
  echo "   GPU memory with the server up: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | paste -sd' ')"
  for a in none; do for i in $(seq 5400); do [ -e $R/d-$a ] || [ -e $R/gone ] && break; sleep 1; done; [ -e $R/d-$a ] || { echo "== the answering nodes did not come ($a)"; break; }
    HS=$(cat $R/d.hosts); UD=http://${HS%%+*}:18091; echo "== answers by a tensor-parallel group of $(echo $HS | tr '+' '\n' | wc -l) nodes, drafts: $a"; PD_TPS=${PD_TPS:-34} PD_READ=0.0018,0.000036,1,0.02,2200 PD_PASS=${PD_PASS:-10,5.5,0.033} python3 $T/pd-router.py $P2 $UP $UD $HS 18095 $L 2> $L/router.log & RR=$!; sleep 4
    timeout -s KILL 300 python3 $T/pd-chat-test.py "hand-over check" http://127.0.0.1:$P2 3000 32 2>&1 | cut -c1-200
    timeout -s KILL 900 python3 $T/pd-diff.py "Muse, read by the card or by the nodes" http://127.0.0.1:$P2 $UD 3000,20000 2>&1 | tail -n 3 | cut -c1-300
    timeout -s KILL 3600 python3 $T/pd-load.py "Muse, L40S + 4, 30 tok/s kept" http://127.0.0.1:$P2 2,4 8000 512 249088 8 2>&1 | stdbuf -oL cut -c1-420; timeout -s KILL 3600 python3 $T/pd-load.py "Muse, L40S + 4, 30 tok/s kept" http://127.0.0.1:$P2 2,4,8 8000 512 249088 3 2>&1 | stdbuf -oL cut -c1-420
    grep -E "prompt of [0-9]{6} tokens|[0-9]{6} tokens, [0-9]+ of them new" $L/router.log | cut -c1-200 | sed 's/^/   /' | head -n 14; grep -E "through P|not used" $L/router.log | cut -c1-200 | sed 's/^/   /' | tail -n 9; kill $RR; touch $R/next-$a; done
  touch $R/stop; grep -hiE "error|failed" $L/p.log | tail -n 5 | cut -c1-200; kill $PA; wait $PA 2>/dev/null; rm -rf $L $C ;;
gpJ)   # deployment load test, Inkling: one L40S in front of one tensor-parallel group of four nodes (pgJ@4), 2 full windows of 249088, prompt caches on SSD on both sides   ~70 min
  T=a64fx/tools; R=$HOME/gpl-rdv/${RDV:-x}; umask 077; mkdir -p $R; build || { touch $R/gpu $R/stop; exit 1; }; L=/tmp/$USER-pd-$$; C=/tmp/$USER-pdc-$$; mkdir -p $L $C; MM=$HOME/models/inkling2-mini/Inkling-2-Mini-NVFP4.gguf; [ -s $MM ] || { touch $R/gpu $R/stop; exit 1; }
  head -c 16 /dev/urandom | od -An -tx1 | tr -d ' \n' > $R/key; hostname -I | tr ' ' '\n' | grep -F . | paste -sd, > $R/gpu.ips; export PD_KEY=$(cat $R/key) CHAT_KW='{ "enable_thinking": false }' PD_SEND=$B/state-send PIPE_LINK=verbs; touch $R/gpu
  for d in /sys/class/infiniband/*; do grep -q ACTIVE $d/ports/1/state && grep -q InfiniBand $d/ports/1/link_layer && { export GGML_RDMA_DEV=${d##*/}; break; }; done
  env LLAMA_CACHE_DISK=$C LLAMA_CACHE_DISK_MIB=400000 LLAMA_SLOT_CACHE=1 LLAMA_STATE_TP=4 LLAMA_API_KEY=$PD_KEY $B/bin/llama-server -m $MM -ngl 99 -fa on -c 498176 -b 2048 -ub 2048 -np 2 --no-kv-unified --cache-ram 1 --ctx-checkpoints 4 --jinja --slot-save-path $L/ --host 127.0.0.1 --port $P1 > $L/p.log 2>&1 & PA=$!
  UP=http://127.0.0.1:$P1; for i in $(seq 1200); do [ "$(curl --noproxy '*' -s -m 5 -o /dev/null -w '%{http_code}' $UP/health)" = 200 ] && break; kill -0 $PA 2>/dev/null || break; sleep 1; done; kill -0 $PA 2>/dev/null || { echo "== no server here"; tail -n 8 $L/p.log | cut -c1-200; touch $R/stop; rm -rf $L; exit 1; }
  echo "   GPU memory with the server up: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | paste -sd' ')"
  for a in none; do for i in $(seq 5400); do [ -e $R/d-$a ] || [ -e $R/gone ] && break; sleep 1; done; [ -e $R/d-$a ] || { echo "== the answering nodes did not come ($a)"; break; }
    HS=$(cat $R/d.hosts); UD=http://${HS%%+*}:18091; echo "== answers by a tensor-parallel group of $(echo $HS | tr '+' '\n' | wc -l) nodes, drafts: $a"; PD_POOL_P=498176 PD_READ=0.003,0.00004,1,0.02,2000 PD_TPS=${PD_TPS:-31} PD_PASS=${PD_PASS:-13,6.2,0.045} python3 $T/pd-router.py $P2 $UP $UD $HS 18095 $L 2> $L/router.log & RR=$!; sleep 4
    timeout -s KILL 300 python3 $T/pd-chat-test.py "hand-over check" http://127.0.0.1:$P2 3000 32 2>&1 | cut -c1-200
    timeout -s KILL 900 python3 $T/pd-diff.py "Inkling, read by the card or by the nodes" http://127.0.0.1:$P2 $UD 3000,20000 2>&1 | tail -n 3 | cut -c1-300
    timeout -s KILL 2400 python3 $T/pd-load.py "Inkling, L40S + 4" http://127.0.0.1:$P2 3 8000 512 249088 8 2>&1 | stdbuf -oL cut -c1-420; timeout -s KILL 3600 python3 $T/pd-load.py "Inkling, L40S + 4, 30 tok/s kept" http://127.0.0.1:$P2 4,8 8000 512 249088 3 2>&1 | stdbuf -oL cut -c1-420
    grep -E "prompt of [0-9]{6} tokens|[0-9]{6} tokens, [0-9]+ of them new" $L/router.log | cut -c1-200 | sed 's/^/   /' | head -n 14; grep -E "through P|not used" $L/router.log | cut -c1-200 | sed 's/^/   /' | tail -n 9; kill $RR; touch $R/next-$a; done
  touch $R/stop; grep -hiE "error|failed" $L/p.log | tail -n 5 | cut -c1-200; kill $PA; wait $PA 2>/dev/null; rm -rf $L $C ;;
gpK)
  build || exit 1; cmake -S . -B $B -DLLAMA_BUILD_TESTS=ON > /dev/null 2>&1; cmake --build $B -j ${SLURM_CPUS_PER_TASK:-16} --target test-backend-ops llama-eval-callback >> $B.log 2>&1 || echo "   no test-backend-ops / eval-callback"
  D=/tmp/$USER-gpk-$$; mkdir -p $D; cat docs/*.md docs/*/*.md README.md 2>/dev/null | head -c 400000 > $D/t.txt; PX="$B/bin/llama-perplexity -m $Q -f $D/t.txt -fa on"
  echo "== the backend's op tests"; for o in LIGHTNING_INDEXER TOP_K_MASK GATED_DELTA_NET FLASH_ATTN_EXT MUL_MAT_ID SSM_CONV CUSTOM GET_ROWS SET_ROWS; do timeout -s KILL 600 $B/bin/test-backend-ops test -b CUDA0 -o $o > $D/o 2>&1; echo "   $o: $(grep -aoE "[0-9]+/[0-9]+ tests passed" $D/o | head -n 1); $(grep -a "FAIL" $D/o | head -n 3 | cut -c1-260 | tr '\n' ' ')"; done
  echo "== reference: this node's CPU, 4 x 4096"; t0=$SECONDS; timeout -s KILL 2400 $PX -c 4096 --chunks 4 -b 512 -ub 512 -t 16 --device none --save-all-logits $D/base > $D/o 2>&1; grep -aE "Final|rror" $D/o | tail -n 2 | cut -c1-160; echo "   $((SECONDS - t0)) s"
  kl() { local lab=$1; shift; env "${EV[@]}" timeout -s KILL 900 $PX -c 4096 --chunks 4 -ngl 99 "$@" --kl-divergence --kl-divergence-base $D/base > $D/o 2>&1; echo "   KL $lab: $(grep -aE "^Mean *(PPL|KLD)|Mean +KLD|Mean +PPL\(Q\)|Same top|PPL\(Q\) +:" $D/o | tr -s ' ' | paste -sd';' | cut -c1-240)"; grep -aE "rror|abort" $D/o | head -n 2 | cut -c1-160; }
  EV=(X=1); kl "all as it is, ub 512" -b 512 -ub 512; kl "ub 2048" -b 2048 -ub 2048; ALL=(LLAMA_DCONV=0 LLAMA_MOE_ENGINE=0 LLAMA_HC_ENGINE=0 LLAMA_GDN_FUSE=0 LLAMA_KV_ROWS_DISABLE=1 LLAMA_CROP_LATE=0 LLAMA_HC_POST_X=0 LLAMA_HC_MIX_PP=0 LLAMA_MIXER_HALF=0 LLAMA_FFN_HALF=0 LLAMA_DCONV_RP=0 LLAMA_DCONV_PLE=0)
  EV=("${ALL[@]}"); kl "every switch off, ub 512" -b 512 -ub 512; for e in "${ALL[@]}" LLAMA_LI_IND_MAX=0; do EV=($e); kl "$e" -b 512 -ub 512; done; EV=(X=1); kl "no flash attention" -b 512 -ub 512 -fa off; kl "experts on the CPU" -b 512 -ub 512 -cmoe
  echo "== first tensors that differ (2048 tokens)"; head -c 9000 $D/t.txt > $D/s.txt; for d in none CUDA0; do timeout -s KILL 900 $B/bin/llama-eval-callback -m $Q -f $D/s.txt -c 4096 -b 4096 -ub 4096 -fa on -n 1 $([ $d = none ] && echo "--device none" || echo "-ngl 99") > $D/e-$d 2>&1; done
  python3 a64fx/tools/evalcb-diff.py $D/e-none $D/e-CUDA0 | head -n 40; rm -rf $D ;;
gpO|gpL)   # the GPU side of the production launcher, with prO@4 of sdot-verify.sh in the same entry                                                                    ~40 min
  build || exit 1; L="qwen4-gpu muse-4-gpu inkling-4-gpu"; [ $PART = gpL ] && L=mistral-4-gpu   # gpL@2: two cards, with prL@4
  for c in $L; do Q=$HOME/gpl-rdv/prod-${RDV:-x}-$c; echo "== $c"; SRC=$SRC PROD_TEST=1 PROD_DIR=$Q timeout -s KILL 2400 bash a64fx/serve/gpu.sh $c 2>&1 | grep -v "first line of\|Bearer" | cut -c1-240; sleep 5; rm -rf $Q; done ;;
gpF|gpG)
  build || exit 1; export BT=2700; NG=$(nvidia-smi -L | wc -l); if [ $PART = gpF ]; then MM=$HOME/models/nemochonk/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf; LB="Mistral, $NG x L40S"; else MM=$(ls $HOME/models/deepseek41/*-00001-of-00008.gguf | head -n 1); LB="DeepSeek V4.1 Flash, $NG x L40S"; fi
  echo "== $LB"; bn "$LB" $MM -p 2048 -n 8 -r 1 -b 2048 -ub 2048; for c in "8192 2048" "16384 2048" "16384 1024" "32768 4096"; do read b u <<< "$c"; bn "$LB, -b $b" $MM -p 32768 -n 0 -r 1 -b $b -ub $u; done; bn "$LB, -b 16384" $MM -p 131072 -n 0 -r 1 -b 16384 -ub 2048
  timeout -s KILL 900 $B/bin/llama-completion -m $MM -ngl 99 -fa on -c 40960 -b 16384 -ub 2048 -n 4 -p "The" -no-cnv 2>&1 | grep -iE "pipeline parallel|n_copies|compute buffer|graph splits|graph nodes" | cut -c1-160 | head -n 16; nvidia-smi --query-gpu=memory.used --format=csv,noheader | paste -sd' ' ;;
esac
rm -f /tmp/gpv-$$.e; echo "== done"

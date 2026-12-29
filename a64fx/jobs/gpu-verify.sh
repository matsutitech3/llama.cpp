#!/bin/bash
#SBATCH -p ai-l40s -N 1 --ntasks=1 --cpus-per-task=16 --gres=gpu:1 -t 01:00:00 -J pipe-verify
# Parts on an L40S node (GPU-PREFILL-PLAN.md; asked for by the user 12-29 08:35): prompts on GPUs, answers on A64FX. The log goes the way of the other parts.
#   gpA : what the node has (driver, compilers, networks), a CUDA build of this branch in build-cuda, Qwen4 IQ4_NL: prompt and answer speed by length        ~40 min the first time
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
esac
rm -f /tmp/gpv-$$.e; echo "== done"

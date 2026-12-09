#!/bin/bash
# FX700 (R-CCS Cloud) preflight. Run on the login node:  bash fx700-preflight.sh
# 1) prints queue state for partition fx700, 2) submits a 15-minute exclusive job to one FX700 node,
# waits for it, and prints everything phase 0 needs to know: CPU clock/cores, NUMA, memory, toolchain
# (GCC must support <arm_sve.h>, i.e. GCC >= 10), modules, storage visibility/fstype, internet reachability.
# Read-only except for a small log file in $PWD. Ctrl+C is safe; the log stays in preflight-<jobid>.log.
set -u
PART=${PART:-fx700}
echo "== login node: $(hostname)  arch=$(uname -m)  user=$(whoami)  $(date)"
echo "== sinfo -p $PART"
sinfo -p "$PART" -o "%P avail=%a limit=%l nodes=%D state=%t cpus=%c mem=%m" 2>&1
echo "== squeue -p $PART (everyone)"
squeue -p "$PART" -o "%i %u %j %t %M %D %R" 2>&1 | head -40
echo "== my account/limits"
sacctmgr -n show assoc user="$USER" format=account,partition,qos,maxjobs,maxsubmit 2>&1 | head -5
echo "== home quota"
lfs quota -h -u "$(whoami)" /hs/work0 2>&1 | head -5
df -hT "$HOME" 2>&1 | tail -1

JOB=$(mktemp -p "$PWD" preflight-job.XXXXXX.sh)
cat > "$JOB" <<'EOS'
#!/bin/bash
#SBATCH -J fx700-preflight
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -t 00:15:00
echo "== compute node: $(hostname)  arch=$(uname -m)  $(date)"
cat /etc/os-release | head -2
echo "== CPU"; lscpu | grep -E 'Model name|Socket|Thread|Core|NUMA|MHz|^CPU\(s\)|Flags' | cut -c1-200
cat /sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq 2>/dev/null | sed 's/^/cpuinfo_max_freq kHz: /'
cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq 2>/dev/null | sed 's/^/scaling_cur_freq kHz: /'
grep -m1 Features /proc/cpuinfo | tr ' ' '\n' | grep -E '^(sve|fphp|asimdhp|asimddp|bf16|i8mm)$' | tr '\n' ' '; echo
echo "== memory"; free -g; numactl -H 2>&1 | head -12
echo "== toolchain"
for c in gcc g++ cc clang armclang FCCpx fccpx cmake make python3 pip3 git curl; do printf '%-9s' "$c"; (command -v $c >/dev/null && $c --version 2>&1 | head -1) || echo "-"; done
echo "-- SVE ACLE header test (needs GCC >= 10):"
printf '#include <arm_sve.h>\nint main(){svint8_t a=svdup_s8(1);return svaddv_s8(svptrue_b8(),a);}\n' > /tmp/sve_t.c
gcc -march=armv8.2-a+sve -fsyntax-only /tmp/sve_t.c 2>&1 | head -3 && echo "gcc SVE ACLE: see lines above (blank = OK)"
echo "-- modules:"; (module avail 2>&1 | head -80)
ls /opt /cloud_opt 2>&1 | head -30
echo "== storage"
echo "HOME=$HOME  USER_SCRATCH_DIR=${USER_SCRATCH_DIR:-unset}  USER_TMP_DIR=${USER_TMP_DIR:-unset}  TMPDIR=${TMPDIR:-unset}"
df -hT "$HOME" /tmp "${USER_SCRATCH_DIR:-/tmp}" "${USER_TMP_DIR:-/tmp}" 2>&1
ls -ld "$HOME" && touch "$HOME/.fx700_visibility_test" && echo "home writable from compute node" && rm -f "$HOME/.fx700_visibility_test"
echo "== network from compute node (10 s timeouts)"
for u in https://github.com https://huggingface.co https://pypi.org; do printf '%s -> ' $u; curl -sI -m 10 $u 2>&1 | head -1 || echo fail; done
echo "== limits"; ulimit -a | grep -E 'max memory|stack|open files|locked'; cat /sys/kernel/mm/transparent_hugepage/enabled 2>/dev/null
echo "== done $(date)"
EOS
echo "== submitting preflight to $PART (waits for a free node; Ctrl+C is safe)"
sbatch --wait -p "$PART" -o "preflight-%j.log" "$JOB"
rc=$?
rm -f "$JOB"
LOG=$(ls -t preflight-*.log 2>/dev/null | head -1)
echo "== sbatch exit $rc, log: $LOG"
[ -n "$LOG" ] && cat "$LOG"

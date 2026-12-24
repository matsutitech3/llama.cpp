#!/bin/bash
#SBATCH -p fx700 -N 1 --ntasks=1 --cpus-per-task=48 --exclusive -t 00:40:00 -J srv-qwen4
#SBATCH -o /dev/null
# Test-production llama-server on one FX700 node for SERVE_MIN minutes (default 30), production settings of the A64FX loop:
# Qwen4-35B-A3B Q4_G64, 48 threads, -b 2048 -ub 1024 -bs (backend sampling), no MTP, prompt cache + context checkpoints on.
# Model and PLE table on the node's NVMe. Listens on the node's cluster address with a random API key; reach it from a laptop
# through the login node with an SSH tunnel (the exact command is written to ~/srv-qwen4.info).
# Fixed API key (optional): put it on the first line of ~/.srv-qwen4.key (chmod 600); otherwise each job makes a random one.
#   submit:  sbatch ~/llama-sdot/a64fx/jobs/serve.sh          (optional env: SERVE_MIN=60 CTX=65536 PARALLEL=4 PORT=28080)
# Defaults: 256k context in one KV pool shared by 4 slots (--kv-unified: any one user can reach 256k; all together <= 256k),
# prompt cache 1 GiB in RAM (--cache-ram; the 8 GiB default does not fit next to 20 GB of weights + a 256k cache on 32 GB),
# 4 delta-net checkpoints per slot, and an SSD tier for the prompt cache on node-local NVMe (LLAMA_CACHE_DISK, 128 GiB):
# conversations that leave RAM come back from the SSD instead of re-processing their prompt.
# Earlier default 4 slots sharing CTX (16k each at 65536): dsZR, 4 concurrent requests: 51.2 generated / 473.9 total tok/s
# with 4 slots vs 45.8 / 426.9 with 1 (per-request decode drops to 16-28 tok/s while prompts are processed); PARALLEL=1 for
# the lowest single-user latency.
#   stop:    scancel -n srv-qwen4
set -u
SRC=$HOME/llama-sdot; B=$SRC/build-sdot; M=${MODEL:-$HOME/models/Qwen4-35B-A3B-Q4_G64.gguf}
MIN=${SERVE_MIN:-30}; CTX=${CTX:-196608}; NPAR=${PARALLEL:-4}; CRAM=${CACHE_RAM:-1024}; CKPT=${CTX_CKPT:-4}; CDISK=${CACHE_DISK_MIB:-131072}; PORT=${PORT:-$((20000 + RANDOM % 10000))}
# SERVE_UNTIL (epoch seconds, set by demo.sh book): serve until that time, whenever the job got its node
if [ -n "${SERVE_UNTIL:-}" ]; then MIN=$(( (SERVE_UNTIL - $(date +%s)) / 60 )); [ $MIN -ge 1 ] || exit 0; fi
INFO=${SRV_INFO:-$HOME/srv-qwen4.info}; LOG=${SRV_LOG:-$HOME/srv-qwen4-${SLURM_JOB_ID:-x}.log}
exec > "$LOG" 2>&1
export OMP_NUM_THREADS=48 OMP_PROC_BIND=close OMP_PLACES=cores OMP_WAIT_POLICY=active GGML_SDOT_Q4=1 GGML_SDOT_NUMA_MOVE=1
unset LLAMA_ARG_LOAD_MODE
# Lock the KV cache and compute buffers too, at -c 196608 (q117): dsZk (all locked, 196608) 120k prompt 588 tok/s, decode at 120k
# 66.4 tok/s, RSS 27.7 GB; dsZT (weights only, 262144) 531 tok/s, 15.8 tok/s; q116: all locked at 262144 is OOM-killed.
# CTX=262144 needs GGML_MLOCK_BUFFERS=-1 (KV unlocked: decode at depth degrades).
export GGML_MLOCK_BUFFERS=${GGML_MLOCK_BUFFERS:-64}
echo "starting on $(hostname -f) at $(date '+%F %T'), job ${SLURM_JOB_ID:-?}" > "$INFO"

pick_stage_dir() {   # node-local NVMe (same rule as sdot-verify.sh)
  local t src fs d
  for t in $(findmnt -rn -o TARGET 2>/dev/null) /local /scratch /worktmp /tmp; do
    [ -d "$t" ] || continue
    src=$(findmnt -rn -o SOURCE -T "$t" 2>/dev/null | head -n1); fs=$(findmnt -rn -o FSTYPE -T "$t" 2>/dev/null | head -n1)
    case "$fs" in tmpfs|ramfs|lustre|nfs*|overlay|squashfs|proc|sysfs|devtmpfs|cgroup*|autofs|"") continue;; esac
    case "$src" in /dev/*) ;; *) continue;; esac
    lsblk -sno NAME "$src" 2>/dev/null | grep -q nvme || continue
    for d in "$t/$USER/llama-stage" "$t/llama-stage-$USER"; do mkdir -p "$d" 2>/dev/null && [ -w "$d" ] && { echo "$d"; return; }; done
  done
}
SD=$(pick_stage_dir)
[ -n "$SD" ] || { echo "no node-local NVMe stage dir" | tee -a "$INFO"; exit 1; }
export LLAMA_STAGE_DIR=$SD
mkdir -p "$SD/full" "$SD/srvbin" "$SD/pcache"
rm -f "$SD"/pcache/llama-pc-*.bin 2>/dev/null   # per-process files of an earlier run; persistent pc-*.bin files stay (LLAMA_CACHE_DISK_PERSIST)
export LLAMA_CACHE_DISK=$SD/pcache LLAMA_CACHE_DISK_MIB=$CDISK
ML=$SD/full/$(basename "$M")
if [ "$(stat -c %s "$M")" != "$(stat -c %s "$ML" 2>/dev/null)" ]; then echo "$(date +%T) staging model"; cp "$M" "$ML.tmp" && mv "$ML.tmp" "$ML"; fi
# private copy of the binaries: a loop build job may rewrite build-sdot while the server runs
cp -f "$B"/bin/llama-server "$B"/bin/*.so* "$SD/srvbin/" 2>/dev/null; cp -f "$B"/lib/*.so* "$SD/srvbin/" 2>/dev/null
[ -x "$SD/srvbin/llama-server" ] || { echo "no llama-server in $B/bin" | tee -a "$INFO"; exit 1; }
export LD_LIBRARY_PATH=$SD/srvbin:${LD_LIBRARY_PATH:-}

# API key: your own from ~/.srv-qwen4.key (first line; keep it chmod 600) so clients keep working across jobs, else a new random key
KF=$HOME/.srv-qwen4.key
if [ -s "$KF" ]; then KEY=$(head -n1 "$KF" | tr -d ' \r\n'); else KEY=$(head -c 16 /dev/urandom | od -An -tx1 | tr -d ' \n'); fi
# all IPv4 addresses of the node: "getent hosts" gives an IPv6 link-local address here, which cannot be bound (q150, q151). The server
# listens on every interface (API key required); demo.sh picks the address that the login node reaches
NODE=$(hostname -f); ADDRS=$(hostname -I | tr ' ' '\n' | grep -E '^[0-9]+(\.[0-9]+){3}$' | grep -v '^127\.' | tr '\n' ' '); ADDR=${ADDRS%% *}
[ -n "$ADDR" ] || { echo "no IPv4 address on $NODE" | tee -a "$INFO"; exit 1; }
launch() {
"$SD/srvbin/llama-server" -m "$ML" -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa on -lzm auto -lm "${LOAD_MODE:-mlock}" \
    -c "$CTX" -b 2048 -ub 1024 -bs --parallel "$NPAR" --cont-batching --kv-unified --cache-ram "$CRAM" --ctx-checkpoints "$CKPT" --jinja --alias qwen4-35b-a3b \
    --host 0.0.0.0 --port "$PORT" --api-key "$KEY" &
PID=$!
}
launch
echo "$(date +%T) server started, waiting for it on port $PORT (addresses $ADDRS)"; HC=""
for i in $(seq 1 1500); do
  HC=$(curl --noproxy '*' -s -m 5 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/health" 2>/dev/null); [ "$HC" = 200 ] && break
  kill -0 $PID 2>/dev/null || { echo "server exited during load; see $LOG" | tee -a "$INFO"; exit 1; }
  sleep 1
done
[ "$HC" = 200 ] || { echo "server does not answer (HTTP $HC); see $LOG" | tee -a "$INFO"; kill $PID; exit 1; }
echo "$(date +%T) ready"
END=$(date -d "+$MIN min" '+%H:%M'); [ -z "${SERVE_UNTIL:-}" ] || END=$(date -d "@$SERVE_UNTIL" '+%H:%M')
cat > "$INFO" <<EOF
llama-server READY on $NODE ($ADDR:$PORT), job ${SLURM_JOB_ID:-?}, until about $END (scancel -n srv-qwen4 to stop)
addresses: $ADDRS
model qwen4-35b-a3b (Q4_G64), ctx $CTX, -ub 1024 -bs, no MTP
API key: $KEY

Laptop (PowerShell), keep this window open:
  ssh -i C:\.ssh\rccs_cloud -o IdentitiesOnly=yes -o ServerAliveInterval=30 -N -L 8080:$ADDR:$PORT satoshi.matsuoka@login.cloud.r-ccs.riken.jp

Then, in another window:
  curl.exe http://127.0.0.1:8080/v1/models -H "Authorization: Bearer $KEY"
OpenAI-compatible base URL: http://127.0.0.1:8080/v1   (api key: $KEY, model: qwen4-35b-a3b)
Web UI: http://127.0.0.1:8080   (enter the key when asked)
log: $LOG
EOF
# until the end time; a server that dies is started again on the same address and port, with the same key (at most 20 times)
[ -z "${SERVE_UNTIL:-}" ] || MIN=$(( (SERVE_UNTIL - $(date +%s)) / 60 ))
T1=$((SECONDS + MIN * 60)); n=0
while [ $SECONDS -lt $T1 ]; do
  sleep 2
  kill -0 $PID 2>/dev/null && continue
  wait $PID; n=$((n + 1)); echo "server exited with $? at $(date '+%F %T'), restart $n" | tee -a "$INFO"
  [ $n -le 20 ] || break
  launch
done
kill $PID; wait $PID 2>/dev/null
echo "stopped at $(date '+%F %T')" >> "$INFO"

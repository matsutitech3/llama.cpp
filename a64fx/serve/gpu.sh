#!/bin/bash
#SBATCH -p ai-l40s -N 1 --ntasks=1 --cpus-per-task=16 -J prod-gpu
#SBATCH -o /dev/null
# The GPU side: reads the prompts, sends their states to node.sh and runs the router, the one address for the clients
set -u; umask 077; NAME=${1:-${PROD_NAME:?}}; SRC=${SRC:-$HOME/llama-pipe}; cd "$SRC" || exit 1; . a64fx/serve/profiles.sh; profile "$NAME" || exit 1; [ $CARDS -gt 0 ] || { echo "$NAME needs no card"; exit 1; }
R=${PROD_DIR:-$HOME/.prod/$NAME}; mkdir -p $R; [ -n "${PROD_TEST:-}" ] || exec > $R/gpu.log 2>&1; B=$SRC/build-cuda; T=a64fx/tools; P1=$((20000 + SLURM_JOB_ID % 5000 * 2)); P2=${PORT:-$((P1 + 1))}; L=/tmp/$USER-prod-$SLURM_JOB_ID; mkdir -p $L/c
[ -x $B/bin/llama-server ] && [ -x $B/state-send ] || { echo "== build-cuda is missing: part gpA builds it"; touch $R/gone; exit 1; }; [ -s "$GMODEL" ] || { echo "== the card's file is missing: $GMODEL"; touch $R/gone; exit 1; }
for f in /etc/profile.d/modules.sh /etc/profile.d/lmod.sh /usr/share/modules/init/bash /usr/share/Modules/init/bash; do [ -f $f ] && . $f && break; done
type module > /dev/null 2>&1 && { module load system/ai-l40s > /dev/null 2>&1; C=$(module -t avail 2>&1 | grep -iE "^cuda|/cuda|cuda/" | sort -V | tail -n 1); [ -n "$C" ] && module load "${C%(default)}" > /dev/null 2>&1; }
cp $B/bin/llama-server $B/state-send $L/; KEYF=$R/key
if [ -s $HOME/.srv-qwen4.key ] && [ -z "${PROD_TEST:-}" ]; then head -n 1 $HOME/.srv-qwen4.key | tr -d ' \r\n' > $KEYF; else head -c 16 /dev/urandom | od -An -tx1 | tr -d ' \n' > $KEYF; fi
rm -f $R/stop $R/gone $R/d; export PD_KEY=$(cat $KEYF) PD_SEND=$L/state-send PIPE_LINK=verbs LLAMA_API_KEY=; LLAMA_API_KEY=$PD_KEY
for d in /sys/class/infiniband/*; do grep -q ACTIVE $d/ports/1/state && grep -q InfiniBand $d/ports/1/link_layer && { export GGML_RDMA_DEV=${d##*/}; break; }; done
hostname -I | tr ' ' '\n' | grep -F . | paste -sd, > $R/gpu.ips
env $GENV LLAMA_CACHE_DISK=$L/c LLAMA_CACHE_DISK_MIB=400000 $L/llama-server -m $GMODEL -ngl 99 -fa on -b 2048 -ub 2048 $GARGS --cache-ram 1 --ctx-checkpoints 4 --jinja --alias ${NAME%%-*} --slot-save-path $L/ --host 127.0.0.1 --port $P1 > $R/gpu-server.log 2>&1 & PA=$!
ok=0; for i in $(seq 1800); do [ "$(curl --noproxy '*' -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:$P1/health)" = 200 ] && { ok=1; break; }; kill -0 $PA 2>/dev/null || break; sleep 1; done
[ $ok = 1 ] || { echo "== no server on the card"; tail -n 8 $R/gpu-server.log | cut -c1-200; touch $R/gone $R/stop; rm -rf $L; exit 1; }
echo "$(date +%T) the card is ready, MiB in use: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | paste -sd' ')"; touch $R/gpu
for i in $(seq 14400); do [ -e $R/d ] || [ -e $R/gone ] && break; sleep 1; done; [ -e $R/d ] || { echo "== the answering nodes did not come"; touch $R/stop; kill $PA; rm -rf $L $R/gpu; exit 1; }
HS=$(cat $R/d.hosts); GB=$(cat $R/d.gb); if [ $MODE = each ]; then UD=$(for h in ${HS//,/ }; do echo http://$h:18091; done | paste -sd,); else UD=http://${HS%%+*}:18091; fi
rt() { env $RENV PD_CACHE_GB=$((GB * 9 / 10)) python3 $T/pd-router.py 0.0.0.0:$P2 http://127.0.0.1:$P1 $UD $HS 18095 $L 2>> $R/router.log & RR=$!; }; : > $R/router.log; rt; sleep 5
echo "ready: http://$(hostname -I | cut -d' ' -f1):$P2/v1 (model ${NAME%%-*}); key: first line of $KEYF; stop: touch $R/stop" | tee $R/info
if [ -n "${PROD_TEST:-}" ]; then export CHAT_KW=$KW; for w in 3000 24000; do timeout -s KILL 900 python3 $T/pd-chat-test.py "$NAME" http://127.0.0.1:$P2 $w 200 2>&1 | tail -n 5 | cut -c1-200; done; timeout -s KILL 900 python3 $T/at-once.py http://127.0.0.1:$P2 1,2 code 0 300 2>&1 | cut -c1-200; grep -E "not used|rror" $R/router.log | head -n 4 | cut -c1-200; touch $R/stop; fi
while [ ! -e $R/stop ]; do sleep 2; kill -0 $RR 2>/dev/null || { echo "$(date '+%F %T') the router ended, started again"; rt; }; kill -0 $PA 2>/dev/null || { echo "$(date '+%F %T') the card's server ended"; touch $R/stop; }; done
kill $RR $PA; for i in $(seq 120); do [ -e $R/d ] || break; sleep 1; done; rm -rf $L $R/gpu $R/info $R/stop; echo "$(date '+%F %T') stopped"

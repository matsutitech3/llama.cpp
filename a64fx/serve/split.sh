#!/bin/bash
#SBATCH -p fx700 --ntasks-per-node=1 --cpus-per-task=48 --exclusive -J prod-split
#SBATCH -o /dev/null
# Nodes that read prompts, nodes that write answers and a router in front, without a GPU:  submit.sh NAME [HOURS]  (names and settings: split() in profiles.sh). Every side is a node.sh of its own.
# The router lets a writing server have only as many answers at once as stay at 30 tok/s or more each; the others wait, with a sign of life, and beyond PD_MAX requests get status 429.
# SPLIT_TEST='commands': start, run them with the router's address in U0, stop
set -u; umask 077; NAME=${1:?}; SRC=${SRC:-$HOME/llama-pipe}; cd "$SRC" || exit 1; . a64fx/serve/profiles.sh; split "$NAME" || exit 1
Q=${SPLIT_DIR:-$HOME/.prod/$NAME}; mkdir -p -m 700 $Q; [ -n "${SPLIT_TEST:-}" ] || exec > $Q/split.log 2>&1
HL=($(scontrol show hostnames "$SLURM_JOB_NODELIST")); [ ${#HL[@]} -ge $((RN + WN * WG)) ] || { echo "== $NAME needs $((RN + WN * WG)) nodes"; exit 1; }
j() { local IFS=,; echo "$*"; }; HP=$(j ${HL[@]:0:$RN}); TO=; W=(); sides=r; J=/tmp/$USER/prod-$SLURM_JOB_ID
# states go to every node of a server (,), another server's nodes follow after a semicolon; servers of one node are a plain list
for ((g = 0; g < WG; g++)); do W[$g]=$(j ${HL[@]:$((RN + g * WN)):$WN}); sides="$sides w$g"; [ $WN = 1 ] && s=, || s=';'; TO=$TO${TO:+$s}$(echo ${W[$g]} | sed 's/,/:18095,/g; s/$/:18095/'); done
for q in $sides; do rm -rf $Q/$q; mkdir -p -m 700 $Q/$q; done; rm -f $Q/stop $Q/info
if [ -s $HOME/.srv-qwen4.key ] && [ -z "${SPLIT_TEST:-}" ]; then head -n 1 $HOME/.srv-qwen4.key > $Q/key; elif [ ! -s $Q/key ]; then head -c 16 /dev/urandom | od -An -tx1 | tr -d ' \n' > $Q/key; fi; for q in $sides; do cp $Q/key $Q/$q/key; done
side() { env SRC=$SRC PROD_TEST=1 PROD_HOLD=1 PROD_NODRAFT=1 "$@" > $D/out 2>&1 & PL="$PL $!"; }   # (PROD_TEST + PROD_HOLD: up until $D/stop, no measurements)
PL=; D=$Q/r; side PROD_DIR=$D PROD_TAG=-r PROD_NODELIST=$HP PROD_NODES=$RN PROD_CRAM=0 PROD_CKPT=0 $RE PROD_XENV="$RX PD_SEND=$J-r/bin/state-send PD_SEND_ALL=1 PD_TO=$TO" bash a64fx/serve/node.sh $RP
for ((g = 0; g < WG; g++)); do D=$Q/w$g; side PROD_DIR=$D PROD_TAG=-w PROD_NODELIST=${W[$g]} PROD_RECV=$HP $WE PROD_XENV="$WX" bash a64fx/serve/node.sh $WP; done
end() { [ -n "${RR:-}" ] && kill $RR 2>/dev/null; for q in $sides; do touch $Q/$q/stop; done; wait $PL; rm -f $Q/info; [ -z "${SPLIT_DIR:-}" ] || rm -rf $Q; }
for q in $sides; do for i in $(seq 1200); do [ -s $Q/$q/info ] || [ -e $Q/$q/gone ] && break; sleep 1; done; [ -s $Q/$q/info ] || { echo "== side $q did not start"; grep -v "first line of\|Bearer" $Q/$q/out | tail -n 12 | cut -c1-220; end; exit 1; }; done
grep -hE "GB left|arithmetic|SLOW" $Q/*/out | cut -c1-300
u() { grep -o 'http://[^/]*' $Q/$1/info | head -n 1; }; UW=; for ((g = 0; g < WG; g++)); do UW=$UW${UW:+,}$(u w$g); done; export PD_KEY=$(head -n 1 $Q/key | tr -d ' \r\n'); GB=$(cat $Q/w*/d.gb | sort -n | head -n 1)
router() { env PD_AUTO=1 PD_REMOTE=1 PD_ALIVE=10 PD_MAX=${PROD_MAX:-64} PD_CACHE_GB=$((GB * 9 / 10)) $RT python3 a64fx/tools/pd-router.py ${SPLIT_ADDR:-0.0.0.0:18099} $(u r) $UW - 18095 $Q/r 2>> $Q/router.log & RR=$!; }
: > $Q/router.log; router; sleep 5; U0=http://127.0.0.1:18099
if [ -n "${SPLIT_TEST:-}" ]; then export CHAT_KW=$SKW; eval "$SPLIT_TEST"
  curl --noproxy '*' -s $U0/pd-stats | python3 -c 'import json, sys; j = json.load(sys.stdin); print("   learned:", json.dumps(j["speed"]), j["chose"], "SSD kept", j["ssd_kept"], "back", j["ssd_hits"], "missed", j["missed"], "turned away", j["turned_away"])' | cut -c1-1300
  grep -v Bearer $Q/router.log | grep -E "not used|does not hold|repr|rror" | head -n 6 | cut -c1-240; grep -hE "mismatch|do not belong|cannot read|sending .* failed|GGML_ASSERT|SLOW STEP" $Q/*/server.log | cut -c1-200 | sort | uniq -c | head -n 12
  echo "   GB left at the end: $(srun --overlap -N ${#HL[@]} --ntasks-per-node=1 awk '/MemAvailable/{printf "%.1f\n", $2 / 1048576}' /proc/meminfo | sort -n | paste -sd' ')"
else echo "ready: http://$(hostname -I | cut -d' ' -f1):18099/v1; key: first line of $Q/key; stop: touch $Q/stop" | tee $Q/info
  while [ ! -e $Q/stop ]; do sleep 2; kill -0 $RR 2>/dev/null || { wait $RR; echo "$(date '+%F %T') the router ended, starting it again"; sleep 3; router; }; for q in $sides; do [ -e $Q/$q/gone ] && { echo "== side $q is gone"; touch $Q/stop; }; done; done; fi
end; echo "$(date '+%F %T') stopped"

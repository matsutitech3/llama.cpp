#!/bin/bash
#SBATCH -p fx700 --ntasks-per-node=1 --cpus-per-task=48 --exclusive -J prod-node
#SBATCH -o /dev/null
# The A64FX side of a production configuration:  submit.sh NAME [HOURS]  sends this job (and gpu.sh). PROD_TEST=1: start, a few measurements, stop.
# $R holds what the two sides tell each other (mode 700). The API key is the first line of $KEYF and is never written to a log
set -u; umask 077; NAME=${1:-${PROD_NAME:?}}; SRC=${SRC:-$HOME/llama-pipe}; cd "$SRC" || exit 1; . a64fx/serve/profiles.sh; profile "$NAME" || exit 1
R=${PROD_DIR:-$HOME/.prod/$NAME}; mkdir -p $R; PORT=${PORT:-18091}; [ -n "${PROD_TEST:-}" ] || exec > $R/node.log 2>&1
B=$SRC/build-sdot; L=/tmp/$USER/prod-$SLURM_JOB_ID${PROD_TAG:-}; HL=($(scontrol show hostnames "${PROD_NODELIST:-$SLURM_JOB_NODELIST}")); HL=(${HL[@]:0:$NODES}); H=$(IFS=,; echo "${HL[*]}")
[ ${#HL[@]} = $NODES ] || { echo "== $NAME needs $NODES nodes"; exit 1; }
export OMP_NUM_THREADS=48 OMP_PROC_BIND=close OMP_PLACES=cores OMP_WAIT_POLICY=active GGML_SDOT_Q4=1; unset LLAMA_ARG_LOAD_MODE
all() { srun --overlap -N $NODES -w $H --ntasks-per-node=1 -c 48 "$@"; }
stop() { kill -TERM $1 2>/dev/null; for i in $(seq 60); do kill -0 $1 2>/dev/null || return; sleep 1; done; kill -INT $1; sleep 0.3; kill -INT $1; sleep 10; kill -KILL $1 2>/dev/null; }
all bash -c "find /tmp/$USER -maxdepth 1 -name 'prod-*' -mmin +60 ! -name 'prod-$SLURM_JOB_ID*' -exec rm -rf {} + 2>/dev/null; mkdir -p $L/c $L/bin && cp $B/bin/llama-server $L/bin/ && { cp $B/state-send $L/bin/ 2>/dev/null; true; } && { cp $B/bin/*.so* $B/lib/*.so* $L/bin/ 2>/dev/null; true; }" || { echo "== cannot copy the programs"; exit 1; }   # a private copy: the test loop rebuilds in place
KEYF=$R/key; PR=; GI=
if [ $CARDS -gt 0 ]; then echo "$(date +%T) waiting for the GPU side"; for i in $(seq 7200); do [ -e $R/gpu ] && break; sleep 1; done; [ -e $R/gpu ] || { echo "== it did not come"; exit 1; }
  GI=$(cat $R/gpu.ips); srun --overlap -N $NODES -w $H --ntasks-per-node=1 -c 48 $L/bin/state-send recv 18095 $L $GI > $R/recv.log 2>&1 & PR=$!
elif [ -s $HOME/.srv-qwen4.key ] && [ -z "${PROD_TEST:-}" ]; then KEYF=$HOME/.srv-qwen4.key; elif [ ! -s $KEYF ]; then head -c 16 /dev/urandom | od -An -tx1 | tr -d ' \n' > $KEYF; fi
export LLAMA_API_KEY=$(head -n 1 $KEYF | tr -d ' \r\n') PD_KEY=; PD_KEY=$LLAMA_API_KEY
FILE=$MODEL
# states of prompts that other nodes (PROD_RECV=h0,h1,..) have read
[ -z "${PROD_RECV:-}" ] || { srun --overlap -N $NODES -w $H --ntasks-per-node=1 -c 48 $L/bin/state-send recv 18095 $L $PROD_RECV > $R/recv.log 2>&1 & PR=$!; }
if [ $MODE = tp ] && [ "${CUT:-}" = load ]; then XENV="$XENV TP_HOSTS=$H PIPE_LINK=verbs"   # every node reads its share of the whole file (qwen4exp)
elif [ $MODE = tp ]; then
  clang++ -O2 -mcpu=a64fx -std=c++17 -Iggml/include a64fx/tools/tp-split.cpp $(for k in 1 2; do echo $B/ggml/src/libggml.a $B/ggml/src/libggml-cpu.a $B/ggml/src/libggml-base.a; done) -fopenmp -ldl -lm $([ -e /usr/lib64/libibverbs.so ] && echo -libverbs) -o $R/tps || exit 1
  all bash -c "$R/tps $MODEL $L/m $NODES \$SLURM_PROCID > $L/split.log 2>&1" || { echo "== the file could not be split"; exit 1; }; FILE=$L/m-tp0of$NODES.gguf; XENV="$XENV TP_HOSTS=$H PIPE_LINK=verbs"
elif [ $MODE = pipe ]; then XENV="$XENV PIPE_HOSTS=$H PIPE_CUTS=$CUTS PIPE_LINK=verbs"; [ -n "$DRAFT" ] && XENV="$XENV PIPE_DSPARK=$DRAFT"; fi
GB=$(all df -BG --output=avail /tmp | awk '/G/{gsub("G",""); if (!m || $1 < m) m = $1} END{print int(m * 0.8)}'); [ "$GB" -gt 400 ] && GB=400
printf '#!/bin/bash\n# the tables read by row (n-grams) go to the SSD once, on the nodes that hold them\ncase ",%s," in *,all,*|*,$SLURM_PROCID,*) mkdir -p /tmp/$USER/llama-stage; export LLAMA_STAGE_DIR=/tmp/$USER/llama-stage ;; *) unset LLAMA_STAGE_DIR ;; esac\nexec "$@"\n' "$STAGE" > $R/w.sh; chmod +x $R/w.sh
# (srun itself in the background, not the function: a signal has to reach it)
[ -n "${PROD_TEST:-}" ] && [ $MODE = pipe ] && XENV="PIPE_TRACE=2 $XENV"   # seconds in which a stage computed much slower than before, with the busiest programs of its node
up() { srun --overlap -N $NODES -w $H --ntasks-per-node=1 -c 48 -K -l env MALLOC_ARENA_MAX=2 GGML_SDOT_NUMA_MOVE=1 GGML_MLOCK_BUFFERS=64 LD_LIBRARY_PATH=$L/bin LLAMA_CACHE_DISK=$L/c LLAMA_CACHE_DISK_MIB=$((GB * 1000)) $XENV $R/w.sh $L/bin/llama-server -m $FILE -t 48 -C 0xFFFFFFFFFFFF --cpu-strict 1 --poll 100 -fa on -lzm auto -lm $LOAD \
    -c $CTX -b $UB -ub $UB -np $USERS $KV --cache-ram ${PROD_CRAM:-$CRAM} --ctx-checkpoints ${PROD_CKPT:-$CKPT} --jinja --alias ${NAME%%-*} --slot-save-path $L/ --host 0.0.0.0 --port $PORT --threads-http 24 $ARGS > $R/server.log 2>&1 & PB=$!
  local hs=${HL[0]} h r; [ $MODE = each ] && hs=${HL[*]}
  for h in $hs; do r=0; for i in $(seq 1800); do [ "$(curl --noproxy '*' -s -m 5 -o /dev/null -w '%{http_code}' http://$h:$PORT/health)" = 200 ] && { r=1; break; }; kill -0 $PB 2>/dev/null || break; sleep 1; done; [ $r = 1 ] || { echo "== no server on $h"; grep -hE "GGML_ASSERT|GGML_ABORT|terminate called|what\(\)|SIG[A-Z]+|error:|failed to|^[0-9]*: *#[0-9]+ .*(ggml|llama|server|common|sdot|std::)" $R/server.log | grep -v "Bearer" | head -n 30 | cut -c1-220; tail -n 8 $R/server.log | cut -c1-200; return 1; }; done; }
# one slow node holds up all of them
if [ $NODES -gt 1 ] && clang++ -Ofast -mcpu=a64fx -fopenmp a64fx/tools/node-speed.cpp -o $R/node-speed 2>/dev/null; then
  all $R/node-speed 2>/dev/null | sort -V > $R/speeds; awk '{m[NR] = $2; c[NR] = $3; n[NR] = $1; x = x < $2 ? $2 : x; y = y < $3 ? $3 : y} END{for (i = 1; i <= NR; i++) {o = o " " n[i] "=" m[i] "/" c[i]; if (m[i] < 0.9 * x || c[i] < 0.9 * y) w = w " " n[i]} print "   memory GB/s / arithmetic:" o; if (w != "") print "   SLOW NODES:" w}' $R/speeds; fi
echo "$(date +%T) $NAME on $NODES node(s): $H"; up || { touch $R/gone; exit 1; }
# the start that copies the tables to the SSD leaves the node's memory full of the file's pages, and the weights end up on the wrong memory banks: the same server wrote 70 tok/s after it and 82 after a second start (s053)
if [ -z "${PROD_NORESTART:-}" ] && grep -q "LLAMA_STAGE: staged" $R/server.log; then echo "$(date +%T) the tables are on the SSD now: starting once more"; stop $PB; up || { touch $R/gone; exit 1; }; fi
AV=$(all awk '/MemAvailable/{printf "%.1f\n", $2 / 1048576}' /proc/meminfo | sort -n | paste -sd' '); echo "$(date +%T) ready after $SECONDS s, GB left $AV"
# what the network card and the kernel's memory management counted while the server ran (written at the end, differences only)
CT='echo "$(hostname -s) $(for f in /sys/class/infiniband/*/ports/1/hw_counters/* /sys/class/infiniband/*/ports/1/counters/*{error,discard,wait,downed}*; do [ -r $f ] && case $f in *lifespan*) ;; *) echo "${f##*/}=$(cat $f 2>/dev/null)" ;; esac; done | sort -u | paste -sd" ") $(grep -E "^(pgscan_direct|pgscan_kswapd|pswpin|pswpout|allocstall_normal|compact_stall|pgmajfault|numa_hint_faults|pgmigrate_success) " /proc/vmstat | tr " " "=" | paste -sd" ")"'
all bash -c "$CT" > $R/count0 2>/dev/null
sep=,; [ $MODE = each ] || sep=+; for h in ${HL[@]}; do srun --overlap -N 1 -w $h --ntasks-per-node=1 bash -c 'hostname -I | cut -d" " -f1'; done | paste -sd$sep > $R/d.hosts; echo $GB > $R/d.gb; A=$(cut -d$sep -f1 $R/d.hosts); touch $R/d
[ $CARDS = 0 ] && { echo "ready: http://$A:$PORT/v1 (model ${NAME%%-*}); key: first line of $KEYF; stop: touch $R/stop"; } | tee $R/info
if [ -n "${PROD_TEST:-}" ] && [ $CARDS = 0 ] && [ -z "${PROD_HOLD:-}" ]; then export CHAT_KW=$KW; n=1; [ $USERS -ge 2 ] && n=1,2; [ $USERS -ge 4 ] && n=1,2,4; [ $USERS -ge 8 ] && n=1,2,4,8; [ $USERS -ge 32 ] && n=1,2,4,8,16,32; n=${PROD_AT:-$n}
  [ -z "${PROD_ASK:-}" ] || for q in "What is the capital of Japan, and what is it known for? Answer in two sentences." "Write a Python function that returns the n-th Fibonacci number, with a test." "A train leaves at 9:40 and arrives at 13:05. How long is the trip? Explain briefly."; do
    curl --noproxy '*' -s -m 300 -H "Authorization: Bearer $PD_KEY" http://127.0.0.1:$PORT/v1/chat/completions -d "$(python3 -c 'import json,sys; print(json.dumps(dict(messages=[dict(role="user",content=sys.argv[1])],temperature=0,max_tokens=250,chat_template_kwargs=json.loads(sys.argv[2]))))' "$q" "$KW")" | python3 -c 'import json,sys; j=json.load(sys.stdin); print("   ANSWER", repr(j["choices"][0]["message"]["content"])[:700], "%.1f tok/s" % j["timings"]["predicted_per_second"])'; done
  [ -z "${PROD_PROBE:-}" ] || timeout -s KILL 900 python3 a64fx/tools/probe.py http://127.0.0.1:$PORT "$PROD_PROBE" ${PROD_PROBE_N:-200} 2>&1 | tail -n 2   # accuracy of reading against another run
  timeout -s KILL 900 python3 a64fx/tools/at-once.py http://127.0.0.1:$PORT $n ${PROD_MODES:-code} 0 300 2>&1 | cut -c1-200
  timeout -s KILL ${PROD_WT:-1500} python3 a64fx/tools/window-chat.py http://127.0.0.1:$PORT "$NAME" ${PROD_DEPTHS:-8192,${PROD_DEPTH:-32768}} 200 2>&1 | grep -E "WIN|rror" | cut -c1-240; touch $R/stop; fi
T1=$((SECONDS + ${PROD_MIN:-1000000} * 60)); n=0
while [ $SECONDS -lt $T1 ] && [ ! -e $R/stop ]; do sleep 2; kill -0 $PB 2>/dev/null && continue; wait $PB; n=$((n + 1)); echo "$(date '+%F %T') the server ended, start $n"; [ $n -le 20 ] && up || break; done
all bash -c "$CT" > $R/count1 2>/dev/null; awk '{for (i = 2; i <= NF; i++) {split($i, a, "="); if (FNR == NR) v[$1 a[1]] = a[2]; else if (a[2] - v[$1 a[1]] > 0) o[$1] = o[$1] " " a[1] "=" a[2] - v[$1 a[1]]}} END{for (h in o) print "   counted on " h ":" o[h]}' $R/count0 $R/count1 | cut -c1-600
grep -h "ggml-xgroup: round" $R/server.log | sed 's/^/   /' | head -8
[ -n "${PROD_TEST:-}" ] && grep -h "TRACE" $R/server.log | awk '{k = $0 ~ /busiest/ ? "b" : "s"; if (n[k]++ < (k == "b" ? 6 : 14)) print "   " $0}' | sed "s/${USER:-none}//g" | cut -c1-330
stop $PB; [ -n "$PR" ] && kill $PR 2>/dev/null; echo "   errors in the server's log: $(grep -ciE 'GGML_ASSERT|abort|failed to' $R/server.log)"; all rm -rf $L; rm -f $R/d $R/gone; [ $CARDS = 0 ] && rm -f $R/stop; echo "$(date '+%F %T') stopped"

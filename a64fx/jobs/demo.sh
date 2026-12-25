#!/bin/bash
# Login-node side of a64fx/tools/demo.ps1 (Open WebUI on a laptop, llama-server on one FX700 node).
#   demo.sh start [hours=8]   submit serve.sh, or reuse a running one; wait until it answers; last line on stdout:
#                             DEMO <address> <port> <key> <job> <end time>
#   demo.sh status | stop
#   demo.sh book <begin> <end>   e.g. 2026-12-25T08:30 2026-12-25T12:15: a server job for later (job name srv-demo), prints its id.
#                             "start" uses it once its time has come; before that, "start" and "stop" leave it alone
# Progress goes to stderr. The key is only on that one line.
INFO=$HOME/srv-qwen4.info; NAME=srv-qwen4
BOOK=srv-demo
# a booked job that runs (or waits for a node after its begin time), else one submitted by "start"
job() {
  { squeue -h -u "$USER" -n $BOOK -t PD,CF,R -o '%i %r' | grep -v BeginTime; squeue -h -u "$USER" -n $NAME -t PD,CF,R -o '%i %r'; } | awk 'NR == 1 { print $1 }'
}
case "${1:-start}" in
stop)   scancel -u "$USER" -n $NAME; scancel -u "$USER" -n $BOOK -t R; scancel -u "$USER" -n $BOOK -t CF; echo "server stopped" >&2 ;;
status) squeue -u "$USER" -n $NAME,$BOOK -o '%.10i %.10j %.10T %.10M %.10l %.20S %R'; grep -v -i "key\|Bearer" "$INFO" 2>/dev/null | head -n 3 ;;
book)
  T0=$(date -d "$2" +%s) && T1=$(date -d "$3" +%s) && [ $T1 -gt $T0 ] && [ $T1 -gt "$(date +%s)" ] || { echo "book: bad times" >&2; exit 1; }
  scancel -u "$USER" -n $BOOK -t PD   # a new booking replaces one that has not started
  SERVE_UNTIL=$T1 PORT=28080 sbatch --parsable -J $BOOK --begin="$2" -t $(((T1 - T0) / 60 + 10)) "$HOME/llama-sdot/a64fx/jobs/serve.sh" ;;
start)
  H=${2:-8}; J=$(job)
  if [ -n "$J" ]; then echo "using the server job that is already there: $J" >&2
  else
    MIN=$((H * 60))
    # the partition's time limit ([d-]h:m:s or infinite)
    L=$(sinfo -h -p fx700 -o '%l' | head -n1)
    LM=$(echo "$L" | awk '{ if ($0 !~ /[0-9]/) { print 0; exit } d = 0; t = $0; if (split($0, a, "-") == 2) { d = a[1]; t = a[2] } n = split(t, b, ":")
         if (n == 3) m = b[1] * 60 + b[2]; else if (n == 2) m = b[1]; else m = b[1]; print d * 1440 + m }')
    if [ "${LM:-0}" -gt 0 ] && [ $((MIN + 15)) -gt "$LM" ]; then MIN=$((LM - 15)); echo "partition limit $L: serving $MIN minutes" >&2; fi
    # a build job of the loop may be rewriting the binaries that serve.sh copies: start after it
    BLD=$(squeue -h -u "$USER" -n sdot-build -t PD,CF,R -o '%i' | paste -sd:); DEP=""
    [ -z "$BLD" ] || { DEP="--dependency=afterany:$BLD"; echo "a build is under way (job $BLD); the server starts after it" >&2; }
    J=$(SERVE_MIN=$MIN PORT=28080 sbatch --parsable $DEP -t $((MIN + 15)) "$HOME/llama-sdot/a64fx/jobs/serve.sh") || { echo "sbatch failed" >&2; exit 1; }
    J=${J%%;*}; echo "submitted job $J for $MIN minutes" >&2
  fi
  last=""
  while :; do
    if grep -q "READY on .*, job $J," "$INFO" 2>/dev/null; then break; fi
    st=$(squeue -h -j "$J" -o '%T %R' 2>/dev/null)
    [ -n "$st" ] || { sleep 3; grep -q "READY on .*, job $J," "$INFO" && break; echo "job $J ended before the server was ready:" >&2; tail -n 5 "$HOME/srv-qwen4-$J.log" >&2; exit 1; }
    [ "$st" = "$last" ] || { echo "$(date +%H:%M:%S) job $J: $st" >&2; last=$st; }
    sleep 3
  done
  # the address that answers from here: the tunnel goes through a login node
  NODE=$(sed -n 's/^llama-server READY on \([^ ]*\) .*/\1/p' "$INFO"); PT=$(sed -n 's/^llama-server READY on [^ ]* ([^)]*:\([0-9]*\)).*/\1/p' "$INFO"); A=""
  for a in $(sed -n 's/^addresses: //p' "$INFO") "$NODE"; do
    [ "$(curl --noproxy '*' -s -m 5 -o /dev/null -w '%{http_code}' "http://$a:$PT/health")" = 200 ] && { A=$a; break; }
    echo "no answer from $a:$PT" >&2
  done
  [ -n "$A" ] || { echo "the server runs on $NODE but this login node cannot reach it" >&2; exit 1; }
  KEY=$(sed -n 's/^API key: //p' "$INFO"); END=$(sed -n 's/^llama-server READY.*until about \([0-9:]*\).*/\1/p' "$INFO")
  echo "DEMO $A $PT $KEY $J $END" ;;
*) echo "usage: demo.sh start [hours] | book <begin> <end> | status | stop" >&2; exit 1 ;;
esac

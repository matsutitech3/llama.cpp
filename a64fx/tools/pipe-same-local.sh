# pipe-same.py on this machine: pipe-same-local.sh 1|3 stages, ENV [ARGS]
B=/home/claude/build-x86/bin; N=$1; A="-m ${M:-/tmp/m3.gguf} -c 65536 -b 512 -ub 512 -np 16 -kvu -lm none --cache-ram 0 --host 127.0.0.1 -t 1 --no-webui $3"; P=()
if [ $N = 1 ]; then env $2 $B/llama-server $A --port 18090 > /tmp/m3.p0.log 2>&1 & P+=($!); else for s in 0 1 2; do env $2 PIPE_STAGE=$s PIPE_HOSTS=127.0.0.1,127.0.0.1,127.0.0.1 PIPE_CUTS=2,4 PIPE_LINK=tcp PIPE_PORT=29700 $B/llama-server $A --port 1809$s > /tmp/m3.p$s.log 2>&1 & P+=($!); done; fi
for i in $(seq 60); do [ "$(curl --noproxy '*' -s -o /dev/null -w '%{http_code}' http://127.0.0.1:18090/health)" = 200 ] && break; sleep 1; done
python3 $(dirname "$0")/pipe-same.py http://127.0.0.1:18090
kill -9 "${P[@]}"; wait 2>/dev/null

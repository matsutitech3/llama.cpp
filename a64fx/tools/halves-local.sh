# writers in stages of several nodes (PIPE_TP): 2 stages x 3 nodes of a toy model against one group of 3 (TP_HOSTS) and one server: the same answers, alone and 4 at once; then states of a reading pipeline
M=${M:-/tmp/m3.gguf}; B=${B:-/home/claude/build-x86/bin}; A="-m $M -c 8192 -b 256 -ub 256 -np 4 -kvu --cache-ram 0 -lm none --host 127.0.0.1 -t 1 --no-webui"; P=(); rm -f /tmp/hv*.shm*
H3=127.0.0.1,127.0.0.1,127.0.0.1; H6=$H3,$H3; export OMP_WAIT_POLICY=passive PIPE_LINK=tcp
$B/llama-server $A --port 18300 > /tmp/hv.one.log 2>&1 & P+=($!)
for s in 0 1 2; do env TP_HOSTS=$H3 PIPE_STAGE=$s SLURM_PROCID=$s PIPE_PORT=29910 GGML_XG_SHM=/tmp/hvg.shm $B/llama-server $A --port 1831$s > /tmp/hv.g$s.log 2>&1 & P+=($!); done
for s in 0 1 2 3 4 5; do env $ENV2 PIPE_HOSTS=$H6 PIPE_TP=3 PIPE_CUTS=3 PIPE_STAGE=$s SLURM_PROCID=$s PIPE_PORT=29930 GGML_XG_SHM=/tmp/hvh.shm $B/llama-server $A --port 1832$s > /tmp/hv.h$s.log 2>&1 & P+=($!); done
for p in 18300 18310 18320; do for i in $(seq 90); do [ "$(curl --noproxy '*' -s -o /dev/null -w '%{http_code}' http://127.0.0.1:$p/health)" = 200 ] && break; sleep 1; done; done
python3 - <<'Y'
import json,os,urllib.request as U,random,threading,time
T_O=float(os.environ.get('T_O','100'))
op=U.build_opener(U.ProxyHandler({}))
def q(p,t,s,n=24):
    r=json.load(op.open(U.Request(f"http://127.0.0.1:{p}/completion",json.dumps(dict(prompt=t,n_predict=n,id_slot=s,temperature=0,cache_prompt=False,return_tokens=True,ignore_eos=True,n_probs=1)).encode(),{"Content-Type":"application/json"}),timeout=T_O)); return r["tokens"]
random.seed(3); T=[[random.randrange(3,90) for _ in range(random.randrange(5,700))] for _ in range(24)]
ref={p:[q(p,t,0) for t in T] for p in (18300,18310,18320)}
same=lambda a,b: sum(x==y for x,y in zip(a,b))
print("alone: halves = one server %d of %d, = one group %d; group = one server %d" % (same(ref[18320],ref[18300]),len(T),same(ref[18320],ref[18310]),same(ref[18310],ref[18300])))
for port,name in ((18300,"one server"),(18310,"one group"),(18320,"halves")):
    got=[None]*len(T); L=threading.Lock(); todo=list(range(len(T)))
    def user(s):
        while True:
            with L:
                if not todo: return
                k=todo.pop(0)
            got[k]=q(port,T[k],s)
    t=time.time(); th=[threading.Thread(target=user,args=(s,)) for s in range(4)]; [x.start() for x in th]; [x.join() for x in th]
    d=[next((i for i,(a,b) in enumerate(zip(x,y)) if a!=b),None) for x,y in zip(got,ref[port])]
    print("4 at once, %s: same as alone %d of %d, first differences at %s, %.1f s" % (name,same(got,ref[port]),len(T),[x for x in d if x is not None],time.time()-t))
Y
[ -n "$STACK" ] && for p in "${P[@]:4}"; do echo "== $p"; timeout 20 gdb -p $p -batch -ex 'thread apply 1 bt 12' 2>/dev/null | grep '^#' | cut -c1-140; done
kill -9 "${P[@]}" 2>/dev/null; wait 2>/dev/null; grep -hE "ASSERT|failed|pipeline: |PIPE_|error|does not" /tmp/hv.h?.log | sort | uniq -c | head -${SHOW:-14} | cut -c1-200

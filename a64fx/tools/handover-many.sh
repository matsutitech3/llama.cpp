# a state read by one server (PP=1) or a pipeline of 3 (PP=3), loaded by 3 tensor-parallel nodes: same tokens as the reader's own, nothing read again
PP=$1; shift; M=/tmp/m3.gguf; B=/home/claude/build-x86/bin; SV=/tmp/hosv/; rm -rf $SV; mkdir -p $SV; H3=127.0.0.1,127.0.0.1,127.0.0.1; A="-m $M -c 8192 -b 256 -ub 256 -np 4 -kvu --cache-ram 0 -lm none --host 127.0.0.1 -t 1 --no-webui --slot-save-path $SV"
export LLAMA_KEEP_PARTS=1; P=()
if [ $PP = 1 ]; then env $PENV $B/llama-server $A --port 18090 > /tmp/ho.p0.log 2>&1 & P+=($!); else for s in 0 1 2; do env $PENV PIPE_STAGE=$s PIPE_HOSTS=$H3 PIPE_CUTS=2,4 PIPE_LINK=tcp PIPE_PORT=29700 $B/llama-server $A --port 1809$s > /tmp/ho.p$s.log 2>&1 & P+=($!); done; fi
if [ -n "$HALVES" ]; then   # writers in 2 stages of 3 nodes
rm -f /tmp/hoxg.shm*; for s in 0 1 2 3 4 5; do env $DENV PIPE_HOSTS=$H3,$H3 PIPE_TP=3 PIPE_CUTS=2 PIPE_STAGE=$s SLURM_PROCID=$s PIPE_PORT=29810 PIPE_LINK=tcp GGML_XG_SHM=/tmp/hoxg.shm OMP_WAIT_POLICY=passive $B/llama-server $A --port 1819$s "$@" > /tmp/ho.d$s.log 2>&1 & P+=($!); done
else
rm -f /tmp/hoxg.shm; for s in 0 1 2; do env $DENV TP_HOSTS=$H3 PIPE_STAGE=$s SLURM_PROCID=$s PIPE_PORT=29810 PIPE_LINK=tcp GGML_XG_SHM=/tmp/hoxg.shm OMP_WAIT_POLICY=passive $B/llama-server $A --port 1819$s "$@" > /tmp/ho.d$s.log 2>&1 & P+=($!); done
fi
for p in 18090 18190; do for i in $(seq 90); do [ "$(curl --noproxy '*' -s -o /dev/null -w '%{http_code}' http://127.0.0.1:$p/health)" = 200 ] && break; sleep 1; done; done
python3 - <<'Y'
# many prompts at once: 4 slots read, state saved while the others read on; every answer must be the one that the writers give when they read alone
import json,urllib.request as U,random,threading,time,queue
op=U.build_opener(U.ProxyHandler({}))
def q(p,path,d): return json.load(op.open(U.Request(f"http://127.0.0.1:{p}{path}",json.dumps(d).encode(),{"Content-Type":"application/json"}),timeout=300))
random.seed(5); N=16; T=[[random.randrange(3,90) for _ in range(random.randrange(60,800))] for _ in range(N)]; c=dict(temperature=0,cache_prompt=True,return_tokens=True,ignore_eos=True); got={}; todo=queue.Queue(); [todo.put(i) for i in range(N)]; dl=threading.Lock()
def user(s):
    while True:
        try: k=todo.get_nowait()
        except queue.Empty: return
        t=T[k]; q(18090,"/completion",dict(prompt=t[:-1],n_predict=0,id_slot=s,**c)); r=q(18090,f"/slots/{s}?action=save",dict(filename=f"b{k}.bin")); assert r["n_saved"]==len(t)-1,(r,len(t))
        with dl: q(18190,"/slots/1?action=restore",dict(filename=f"b{k}.bin")); g=q(18190,"/completion",dict(prompt=t,n_predict=16,id_slot=1,**c)); got[k]=(g["tokens"],g["timings"]["prompt_n"])
t0=time.time(); th=[threading.Thread(target=user,args=(s,)) for s in range(4)]; [x.start() for x in th]; [x.join() for x in th]; t1=time.time()
ok=sum(q(18190,"/completion",dict(prompt=T[k],n_predict=16,id_slot=0,**dict(c,cache_prompt=False)))["tokens"]==got[k][0] for k in got)
print("differ at", {k: next((i for i,(x,y) in enumerate(zip(got[k][0], q(18190,"/completion",dict(prompt=T[k],n_predict=16,id_slot=0,**dict(c,cache_prompt=False)))["tokens"])) if x!=y), None) for k in got if got[k][0]!=q(18190,"/completion",dict(prompt=T[k],n_predict=16,id_slot=0,**dict(c,cache_prompt=False)))["tokens"]})
print("at once: %d of %d prompts answered, %d with the same tokens, read again %s, %.1f s"%(len(got),N,ok,sorted({g[1] for g in got.values()}),t1-t0))
Y
kill -9 "${P[@]}" 2>/dev/null; wait 2>/dev/null; grep -hE "mismatch|cannot|not belong|ASSERT|failed" /tmp/ho.d?.log /tmp/ho.p?.log | sort | uniq -c | head

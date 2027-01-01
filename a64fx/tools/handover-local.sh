# a state read by one server (PP=1) or a pipeline of 3 (PP=3), loaded by 3 tensor-parallel nodes: same tokens as the reader's own, nothing read again
PP=$1; shift; M=/tmp/m3.gguf; B=/home/claude/build-x86/bin; SV=/tmp/hosv/; rm -rf $SV; mkdir -p $SV; H3=127.0.0.1,127.0.0.1,127.0.0.1; A="-m $M -c 4096 -b 256 -ub 256 -np 2 -kvu -lm none --host 127.0.0.1 -t 1 --no-webui --slot-save-path $SV"
export LLAMA_KEEP_PARTS=1; P=()
if [ $PP = 1 ]; then env $PENV $B/llama-server $A --port 18090 > /tmp/ho.p0.log 2>&1 & P+=($!); else for s in 0 1 2; do env $PENV PIPE_STAGE=$s PIPE_HOSTS=$H3 PIPE_CUTS=2,4 PIPE_LINK=tcp PIPE_PORT=29700 $B/llama-server $A --port 1809$s > /tmp/ho.p$s.log 2>&1 & P+=($!); done; fi
rm -f /tmp/hoxg.shm; for s in 0 1 2; do env $DENV TP_HOSTS=$H3 PIPE_STAGE=$s SLURM_PROCID=$s PIPE_PORT=29810 PIPE_LINK=tcp GGML_XG_SHM=/tmp/hoxg.shm OMP_WAIT_POLICY=passive $B/llama-server $A --port 1819$s "$@" > /tmp/ho.d$s.log 2>&1 & P+=($!); done
for p in 18090 18190; do for i in $(seq 90); do [ "$(curl --noproxy '*' -s -o /dev/null -w '%{http_code}' http://127.0.0.1:$p/health)" = 200 ] && break; sleep 1; done; done
python3 - <<'Y'
import json,urllib.request as U,random
def q(p,path,d): return json.load(U.urlopen(U.Request(f"http://127.0.0.1:{p}{path}",json.dumps(d).encode(),{"Content-Type":"application/json"}),timeout=300))
random.seed(3)
for k,n in enumerate((300,700,77)):
    t=[random.randrange(3,90) for _ in range(n)]; c=dict(temperature=0,cache_prompt=True,return_tokens=True,ignore_eos=True)
    q(18090,"/completion",dict(prompt=t[:-1],n_predict=0,id_slot=0,**c)); print("saved",q(18090,"/slots/0?action=save",dict(filename=f"a{k}.bin")).get("n_saved"))
    w=q(18090,"/completion",dict(prompt=t,n_predict=24,id_slot=0,**c)); 
    try: r=q(18190,"/slots/1?action=restore",dict(filename=f"a{k}.bin")); print("restored",r.get("n_restored"))
    except Exception as e: print("restore failed",e.read()[:200])
    g=q(18190,"/completion",dict(prompt=t,n_predict=24,id_slot=1,**c)); own=q(18190,"/completion",dict(prompt=t,n_predict=24,id_slot=0,**dict(c,cache_prompt=False)))
    eq=lambda a,b: next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),24)
    print("same tokens as the reader: %d of 24, tokens read %d; the nodes' own reading: %d of 24"%(eq(g["tokens"],w["tokens"]),g["timings"]["prompt_n"],eq(own["tokens"],w["tokens"])))
Y
kill -9 "${P[@]}" 2>/dev/null; wait 2>/dev/null; grep -hE "mismatch|cannot|not belong|ASSERT|failed" /tmp/ho.d?.log /tmp/ho.p?.log | sort | uniq -c | head

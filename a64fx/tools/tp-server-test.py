# llama-server with tensor parallelism (TP_HOSTS) against one server, on one machine: same tokens, caches, two users, relaunch. Needs a small Muse model and its tp-split files (paths below)
import subprocess,os,time,json,urllib.request as U,sys,shutil
B='/home/claude/build-x86/bin/llama-server'; E=int(sys.argv[1]); D='/tmp/tp-server/cache'; 
def start(E,port,extra=[]):
    ps=[]
    try: os.remove('/tmp/tp-server/shm')
    except OSError: pass
    for r in range(E):
        env=dict(os.environ,OMP_WAIT_POLICY='passive',PIPE_LINK='tcp')
        m='/tmp/tiny/mg/muse.gguf'
        if E>1: env.update(TP_HOSTS=','.join(['127.0.0.1']*E),PIPE_STAGE=str(r),PIPE_PORT='29710',GGML_XG_SHM='/tmp/tp-server/shm'); m=f'/tmp/tp-server/h-tp0of{E}.gguf'
        env.update(LLAMA_CACHE_DISK=f'{D}{E}-{r}',LLAMA_CACHE_DISK_MIB='500')
        ps.append(subprocess.Popen([B,'-m',m,'-c','4096','-np','2','--kv-unified','-t','2','-b','256','-ub','128','--host','127.0.0.1','--port',str(port),'--cache-ram','64',*extra],env=env,stdout=open(f'/tmp/tp-server/s{E}-{r}.log','a'),stderr=subprocess.STDOUT))
    for i in range(120):
        try: U.urlopen(f'http://127.0.0.1:{port}/health',timeout=2); return ps
        except Exception: time.sleep(.5)
        if any(p.poll() is not None for p in ps): break
    print('not up'); [p.kill() for p in ps]; os.system(f'tail -5 /tmp/tp-server/s{E}-*.log'); sys.exit(1)
def ask(port,toks,n=24,slot=-1):
    r=U.Request(f'http://127.0.0.1:{port}/completion',json.dumps(dict(prompt=toks,n_predict=n,temperature=0,return_tokens=True,ignore_eos=True,cache_prompt=True,id_slot=slot)).encode(),{'Content-Type':'application/json'})
    j=json.load(U.urlopen(r,timeout=100)); return j['tokens'],j['timings']['prompt_n']
import random,concurrent.futures as F
random.seed(5); P=[[random.randrange(3,90) for _ in range(k)] for k in (300,410,520,77)]
def run(E,port,extra=['-md','/tmp/tiny/mg/df2.gguf','--spec-type','draft-dflash2','--spec-draft-n-max','5'] if len(sys.argv)>2 else []):
    for r in range(E): shutil.rmtree(f'{D}{E}-{r}',ignore_errors=True)
    ps=start(E,port,extra); out=[]
    out.append(ask(port,P[0])); out.append(ask(port,P[1])); out.append(ask(port,P[2])); out.append(ask(port,P[0]+P[3])); out.append(ask(port,P[1]+[5,6,7]))
    with F.ThreadPoolExecutor(4) as x: out+=list(x.map(lambda p:ask(port,p+[9]),P))
    ps[0].terminate(); [p.wait(60) for p in ps]; codes=[p.returncode for p in ps]
    ps=start(E,port,extra); out.append(ask(port,P[2]+[9,8])); ps[0].terminate(); [p.wait(60) for p in ps]
    return out,codes
a,_=run(1,8791,[]); b,c=run(E,8792)
for i,(x,y) in enumerate(zip(a,b)): print(i,'same' if x[0]==y[0] else 'DIFF %d'%next(k for k in range(24) if x[0][k]!=y[0][k]),'prompt tokens read',x[1],y[1])
print('exit codes',c)

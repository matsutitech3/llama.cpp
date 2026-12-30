import subprocess,os,sys,time,json,urllib.request as U,random,shutil
import os; B=os.environ.get('SERVER','build/bin/llama-server'); L='/tmp/pd-router-test'; shutil.rmtree(L,ignore_errors=True); os.makedirs(L); m=sys.argv[1]   # a small GGUF: P with a memory per slot, D with one for all, the router between them
env=dict(os.environ,OMP_WAIT_POLICY='passive',LLAMA_SLOT_CACHE='1',no_proxy='*'); ps=[]
for port,x in ((8811,['--no-kv-unified']),(8812,['--kv-unified'])): ps.append(subprocess.Popen([B,'-m',m,'-c','4096','-np','2','-t','2','--host','127.0.0.1','--port',str(port),'--cache-ram','64','--slot-save-path',L+'/',*x],env=env,stdout=open(f'/tmp/rt{port}.log','w'),stderr=subprocess.STDOUT))
def get(u): return U.build_opener(U.ProxyHandler({})).open(u,timeout=60)
for port in (8811,8812):
    for i in range(100):
        try: get(f'http://127.0.0.1:{port}/health'); break
        except Exception: time.sleep(.4)
print('caps',[json.load(get(f'http://127.0.0.1:{p}/props'))['default_generation_settings']['n_ctx'] for p in (8811,8812)])
r=subprocess.Popen([sys.executable,''+os.path.dirname(os.path.abspath(__file__))+'/pd-router.py','8813','http://127.0.0.1:8811','http://127.0.0.1:8812','127.0.0.1','0',L],env=dict(env,PD_REMOTE='1',PD_READ='0.0018,0.000036,0.01,0,20000',PD_POOL_P='4096',PD_PASS='10,5,0.03',PD_TPS='34'),stderr=open('/tmp/rt.log','w'))
time.sleep(3)
def ask(port,t,n=16):
    q=U.Request(f'http://127.0.0.1:{port}/completion',json.dumps(dict(prompt=t,n_predict=n,temperature=0,return_tokens=True,ignore_eos=True)).encode(),{'Content-Type':'application/json'}); j=json.load(get(q)); return j['tokens'],j['timings']['prompt_n']
random.seed(3)
try:
    for k in (700,900):
        p=[random.randrange(3,90) for _ in range(k)]; a=ask(8813,p); q=p+a[0]+[random.randrange(3,90) for _ in range(5)]; b=ask(8813,q); print(k,'D read',a[1],'follow-up',b[1])
        ps_=ask(8812,q); print('  same as D alone',ps_[0]==b[0])
finally: r.terminate(); [x.terminate() for x in ps]; [x.wait() for x in ps]

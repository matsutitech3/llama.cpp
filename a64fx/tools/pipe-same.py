#!/usr/bin/env python3
# Does a server give the same answers when it is busy as when it is not? pipe-same.py URL [PROMPTS] [AT ONCE]: each prompt alone, then all at once, greedy. A change of a log-probability of some 0.01 is rounding
# (other batches, other sums); much more is a fault: rows of two prompts in the wrong order between the stages showed up here only. PD_KEY
import os, sys
import json,random,threading,urllib.request as U
url=sys.argv[1]; N=int(sys.argv[2]) if len(sys.argv)>2 else 24; M=int(sys.argv[3]) if len(sys.argv)>3 else N; HI=int(os.environ.get('SAME_VOCAB','90'))
op=U.build_opener(U.ProxyHandler({})); random.seed(3)
def q(t):
    r=json.load(op.open(U.Request(url+"/completion",json.dumps(dict(prompt=t,n_predict=24,temperature=0,cache_prompt=False,return_tokens=True,ignore_eos=True,n_probs=40)).encode(),{"Content-Type":"application/json","Authorization":"Bearer "+os.environ.get("PD_KEY","")}),timeout=200)); return r["tokens"],[{x["id"]:x["logprob"] for x in c["top_logprobs"]} for c in r["completion_probabilities"]]
T=[[random.randrange(3,HI) for _ in range(random.randrange(30,900))] for _ in range(N)]; a=[q(t) for t in T]; b=[None]*N
gate=threading.Semaphore(M)
def f(i):
    with gate: b[i]=q(T[i])
th=[threading.Thread(target=f,args=(i,)) for i in range(N)]; [x.start() for x in th]; [x.join() for x in th]
d=[max(abs(x[1][0][k]-y[1][0][k]) for k in x[1][0] if k in y[1][0]) for x,y in zip(a,b)]; d2=[]
for x,y in zip(a,b):
    for i in range(1,24):
        if x[0][:i]!=y[0][:i]: break
        d2.append(max(abs(x[1][i][k]-y[1][i][k]) for k in x[1][i] if k in y[1][i]))
g=sorted((lambda v:v[0]-v[1])(sorted(x[1][0].values(),reverse=True)) for x in a)
print("same answers %d of %d, first token %d | change of a log-probability, first token: median %.4f max %.4f; later: %s | gap of the best two, median %.4f"%(sum(x[0]==y[0] for x,y in zip(a,b)),N,sum(x[0][0]==y[0][0] for x,y in zip(a,b)),sorted(d)[len(d)//2],max(d),"median %.4f max %.4f"%(sorted(d2)[len(d2)//2],max(d2)) if d2 else "-",g[len(g)//2]))

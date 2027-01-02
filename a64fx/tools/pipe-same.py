#!/usr/bin/env python3
# Does a server give the same answers when it is busy as when it is not? pipe-same.py URL [PROMPTS] [AT ONCE]: each prompt alone, then all at once, greedy. A change of a log-probability of some 0.01 is rounding
# (other batches, other sums); much more is a fault: rows of two prompts in the wrong order between the stages showed up here only. PD_KEY
import os, sys
import json,random,threading,urllib.request as U
url=sys.argv[1]; N=int(sys.argv[2]) if len(sys.argv)>2 else 24; M=int(sys.argv[3]) if len(sys.argv)>3 else N; HI=int(os.environ.get('SAME_VOCAB','90'))
op=U.build_opener(U.ProxyHandler({})); random.seed(3)
def q(t):
    r=json.load(op.open(U.Request(url+"/completion",json.dumps(dict(prompt=t,n_predict=24,temperature=0,cache_prompt=False,return_tokens=True,ignore_eos=True,n_probs=40)).encode(),{"Content-Type":"application/json","Authorization":"Bearer "+os.environ.get("PD_KEY","")}),timeout=200)); return r["tokens"],[{x["id"]:x["logprob"] for x in c["top_logprobs"]} for c in r["completion_probabilities"]]
W=open(os.environ['SAME_TEXT']).read().split() if os.environ.get('SAME_TEXT') else None
def tk(s): return json.load(op.open(U.Request(url+'/tokenize',json.dumps(dict(content=s)).encode(),{'Content-Type':'application/json','Authorization':'Bearer '+os.environ.get('PD_KEY','')}),timeout=600))['tokens']
T=[(lambda a,l:tk(' '.join(W[a:a+l])))(random.randrange(max(1,len(W)-800)),random.randrange(40,700)) if W else [random.randrange(3,HI) for _ in range(random.randrange(30,900))] for _ in range(N)]; a=[q(t) for t in T]; b=[None]*N
gate=threading.Semaphore(M)
def f(i):
    with gate: b[i]=q(T[i])
th=[threading.Thread(target=f,args=(i,)) for i in range(N)]; [x.start() for x in th]; [x.join() for x in th]
d=[max(abs(x[1][0][k]-y[1][0][k]) for k in x[1][0] if k in y[1][0]) for x,y in zip(a,b)]; d2=[]
for x,y in zip(a,b):
    for i in range(1,24):
        if x[0][:i]!=y[0][:i]: break
        d2.append(max(abs(x[1][i][k]-y[1][i][k]) for k in x[1][i] if k in y[1][i]))
# which one is right? the same places once more, read as part of a prompt (other kernels again): answers alone and answers under load should be equally far from that. KL over the candidates that both list
import math
def kl(p,q):
    k=[i for i in p if i in q]; zp=sum(math.exp(p[i]) for i in k); zq=sum(math.exp(q[i]) for i in k); return sum(math.exp(p[i])/zp*(p[i]-q[i]-math.log(zp)+math.log(zq)) for i in k)
def one(t): r=json.load(op.open(U.Request(url+"/completion",json.dumps(dict(prompt=t,n_predict=1,temperature=0,cache_prompt=False,n_probs=40)).encode(),{"Content-Type":"application/json","Authorization":"Bearer "+os.environ.get("PD_KEY","")}),timeout=600)); return {x["id"]:x["logprob"] for x in r["completion_probabilities"][0]["top_logprobs"]}
K=[[],[],[]]; top=[0,0,0]; n3=0
for t,x,y in list(zip(T,a,b))[:16]:
    for i in (1,6,15,23):
        if x[0][:i]!=y[0][:i]: break
        r=one(t+x[0][:i]); n3+=1
        for j,(u,v) in enumerate(((r,x[1][i]),(r,y[1][i]),(x[1][i],y[1][i]))): K[j].append(kl(u,v)); top[j]+=max(u,key=u.get)==max(v,key=v.get)
m=lambda v:"mean %.4f median %.4f max %.3f"%(sum(v)/len(v),sorted(v)[len(v)//2],max(v)) if v else "-"
print("KL at %d places | read as a prompt against alone: %s, same best %d | against under load: %s, same best %d | alone against under load: %s, same best %d"%(n3,m(K[0]),top[0],m(K[1]),top[1],m(K[2]),top[2]))
g=sorted((lambda v:v[0]-v[1])(sorted(x[1][0].values(),reverse=True)) for x in a)
print("same answers %d of %d, first token %d | change of a log-probability, first token: median %.4f max %.4f; later: %s | gap of the best two, median %.4f"%(sum(x[0]==y[0] for x,y in zip(a,b)),N,sum(x[0][0]==y[0][0] for x,y in zip(a,b)),sorted(d)[len(d)//2],max(d),"median %.4f max %.4f"%(sorted(d2)[len(d2)//2],max(d2)) if d2 else "-",g[len(g)//2]))

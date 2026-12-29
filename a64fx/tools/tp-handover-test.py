# one server reads the prompts and saves the state for two nodes; the tensor-parallel server loads it and goes on
import re
src=open('tp-server-test.py').read(); src=src[:src.index('def run(')]; import sys; sys.argv=['x','4']; exec(src)
import shutil,os; SV='/tmp/tp-server/sv/'; shutil.rmtree(SV,ignore_errors=True); os.makedirs(SV)
def slot(port,i,a,f):
    r=U.Request(f'http://127.0.0.1:{port}/slots/{i}?action={a}',json.dumps(dict(filename=f)).encode(),{'Content-Type':'application/json'}); return json.load(U.urlopen(r,timeout=60))
X=['--slot-save-path',SV]; ref=start(1,8791,X); want=[ask(8791,p,24,0) for p in P[:3]]; ref[0].terminate(); ref[0].wait()
os.environ['LLAMA_STATE_TP']='4'; one=start(1,8791,X)
for k,p in enumerate(P[:3]): ask(8791,p[:-1],0,0); print(slot(8791,0,'save',f'a{k}.bin'))
one[0].terminate(); one[0].wait(); del os.environ['LLAMA_STATE_TP']; os.system('ls -l '+SV)
two=start(4,8792,X)
for k,p in enumerate(P[:3]):
    print(slot(8792,1,'restore',f'a{k}.bin').get('n_restored')); r=ask(8792,p,24,1); print('same' if r[0]==want[k][0] else 'DIFFERENT','tokens read',r[1])
two[0].terminate(); [q.wait() for q in two]

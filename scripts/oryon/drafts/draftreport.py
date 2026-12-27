# Prints one table per benchmark set: speed against the run without drafts, mean of both rounds. Verdict: +1.5% overall, prompt speed within 5%.
import csv,sys,os,statistics as st
root=sys.argv[1]
f=lambda x: float(x) if x not in ('',None) else None
for s in 'main vocab depth copy gpu long users dense-qwen38 dense-muse'.split():
    p=f'{root}/drafts-{s}{"-smoke" if len(sys.argv)>2 else ""}/result.csv'
    if not os.path.exists(p): continue
    R=[r for r in csv.DictReader(open(p,encoding='utf-8-sig',errors='replace')) if r.get('tg')]
    if not R: continue
    C=list(dict.fromkeys(r['cfg'] for r in R)); P=list(dict.fromkeys(r['prompt'] for r in R)); C.sort(key=lambda c:c!='none')
    g=lambda c,q,k:[v for r in R if r['cfg']==c and r['prompt']==q for v in [f(r[k])] if v is not None]
    print(f'\n== {s}  (rounds {sorted(set(r["round"] for r in R))}), tok/s, share of drafts accepted'); print(f'{"":17s}'+''.join(f'{q:>13s}' for q in P)+f'{"overall":>10s}{"prompt":>9s}{"spread":>8s}')
    for c in C:
        cells=[];rat=[];pr=[];sp=[]
        for q in P:
            t=g(c,q,'tg'); b=g('none',q,'tg')
            if not t: cells.append(f'{"-":>13s}'); continue
            d=sum(g(c,q,'drafted')); a=sum(g(c,q,'accepted')); cells.append(f'{st.mean(t):7.1f} {f"{100*a/d:3.0f}%" if d else "":>5s}'); sp.append((max(t)-min(t))/st.mean(t))
            if b: rat.append(st.mean(b)/st.mean(t))   # time ratio, so slow prompts count as they do in use
            pp,bp=g(c,q,'pp'),g('none',q,'pp')
            if pp and bp and s!='users': pr.append(st.mean(pp)/st.mean(bp))
        o=len(rat)/sum(rat)-1 if rat else 0; pq=st.mean(pr)-1 if pr else 0
        v='' if c=='none' else ('  KEEP' if o>=.015 and pq>-.05 and len(rat)==len(P) else '  no'); print(f'{c:17s}'+''.join(cells)+f'{100*o:+9.1f}%{100*pq:+8.0f}%{100*max(sp or [0]):7.0f}%{v}')
    if s=='users':
        print('  total tok/s over all chats, prompts included:',{c:[round(st.mean(g(c,q,"pp")),1) for q in P] for c in C})
    h=[f(r['hottest']) for r in R]; print(f'  hottest sensor {max(x for x in h if x is not None):.0f} C')

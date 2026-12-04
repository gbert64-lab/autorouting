import sys; sys.path.insert(0,'.'); import sim, engine as E, json, numpy as np, pickle
G=json.load(open('genome.json')); res={}
def score(lbl):
    S=sim.prep_sig(G); out={}
    for a,b_ in (('2026-06-08','2026-09-30'),('2026-10-01','2026-11-19'),('2026-11-20','2026-11-30')):
        tr,eq,_=sim.run(G,a,b_,12,book=False,start_eq=0,S=S); o,_=sim.summarize(tr,eq,0,a,b_,''); out[a]=(o['net'],o['trades'],o['t_daily'])
    tr,eq,_=sim.run(G,'2026-06-03','2026-11-19',12,book=True,S=S); o,_=sim.summarize(tr,eq,500,'2026-06-03','2026-11-19',''); out['book_end_Nov19']=(o['end'],o['trades'])
    print(lbl,out,flush=True); res[lbl]=out
E.NANMINMAX='ignore'; score('nan_minmax_ignore'); E.NANMINMAX='propagate'
for g in (56,57,59,60):
    E.STEP=g*60; b,f=E.load(); M={}
    for t in E.TK:
        x=b[b.ticker==t].sort_values('bend').reset_index(drop=True); fr=f[f.ticker==t]
        FX,mid=E.features(x,fr)
        M[t]=dict(x=x,FX=FX,mid=mid,days=np.array([E.et_day(v) for v in x.bend]),fdays=set(E.et_day(v) for v in fr.fts),fr=fr.sort_values('fts'))
    sim.M=M; score(f'grain{g}')
json.dump(res,open('sens.json','w'),indent=1)

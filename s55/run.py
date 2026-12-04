import sys, json, numpy as np, pandas as pd, pickle, os
sys.path.insert(0,'.'); import engine as E
G=json.load(open('genome.json'))
if os.path.exists('prep.pkl'): b,f,M=pickle.load(open('prep.pkl','rb'))
else:
    b,f=E.load(); M={}
    for t in E.TK:
        x=b[b.ticker==t].sort_values('bend').reset_index(drop=True); fr=f[f.ticker==t]
        FX,mid=E.features(x,fr)
        days=np.array([E.et_day(v) for v in x.bend])
        fdays=set(E.et_day(v) for v in fr.fts)
        M[t]=dict(x=x,FX=FX,mid=mid,days=days,fdays=fdays,fr=fr.sort_values('fts'))
    pickle.dump((b,f,M),open('prep.pkl','wb'))
print('prep done',{t:len(M[t]['x']) for t in M})

import sys; sys.path.insert(0,'.'); from sim import *
G=json.load(open('genome.json')); S=prep_sig(G)
for t in E.TK:
    L,Sh,X,sz=S[t]; print(t,'L%.3f S%.3f X%.3f both%.3f sz3%.3f'%(L.mean(),Sh.mean(),X.mean(),(L&Sh).mean(),(sz==3).mean()))
tr,eq,cash=run(G,'2026-06-03','2026-11-19',12,book=True,S=S)
o,_=summarize(tr,eq,500,'2026-06-03','2026-11-19','book Jun3-Nov19 12bp'); print(o)
print('fills',2*len(tr)); print(tr.groupby(['side']).net.agg(['count','sum']))
tr2,eq2,c2=run(G,'2026-10-01','2026-11-19',12,book=False,start_eq=0,S=S)
print('permarket heldout net',round(tr2.net.sum(),2),'n',len(tr2),'fees',round(tr2.fees.sum(),2),'fund',round(tr2.funding.sum(),2),'liq',(tr2.reason=='liq').sum())
for a,b_ in (('2026-10-01','2026-10-25'),('2026-10-26','2026-11-19'),('2026-06-08','2026-08-06'),('2026-06-08','2026-09-30')):
    t3,_,_=run(G,a,b_,12,book=False,start_eq=0,S=S); print(a,b_,round(t3.net.sum(),2),len(t3))

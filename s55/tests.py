import sys; sys.path.insert(0,'.'); from sim import *
import copy
G=json.load(open('genome.json')); S=prep_sig(G)
# blind short baseline: same engine, same sizing (mult 3), max hold 168, cooldown 0
B={t:(np.zeros_like(v[0]),np.ones_like(v[1]),np.zeros_like(v[2]),np.full_like(v[3],3.0)) for t,v in S.items()}
W={'train Jun8-Sep30':('2026-06-08','2026-09-30'),'heldout Oct1-Nov19':('2026-10-01','2026-11-19'),
   'outside Nov20-30':('2026-11-20','2026-11-30'),'full Jun3-Nov30':('2026-06-03','2026-11-30')}
R={}
for fee in (12,4):
    for wn,(a,b_) in W.items():
        for nm,SS,cool in (('genome',S,24),('blindshort',B,0)):
            tr,eq,_=run(G,a,b_,fee,book=True,S=SS,cool=cool)
            o,daily=summarize(tr,eq,500,a,b_,f'book {nm} {wn} {fee}bp'); R[o['label']]=o; print(o)
            if nm=='genome' and wn.startswith('full') : tr.to_csv(f'trades_book_{fee}bp.csv',index=False); daily.to_csv(f'daily_book_{fee}bp.csv')
            if nm=='blindshort' and wn.startswith('full') : daily.to_csv(f'daily_blindshort_{fee}bp.csv')
            tr,eq,_=run(G,a,b_,fee,book=False,start_eq=0,S=SS,cool=cool)
            o,daily=summarize(tr,eq,0,a,b_,f'permkt {nm} {wn} {fee}bp'); R[o['label']]=o; print(o)
            if nm=='genome' and fee==12:
                pc=tr.groupby('mkt').net.agg(['count','sum']).round(2); R[f'percoin {wn}']=pc.to_dict()
                if wn.startswith('full'): tr.to_csv('trades_permkt_12bp.csv',index=False)
json.dump(R,open('tests.json','w'),indent=1,default=str)

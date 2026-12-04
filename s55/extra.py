import sys; sys.path.insert(0,'.'); from sim import *
G=json.load(open('genome.json')); S=prep_sig(G)
out={}
for a,b_ in (('2026-08-07','2026-09-30'),('2026-08-07','2026-11-30')):
    tr,eq,_=run(G,a,b_,12,book=False,start_eq=0,S=S); o,_=summarize(tr,eq,0,a,b_,f'permkt {a}..{b_}'); print(o); out[o['label']]=o
tr=pd.read_csv('trades_permkt_12bp.csv')
tr['ret']=tr.net/(tr.q*tr.entry)
pc=tr.groupby('mkt').agg(n=('net','size'),net=('net','sum'),hit=('net',lambda s:(s>0).mean())).round(2).sort_values('net'); print(pc); out['percoin_full_permkt']=pc.to_dict()
s=tr.net.sort_values(ascending=False); print('top5 share',round(s.head(5).sum()/s.sum(),3),'top10',round(s.head(10).sum()/s.sum(),3),'net ex top10',round(s.iloc[10:].sum(),2))
out['top5_share']=float(s.head(5).sum()/s.sum()); out['net_ex_top10']=float(s.iloc[10:].sum())
print('ret/trade mean %.4f median %.4f'%(tr.ret.mean(),tr.ret.median()))
print(tr.reason.value_counts()); print('mean bars',tr.bars.mean())
trb=pd.read_csv('trades_book_12bp.csv'); print('book reasons',trb.reason.value_counts().to_dict(), 'book mkts',trb.mkt.value_counts().head(5).to_dict())
json.dump(out,open('extra.json','w'),indent=1,default=str)

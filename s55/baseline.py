# Direction baseline at 58-min bars on the 19 Everline crypto perps (box data). NOT the genome: features/engine unavailable.
import pandas as pd, numpy as np, json
C=['AAVE','ADA','BCH','BNB','BTC','DOGE','ETH','HYPE','KSHIB','LINK','LTC','NEAR','SOL','SUI','UNI','VVV','WLD','XRP','ZEC']
T=['KX%sPERP'%c for c in C]
d=pd.read_parquet('/workspace/perps/parquet/candles_c1.parquet',columns=['ticker','ts','bid_close','ask_close'])
d=d[d.ticker.isin(T)].dropna(subset=['bid_close','ask_close'])
d=d[(d.ask_close>d.bid_close)&(d.bid_close>0)]
d['bar']=(d.ts//(58*60))  # epoch-anchored 58-min fold (anchor unverified vs Skippy)
b=d.sort_values('ts').groupby(['ticker','bar']).last().reset_index()
b['mid']=(b.bid_close+b.ask_close)/2; b['hs']=(b.ask_close-b.bid_close)/2/b.mid
f=pd.read_parquet('/workspace/perps/parquet/funding.parquet'); f=f[f.ticker.isin(T)]
f['ts']=f.funding_time.astype('int64')//10**9 if f.funding_time.dtype!=object else pd.to_datetime(f.funding_time).astype('int64')//10**9
out={'bars_per_day':1440/58,'coins':{}}
def run(start_ts,tag,cap):
    per=cap/len(T); daily={}
    res={}
    for side,sg in (('long',1),('short',-1)):
        tot=pd.Series(dtype=float)
        for t in T:
            x=b[(b.ticker==t)&(b.ts>=start_ts)].sort_values('ts')
            if len(x)<50: continue
            p0=x.ask_close.iloc[0] if sg>0 else x.bid_close.iloc[0]
            q=per/p0
            pnl=sg*q*(x.mid.values-p0)-q*p0*0.0004
            last_exit=sg*q*((x.bid_close.iloc[-1] if sg>0 else x.ask_close.iloc[-1])-p0)-q*p0*0.0004-q*x.mid.iloc[-1]*0.0004
            ff=f[(f.ticker==t)&(f.ts>=x.ts.iloc[0])&(f.ts<=x.ts.iloc[-1])]
            fund=np.array([-sg*q*r.mark_price*r.funding_rate if not np.isnan(r.mark_price) else 0 for r in ff.itertuples()])
            fcum=pd.Series(np.cumsum(fund),index=ff.ts.values).reindex(x.ts.values,method='ffill').fillna(0).values if len(ff) else 0
            s=pd.Series(pnl+fcum,index=pd.to_datetime(x.ts.values,unit='s'))
            s.iloc[-1]=last_exit+(fcum[-1] if len(ff) else 0)
            s=s.resample('1D').last().ffill()
            tot=tot.add(s,fill_value=0) if len(tot) else s
            res.setdefault(side+'_coin',{})[t]=round(float(s.iloc[-1]),3)
        tot=tot.ffill(); dd=tot.diff().dropna()
        days=(tot.index[-1]-tot.index[0]).days
        res[side]={'end_pnl':round(float(tot.iloc[-1]),2),'days':days,'usd_per_day':round(float(tot.iloc[-1])/days,3),
                   'worst_day':round(float(dd.min()),2),'max_dd':round(float((tot.cummax()-tot).max()),2),'coins_pos':int(sum(v>0 for v in res[side+'_coin'].values()))}
        res[side+'_curve']=tot
    return res
start_full=0; start_recent=int(pd.Timestamp('2026-10-01',tz='UTC').timestamp())
R={}
for tag,st in (('full',start_full),('recent_Oct1',start_recent)):
    for cap in (59.09,500):
        r=run(st,tag,cap); R[f'{tag}_{cap}']=r
        print(tag,cap,{k:v for k,v in r.items() if not k.endswith('_curve') and not k.endswith('_coin')})
json.dump({k:{kk:vv for kk,vv in v.items() if not kk.endswith('_curve')} for k,v in R.items()},open('baseline.json','w'),indent=1)
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.style.use('dark_background')
fig,ax=plt.subplots(figsize=(7,9))
for k,c in (('full_59.09','#4fc3f7'),):
    for side,ls in (('long','-'),('short','--')):
        cv=R[k][side+'_curve']; ax.plot(cv.index,cv.values,ls,color='#4fc3f7' if side=='long' else '#ff8a65',lw=2.5,label=f'Blind {side}, all 19 coins')
ax.axhline(0,color='#888',lw=1); ax.set_title('Baseline the genome must beat\n58-min bars, $59.09 total notional, 1x\n(NOT xpr-13626: engine not on box)',fontsize=14)
ax.set_ylabel('Cumulative P&L ($)',fontsize=13); ax.legend(fontsize=12); ax.tick_params(labelsize=11); fig.autofmt_xdate()
fig.tight_layout(); fig.savefig('baseline_cum_pnl.png',dpi=130)
fig,ax=plt.subplots(figsize=(7,9))
lc=R['full_59.09']['long_coin']; ks=sorted(lc,key=lc.get)
ax.barh([k.replace('KX','').replace('PERP','') for k in ks],[lc[k] for k in ks],color=['#66bb6a' if lc[k]>0 else '#ef5350' for k in ks])
ax.axvline(0,color='#888'); ax.set_title('Blind long P&L per coin\n$3.11 notional each, Jun 3 - Nov 30',fontsize=14); ax.set_xlabel('$',fontsize=13); ax.tick_params(labelsize=12)
fig.tight_layout(); fig.savefig('baseline_per_coin.png',dpi=130)

import sys, json, numpy as np, pandas as pd, pickle, datetime as dt, os
sys.path.insert(0,'.'); import engine as E
b=f=M=None

def load_prep(path='prep.pkl'):
    """Load feature cache. Call explicitly, or first prep_sig/run will try prep.pkl."""
    global b,f,M
    b,f,M=pickle.load(open(path,'rb'))
    return M

def _ensure_prep():
    global M
    if M is None:
        if not os.path.exists('prep.pkl'):
            raise FileNotFoundError('prep.pkl missing — run: python run.py')
        load_prep('prep.pkl')

def D(s): return dt.date.fromisoformat(s)

def prep_sig(G):
    _ensure_prep()
    S={}
    for t,m in M.items():
        L,Sh,X,sz=E.signals(G,m['FX']); S[t]=(L,Sh,X,sz)
    return S

def segments(m,d0,d1):
    days=m['days']; ok=np.array([(d0<=d<=d1) and (d in m['fdays']) for d in days])
    seg=np.full(len(days),-1); sid=-1; prevday=None; prev_ok=False
    for i in range(len(days)):
        if not ok[i]: prev_ok=False; continue
        if not(prev_ok and (days[i]==prevday or days[i]==prevday+dt.timedelta(days=1))): sid+=1
        seg[i]=sid; prev_ok=True; prevday=days[i]
    return seg

def run(G,d0,d1,fee_bp=12,book=False,start_eq=500.0,S=None,maxhold=168,cool=24,notional=1600,liq=True):
    _ensure_prep()
    d0,d1=D(d0),D(d1); fee=fee_bp/1e4
    S=S or prep_sig(G)
    seg={t:segments(M[t],d0,d1) for t in M}
    # global event list
    ev=[]
    for t,m in M.items():
        for i in np.where(seg[t]>=0)[0]: ev.append((int(m['x'].bend[i]),E.TK.index(t),t,i))
    ev.sort()
    st={t:dict(pos=0,q=0,px=0.0,oi=None,cool=-10**9,pend=None,last_mid=np.nan,fund=0.0,fee=0.0,otime=None) for t in M}
    cash=start_eq; trades=[]; eqcurve=[]
    def close(t,i,px,reason):
        nonlocal cash
        s=st[t]; m=M[t]
        fe=abs(s['q'])*px*fee
        gross=s['pos']*s['q']*(px-s['px'])
        cash+=gross-fe
        trades.append(dict(mkt=t,side='long' if s['pos']>0 else 'short',open=s['otime'],close=int(m['x'].bend[i]),q=s['q'],
            entry=s['px'],exit=px,gross=gross,fees=s['fee']+fe,funding=s['fund'],net=gross-s['fee']-fe+s['fund'],reason=reason,bars=i-s['oi']))
        s.update(pos=0,q=0,cool=i+cool,fund=0.0,fee=0.0)
    def open_notional(excl):
        return sum(abs(st[u]['q'])*st[u]['last_mid'] for u in M if u!=excl and st[u]['pos']!=0)
    def equity():
        return cash+sum(st[u]['pos']*st[u]['q']*(st[u]['last_mid']-st[u]['px']) for u in M if st[u]['pos']!=0)
    prevb={t:None for t in M}
    for bend,_,t,i in ev:
        m=M[t]; s=st[t]; x=m['x']; L,Sh,X,sz=S[t]
        bid,ask=x.bid[i],x.ask[i]; mid=(bid+ask)/2
        # new segment?
        sg=seg[t][i]; first=(i==0 or seg[t][i-1]!=sg)
        last=(i==len(seg[t])-1 or seg[t][i+1]!=sg)
        if first: s['pend']=None; s['cool']=-10**9; prevb[t]=None
        # funding for boundaries in (prev bend, bend] while held
        if s['pos']!=0 and prevb[t] is not None:
            fr=m['fr']; sel=fr[(fr.fts>prevb[t])&(fr.fts<=bend)]
            for r in sel.itertuples():
                mk=r.mark_price if not np.isnan(r.mark_price) else mid
                pay=-s['pos']*s['q']*mk*r.funding_rate
                s['fund']+=pay; cash+=pay
        # liquidation approx (1x isolated): short loses all margin if price doubles; long if price -> ~0
        if liq and s['pos']<0 and not np.isnan(x.hi[i]) and x.hi[i]>=2*s['px']:
            close(t,i,2*s['px'],'liq')
        s['last_mid']=mid
        # execute pending
        p=s['pend']; s['pend']=None
        if p is not None:
            if p[0]=='close' and s['pos']!=0: close(t,i,bid if s['pos']>0 else ask,p[1])
            elif p[0]=='open' and s['pos']==0:
                side,mult=p[1],p[2]; tgt=notional*mult
                if book:
                    tgt=min(tgt,equity()-open_notional(t))
                    q=int(round(tgt/mid)) if tgt>0 else 0
                else:
                    q=int(min(max(round(tgt/mid),1),9000)) if tgt>0 else 0
                if q>0:
                    px=ask if side>0 else bid; fe=q*px*fee; cash-=fe
                    s.update(pos=side,q=q,px=px,oi=i,fee=fe,fund=0.0,otime=bend)
        if last:
            if s['pos']!=0: close(t,i,bid if s['pos']>0 else ask,'segend')
            prevb[t]=bend; eqcurve.append((bend,equity())); continue
        # decisions at bar close
        if s['pos']!=0:
            if i-s['oi']>=maxhold: s['pend']=('close','maxhold')
            elif X[i]: s['pend']=('close','exit')
        else:
            if i>=s['cool'] and (L[i]!=Sh[i]) and sz[i]>0:
                s['pend']=('open',1 if L[i] else -1,sz[i])
        prevb[t]=bend
        eqcurve.append((bend,equity()))
    tr=pd.DataFrame(trades)
    eq=pd.Series([e for _,e in eqcurve],index=pd.to_datetime([b_ for b_,_ in eqcurve],unit='s',utc=True).tz_convert('America/New_York'))
    return tr,eq,cash

def summarize(tr,eq,start_eq,d0,d1,label=''):
    daily=eq.groupby(eq.index.date).last()
    alld=pd.date_range(d0,d1).date
    daily=daily.reindex(alld).ffill().fillna(start_eq)
    dp=daily.diff(); dp.iloc[0]=daily.iloc[0]-start_eq
    n=len(dp); tstat=dp.mean()/dp.std(ddof=1)*np.sqrt(n) if dp.std()>0 else np.nan
    out=dict(label=label,end=round(float(daily.iloc[-1]),2),net=round(float(daily.iloc[-1]-start_eq),2),days=n,
        usd_day=round(float(dp.mean()),3),worst_day=round(float(dp.min()),2),
        max_dd=round(float((daily.cummax()-daily).max()),2),trades=int(len(tr)),
        hit=round(float((tr.net>0).mean()),3) if len(tr) else None,t_daily=round(float(tstat),2) if tstat==tstat else None)
    if len(tr):
        for sd in ('long','short'): out[sd+'_net']=round(float(tr[tr.side==sd].net.sum()),2); out[sd+'_n']=int((tr.side==sd).sum())
        out['fees']=round(float(tr.fees.sum()),2); out['funding']=round(float(tr.funding.sum()),2)
    return out,daily

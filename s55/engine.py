# Independent re-implementation of the Everline engine from Muse's text definitions (msg 1a2303dfe8204655).
# Written from scratch on the box; no code from Muse was run. Offline/paper only.
import pandas as pd, numpy as np, json, math, sys
from zoneinfo import ZoneInfo
ET=ZoneInfo('America/New_York')
C=['AAVE','ADA','BCH','BNB','BTC','DOGE','ETH','HYPE','KSHIB','LINK','LTC','NEAR','SOL','SUI','UNI','VVV','WLD','XRP','ZEC']
TK=['KX%sPERP'%c for c in C]
LAG=[1,2,3,6,12,24,48,72,120,168]
CV=[-1000,-500,-250,-100,-50,-25,-10,-5,-2,-1,-0.5,-0.25,0,0.25,0.5,1,2,5,10,25,50,100,250,500,1000]
STEP=3480
NANMINMAX = 'propagate'   # Muse: arithmetic propagates NaN; alt 'ignore' (Rust f64::min style)

def load():
    d=pd.read_parquet('/workspace/perps/parquet/candles_c1.parquet')
    d=d[d.ticker.isin(TK)].copy()
    d['bend']=(np.ceil(d.ts/STEP)*STEP).astype(np.int64)
    d=d.sort_values(['ticker','ts'])
    g=d.groupby(['ticker','bend'])
    b=g.agg(bid=('bid_close','last'),ask=('ask_close','last'),hi=('high','max'),lo=('low','min'),
            vol=('volume','sum'),oi=('oi','last')).reset_index()
    b=b.dropna(subset=['bid','ask']); b=b[(b.bid>0)&(b.ask>=b.bid)]
    f=pd.read_parquet('/workspace/perps/parquet/funding.parquet'); f=f[f.ticker.isin(TK)].copy()
    f['fts']=(pd.to_datetime(f.funding_time,utc=True)-pd.Timestamp('1970-01-01',tz='UTC'))//pd.Timedelta(seconds=1)
    return b,f

def zrel(s,w,minp=12):
    m=s.rolling(w,min_periods=minp).mean(); sd=s.rolling(w,min_periods=minp).std(ddof=0)
    z=(s-m)/sd; z[sd==0]=np.nan; return z

def features(x,fr):
    x=x.reset_index(drop=True); n=len(x)
    mid=(x.bid+x.ask)/2; lm=np.log(mid)
    F={}
    lr=lambda k:(lm-lm.shift(k))*1e4
    r1=lr(1)
    F[0]=r1; F[1]=lr(6); F[2]=lr(24); F[3]=lr(72)
    ema=mid.ewm(alpha=2/49,adjust=False).mean()
    prem=(mid-ema)/ema*1e4; prem[np.arange(n)<11]=np.nan; F[4]=prem
    F[5]=prem-prem.shift(24)
    def rv(k):
        s=r1.rolling(k-1,min_periods=k-1).std(ddof=0); s[np.arange(n)<=k]=np.nan; return s
    F[8]=rv(24); F[9]=rv(72)
    F[10]=(x.ask-x.bid)/mid*1e4
    vm=x.vol.rolling(48,min_periods=12).mean(); v11=x.vol/vm-1; v11[vm<=0]=np.nan; F[11]=v11
    oi=x.oi; o24=oi.shift(24); oc=(oi/o24-1)*100; oc[(o24<=0)|o24.isna()]=np.nan; F[12]=oc
    F[13]=(x.hi-x.lo)/mid*1e4
    hrs=np.array([pd.Timestamp(int(t),unit='s',tz='UTC').tz_convert(ET).hour for t in x.bend])
    F[14]=pd.Series(np.sin(2*np.pi*hrs/24)); F[15]=pd.Series(np.cos(2*np.pi*hrs/24))
    # funding: rate_bps_x100 = rate*1e6 ; visible if boundary strictly before bar end
    fr=fr.sort_values('fts'); ft=fr.fts.values; rr=fr.funding_rate.values*1e6
    idx=np.searchsorted(ft,x.bend.values,side='left')-1  # last ft < bend
    rs=pd.Series(rr)
    ma3=rs.rolling(3,min_periods=1).mean().values; mean30=rs.rolling(30,min_periods=1).mean().values
    z30=zrel(rs,30).values
    run=np.zeros(len(rr))
    for i in range(len(rr)):
        sgn=np.sign(rr[i])
        if sgn==0: run[i]=0
        else: run[i]=sgn*(abs(run[i-1])+1 if i>0 and np.sign(rr[i-1])==sgn else 1)
    def pick(a): out=np.full(n,np.nan); ok=idx>=0; out[ok]=a[idx[ok]]; return pd.Series(out)
    F[6]=pick(rr); F[7]=pick(ma3); F[16]=pick(z30); F[17]=pick(mean30); F[18]=pick(run)
    # bars to settle: next 00/08/16 ET boundary strictly after bar end, in whole hours (ceil)
    b19=[]
    for t in x.bend:
        e=pd.Timestamp(int(t),unit='s',tz='UTC').tz_convert(ET)
        import datetime as _dt
        d0=e.date()
        cands=[pd.Timestamp(_dt.datetime(dd.year,dd.month,dd.day,h),tz=ET) for dd in (d0,d0+_dt.timedelta(days=1)) for h in (0,8,16)]
        nb=min(c for c in cands if c>e)
        b19.append(math.ceil((nb-e).total_seconds()/3600))
    F[19]=pd.Series(b19,dtype=float)
    pm=mid.shift(1).rolling(48,min_periods=48).max(); F[20]=(mid-pm)/pm*1e4
    F[21]=zrel(x.vol,48); F[22]=zrel(r1,48); F[23]=zrel(x.vol,24)
    mn=mid.rolling(24,min_periods=24).min(); mx=mid.rolling(24,min_periods=24).max()
    cp=(mid-mn)/(mx-mn); cp[mx==mn]=np.nan; F[24]=cp
    f8=F[8]; v=f8.dropna(); z=zrel(v,96); F[25]=z.reindex(f8.index)
    F[26]=lr(4)
    return np.column_stack([F[i].values.astype(float) for i in range(27)]), mid.values

def _mm(a,b,op):
    if NANMINMAX=='propagate':
        r=op(a,b); return r
    return (np.fmin if op is np.minimum else np.fmax)(a,b)

def ev(node,FX,n):
    if isinstance(node,dict):
        (k,v),=node.items()
    else: raise ValueError(node)
    if k=='Feature': return FX[:,v]
    if k=='Const': return np.full(n,float(CV[v]))
    if k=='Neg': return -ev(v,FX,n)
    if k=='Abs': return np.abs(ev(v,FX,n))
    if k in('Add','Sub','Mul','Div','Min','Max'):
        a=ev(v[0],FX,n); b=ev(v[1],FX,n)
        with np.errstate(all='ignore'):
            return {'Add':lambda:a+b,'Sub':lambda:a-b,'Mul':lambda:a*b,'Div':lambda:a/b,
                    'Min':lambda:_mm(a,b,np.minimum),'Max':lambda:_mm(a,b,np.maximum)}[k]()
    if k=='Lag':
        a=ev(v[0],FX,n); L=LAG[v[1]]; out=np.full(n,np.nan); out[L:]=a[:-L]; return out
    if k=='Cmp':
        op,a,b=v; a=ev(a,FX,n); b=ev(b,FX,n)
        with np.errstate(invalid='ignore'):
            r={'Gt':a>b,'Ge':a>=b,'Lt':a<b,'Le':a<=b}[op]
        return r.astype(float)  # NaN compare -> False
    if k=='And':
        r=np.ones(n,bool)
        for c in v: r&=ev(c,FX,n)>0.5
        return r.astype(float)
    if k=='Or':
        r=np.zeros(n,bool)
        for c in v: r|=ev(c,FX,n)>0.5
        return r.astype(float)
    raise ValueError(k)

def signals(G,FX):
    n=len(FX)
    L=ev(G['entry_long'],FX,n)>0.5; S=ev(G['entry_short'],FX,n)>0.5; X=ev(G['exit_rule'],FX,n)>0.5
    sz=ev(G['size'],FX,n); sz=np.where(np.isnan(sz),0,np.clip(sz,0,3))
    return L,S,X,sz

def et_day(t): return pd.Timestamp(int(t),unit='s',tz='UTC').tz_convert(ET).date()

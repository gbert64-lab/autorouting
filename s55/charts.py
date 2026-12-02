import pandas as pd, numpy as np, json, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.style.use('dark_background'); plt.rcParams['text.usetex']=False; plt.rcParams['text.parse_math']=False; R=json.load(open('tests.json'))
def shade(ax):
    for a,b,c,l in (('2026-06-08','2026-09-30','#333355','train'),('2026-10-01','2026-11-19','#335533','held-out'),('2026-11-20','2026-11-30','#664422','outside')):
        ax.axvspan(pd.Timestamp(a),pd.Timestamp(b)+pd.Timedelta(days=1),color=c,alpha=0.3,lw=0); ax.text(pd.Timestamp(a)+pd.Timedelta(days=2),ax.get_ylim()[1]*0.93,l,fontsize=11,color='#ddd')
# 1 cumulative book form
fig,ax=plt.subplots(figsize=(7,9))
for fn,c,l in (('daily_book_12bp.csv','#4fc3f7','xpr-13626, 12 bp'),('daily_book_4bp.csv','#81c784','xpr-13626, 4 bp'),('daily_blindshort_12bp.csv','#ff8a65','Blind short, 12 bp')):
    d=pd.read_csv(fn,index_col=0,parse_dates=True).iloc[:,0]; ax.plot(d.index,d.values,color=c,lw=2.5,label=f'{l}: ${d.iloc[-1]:.0f}')
ax.axhline(500,color='#888',lw=1); ax.set_ylabel('Book equity ($), $500 start',fontsize=13)
ax.set_title('xpr-13626 book form, my rebuild\n58-min bars, 19 coins, Jun 3 - Nov 30',fontsize=14)
shade(ax); ax.legend(fontsize=12,loc='lower left'); ax.tick_params(labelsize=11); fig.autofmt_xdate(); fig.tight_layout(); fig.savefig('cum_pnl_book.png',dpi=130)
# 2 per-trade bars, per-market form
tr=pd.read_csv('trades_permkt_12bp.csv').sort_values('close')
fig,ax=plt.subplots(figsize=(7,9))
cols=['#66bb6a' if s=='long' else '#ef5350' for s in tr.side]
ax.bar(pd.to_datetime(tr.close,unit='s'),tr.net,width=0.8,color=cols)
ax.axhline(0,color='#888',lw=1); ax.set_ylabel('Net $ per trade ($4,800 notional)',fontsize=13)
ax.set_title(f'Every trade, per-market form, 12 bp\n{len(tr)} trades; green = long, red = short',fontsize=14)
shade(ax); ax.tick_params(labelsize=11); fig.autofmt_xdate(); fig.tight_layout(); fig.savefig('per_trade_bars.png',dpi=130)
# 3 vs baseline per window (book form, $500 fresh each window)
W=['train Jun8-Sep30','heldout Oct1-Nov19','outside Nov20-30']
fig,ax=plt.subplots(figsize=(7,9)); x=np.arange(3); w=0.38
g=[R[f'book genome {k} 12bp']['net'] for k in W]; bsh=[R[f'book blindshort {k} 12bp']['net'] for k in W]
ax.bar(x-w/2,g,w,color='#4fc3f7',label='xpr-13626'); ax.bar(x+w/2,bsh,w,color='#ff8a65',label='Blind short')
for i,(a,b) in enumerate(zip(g,bsh)):
    ax.text(i-w/2,a,f'{a:+.0f}',ha='center',va='bottom' if a>=0 else 'top',fontsize=12); ax.text(i+w/2,b,f'{b:+.0f}',ha='center',va='bottom' if b>=0 else 'top',fontsize=12)
ax.set_xticks(x); ax.set_xticklabels(['Train\nJun 8-Sep 30','Held-out\nOct 1-Nov 19','Outside\nNov 20-30'],fontsize=12)
ax.axhline(0,color='#888'); ax.set_ylabel('Net $ on a fresh $500 book, 12 bp',fontsize=13)
ax.set_title('Genome vs blind short, same engine',fontsize=14); ax.legend(fontsize=12); fig.tight_layout(); fig.savefig('vs_baseline.png',dpi=130)

"""Does FPI (foreign portfolio investor) equity buying tell where Nifty goes next? Read-only.

Uses data/fpi_archive/parsed.parquet (scripts/backfill_fpi_history.py). Flow over the last 5/15/30 sessions, divided
by its own usual size, against Nifty from the NEXT open to the close 1/2/5/15 sessions on. p_shift: how often the
same two series, shifted against each other in time, are linked at least as strongly.
Result 23 Dec 2026: no link (12 tests, smallest p 0.06). Flow and Nifty move together in the SAME 15 sessions (0.48).
"""


import duckdb,pandas as pd,numpy as np
c=duckdb.connect('data/market_data.duckdb',read_only=True)
n=pd.read_parquet('data/fpi_archive/parsed.parquet'); n.trade_date=pd.to_datetime(n.trade_date)
e=n[n.category=='Equity'].set_index('trade_date').net_investment_cr
px=c.execute("select trade_date d,open_val o,close_val x from index_data where index_name ilike 'nifty 50' order by 1").df().set_index('d'); px=px[px.o>0]
f=e.groupby(px.index[np.minimum(px.index.searchsorted(e.index),len(px)-1)]).sum().reindex(px.index)   # non-session prints go to the next session
ok=f.notna(); f=f.fillna(0)
size=f.abs().rolling(250,min_periods=120).mean()
rng=np.random.default_rng(1); out=[]
for L in (5,15,30):
    s=(f.rolling(L).sum()/size/L)
    for H in (1,2,5,15):
        r=(px.x.shift(-H)/px.o.shift(-1)-1)*100          # enter next open, leave H sessions on at the close
        z=pd.concat([s,r],axis=1).dropna()['2013-07-01':'2026-11-30']; z.columns=['s','r']
        ic=z.s.rank().corr(z.r.rank()); neff=len(z)/max(H,L); 
        a=z.s.rank().values; b=z.r.rank().values; k=len(z); null=[np.corrcoef(a,np.roll(b,sh))[0,1] for sh in rng.integers(60,k-60,400)]
        p=np.mean(np.abs(null)>=abs(ic)); q=z.s.quantile([.2,.8])
        hi,lo=z.r[z.s>=q[.8]],z.r[z.s<=q[.2]]
        half=[z.s[:k//2].rank().corr(z.r[:k//2].rank()),z.s[k//2:].rank().corr(z.r[k//2:].rank())]
        out.append((L,H,k,round(ic,3),round(p,3),*np.round(half,3),round(hi.mean(),2),round(lo.mean(),2),round(z.r.mean(),2),round((hi>0).mean()*100),round((lo>0).mean()*100),round((z.r>0).mean()*100)))
print(pd.DataFrame(out,columns='L H n ic p_shift ic_h1 ic_h2 buy_avg sell_avg all_avg buy_up sell_up all_up'.split()).to_string())
same=pd.concat([f.rolling(15).sum()/size,(px.x/px.x.shift(15)-1)],axis=1).dropna(); print('same-window corr',round(same.corr('spearman').iloc[0,1],2))

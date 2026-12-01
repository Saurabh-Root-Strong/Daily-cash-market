"""The numbers quoted on the Options Analysis page (30 Nov 2026): what the colours say about the
same day and the next, how often the straddle held, how often the unusual rule fires.

    venv\\Scripts\\python scripts/study_options_board.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import warnings
warnings.simplefilter("ignore")
import numpy as np, pandas as pd
import src.analytics.options_board as ob
from src.data.repository import query_dataframe

idx = query_dataframe("SELECT * FROM index_data WHERE index_name IN ('Nifty 50', 'Nifty Bank')")
for sym in ('NIFTY','BANKNIFTY'):
    raw = query_dataframe("SELECT * FROM fno_bhavcopy WHERE symbol = ? AND instrument = 'OPTIDX' AND trade_date >= DATE '2022-01-01'", [sym])
    raw['trade_date']=pd.to_datetime(raw.trade_date).astype('datetime64[ns]'); raw['expiry_date']=pd.to_datetime(raw.expiry_date).astype('datetime64[ns]')
    ix=idx[idx.index_name==ob.INDEX_NAME[sym]].copy(); ix['trade_date']=pd.to_datetime(ix.trade_date).astype('datetime64[ns]'); ix=ix.set_index('trade_date').sort_index()
    sp=ix.rename(columns=dict(open_val='open',high_val='high',low_val='low',close_val='close',prev_close='prev'))[['open','high','low','close','prev']]
    ses=list(sp.index[sp.index>='2022-01-01']); pos={d:i for i,d in enumerate(ses)}
    by=dict(list(raw.groupby('expiry_date')))
    done=sorted(e for e,g in by.items() if g.trade_date.max()==e)
    kinds=ob.classify_expiries(done); rows=[]; hist={}; prev=None
    for e in done:
        kind=kinds[e.date()]
        use=[d for d in ses if (prev is None or d>prev) and d<=e]; prev=e
        if not use: continue
        ctx=ses[max(0,pos[use[0]]-1)]
        r=by[e]; r=r[(r.trade_date>=ctx)]
        ch=ob.prepare_chain(r,1,[d for d in ses if ctx<=d<=e]); sm=ob.session_summary(ch,sp,e)
        n={d:pos[e]-pos[d] for d in sm.trade_date}
        F=dict(zip(sm.trade_date,sm.F)); ch=ob.add_iv(ch,F,{d:(n[d]/252 if n[d]>0 else np.nan) for d in n})
        A=ob.apply_states(ch); B=ob.apply_states(ch,'IV')
        for q in sm.itertuples():
            d=q.trade_date
            if d not in use or not np.isfinite(q.spot): continue
            st=A[A.trade_date==d]; ks=ob.ladder_strikes(st.K,q.spot,100.0 if sym=='NIFTY' else 200.)
            o={}
            for nm,X in (('prem',A),('iv',B)):
                x=X[(X.trade_date==d)&X.K.isin(ks)]; bb=ob.bull_bear(x); t=float((bb.bull+bb.bear).sum())
                o[nm]=float(bb.net.sum())/t if t>0 else np.nan
            L=st[st.K.isin(ks)]
            cells={sd:np.abs(L[L.side==sd].d_oi.fillna(0).values) for sd in('CE','PE')}
            key=(kind,n[d]); past=hist.setdefault(key,[])[-8:]
            al=al3=np.nan
            if len(past)>=4:
                al=al3=0
                for sd in cells:
                    y=np.quantile(np.concatenate([p[sd] for p in past]),.9); tot=L[L.side==sd].oi.sum()
                    al+=int(((cells[sd]>=2*y)&(cells[sd]>=.02*tot)).sum()); al3+=int(((cells[sd]>=3*y)&(cells[sd]>=.02*tot)).sum())
            hist[key].append(cells)
            i=pos[d]; c=sp.close
            rows.append(dict(d=d,n=n[d],kind=kind,prem=o['prem'],iv=o['iv'],ret=c[d]/c[ses[i-1]]-1 if i else np.nan,nxt=(c[ses[i+1]]/c[d]-1) if i+1<len(ses) else np.nan,
              nrng=(sp.high[ses[i+1]]-sp.low[ses[i+1]])/c[d] if i+1<len(ses) else np.nan, rng=(q.high-q.low)/q.spot, al=al,al3=al3,mv=abs(c[e]/q.F-1) if np.isfinite(q.F) else np.nan,sd=q.straddle/q.F,mp=q.max_pain,spot=q.spot,exp=c[e]))
    R=pd.DataFrame(rows); X=R[R.n>0]
    print('\n',sym,len(R),R.d.min(),R.d.max(),flush=True)
    for nm in('prem','iv'):
        z=X.dropna(subset=[nm,'ret','nxt']); same=(np.sign(z[nm])==np.sign(z.ret)).mean(); r0=z[nm].rank().corr(z.ret.rank()); r1=z[nm].rank().corr(z.nxt.rank())
        a,b=z.ret.rank(),z[nm].rank(); res=b-np.polyval(np.polyfit(a,b,1),a); r2=res.corr(z.nxt.rank())
        print(nm,len(z),f'same-sign {same:.3f} rank same-day {r0:+.2f} next {r1:+.3f} t {r1*np.sqrt(len(z)):+.1f} next|move {r2:+.3f} t {r2*np.sqrt(len(z)):+.1f} nextUp|bull {(z[z[nm]>0].nxt>0).mean():.3f} base {(z.nxt>0).mean():.3f}')
    z=X.dropna(subset=['sd','mv'])
    for k,g in z.groupby(z.n.clip(upper=15)):
        print('n',k,len(g),f'inside {(g.mv<=g.sd).mean():.3f} med ratio {(g.mv/g.sd).median():.2f} p80 {(g.mv/g.sd).quantile(.8):.2f}')
    print('ALL inside',(z.mv<=z.sd).mean(),'cycles',len(done))
    z=R.dropna(subset=['al']); print('alerts/day x2',z.al.mean(),'days any',(z.al>0).mean(),'x3',z.al3.mean(),(z.al3>0).mean()); print('last 120',z.tail(120).al.mean(),z.tail(120).al3.mean(),(z.tail(120).al>0).mean())
    print('next range al>0',z[z.al>0].nrng.mean(),'none',z[z.al==0].nrng.mean(),'today range',z[z.al>0].rng.mean(),z[z.al==0].rng.mean())
    z=z.dropna(subset=['nrng','rng']); a,b=z.rng.rank(),z.nrng.rank(); rr=b-np.polyval(np.polyfit(a,b,1),a); cc=rr.corr(z.al.rank()); print('alerts->next range beyond today range',cc,cc*np.sqrt(len(z)))
    z=X[((X.mp-X.spot).abs()/X.spot>.005)&(X.n<=3)]; print('max pain pull n<=3', (np.sign(z.exp-z.spot)==np.sign(z.mp-z.spot)).mean(),len(z),'alert',flush=True)

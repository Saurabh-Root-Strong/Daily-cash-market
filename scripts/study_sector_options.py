"""
Sector Performance's options word (members' 'Positions say', weighted): does it call the sector's next sessions?

Fixed before running (23 Dec 2026): every 14th session from Jan 2023, near month (next month inside the last 3
sessions), that day's members and weights; sector return minus the average sector, 1 / 2 / 5 sessions ahead;
per-date LONG minus SHORT. Counts only at |t| >= 3 with both halves |t| >= 2.

RESULT (68 dates, 1,362 rows): NOTHING PASSES.
  options LONG - SHORT           1d -7bp t -0.7 | 2d -14bp t -1.2 | 5d -23bp t -1.2 ; rank IC -.01 / -.01 / -.05
  only where trend is LONG       1d -32bp t -2.1 | 2d -50bp t -2.4 | 5d -38bp t -1.1 (27 dates; wrong sign for a
                                 'both agree' reading, fails the bar)
  only where trend is SHORT      t +0.2 / -0.2 / +0.4
  rank correlation with the PAST 5 sessions' sector move: +0.69 (t 38): the word mostly repeats the last week's price.
  55 dates have both words: an effect under about 35bp in 2 sessions could not have been seen.

    python scripts/study_sector_options.py collect 0 FOLDER     (and 1; ~15 minutes each, side by side)
    python scripts/study_sector_options.py read FOLDER
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from src.analytics import futures_stance as fs
from src.analytics import index_stance as xs
from src.analytics import sector_fno as sf
from src.analytics import sector_stance as sst
from src.analytics.options_stance import positions_batch
from src.data.repository import query_dataframe as q


def collect(k: int, out: str) -> None:
    p=fs.get_panel(fs.latest_session()); p=p[(p.slot.isin(["near","next"]))&(p.inst.astype(str)=="FUTSTK")&(p.trade_date>="2023-01-01")][["symbol","slot","trade_date","expiry","left"]]
    ren=fs._raw(fs.latest_session())
    inv={}
    for o,n in ren.attrs["renames"].items(): inv.setdefault(n,[]).append(o)
    span=ren.groupby("symbol").trade_date.agg(["min","max"]); del ren
    days=sorted(p.trade_date.unique())[5:-6:14][k::2]
    rows=[]
    for d in days:
        x=p[p.trade_date==d]; near=x[x.slot=="near"]; use="near" if near.left.median()>=3 else "next"
        x=x[x.slot==use]
        on=set(q("SELECT DISTINCT symbol FROM fno_bhavcopy WHERE instrument='FUTSTK' AND trade_date=?",[pd.Timestamp(d).date()]).symbol)
        nm={}
        for s in x.symbol.astype(str): nm[s if s in on else next((o for o in inv.get(s,[]) if o in on),s)]=s
        e=dict(zip(x.symbol.astype(str),x.expiry))
        g=positions_batch(pd.Timestamp(d).date(),{o:[pd.Timestamp(e[s]).date()] for o,s in nm.items()})
        rows+=[(d,nm[o],use,v["stance"],v["flow5"]) for (o,_),v in g.items()]
        pd.DataFrame(rows,columns=["day","symbol","slot","word","flow5"]).to_parquet(out)
        print(str(d)[:10],use,len(g),flush=True)
    print("DONE",len(days))


def read(folder: str) -> None:
    o=pd.concat([pd.read_parquet(f"{folder}/os{i}.parquet") for i in (0,1)])
    sec,s,_=sst.get_panel(sst.latest_session()); names=sst._names(); o["symbol"]=o.symbol.map(lambda x:names.get(x,x))
    s=s.assign(sector=s.sector.astype(str)); sr=s[s.trade_date>="2022-12-01"]
    R=(sr.w.astype(float)*sr.r.astype(float).fillna(0)).groupby([sr.trade_date,sr.sector]).sum().unstack()
    st=sec.assign(sector=sec.sector.astype(str),stance=sec.stance.astype(str)).set_index(["sector","trade_date"]).stance
    out=[]
    for d,g in o.groupby("day"):
        e=pd.Timestamp("2030-01-01"); pos={(r.symbol,e.date()):dict(stance=r.word,flow5=r.flow5) for r in g.itertuples()}
        i=R.index.get_loc(d)
        for k,w in sf.groups(s[(s.trade_date<=d)&(s.trade_date>d-pd.Timedelta(days=15))],d).items():
            m={x:v for x,v in w.items() if (x,e.date()) in pos}
            if len(m)<2: continue
            b=xs.bucket_options(pos,tuple(m),e,m)
            out.append(dict(day=d,sector=k,n=len(m),word=b["word"],flow=b["flow"],trend=st.get((k,d)),past5=R[k].iloc[i-4:i+1].sum(),**{f"f{h}":R[k].iloc[i+1:i+1+h].sum() for h in (1,2,5)}))
    a=pd.DataFrame(out); print(a.day.nunique(),"dates",len(a),"rows",a.word.value_counts(normalize=True).round(3).to_dict()); print("trend vs options opposite:",round((((a.trend=='long')&(a.word=='bearish'))|((a.trend=='short')&(a.word=='bullish'))).mean(),3))
    for h in (1,2,5): a[f"x{h}"]=a[f"f{h}"]-a.groupby("day")[f"f{h}"].transform("mean")
    def t(x): x=x.dropna(); return x.mean()*1e4, x.mean()/x.std(ddof=1)*np.sqrt(len(x)), len(x)
    half=a.day.sort_values().drop_duplicates().iloc[a.day.nunique()//2]
    def show(nm,A,B,c):
        df=(a[A].groupby("day")[c].mean()-a[B].groupby("day")[c].mean()).dropna()
        f,h1,h2=t(df),t(df[df.index<half]),t(df[df.index>=half]); print(f"{nm:46s} {c} {f[0]:+7.1f}bp t {f[1]:+.2f} (dates {f[2]}) halves t {h1[1]:+.2f}/{h2[1]:+.2f}")
    bu,be=a.word=="bullish",a.word=="bearish"
    for c in ("x1","x2","x5"):
        show("options LONG - SHORT",bu,be,c); show("trend LONG: options LONG - SHORT",bu&(a.trend=="long"),be&(a.trend=="long"),c); show("trend SHORT: options LONG - SHORT",bu&(a.trend=="short"),be&(a.trend=="short"),c)
        ic=a[a.flow.notna()].groupby("day").apply(lambda g:g.flow.rank().corr(g[c].rank())); print("   rank IC",round(ic.mean(),3),"t",round(ic.mean()/ic.std()*np.sqrt(ic.notna().sum()),2))
    ic=a[a.flow.notna()].groupby("day").apply(lambda g:g.flow.rank().corr(g.past5.rank())); print("IC with the PAST 5 sessions",round(ic.mean(),3),"t",round(ic.mean()/ic.std()*np.sqrt(len(ic)),1))


if __name__ == "__main__":
    if sys.argv[1] == "collect":
        collect(int(sys.argv[2]), f"{sys.argv[3]}/os{sys.argv[2]}.parquet")
    else:
        read(sys.argv[2])

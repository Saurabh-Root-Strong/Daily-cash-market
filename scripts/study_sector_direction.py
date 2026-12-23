"""Fixed before running: All-row near label on day t vs REAL sector index close t -> t+5 / t+10, 2023-26.
A = signed move pooled; B = LONG-label sectors minus SHORT-label sectors, same day (market removed).
Daily average across sectors first, then t by calendar month. Bar |t|>=3 and both halves |t|>=2, same sign."""
import sys, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
R=Path(__file__).resolve().parents[1]; sys.path[:0]=[str(R), str(R/"scripts")]
import numpy as np, pandas as pd
from src.analytics import sector_index as si, index_stance as xs, futures_stance as fs
from src.data.repository import query_dataframe as q
from study_sector_basket import DB_NAME, FROM
p=fs.get_panel(); D=p.trade_date.max(); p=p[p.slot=="near"]; out=[]
for c in si.SECTORS:
    m=si.meta(c,D)
    if not m.get("buckets"): continue
    a=si.all_label(m); s=xs.bucket_series(p,m["buckets"][a],"near",a,m["cap"][a])[["trade_date","stance"]]
    i=q("SELECT trade_date, close_val c FROM index_data WHERE index_name=? ORDER BY 1",[DB_NAME[c]]); i["trade_date"]=pd.to_datetime(i.trade_date)
    for h in (5,10): i[f"f{h}"]=(i.c.shift(-h)/i.c-1)*100
    out.append(s.merge(i,on="trade_date").assign(code=c))
x=pd.concat(out); x=x[(x.trade_date>=FROM)&x.stance.isin(["long","short"])]
x["d"]=np.where(x.stance=="long",1,-1)
def t(s):
    s=s.dropna(); mth=s.groupby(s.index.to_period("M")); e=mth.sum()-s.mean()*mth.size(); n=len(e)
    return s.mean(), s.mean()/(np.sqrt((e**2).sum()*n/(n-1))/len(s))
for h in (5,10):
    A=(x.d*x[f"f{h}"]).groupby(x.trade_date).mean()
    g=x.pivot_table(index="trade_date",columns="stance",values=f"f{h}"); B=g.long-g.short
    for k,s in (("A signed",A),("B long-short",B)):
        print(f"{k:13s} {h:2d}d: all %+.2f%% t %+.1f"%t(s)," 2023-24 %+.2f%% t %+.1f"%t(s[:"2024"])," 2025-26 %+.2f%% t %+.1f"%t(s["2025":]), "days",s.notna().sum())

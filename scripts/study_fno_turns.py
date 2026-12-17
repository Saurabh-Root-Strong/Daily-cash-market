"""Study behind src/analytics/fno_turns.py: do near + next month stance turns call the stock?

Usage: python scripts/study_fno_turns.py [window]   (default 5 sessions)

Event = first session of a new joint near+next label that differs from the label `window` sessions back.
Outcome = all-months futures move over the next 1/2/5/10/21 sessions minus the same day's average stock,
signed by the new side, t counted per market day. Then halves, and the options book (lean_stk) agreeing.
Result 17 Dec 2026: null everywhere (fno_turns.STUDY)."""
import sys
sys.path.insert(0, ".")
import pandas as pd, numpy as np, glob
p = pd.read_parquet(glob.glob("data/futures_stance/panel_v6_*.parquet")[0],
                    columns=["symbol","inst","slot","trade_date","stance","ret1","stale"])
for c in ("symbol","inst","slot","stance"): p[c]=p[c].astype(object)
s = p[p.inst=="FUTSTK"]
w = s.pivot_table(index=["symbol","trade_date"], columns="slot", values="stance", aggfunc="first")
w["joint"] = np.where((w["near"]==w["next"]) & w["near"].isin(["long","short","flat"]), w["near"], "mixed")
a = s[s.slot=="all"].set_index(["symbol","trade_date"])["ret1"].astype(float)
w = w.join(a.rename("r")).reset_index().sort_values(["symbol","trade_date"])
g = w.groupby("symbol")
r = w["r"].fillna(0.0)
for k in (1,2,5,10,21):
    lr = np.log1p(r)
    fw = sum(lr.groupby(w["symbol"]).shift(-i) for i in range(1,k+1))
    ahead = (g["trade_date"].shift(-k) - w["trade_date"]).dt.days
    fw = fw.where(ahead <= k*1.6+6)
    w[f"f{k}"] = np.expm1(fw)
    w[f"x{k}"] = w[f"f{k}"] - w.groupby("trade_date")[f"f{k}"].transform("mean")
W = int(sys.argv[1]) if len(sys.argv)>1 else 5
w["was"] = g["joint"].shift(W)
w["prev"] = g["joint"].shift(1)
gap = (w["trade_date"] - g["trade_date"].shift(W)).dt.days > W*1.6+6
w.loc[gap,"was"]=np.nan
w = w[w.trade_date >= "2023-01-01"]
# event: first session of a new joint label vs W ago (entered today, was different W ago)
ev = w[(w.joint!=w.prev) & w.was.notna() & (w.joint!=w.was)]
def tstat(df, col, sign):
    d = (df[col]*sign).groupby(df["trade_date"]).mean().dropna()
    return d.mean()*1e4, d.mean()/d.std()*np.sqrt(len(d)), len(d), len(df)
print(f"W={W}  events since 2023:", len(ev))
rows=[]
for (was, now), e in ev.groupby(["was","joint"]):
    if now=="mixed" or was=="mixed" and False: pass
    sign = {"long":1,"short":-1}.get(now, {"long":-1,"short":1}.get(was,0))
    if sign==0: continue
    out={"was":was,"now":now,"n":len(e)}
    for k in (1,2,5,10,21):
        bp,t,days,n = tstat(e, f"x{k}", sign)
        out[f"x{k}bp"]=round(bp,1); out[f"t{k}"]=round(t,2)
    out["hit5"]=round(((e["x5"]*sign)>0).mean(),3)
    rows.append(out)
print(pd.DataFrame(rows).to_string())
# halves for reversals
for (was,now) in [("short","long"),("long","short"),("flat","long"),("flat","short")]:
    e = ev[(ev.was==was)&(ev.joint==now)]; sign = 1 if now=="long" else -1
    for lo,hi in [("2023","2024-12-31"),("2025","2026-12-31")]:
        h = e[(e.trade_date>=lo)&(e.trade_date<=hi)]
        print(was,"->",now,lo, [tuple(round(v,2) for v in tstat(h,f"x{k}",sign)[:2]) for k in (2,5,10)])
# persistence: how long new label lasts (sessions until joint changes)
w2 = w.copy()
w2["run"] = (w2.joint != w2.groupby("symbol")["joint"].shift()).groupby(w2["symbol"]).cumsum()
lens = w2.groupby(["symbol","run"]).agg(lab=("joint","first"), n=("joint","size"))
print("median run joint:", lens.groupby("lab")["n"].median().to_dict())

# ── options agreement on the turn (40 stocks in lean_stk) ──
l = pd.read_parquet("data/options_stance/lean_stk.parquet")
print(l.columns.tolist(), l.shape)
dcol = "day" if "day" in l else "trade_date"
l = l.rename(columns={dcol:"trade_date"}); l["trade_date"]=pd.to_datetime(l["trade_date"])
wc = "word" if "word" in l else "stance"
print(l[wc].value_counts())
e = ev[ev.joint.isin(["long","short"])].merge(l[["symbol","trade_date",wc]], on=["symbol","trade_date"])
e["side"]=np.where(e.joint=="long",1,-1)
e["osd"]=e[wc].map({"bullish":1,"bearish":-1}).fillna(0)
e["agree"]=np.select([e.osd==e.side, e.osd==-e.side],["agree","oppose"],"quiet")
print("events w/ options:", len(e))
for a_, h in e.groupby("agree"):
    print(a_, len(h), [tuple(round(v,2) for v in tstat(h.assign(s=h[f"x{k}"]*h.side),"s",1)[:2]) for k in (2,5,10)])

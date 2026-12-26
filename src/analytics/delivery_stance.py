"""
Sector Performance's 'Delivery stance': which side the DELIVERED money of the last 10 sessions was on.

Delivered = bought and taken home, not squared off the same day. For each stock and session:
    amount  delivered rupees against the stock's own usual (median of the 63 sessions before), so 1 = a usual day
    side    the day's price move against the stock's usual daily move, held inside -1..+1
    x       amount * side: heavy delivery on a strong up day is near +2 or more, light delivery counts little
A sector is the weighted mean of its stocks' x (Master stance's own weights, none above 20%). The stance is the mean
of the last N sessions against the usual size of that mean over the past year: beyond +-DEAD LONG or SHORT, else FLAT.
Zero-centred: more money delivered on falling days can never read LONG.

Which side of a delivered trade was the keener one is not in the data; the day's price direction stands in for it.

N = 10 and one length for every sector: scripts/study_delivery_stance.py tried 3 to 63 sessions, chosen on 2018-22 and
checked on 2023-26. A sector's own best length in the first half was no better than chance in the second.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from src.analytics.sector_stance import DEAD, Z_MIN, Z_WIN, logit_fit

N, N_MIN = 10, 7        # sessions read; fewest of them with a readable delivery figure
H = 5                   # sessions ahead the percentage is counted over: at 10 none of the window is left (AUC .54)
USUAL, USUAL_MIN = 63, 30
MOVE_MIN = 40           # sessions a stock's usual daily move needs
AMOUNT_MAX = 5.0        # a block taken to delivery counts as five usual days at most
QUORUM = 0.4            # share of a basket's weight that must have a figure that day. Not higher: one or two big new
                        # listings (Jio Platforms, 20% of Telecom) would blank the whole sector for months
MIN_FIT = 1000
FIT_CR = 5.0            # Rs Cr/day a stock needs before its readings teach the stocks' percentage
# scripts/study_delivery_stance.py, 26 Dec 2026, 2018-07..2026-12. The percentage (refit each January, 2020-26): AUC
# .82 sectors, .83 subsectors, .83 stocks; same on LONG and SHORT within 1 point. Sector days in random order: .80, so nearly
# all of it is the 5 shared sessions, not persistence. FLAT has its own fit: AUC .60 / .62 / .65, by fifths of the
# reading stocks 17/32/40/46/51% held 16/31/41/47/50%, sectors 16/23/28/32/35% held 14/26/29/33/33%. DIRECTION, next 10 sessions, LONG minus SHORT (2018-22 / 2023-26):
#   sectors +31bp t 1.6 / +44bp t 2.9, subsectors +43bp t 2.8 / +28bp t 2.7 -- but the same rule with every day counted
#   as a usual delivery day gives +40 / +42 and +49 / +29: the price move does that, delivery adds nothing to it.
#   stocks -7bp t -0.7 / -3bp t -0.5: nothing.
#   Index Performance's buckets (part D, sector fit, today's members applied back): AUC .81, shown 22/43/58/73/91% held
#   24/44/58/72/90%; next 10 sessions on the stance's side +55bp t 1.6 / +27bp t 1.7.
STUDY = dict(bands={"sector": (91, 72, 59, 44, 23), "sub": (91, 73, 58, 43, 23), "stock": (92, 76, 59, 41, 20),
                    "index": (90, 72, 58, 44, 24)},
             flat={"sector": 27, "sub": 28, "stock": 37},
             index_text="Tested 2020-26 on today's members and weights applied back: over the next 10 sessions the index "
                        "buckets went the stance's way by 0.3-0.5% on average, within luck (t 1.6 and 1.7 in the two "
                        "halves).",
             edges=("80% +", "65–80%", "50–65%", "35–50%", "under 35%"))
WORD = {1: "long", -1: "short", 0: "flat"}


def _roll(x: np.ndarray, n: int, mp: int, how: str) -> np.ndarray:
    return getattr(pd.DataFrame(x).rolling(n, min_periods=mp), how)().to_numpy("float32")


def daily(r: np.ndarray, turn: np.ndarray, deliv_per: np.ndarray) -> np.ndarray:
    """x per session (rows, the market's own sessions) and stock (columns). NaN = no figure that day."""
    with np.errstate(all="ignore"):
        d = np.where((turn > 0) & (deliv_per > 0), turn * np.clip(deliv_per, 0, 100) / 100.0, np.nan).astype("float32")
        before = np.vstack([np.full((1, d.shape[1]), np.nan, "float32"), d[:-1]])
        usual = _roll(before, USUAL, USUAL_MIN, "median")
        sd = _roll(r, USUAL, MOVE_MIN, "std")
        amount = np.clip(d / np.where(usual > 0, usual, np.nan), 0, AMOUNT_MAX)
        return (amount * np.clip(r / np.where(sd > 0, sd, np.nan), -1, 1)).astype("float32")


def tables(s: pd.DataFrame, cols=("r", "turn", "deliv_per"), days=None) -> tuple:
    """(sessions, symbols, {column: session x symbol float32 array}) from the stock frame."""
    days = pd.DatetimeIndex(np.sort(s["trade_date"].unique())) if days is None else pd.DatetimeIndex(days)
    sym = s["symbol"].astype(str).astype("category")
    i, j = days.get_indexer(s["trade_date"]), sym.cat.codes.to_numpy()
    out = {}
    for c in cols:
        m = np.full((len(days), len(sym.cat.categories)), np.nan, "float32")
        m[i[i >= 0], j[i >= 0]] = s[c].to_numpy("float32")[i >= 0]
        out[c] = m
    return days, sym.cat.categories, out


def basket(x: np.ndarray, w: np.ndarray, groups: np.ndarray, days) -> pd.DataFrame:
    """Weighted mean of the stocks' x per group and session; NaN when under QUORUM of the weight has a figure."""
    w = np.nan_to_num(np.where(w > 0, w, 0.0))
    ok = np.isfinite(x)
    out = {}
    for g in pd.unique(groups):
        m = groups == g
        ww, k = w[:, m], ok[:, m]
        have, tot = (ww * k).sum(1), ww.sum(1)
        with np.errstate(all="ignore"):
            out[str(g)] = np.where((tot > 0) & (have >= QUORUM * tot),
                                   (ww * np.where(k, x[:, m], 0.0)).sum(1) / have, np.nan)
    return pd.DataFrame(out, index=days)


def fixed_basket(x: pd.DataFrame, weights: dict) -> pd.Series:
    """One list of stocks with fixed weights (an index bucket), read the same way. A member with no column in `x`
    counts as weight without a figure."""
    tot = float(sum(w for w in weights.values() if w > 0))
    mem = [s for s in weights if s in x.columns and weights[s] > 0]
    if not mem or not tot > 0:
        return pd.Series(np.nan, index=x.index)
    v, w = x[mem].to_numpy("float64"), np.array([weights[s] for s in mem], dtype="float64")
    k = np.isfinite(v)
    have = (w * k).sum(1)
    with np.errstate(all="ignore"):
        return pd.Series(np.where(have >= QUORUM * tot, (w * np.where(k, v, 0.0)).sum(1) / have, np.nan), index=x.index)


def frame(x: pd.DataFrame) -> dict:
    """{"m", "z", "side", "head", "keep", "held"}, each like `x` (sessions down, names across).

    side  1 / -1 / 0, NaN = not read (no figure today, under N_MIN in the window, or too little history)
    head  how far past the FLAT band; on FLAT how far from the middle of it (0 to DEAD)
    keep  the sessions that will STILL be in the window H sessions on, signed by the side; on FLAT their size
    held  1 if the same label shows H sessions later, NaN until that is on record"""
    x = x.astype("float64")
    m = x.rolling(N, min_periods=N_MIN).mean()
    sd = m.rolling(Z_WIN, min_periods=Z_MIN).std()
    sd = sd.where(sd > 1e-9)
    z = (m / sd).where(x.notna())
    side = np.sign(z).where(z.abs() >= DEAD, 0.0).where(z.notna())
    lean = x.rolling(N - H, min_periods=N - H - 2).sum() / N / sd
    fut, flat = side.shift(-H), side == 0
    return {"m": m, "z": z, "side": side, "head": np.log1p((z.abs() - DEAD).clip(0, 6)).mask(flat, z.abs()),
            "keep": (lean * side).mask(flat, lean.abs()).clip(-6, 6),
            "held": (fut == side).astype(float).where(fut.notna() & side.notna())}


def teach(f: dict, ok: Optional[pd.DataFrame] = None) -> dict:
    """The readings the percentage may learn from, packed: session number, [head, keep, side], outcome.
    `ok` = where a basket had enough stocks (or a stock enough turnover)."""
    y, a, b, s = (f[c].to_numpy() for c in ("held", "head", "keep", "side"))
    m = np.isfinite(y) & np.isfinite(a) & np.isfinite(b)
    if ok is not None:
        m &= ok.reindex(index=f["side"].index, columns=f["side"].columns).fillna(False).to_numpy(dtype=bool)
    return {"index": f["side"].index, "row": np.nonzero(m)[0].astype("int32"), "y": y[m].astype("int8"),
            "X": np.column_stack([a[m], b[m], s[m]]).astype("float32")}


def model(f: dict, day, ok: Optional[pd.DataFrame] = None) -> Optional[np.ndarray]:
    """Chance-of-lasting fit on readings whose outcome was known by `day`; None when too few. `f`: a frame or its
    `teach`. The side is in the fit: the market rose over these years, so a LONG label lasts longer than an equally
    clear SHORT one. Without it SHORT showed 62% and held 53% (26 Dec 2026 audit).

    Seven numbers: four for LONG / SHORT, then three for FLAT, which is a fit of its own (a label in the middle lasts
    when it is near the middle and the sessions that stay are small); NaN = too few FLAT readings yet."""
    t = f if "row" in f else teach(f, ok)
    k = int(np.searchsorted(t["row"], int(t["index"].searchsorted(pd.Timestamp(day), "right")) - H, "left"))
    X, y = t["X"][:k], t["y"][:k]
    flat = X[:, 2] == 0

    def fit(m, F):
        return logit_fit(F[m], y[m]) if m.sum() >= MIN_FIT and np.unique(y[m]).size == 2 else np.full(F.shape[1] + 1, np.nan)
    c = fit(~flat, np.column_stack([X[:, :2], X[:, 2] > 0]))
    return np.concatenate([c, fit(flat, X[:, :2])]) if np.all(np.isfinite(c)) else None


def press(head, keep, side, c: Optional[np.ndarray]):
    if c is None:
        return np.full(np.shape(head), np.nan)
    head, keep, side = np.asarray(head), np.asarray(keep), np.asarray(side)
    z = np.where(side == 0, c[4] + c[5] * head + c[6] * keep, c[0] + c[1] * head + c[2] * keep + c[3] * (side > 0))
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def reads(f: dict, day, c: Optional[np.ndarray]) -> dict:
    """{name: {word, press, z}} on `day`; {} when it is not a session on record."""
    day = pd.Timestamp(day)
    if day not in f["side"].index:
        return {}
    x = {k: f[k].loc[day] for k in ("side", "head", "keep", "z")}
    p = pd.Series(press(x["head"], x["keep"], x["side"], c), index=x["side"].index)
    return {str(n): ({"word": "no data"} if not np.isfinite(s) else
                     {"word": WORD[int(s)], "press": float(p[n]), "z": float(x["z"][n])})
            for n, s in x["side"].items()}


def frames(s: pd.DataFrame) -> dict:
    """{"sector" / "sub": frame} for every basket of the stock frame, subsector keys = 'sector' + SEP + 'sub';
    "x": every stock's own daily figure (sessions down, symbols across); "stock": what single stocks teach (`teach`)."""
    from src.analytics.sector_stance import EXCLUDE, SEP
    days, syms, t = tables(s, ("r", "turn", "deliv_per", "w", "w_sub", "w0"))
    x = daily(t["r"], t["turn"], t["deliv_per"])
    last = s.drop_duplicates("symbol", keep="last")
    last.index = last["symbol"].astype(str)
    sec = last["sector"].astype(str).reindex(syms).to_numpy()
    sub = (last["sector"].astype(str) + SEP + last["sub"].astype(str)).reindex(syms).to_numpy()
    X = pd.DataFrame(x, index=days, columns=[str(c) for c in syms])
    liq = pd.DataFrame((t["w"] > 0) & (t["w0"] >= FIT_CR) & ~np.isin(sec, EXCLUDE), index=days, columns=X.columns)
    # 200 stocks at a time: every stock's frame at once is several hundred MB
    parts = [teach(frame(X.iloc[:, i:i + 200]), liq.iloc[:, i:i + 200]) for i in range(0, X.shape[1], 200)]
    row = np.concatenate([p["row"] for p in parts])
    o = np.argsort(row, kind="stable")
    stock = {"index": days, "row": row[o], "y": np.concatenate([p["y"] for p in parts])[o],
             "X": np.concatenate([p["X"] for p in parts])[o]}
    return {"sector": frame(basket(x, t["w"], sec, days)), "sub": frame(basket(x, t["w_sub"], sub, days)),
            "x": X, "stock": stock}


def stock_frame(s: pd.DataFrame, days) -> dict:
    """The same reading for single stocks (a slice of the stock frame) on the market's sessions `days`."""
    days, syms, t = tables(s, days=days)
    return frame(pd.DataFrame(daily(t["r"], t["turn"], t["deliv_per"]), index=days, columns=[str(c) for c in syms]))

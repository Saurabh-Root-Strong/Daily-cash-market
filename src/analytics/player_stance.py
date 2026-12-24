"""
Player stance — one row per F&O participant (FII, Pro, Client, DII): which way each has been
moving its index-futures and index-options book, how long that has stood, and how likely the
label is to survive. The participant twin of the month-by-month stance table.

The measure, for each player and each book:

    net futures  = longs - shorts
    net options  = (calls bought + puts sold) - (calls sold + puts bought)
    share        = 100 x net / all open contracts in that book (all four players)

Why a share of the whole market and not contracts:
  * weekly expiry removes about half the option book in one evening, so a raw contract change
    reads "bullish" or "bearish" from settlement alone (22 Dec 2026: FII's raw change was
    +17,489 bullish on a day its bearish share grew);
  * lot-size cuts change every count but not a ratio;
  * every contract has two sides, so the four shares always sum to zero -- the four rows can
    never all be buyers.

Options are read on 5-session sums, so each reading holds one full weekly-expiry cycle.

  trend  = change in the share over TREND_N sessions, against its own trailing-year size
           (z, not demeaned: the label can never point against what the player actually did)
  recent = the same over RECENT_N sessions
  within +-DEAD of zero = flat
  a futures label that points against the contracts really added or cut (one lot size) = flat:
  at monthly expiry the whole book shrinks, so a short nobody touched grows as a share. 30 Dec 2025:
  FII net +639 contracts in 5 sessions, share says "selling". It hits 3% of FII's 5-session labels,
  always on small changes. Options have no such check: their raw changes are settlement every week.

Everything is computed from rows dated <= as_of. The labels describe positions; what they are
worth as a forecast is in STUDY (scripts/study_player_stance.py).
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from src.analytics.big_players import PLAYER_ORDER, _flow_state, _load, _lot_adjust, lot_change
from src.analytics.futures_stance import logit_fit

BOOKS = ("fut", "opt")
TREND_N, RECENT_N = 21, 5
OPT_SMOOTH = 5
DEAD = 0.25
Z_WIN, Z_MIN = 250, 120
STALE_DAYS = {TREND_N: 45, RECENT_N: 14}     # the window spans more calendar days than this = a gap
OPT_EXPIRY_DROP = -15.0   # % fall of the market's open option contracts in one session = an expiry. Since 2022
                          # no session without an index-option expiry fell this far (0 of ~640)
PRESS_H = 10
PRESS_MIN_FIT = 1000
TINY = 2.0      # % of all open option contracts: a book under this says nothing about a view
F = ["lhead", "slope", "recent_back"]
# Walk-forward, the options fit was over-confident at both ends (said 23% / 85%, happened 34% / 74%);
# its log-odds are pulled in by this factor, which lands every band within ~5 points. Chosen on the
# same walk-forward rows, so it is a calibration, not an independent result.
SHRINK = {"fut": 1.0, "opt": 0.6}

# scripts/study_player_stance.py, 23 Dec 2026, 2,219 sessions Jan 2018 - 22 Dec 2026.
STUDY = {"auc": {"fut": 0.71, "opt": 0.66}, "base": {"fut": 0.52, "opt": 0.53},
         "direction_tests": 64, "direction_best_t": 2.7,
         "fii_hit_10": {"fut": 53, "opt": 55}, "corr_past": {"fut": 0.57, "opt": 0.47},
         "short_auc": {"fut": 0.80, "opt": 0.89}}     # 5-session side still showing 2 sessions on


def _shares(wide: dict) -> tuple[dict, dict, dict]:
    """(share, net) per (player, book), and per book the sessions whose file is complete and balanced
    (longs = shorts across the four players). A bad options half does not void the futures half."""
    need = ["fut_idx_long", "fut_idx_short", "opt_idx_call_long", "opt_idx_call_short",
            "opt_idx_put_long", "opt_idx_put_short"]
    tot = sum(wide[p][need].fillna(0.0) for p in PLAYER_ORDER)
    ok = {}
    for book, legs in (("fut", need[:2]), ("opt", need[2:])):
        g = pd.concat([wide[p][legs].notna().all(axis=1) for p in PLAYER_ORDER], axis=1).all(axis=1)
        for a, b in zip(legs[::2], legs[1::2]):
            g &= (tot[a] > 0) & ((tot[a] - tot[b]).abs() <= 0.005 * tot[a])
        ok[book] = g
    f_all = tot["fut_idx_long"].where(ok["fut"])
    o_all = (tot["opt_idx_call_long"] + tot["opt_idx_put_long"]).where(ok["opt"])
    share, net = {}, {}
    for p in PLAYER_ORDER:
        w = wide[p]
        nf = (w["fut_idx_long"] - w["fut_idx_short"]).where(ok["fut"])
        no = ((w["opt_idx_call_long"] + w["opt_idx_put_short"])
              - (w["opt_idx_call_short"] + w["opt_idx_put_long"])).where(ok["opt"])
        net[p, "fut"], net[p, "opt"] = nf, no
        share[p, "fut"] = 100 * nf / f_all
        share[p, "opt"] = (100 * no.rolling(OPT_SMOOTH, min_periods=3).sum()
                           / o_all.rolling(OPT_SMOOTH, min_periods=3).sum()).where(ok["opt"])
    return share, net, ok


def _label(z: pd.Series) -> pd.Series:
    return pd.Series(np.select([z.isna(), z > DEAD, z < -DEAD], ["no data", "up", "down"], "flat"),
                     index=z.index)


def _zchg(s: pd.Series, n: int) -> tuple[pd.Series, pd.Series]:
    """Change over n sessions, and the same in units of its own trailing-year size (root mean square)."""
    d = s.diff(n)
    span = pd.Series(s.index, index=s.index).diff(n).dt.days
    d = d.where(span <= STALE_DAYS[n])
    size = np.sqrt((d ** 2).rolling(Z_WIN, min_periods=Z_MIN).mean())
    return d, d / size.where(size > 1e-9)


def build(wide: dict) -> dict:
    """{(player, book): frame} -- one row per session with share, net, z, label and the recent read."""
    share, net, ok = _shares(wide)
    out = {}
    for k, s in share.items():
        d, z = _zchg(s, TREND_N)
        d5, z5 = _zchg(s, RECENT_N)
        lab, lab5 = _label(z), _label(z5)
        if k[1] == "fut":
            w = wide[k[0]]
            real = _lot_adjust(w["fut_idx_long"]) - _lot_adjust(w["fut_idx_short"])
            lab = lab.mask((d * real.diff(TREND_N) <= 0) & lab.isin(["up", "down"]), "flat")
            lab5 = lab5.mask((d5 * real.diff(RECENT_N) <= 0) & lab5.isin(["up", "down"]), "flat")
        out[k] = pd.DataFrame({"net": net[k], "share": s, "chg": d, "z": z, "stance": lab,
                               "chg5": d5, "z5": z5, "recent": lab5, "ok": ok[k[1]]})
    return out


def pressure_frame(g: pd.DataFrame) -> pd.DataFrame:
    """Trailing features of the current label and whether the same label stood PRESS_H sessions on."""
    d = g["stance"].map({"up": 1.0, "down": -1.0})
    r = g["recent"].map({"up": 1.0, "down": -1.0, "flat": 0.0})
    fut = g["stance"].shift(-PRESS_H)
    return pd.DataFrame({
        "lhead": np.log1p((g["z"].abs() - DEAD).clip(0, 6)),
        "slope": (g["z"] - g["z"].shift(PRESS_H)) * d,
        "recent_back": r * d,
        "surv": (fut == g["stance"]).astype(float).where(fut.notna() & (fut != "no data") & d.notna()),
        "side": d}, index=g.index)


SHORT_H = 2                 # "next 1-2 days": does the 5-session side still show 2 sessions on?
SF = ["lhead", "drop", "run", "today"]


def short_frame(g: pd.DataFrame) -> pd.DataFrame:
    """The 5-session read's features, and whether the same side still showed SHORT_H sessions on.

    drop = how much of the 5-session change was made on its two OLDEST days. Those leave the window
    next, whatever the player does, so a read resting on them fades by arithmetic."""
    d = g["recent"].map({"up": 1.0, "down": -1.0})
    old = g["share"].shift(RECENT_N - SHORT_H) - g["share"].shift(RECENT_N)
    run = g.groupby((g["recent"] != g["recent"].shift()).cumsum()).cumcount() + 1
    fut = g["recent"].shift(-SHORT_H)
    return pd.DataFrame({
        "lhead": np.log1p((g["z5"].abs() - DEAD).clip(0, 6)),
        "drop": (old * d / g["chg5"].abs().where(g["chg5"].abs() > 1e-9)).clip(-3, 3),
        "run": np.log1p(run), "today": np.sign(g["share"].diff()) * d,
        "surv": (fut == g["recent"]).astype(float).where(fut.notna() & (fut != "no data") & d.notna()),
        "side": d}, index=g.index)


def short_pool(frames: dict, book: str) -> pd.DataFrame:
    keys = [k for k in frames if k[1] == book and not (book == "opt" and k[0] == "DII")]
    return pd.concat([short_frame(frames[k]).assign(player=k[0]) for k in keys])


def short_model(frames: dict, book: str):
    t = short_pool(frames, book).dropna(subset=SF + ["surv", "side"])
    if len(t) < PRESS_MIN_FIT or t["surv"].nunique() < 2:
        return None
    b = logit_fit(t[SF].to_numpy(), t["surv"].to_numpy())
    return b if np.all(np.isfinite(b)) else None


def nifty_after(recent: pd.Series, px: pd.DataFrame) -> dict | None:
    """How often Nifty rose over the next SHORT_H sessions after today's 5-session label, against all days.
    From the NEXT open (the file publishes after the close); only outcomes already known are counted."""
    now = recent.iloc[-1]
    if now == "no data":
        return None
    r = (px["close_val"].shift(-SHORT_H) / px["open_val"].shift(-1) - 1).reindex(recent.index)
    known = r.notna() & (recent != "no data")
    m = known & (recent == now)
    spells = int((m & ~m.shift(fill_value=False)).sum())    # days in one spell are one observation
    if spells < 30:
        return None
    up, base = float(100 * (r[m] > 0).mean()), float(100 * (r[known] > 0).mean())
    return {"up": up, "base": base, "days": int(m.sum()), "spells": spells,
            "real": bool(abs(up - base) > 200 * np.sqrt(0.25 / spells))}      # 2 standard errors


def _pool(frames: dict, book: str) -> pd.DataFrame:
    """All players' readings for one book. DII's option book is a small standing hedge: left out."""
    keys = [k for k in frames if k[1] == book and not (book == "opt" and k[0] == "DII")]
    return pd.concat([pressure_frame(frames[k]).assign(player=k[0]) for k in keys])


def pressure_model(frames: dict, book: str):
    """Coefficients from readings whose outcome is already known in `frames` (which end at as_of)."""
    t = _pool(frames, book).dropna(subset=F + ["surv", "side"])
    if len(t) < PRESS_MIN_FIT or t["surv"].nunique() < 2:
        return None
    b = logit_fit(t[F].to_numpy(), t["surv"].to_numpy())
    return b if np.all(np.isfinite(b)) else None


def press(row: pd.Series, model, shrink: float = 1.0, feats: list = F) -> float | None:
    if model is None or not np.all(np.isfinite(row[feats + ["side"]].to_numpy(dtype=float))):
        return None
    x = np.concatenate([[1.0], row[feats].to_numpy(dtype=float)])
    return float(1 / (1 + np.exp(-np.clip(shrink * (x @ model), -30, 30))))


# ── the board ────────────────────────────────────────────────────────────────
_SGN = {"up": 1, "down": -1}


def _run(st: pd.Series) -> dict:
    """How many sessions the last label has stood; censored = its true start is not in the record."""
    v = st.to_numpy()
    i = len(v) - 1
    while i > 0 and v[i - 1] == v[-1]:
        i -= 1
    return {"sessions": len(v) - i, "since": st.index[i].date(),
            "censored": bool(i == 0 or v[i - 1] == "no data")}


def _num(v) -> float | None:
    return float(v) if np.isfinite(v) else None


def view_of(fut: str, opt: str, net_fut: float, net_opt: float) -> tuple[str, str]:
    """(view, which books) from the two trend labels and the side actually held.

    A player still net short who is buying back is LESS BEARISH, not bullish. Pass opt="too small"
    or "no data" when the option book cannot be read."""
    if fut == "no data":
        return "no data", ""
    f, o = _SGN.get(fut, 0), _SGN.get(opt, 0)
    if f and o and f != o:
        return "mixed", "futures and options disagree"
    d = f or o
    if not d:
        return "no change", ""
    held = net_fut if f else net_opt
    word = ("bullish" if held >= 0 else "less bearish") if d > 0 else ("bearish" if held <= 0 else "less bullish")
    return word, "futures and options" if f and o else "futures only" if f else "options only"


def get_player_stance(as_of: date) -> dict:
    """The table's rows for the latest session <= as_of. {"error": ...} instead of raising."""
    try:
        got = _load(as_of)
    except Exception as exc:                                # noqa: BLE001
        return {"error": f"Could not read participant data: {exc}"}
    if got is None:
        return {"error": "No participant or Nifty data on or before that date."}
    wide, px, exp = got
    fr = build(wide)
    idx = fr["FII", "fut"].index
    if not len(idx):
        return {"error": "No participant rows on a Nifty session."}
    d0 = idx[-1]
    model = {b: pressure_model(fr, b) for b in BOOKS}
    model2 = {b: short_model(fr, b) for b in BOOKS}
    d5 = idx[-1 - RECENT_N] if len(idx) > RECENT_N else idx[0]
    expiry5 = bool(((exp > d5) & (exp <= d0)).any())
    opt_legs = ["opt_idx_call_long", "opt_idx_call_short", "opt_idx_put_long", "opt_idx_put_short"]
    opt_all = sum(wide[p].iloc[-1][opt_legs].sum() for p in PLAYER_ORDER)

    # one-day leg changes are mostly settlement when the whole market's book shrinks this much. Read from
    # the file itself: no expiry calendar to go stale, and it covers holidays and the pre-2022 years
    okd = fr["FII", "opt"]["ok"]
    calls_puts = sum(wide[p]["opt_idx_call_long"] + wide[p]["opt_idx_put_long"] for p in PLAYER_ORDER)
    opt_chg = float(100 * (calls_puts.iloc[-1] / calls_puts.iloc[-2] - 1)) \
        if len(idx) > 1 and okd.iloc[-2:].all() else None
    nets = {p: abs(fr[p, "fut"]["net"].iloc[-1]) for p in PLAYER_ORDER}
    biggest = max(nets, key=nets.get) if np.isfinite(list(nets.values())).all() and max(nets.values()) > 0 else None

    rows = []
    for p in PLAYER_ORDER:
        w = wide[p]
        fl, fs_ = w["fut_idx_long"].iloc[-1], w["fut_idx_short"].iloc[-1]
        r = {"name": p, "fut_long_pct": float(100 * fl / (fl + fs_)) if fl + fs_ > 0 else None,
             "opt_size_pct": float(100 * w.iloc[-1][opt_legs].sum() / opt_all) if opt_all else 0.0}
        for b in BOOKS:
            g = fr[p, b]
            n = g.iloc[-1]
            pf = pressure_frame(g.tail(PRESS_H + 1)).iloc[-1]
            r[b] = {"net": float(n["net"]) if np.isfinite(n["net"]) else None,
                    "stance": n["stance"], "recent": n["recent"], **_run(g["stance"]),
                    "z": float(n["z"]) if np.isfinite(n["z"]) else None,
                    "pressure": press(pf, model[b], SHRINK[b]),
                    # the 5-session read as its own row: label, how long it has shown, chance it lasts
                    "short": {"stance": n["recent"], **_run(g["recent"]),
                              "pressure": press(short_frame(g).iloc[-1], model2[b], feats=SF)}}
        if r["opt_size_pct"] < TINY:
            r["opt"].update(stance="too small", recent="too small", pressure=None)
            r["opt"]["short"].update(stance="too small", pressure=None)
        # new longs / longs closing / ... : named only when the bigger leg agrees with the share, and
        # never across a monthly expiry (expiring contracts look like closing)
        r["fut"]["how"] = None
        if not expiry5 and len(w) > RECENT_N:
            dl, ds = (_lot_adjust(w[c]).diff(RECENT_N).iloc[-1] for c in ("fut_idx_long", "fut_idx_short"))
            s = _flow_state(dl, ds)
            if {"LB": "up", "SC": "up", "SB": "down", "LU": "down"}.get(s) == r["fut"]["recent"]:
                r["fut"]["how"] = {"LB": "new longs", "SC": "shorts closing", "SB": "new shorts",
                                   "LU": "longs closing"}[s]
        r["view"], r["view_books"] = view_of(r["fut"]["stance"], r["opt"]["stance"],
                                             r["fut"]["net"] or 0, r["opt"]["net"] or 0)
        r["short_view"], r["short_books"] = view_of(r["fut"]["recent"], r["opt"]["recent"],
                                                    r["fut"]["net"] or 0, r["opt"]["net"] or 0)
        real = _lot_adjust(w["fut_idx_long"]) - _lot_adjust(w["fut_idx_short"])
        # contracts added or cut, in the lot size of the day shown
        lots = {n: lot_change(idx[-1 - n], d0) if len(idx) > n else "" for n in (RECENT_N, TREND_N)}
        r["net_chg"] = {n: _num(real.diff(n).iloc[-1]) for n in lots}
        r["net_lot"] = lots
        r["nifty"] = nifty_after(fr[p, "fut"]["recent"], px)
        rows.append(r)
    return {"data_date": d0.date(), "rows": rows, "complete": all(bool(fr["FII", b]["ok"].iloc[-1]) for b in BOOKS),
            "expiry5": expiry5, "sessions": len(idx), "biggest_net": biggest, "opt_oi_chg": opt_chg,
            "opt_expiry": opt_chg is not None and opt_chg <= OPT_EXPIRY_DROP}

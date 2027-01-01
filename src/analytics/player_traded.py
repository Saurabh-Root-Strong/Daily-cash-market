"""
How much of a player's change in index futures was really traded, and how much left by itself at an expiry?

NSE publishes two files a day: open positions (OI) and contracts traded (Vol). Away from an expiry

    change in net position = contracts bought - contracts sold

to the contract on nearly every day since 2018. On an expiry day settled contracts also leave, so

    expired = change in net position - traded

Traded is not the player's view on its own: part of it replaces the contracts that expired (on 59% of expiry days the
two have opposite signs), so it is shown beside the change and never decides the label.

What is left over without any index expiry is not "expired". It is a lot-size change, or the two files disagreeing
(about one day in a hundred, mostly a few contracts; 12 Jan 2026: FII 6,482). `left` says which.
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from src.analytics.big_players import PLAYER_ORDER, _lot_adjust, lot_change
from src.data.repository import query_dataframe


def load_traded(as_of: date, sessions: pd.DatetimeIndex, last: pd.Timestamp, settled: pd.DatetimeIndex) -> dict:
    """{"net": {player: contracts bought - sold per session, in the lot size of `last`}, "exp": index expiry days}.
    `last` = the last session of the position file, so both files are in the same units. A session without a
    traded file is NaN."""
    v = query_dataframe(
        """SELECT trade_date, client_type, fut_idx_long - fut_idx_short AS net FROM fao_participant
           WHERE upper(data_type) = 'VOL' AND trade_date <= ?""", [as_of])
    v["trade_date"] = pd.to_datetime(v["trade_date"])
    who = v["client_type"].astype(str).str.strip().str.upper()
    idx = sessions[sessions <= last]
    net = {p: _lot_adjust(v[who == p.upper()].drop_duplicates("trade_date").set_index("trade_date")["net"]
                          .astype(float).reindex(idx)) for p in PLAYER_ORDER}
    # every index, not only Nifty: in 2024 Bank Nifty expired on a Wednesday. The table starts in January 2022; before
    # that all monthly index futures expired with Nifty. `settled` (player_stance.fut_settled) holds those days, and the
    # few on which NSE's position file dropped the expired contracts a day late (30 Aug 2019).
    e = query_dataframe("""SELECT DISTINCT trade_date FROM fno_bhavcopy
                           WHERE instrument = 'FUTIDX' AND trade_date = expiry_date AND trade_date <= ?""", [as_of])
    return {"net": net, "exp": pd.DatetimeIndex(pd.to_datetime(e["trade_date"])).union(pd.DatetimeIndex(settled))}


def split(t: dict | None, p: str, a: pd.Timestamp | None, b: pd.Timestamp, net_chg: float | None) -> dict:
    """The change from the close of a to the close of b, in two parts. None = a traded file is missing in between."""
    none = {"traded": None, "expired": None, "left": ""}
    if t is None or a is None or net_chg is None or not np.isfinite(net_chg):
        return none
    s = t["net"][p]
    s = s[(s.index > a) & (s.index <= b)]
    if not len(s) or s.isna().any():
        return none
    traded = float(s.sum())
    rest = float(net_chg) - traded
    if abs(rest) < 0.5:
        return {"traded": traded, "expired": 0.0, "left": ""}
    e = t["exp"]
    left = "expiry" if ((e > a) & (e <= b)).any() else "lot" if lot_change(a, b) else "files"
    return {"traded": traded, "expired": rest, "left": left}

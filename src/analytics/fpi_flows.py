"""
FPI Capital Flow Analytics — NSDL FPI investment flow signals.

Key concepts:
  Equity net flow > 0  → foreign money entering Indian equity market → bullish pressure
  Equity net flow < 0  → FPI selling → supply / bearish pressure

  Risk Appetite Score  = equity_net_15d / (|equity| + |debt| + |hybrid| + ε) × 100
    100% = 100% of net flow in equity (max risk-on)
    0%   = neutral / mixed
    <0%  = net selling equity while buying debt (risk-off flight)

  Last-15-sessions summary = what they bought and sold, and how this equity total ranks against every
  other 15-session stretch on record. No bullish / bearish verdict: the old score sat at its maximum in
  83% of stretches (audit 23 Dec 2026) and the record (from May 2026) is too short to test a forecast.
"""
from __future__ import annotations

from datetime import date, timedelta

import pandas as pd

from src.data.repository import query_dataframe

__all__ = [
    "get_fpi_summary",
    "get_fpi_category_breakdown",
    "get_fpi_risk_appetite",
    "get_fpi_15d_outlook",
    "get_fpi_available_dates",
    "get_fpi_date_range",
]

_EQUITY_CATS = {"Equity"}
_DEBT_CATS   = {"Debt", "Debt-VRR"}
_RISK_CATS   = {"Equity", "Hybrid"}


def get_fpi_available_dates() -> list[date]:
    """All distinct dates with FPI data, most recent first."""
    df = query_dataframe(
        "SELECT DISTINCT trade_date FROM fpi_nsdl_flows ORDER BY trade_date DESC"
    )
    # Plain dates: a pandas Timestamp never equals a datetime.date, so callers
    # testing "is the chosen day in this list" would always get False.
    return [pd.Timestamp(d).date() for d in df["trade_date"]] if not df.empty else []


def get_fpi_date_range() -> tuple[date | None, date | None]:
    """Return (min_date, max_date) of data in DB, or (None, None) if empty."""
    df = query_dataframe(
        "SELECT MIN(trade_date) AS min_d, MAX(trade_date) AS max_d FROM fpi_nsdl_flows"
    )
    if df.empty:
        return None, None
    min_d = df["min_d"].iloc[0]
    max_d = df["max_d"].iloc[0]
    # DuckDB returns NaT/NaN when table is empty
    if pd.isna(min_d) or pd.isna(max_d):
        return None, None
    return pd.Timestamp(min_d).date(), pd.Timestamp(max_d).date()


def pick_fpi_date(selected: date, available: list[date]) -> tuple[date, str]:
    """
    The day the FPI page should show for a chosen date, and a note when it is
    not that day. Falls back to the last day on or before the choice, never to
    a later one, unless the record had not started yet.
    """
    if not available or selected in available:
        return selected, ""
    earlier = [d for d in available if d <= selected]
    if earlier:
        day = max(earlier)
        return day, (f"No FPI data for {selected:%d %b %Y}. "
                     f"Showing the last day before it: {day:%d %b %Y}.")
    day = max(available)
    return day, (f"FPI data starts on {min(available):%d %b %Y}, after the chosen "
                 f"{selected:%d %b %Y}. Showing the latest day instead: {day:%d %b %Y}.")


def get_fpi_summary(as_of_date: date, lookback_days: int = 180) -> pd.DataFrame:
    """
    Daily FPI flows for all categories, last N calendar days up to as_of_date.
    Returns columns: trade_date, category, gross_purchase_cr, gross_sales_cr, net_investment_cr
    """
    start = as_of_date - timedelta(days=lookback_days)
    return query_dataframe("""
        SELECT trade_date, category, gross_purchase_cr, gross_sales_cr, net_investment_cr
        FROM fpi_nsdl_flows
        WHERE trade_date >= ? AND trade_date <= ?
        ORDER BY trade_date, category
    """, [start, as_of_date])


def get_fpi_category_breakdown(as_of_date: date, lookback_days: int = 15) -> pd.DataFrame:
    """
    Cumulative flow per category over last N calendar days: the same window as get_fpi_summary.
    Returns: category, gross_purchase_cr, gross_sales_cr, net_investment_cr, net_pct
    """
    start = as_of_date - timedelta(days=lookback_days)
    df = query_dataframe("""
        SELECT category,
               SUM(gross_purchase_cr) AS gross_purchase_cr,
               SUM(gross_sales_cr)    AS gross_sales_cr,
               SUM(net_investment_cr) AS net_investment_cr
        FROM fpi_nsdl_flows
        WHERE trade_date >= ? AND trade_date <= ?
        GROUP BY category
        ORDER BY net_investment_cr DESC
    """, [start, as_of_date])

    if df.empty:
        return df

    total_abs = df["net_investment_cr"].abs().sum()
    df["net_pct"] = (df["net_investment_cr"] / (total_abs + 1e-9) * 100).round(1)
    return df


def get_fpi_risk_appetite(as_of_date: date, lookback_days: int = 90) -> pd.DataFrame:
    """
    Daily risk appetite score time series (last N calendar days).
    Columns: trade_date, equity_net, debt_net, hybrid_net, total_net, risk_score
    risk_score = equity_net / (|equity| + |debt| + |hybrid| + ε) × 100
    """
    start = as_of_date - timedelta(days=lookback_days)
    raw = query_dataframe("""
        SELECT trade_date, category, net_investment_cr
        FROM fpi_nsdl_flows
        WHERE trade_date >= ? AND trade_date <= ?
        ORDER BY trade_date
    """, [start, as_of_date])

    if raw.empty:
        return pd.DataFrame()

    pivot = raw.pivot_table(
        index="trade_date", columns="category",
        values="net_investment_cr", aggfunc="sum", fill_value=0,
    ).reset_index()

    pivot["equity_net"]  = pivot.get("Equity", 0)
    pivot["debt_net"]    = pivot.get("Debt", 0) + pivot.get("Debt-VRR", 0)
    pivot["hybrid_net"]  = pivot.get("Hybrid", 0)
    pivot["others_net"]  = pivot.get("Others", 0)
    pivot["total_net"]   = (
        pivot["equity_net"] + pivot["debt_net"] +
        pivot["hybrid_net"] + pivot["others_net"]
    )
    denom = (
        pivot["equity_net"].abs() + pivot["debt_net"].abs() +
        pivot["hybrid_net"].abs() + 1e-9
    )
    pivot["risk_score"] = (pivot["equity_net"] / denom * 100).round(1)

    cols = ["trade_date", "equity_net", "debt_net", "hybrid_net", "others_net",
            "total_net", "risk_score"]
    return pivot[[c for c in cols if c in pivot.columns]].sort_values("trade_date")


RANK_SESSIONS = 740      # about 3 years
# Measured 23 Dec 2026, scripts/study_fpi_forward.py: 5/15/30-session equity flow against Nifty from the next
# open over 1/2/5/15 sessions, 3,255 sessions. Rank correlations -0.05 to +0.01, none beats shifted dates.


def get_fpi_15d_outlook(as_of_date: date) -> dict:
    """
    What FPIs did over the last 15 sessions on record. Description only, no market call.

    Returns dict with:
      equity_15d / debt_15d — cumulative net flow over the last 15 data dates (Cr)
      risk_score     — avg risk appetite score (%) over those dates
      capital_flight — bool: net sellers of BOTH equity and debt, each by more than 2,000 Cr
      days_of_data   — sessions actually summed (fewer than 15 early in the record)
      first / last   — the dates summed
      rank_pct       — % of the earlier 15-session stretches of the last 3 years with a smaller equity total (None: too few)
      stretches      — how many stretches that rank rests on
      rationale      — the same in plain words
    """
    appetite = get_fpi_risk_appetite(as_of_date, lookback_days=3650)
    if appetite.empty:
        return _empty_outlook("No FPI data available")
    eq = appetite["equity_net"].astype(float)
    last15 = appetite.tail(15)
    n = len(last15)
    equity, debt = float(last15["equity_net"].sum()), float(last15["debt_net"].sum())
    # flows grew several-fold since 2013, so a stretch is ranked against the last 3 years only
    past = eq.rolling(15).sum().dropna().iloc[:-1].tail(RANK_SESSIONS)
    rank = float(100 * (past < equity).mean()) if n == 15 and len(past) >= 60 else None
    out = {
        "equity_15d": round(equity, 1), "debt_15d": round(debt, 1),
        "risk_score": round(float(last15["risk_score"].mean()), 1),
        "capital_flight": equity < -2000 and debt < -2000, "days_of_data": n,
        "first": pd.Timestamp(last15["trade_date"].iloc[0]).date(),
        "last": pd.Timestamp(last15["trade_date"].iloc[-1]).date(),
        "rank_pct": rank, "stretches": int(len(past)),
    }
    out["rationale"] = _build_rationale(out)
    return out


def _empty_outlook(reason: str) -> dict:
    return {"equity_15d": 0.0, "debt_15d": 0.0, "risk_score": 0.0, "capital_flight": False, "days_of_data": 0,
            "first": None, "last": None, "rank_pct": None, "stretches": 0, "rationale": reason}


def _build_rationale(o: dict) -> str:
    def did(x):
        return f"{'bought' if x >= 0 else 'sold'} ₹{abs(x):,.0f} Cr"
    parts = [f"FPIs {did(o['equity_15d'])} of equity and {did(o['debt_15d'])} of debt, net, over "
             f"{o['days_of_data']} sessions ({o['first']:%d %b} to {o['last']:%d %b %Y})."]
    if o["rank_pct"] is not None:
        parts.append(f"That equity figure is higher than {o['rank_pct']:.0f}% of the {o['stretches']} earlier "
                     f"15-session stretches {'of the last 3 years' if o['stretches'] >= RANK_SESSIONS else 'on record'} "
                     "(they overlap).")
    if o["capital_flight"]:
        parts.append("They were net sellers of both equity and debt.")
    parts.append("This is what they did, not a forecast: from 2013 to 2026 such buying or selling said nothing "
                 "reliable about Nifty over the next 1 to 15 sessions.")
    return " ".join(parts)

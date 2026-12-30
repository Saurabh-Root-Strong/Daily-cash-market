"""Headless render of the Options Analysis page (index and stock), including the ranked
strike-session box and the stage record, so a view calling an analytics function that is not
there fails here instead of in the browser."""
from __future__ import annotations

import pytest

st_testing = pytest.importorskip("streamlit.testing.v1")
AppTest = st_testing.AppTest


def _render_page() -> None:
    """AppTest re-executes this function's source alone: imports live inside it."""
    import pandas as pd
    import streamlit as st

    from src.dashboard.views import options_analysis
    from src.data.repository import query_dataframe

    d = query_dataframe("SELECT max(trade_date) d FROM fno_bhavcopy WHERE instrument = 'OPTIDX'", [])
    day = pd.Timestamp(d["d"].iat[0]).date()
    options_analysis.render(st.session_state.get("_day", day))


def _has_data() -> bool:
    try:
        from src.data.repository import query_dataframe
        n = query_dataframe("SELECT count(*) n FROM fno_bhavcopy WHERE instrument = 'OPTIDX'", [])
        return bool(n["n"].iat[0])
    except Exception:                                                  # noqa: BLE001
        return False


def _run(**state):
    at = AppTest.from_function(_render_page, default_timeout=300)
    for k, v in state.items():
        at.session_state[k] = v
    at.run()
    assert not at.exception, "; ".join(str(e.message) for e in at.exception)
    return " ".join(m.value for m in at.markdown)


@pytest.mark.skipif(not _has_data(), reason="fno_bhavcopy not populated")
@pytest.mark.parametrize("index", ["NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "NIFTYNXT50"])
def test_expiry_table_on_every_index(index):
    at = AppTest.from_function(_render_page, default_timeout=300)
    at.session_state["oa_index"] = index
    at.run()
    assert not at.exception, "; ".join(str(e.message) for e in at.exception)
    assert any("Expiry by expiry" in m.value for m in at.markdown)
    df = [d for d in at.dataframe if "Positions say" in getattr(d.value, "columns", [])]
    from src.data.repository import query_dataframe
    live = query_dataframe("""SELECT COALESCE(SUM(open_interest), 0) o FROM fno_bhavcopy WHERE instrument = 'OPTIDX' AND symbol = ?
        AND trade_date = (SELECT max(trade_date) FROM fno_bhavcopy WHERE instrument = 'OPTIDX') AND expiry_date > trade_date""", [index])
    if not live["o"].iloc[0]:                  # Nifty Next 50 after 29 Dec 2026: the page must say so, not draw a dead month
        assert not df and any("No contract with a session left" in c.value for c in at.caption)
        return
    assert df, "table missing"
    v = df[0].value
    assert 1 <= len(v) <= 6 and v["Contract"].str.contains("month|week|beyond|1–2 days").all()
    if index == "NIFTY":                       # Nifty has weeklies: a week row unless the month ends this week
        assert v["Contract"].str.startswith(("this week", "current month")).iloc[0]
        assert not v["Contract"].str.contains("1–2 days").any()
    elif v["Contract"].str.contains("1–2 days").any():   # monthly-only index: the short row on top
        assert v["Contract"].iloc[0].startswith("next 1–2 days") and "Next 2 days, before" in v.columns


@pytest.mark.skipif(not _has_data(), reason="fno_bhavcopy not populated")
def test_expiry_picker_by_the_panels_switches_the_whole_page():
    at = AppTest.from_function(_render_page, default_timeout=300)
    at.run()
    assert not at.exception
    sym = at.session_state["oa_index"]
    k1, k2, k3 = (f"oa_exp{n}_{sym}" for n in ("", "2", "3"))
    box = at.selectbox(key=k3)
    assert box.value == at.session_state[k1]
    was = box.value
    box.select_index(0 if box.index else 1).run()
    assert not at.exception, "; ".join(str(e.message) for e in at.exception)
    other = at.session_state[k3]
    assert other != was
    # the page's own picker and the copy above the PUTS grid follow
    assert at.session_state[k1] == other
    assert at.selectbox(key=k1).value == other and at.selectbox(key=k2).value == other
    assert at.selectbox(key=k3).value == other


@pytest.mark.skipif(not _has_data(), reason="fno_bhavcopy not populated")
@pytest.mark.parametrize("state", [
    {},
    {"oa_top_by": "oi", "oa_top_side": "PE", "oa_top_d": "each", "oa_top_n": 10, "oa_by": "IV"},
    {"oa_view": "Stock options"},
    {"oa_drv_style": "Line"},
    {"oa_drv_style": "Candles", "oa_span": 40},
    {"oa_span": 5, "_oa_drv_page": 5, "oa_drv_span": 40},      # panels wider than the page
    {"oa_drv_span": "cycle", "_oa_drv_page": 10},
])
def test_page_renders_with_the_ranked_box(state):
    body = _run(**state)
    assert "→" in body                     # at least one ranked or flagged line
    assert "🏆" in body or "Biggest for this stage" in body or "Since the cycle" in body


@pytest.mark.skipif(not _has_data(), reason="fno_bhavcopy not populated")
@pytest.mark.parametrize("stock", ["RELIANCE", "BOSCHLTD"])
def test_expiry_table_on_stock_options(stock):
    """Stocks: monthly rows only, the stock wording, and an ex-date ahead named per row."""
    at = AppTest.from_function(_render_page, default_timeout=300)
    at.session_state["oa_view"] = "Stock options"
    at.session_state["oa_stock"] = stock
    at.run()
    assert not at.exception, "; ".join(str(e.message) for e in at.exception)
    df = [d for d in at.dataframe if "Positions say" in getattr(d.value, "columns", [])]
    assert df, "table missing"
    v = df[0].value
    assert 2 <= len(v) <= 5 and v["Contract"].str.contains("month|beyond|1–2 days").all()
    assert not v["Contract"].str.contains("week").any()
    assert v["Contract"].iloc[0].startswith("next 1–2 days")       # stocks list no weeklies
    assert v["Next 2 days, before"].iloc[0] != "—" and (v["Next 2 days, before"].iloc[1:] == "—").all()
    cap = " ".join(c.value for c in at.caption)
    assert "5 indices" not in cap and "ban list" in cap
    if "Before expiry" in v.columns:
        assert v["Before expiry"].str.startswith(("⚠", "")).all()


@pytest.mark.skipif(not _has_data(), reason="fno_bhavcopy not populated")
def test_demerger_eve_blanks_broken_ranges():
    """TATAMOTORS 13 Oct 2025: premiums collapsed before an adjustment that corp_actions does not list."""
    from datetime import date
    at = AppTest.from_function(_render_page, default_timeout=300)
    at.session_state["oa_view"] = "Stock options"
    at.session_state["oa_stock"] = "TATAMOTORS"
    at.session_state["_day"] = date(2025, 10, 13)
    at.run()
    assert not at.exception, "; ".join(str(e.message) for e in at.exception)
    body = " ".join(m.value for m in at.markdown)
    assert "far below the stock's recent moves" in body

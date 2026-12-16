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
    assert df, "table missing"
    v = df[0].value
    assert 1 <= len(v) <= 5 and v["Contract"].str.contains("month|week|beyond").all()
    if index == "NIFTY":                       # Nifty has weeklies: a week row unless the month ends this week
        assert v["Contract"].str.startswith(("this week", "current month")).iloc[0]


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

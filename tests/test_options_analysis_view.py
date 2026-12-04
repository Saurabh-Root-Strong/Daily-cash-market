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
@pytest.mark.parametrize("state", [
    {},
    {"oa_top_by": "oi", "oa_top_side": "PE", "oa_top_d": "each", "oa_top_n": 10, "oa_by": "IV"},
    {"oa_view": "Stock options"},
])
def test_page_renders_with_the_ranked_box(state):
    body = _run(**state)
    assert "→" in body                     # at least one ranked or flagged line
    assert "🏆" in body or "Biggest for this stage" in body or "Since the cycle" in body

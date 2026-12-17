"""Futures Analysis backtest on a renamed stock: the stance record files Tata Motors as TMPV, the
bhavcopy of 2025 as TATAMOTORS. Both the backtest's 'said then' table and 'what happened next' must
fill, from today's page (TMPV) and from a 2025 page (TATAMOTORS)."""
from __future__ import annotations

from datetime import date

import pytest

st_testing = pytest.importorskip("streamlit.testing.v1")
AppTest = st_testing.AppTest


def _render_page() -> None:
    import streamlit as st

    from src.dashboard.views import futures_analysis
    futures_analysis.render(st.session_state["_day"])


def _has_data() -> bool:
    try:
        from src.data.repository import query_dataframe
        n = query_dataframe("SELECT count(*) n FROM fno_bhavcopy WHERE symbol = 'TATAMOTORS' AND instrument = 'FUTSTK'", [])
        return bool(n["n"].iat[0])
    except Exception:                                                  # noqa: BLE001
        return False


@pytest.mark.skipif(not _has_data(), reason="no TATAMOTORS futures in the file")
@pytest.mark.parametrize("page_day, sym, pick", [
    (date(2026, 12, 16), "TMPV", date(2025, 6, 16)),
    (date(2025, 6, 17), "TATAMOTORS", date(2025, 6, 10)),
])
def test_backtest_follows_a_renamed_stock(page_day, sym, pick):
    at = AppTest.from_function(_render_page, default_timeout=600)
    at.session_state["_day"] = page_day
    at.session_state["fa_view"] = "Stock futures"
    at.session_state["fa_stock"] = sym
    at.session_state["fa_bt_day"] = pick
    at.run()
    assert not at.exception, "; ".join(str(e.message) for e in at.exception)
    text = " ".join(m.value for m in at.markdown) + " ".join(c.value for c in at.caption)
    assert "No stance row" not in text and "had no futures" not in text
    assert "What the table said then" in text and "What happened next" in text
    tables = [d.value for d in at.dataframe if "Trend stance" in getattr(d.value, "columns", [])]
    assert len(tables) >= 2 and all(len(t) >= 3 for t in tables)      # today's table + the one on the pick date

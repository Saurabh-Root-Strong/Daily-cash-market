"""Headless render of the F&O Trades page: the lists on landing, and one stock opened under them
(futures stance table, options expiry table, record of turns)."""
from __future__ import annotations

import pytest

st_testing = pytest.importorskip("streamlit.testing.v1")
AppTest = st_testing.AppTest


def _render_page() -> None:
    """AppTest re-executes this function's source alone: imports live inside it."""
    import pandas as pd
    import streamlit as st

    from src.dashboard.cache import turns_opt
    from src.dashboard.views import fno_trades
    from src.data.repository import query_dataframe

    turns_opt.AUTO_BUILD = False            # no background threads behind a headless run

    d = query_dataframe("SELECT max(trade_date) d FROM fno_bhavcopy WHERE instrument = 'FUTSTK'", [])
    fno_trades.render(st.session_state.get("_day") or pd.Timestamp(d["d"].iat[0]).date())


def _has_data() -> bool:
    try:
        from src.data.repository import query_dataframe
        n = query_dataframe("SELECT count(*) n FROM fno_bhavcopy WHERE instrument = 'FUTSTK'", [])
        return bool(n["n"].iat[0])
    except Exception:                                                  # noqa: BLE001
        return False


def _run(**state):
    at = AppTest.from_function(_render_page, default_timeout=600)
    for k, v in state.items():
        at.session_state[k] = v
    at.run()
    assert not at.exception, "; ".join(str(e.message) for e in at.exception)
    return at


@pytest.mark.skipif(not _has_data(), reason="fno_bhavcopy not populated")
@pytest.mark.parametrize("window", [1, 5, 10])
def test_lists_render(window):
    at = _run(ft_window=window)
    cols = [list(getattr(d.value, "columns", [])) for d in at.dataframe]
    lists = [c for c in cols if "Turn" in c and any(x.startswith("Fut (1–2d") for x in c)
             and any(x.startswith("Opt (1–2d") for x in c) and "Far month" not in c]
    assert lists or any("No stock" in i.value for i in at.info)


@pytest.mark.skipif(not _has_data(), reason="fno_bhavcopy not populated")
def test_opened_stock_shows_both_tables_and_record():
    at = _run(ft_window=5, ft_pick="RELIANCE")
    cols = [set(getattr(d.value, "columns", [])) for d in at.dataframe]
    assert any("Trend stance" in c for c in cols), "futures stance table missing"
    assert any("Positions say" in c for c in cols), "options expiry table missing"
    assert any("How long it lasted" in c for c in cols), "record of turns missing"


@pytest.mark.skipif(not _has_data(), reason="fno_bhavcopy not populated")
def test_past_date_renamed_stock_reads_its_old_name():
    """16 Jun 2025: the panel files Tata Motors as TMPV, the bhavcopy that day as TATAMOTORS. The futures
    stance table must still fill (it read 0 rows before the rename map), and the options table must be
    asked for TATAMOTORS."""
    from datetime import date
    at = _run(_day=date(2025, 6, 16), ft_window=5, ft_pick="TMPV")
    cols = [set(getattr(d.value, "columns", [])) for d in at.dataframe]
    stance = [d.value for d in at.dataframe if "Trend stance" in getattr(d.value, "columns", [])]
    assert stance and len(stance[0]) >= 3, "stance table empty for a renamed stock on a past date"
    assert any("TATAMOTORS" in m.value for m in at.markdown), "options table not read under the day's name"
    assert any("How long it lasted" in c for c in cols)

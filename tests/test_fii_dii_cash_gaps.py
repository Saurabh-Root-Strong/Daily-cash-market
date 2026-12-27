"""Missed FII / DII cash sessions are filled once, only from a source that agrees with NSE."""
from datetime import date, timedelta

import pandas as pd
import pytest

from src.data import repository as repo
from src.ingestion import fii_dii_cash_fetcher as f

DAYS = [date(2026, 11, 1) + timedelta(days=i) for i in range(30)]
MISS = DAYS[12]


@pytest.fixture
def world(monkeypatch):
    src = pd.DataFrame({"trade_date": DAYS, "fii_net": [float(i) for i in range(30)], "dii_net": [float(-i) for i in range(30)]})
    ref = src[src["trade_date"] != MISS].rename(columns={"fii_net": "f", "dii_net": "d"})
    wrote = []

    class R:
        def upsert_fii_dii_cash(self, df):
            wrote.append(df)
            return len(df)
    monkeypatch.setattr(f, "missing_sessions", lambda: [MISS])
    monkeypatch.setattr(f, "get_repository", lambda: R())
    monkeypatch.setattr(f, "fetch_fii_dii_insights_market", lambda: src)
    monkeypatch.setattr(repo, "query_dataframe", lambda *a: ref.copy())
    return src, wrote


def test_only_the_missing_session_is_written(world):
    assert f.fill_missing_sessions() == 1 and world[1][0]["trade_date"].tolist() == [MISS]


def test_a_source_that_disagrees_with_nse_is_not_used(world):
    world[0].loc[3, "fii_net"] += 50
    assert f.fill_missing_sessions() == 0 and world[1] == []


def test_no_source_or_no_figures_writes_nothing(world, monkeypatch):
    world[0].loc[12, "dii_net"] = None
    assert f.fill_missing_sessions() == 0
    monkeypatch.setattr(f, "fetch_fii_dii_insights_market", lambda: pd.DataFrame())
    assert f.fill_missing_sessions() == 0 and world[1] == []


def test_nothing_missing_asks_nobody(world, monkeypatch):
    monkeypatch.setattr(f, "missing_sessions", lambda: [])
    monkeypatch.setattr(f, "fetch_fii_dii_insights_market", lambda: 1 / 0)
    assert f.fill_missing_sessions() == 0

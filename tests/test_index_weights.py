"""Index weights: nearest NSE file, drifted by price, re-summed; missing members flagged."""
import json

import pandas as pd
import pytest

from src.analytics import index_weights as iw


@pytest.fixture
def snap(tmp_path, monkeypatch):
    monkeypatch.setattr(iw, "SNAP_DIR", tmp_path)
    monkeypatch.setattr(iw, "EQBTST_DIR", tmp_path / "none")
    for d, w in (("2026-12-10", {"A": 50.0, "B": 30.0, "C": 20.0}), ("2026-12-17", {"A": 40.0, "B": 40.0, "C": 20.0})):
        (tmp_path / f"weights_X_{d.replace('-', '')}.json").write_text(json.dumps({"day": d, "w": w}))
    # each file holds the previous session's close
    monkeypatch.setattr(iw, "_sessions_before", lambda days: [d - pd.Timedelta(days=1) for d in days])
    return tmp_path


def test_exact_file_day_is_untouched(snap, monkeypatch):
    monkeypatch.setattr(iw, "_growth", lambda syms, a, b: (pd.Series(1.0, index=syms), 0))
    w, info = iw.weights_on("X", "2026-12-16", ("A", "B", "C"))
    assert w == {"A": 40.0, "B": 40.0, "C": 20.0} and info["drift"] == 0 and info["exact"]


def test_drift_moves_with_price_and_resums(snap, monkeypatch):
    monkeypatch.setattr(iw, "_growth", lambda syms, a, b: (pd.Series({"A": 2.0, "B": 1.0, "C": 1.0}), 3))
    w, info = iw.weights_on("X", "2026-12-19", ("A", "B"))
    # 40x2 : 40 : 20 -> 80/140, 40/140
    assert w["A"] == pytest.approx(80 / 140 * 100) and w["B"] == pytest.approx(40 / 140 * 100)
    assert info["drift"] == 3 and not info["backwards"]


def test_member_not_in_file_has_no_weight(snap, monkeypatch):
    monkeypatch.setattr(iw, "_growth", lambda syms, a, b: (pd.Series(1.0, index=syms), 0))
    w, info = iw.weights_on("X", "2026-12-16", ("A", "WIPRO"))
    assert "WIPRO" not in w and info["missing"] == ["WIPRO"]


def test_before_first_file_is_an_estimate(snap, monkeypatch):
    monkeypatch.setattr(iw, "_growth", lambda syms, a, b: (pd.Series(1.0, index=syms), 40))
    _, info = iw.weights_on("X", "2026-10-01", ("A",))
    assert info["backwards"] and not info["exact"]

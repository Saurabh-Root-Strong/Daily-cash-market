"""Big Nifty moves: the swing cutter of the study and the folded box on Sector Performance."""
import importlib.util
import json
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from src.dashboard.views import big_moves_box as bm

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("study_big", ROOT / "scripts/study_big_nifty_moves.py")
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)


def test_swings_run_from_turning_point_to_turning_point():
    c = np.array([100, 103, 106, 104, 101, 99, 100, 104, 108, 103.])
    got = study.swings(c, .04)
    assert (2, 5, -1) in got and (5, 8, 1) in got
    assert all(a[1] == b[0] and a[2] == -b[2] for a, b in zip(got, got[1:]))
    assert study.swings(np.array([100, 101, 100, 101, 100.]), .04) == []       # nothing that big


def test_split_adds_nifty_weight_per_side():
    got = bm.split({"Banking": 30., "IT": 10., "Unknown": 10.}, {"Banking": "short", "IT": "long"})
    assert got == pytest.approx({"short": .6, "long": .2, "no data": .2}) and sum(got.values()) == pytest.approx(1)


def test_table_lists_every_sector_heaviest_first():
    s = json.loads((ROOT / "data/big_nifty_moves/summary.json").read_text(encoding="utf-8"))
    t = bm.table(s, {"IT": 10., "Banking": 30.}, {"Banking": "short"})
    assert list(t["Sector"][:2]) == ["Banking", "IT"] and len(t) == len(s["RALLY"]["sectors"]) and set(t) == set(bm._HELP)
    assert t.loc[0, bm.W] == "75%" and t.loc[0, bm.ST] == ["F▼ SHORT"]
    assert (t.loc[2:, bm.UP] == "—").all()
    assert len(bm.table(s, {}, {})) == len(t)                                  # weights not read


def test_box_never_breaks_the_page(monkeypatch):
    said = []
    monkeypatch.setattr(bm.st, "caption", said.append)
    monkeypatch.setattr(bm, "cached_nifty_sector_weights", lambda *a: 1 / 0)
    bm.render(date(2026, 12, 24), date(2026, 12, 24), {})
    assert "not read" in said[0]

"""Index Performance's stock options column must equal Options Analysis' 'Positions say'."""
from datetime import date

import numpy as np
import pytest

from src.analytics import options_stance as osn


def _db_day():
    try:
        from src.analytics import options_board as ob
        u = ob.get_option_universe(date(2026, 12, 21))
        return date(2026, 12, 21) if u.get("stock") else None
    except Exception:                                                  # noqa: BLE001
        return None


@pytest.mark.parametrize("d", [date(2026, 12, 21), date(2026, 2, 12)])
def test_batch_equals_the_options_table(d):
    if _db_day() is None:
        pytest.skip("no F&O database")
    syms = ("HDFCBANK", "SBIN", "AUBANK")
    want, ref = {}, {}
    for s in syms:
        ct = osn.contract_table(d, s, "OPTSTK")
        ct = ct[ct["slot"].isin(["near", "next"])]
        want[s] = list(ct["expiry"])
        ref.update({(s, r.expiry): (r.stance, r.bull5, r.bear5) for r in ct.itertuples()})
    got = osn.positions_batch(d, want)
    assert ref and set(ref) <= set(got)
    for k, (w, b, r) in ref.items():
        assert got[k]["stance"] == w and np.isclose(got[k]["bull5"], b) and np.isclose(got[k]["bear5"], r)


def test_expiring_today_and_empty_asks_read_nothing():
    d = date(2026, 12, 21)
    assert osn.positions_batch(d, {}) == {}
    assert osn.positions_batch(d, {"SBIN": [d, None]}) == {}           # settles today / no expiry: no query

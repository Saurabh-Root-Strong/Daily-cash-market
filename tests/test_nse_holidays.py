"""config/nse_holidays.yaml: next year's list is in, weekdays only, and Muhurat days stay sessions."""
from datetime import date

from src.analytics.fno_stocks import _nse_holidays


def test_2027_matches_the_nse_circular():
    got = sorted(d for d in _nse_holidays() if d.year == 2027)
    assert got == [date(2027, m, d) for m, d in ((1, 26), (3, 10), (3, 22), (3, 26), (4, 14), (4, 15), (4, 19), (5, 17), (6, 16))]
    assert all(d.weekday() < 5 for d in got)

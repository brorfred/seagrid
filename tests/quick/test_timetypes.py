"""Quick tests for seagrid.timetypes."""

from __future__ import annotations

import pandas as pd
import pytest

from seagrid import timetypes
from seagrid.download import earthdata

T = pd.Timestamp


@pytest.mark.parametrize(
    ("alias", "canonical"),
    [
        ("DAY", "daily"),
        ("day", "daily"),
        ("daily", "daily"),
        ("1D", "daily"),
        ("mo", "monthly"),
        ("MO", "monthly"),
        ("monthly", "monthly"),
        ("8D", "8day"),
        ("8days", "8day"),
        ("hourly", "hourly"),
        ("1h", "hourly"),
        ("MC", "climatology"),
        ("static", "static"),
        (" Daily ", "daily"),
    ],
)
def test_normalize_aliases(alias, canonical):
    assert timetypes.normalize(alias) == canonical


def test_every_alias_maps_to_a_canonical_name():
    assert set(timetypes.ALIASES.values()) == set(timetypes.TIMETYPES)
    for name in timetypes.TIMETYPES:
        assert timetypes.normalize(name) == name


@pytest.mark.parametrize("bad", ["weekly", "", "dayly"])
def test_normalize_rejects_unknown(bad):
    with pytest.raises(ValueError, match="Unknown timetype"):
        timetypes.normalize(bad)


def test_freq():
    assert timetypes.freq("day") == "D"
    assert timetypes.freq("mo") == "MS"
    assert timetypes.freq("hourly") == "h"
    with pytest.raises(ValueError):
        timetypes.freq("8day")
    with pytest.raises(ValueError):
        timetypes.freq("static")


@pytest.mark.parametrize(
    ("dtm", "timetype", "expected"),
    [
        ("2010-03-15 13:45", "hourly", (T("2010-03-15 13:00"), T("2010-03-15 13:00"))),
        ("2010-03-15 13:45", "daily", (T("2010-03-15"), T("2010-03-15"))),
        ("2010-02-11", "monthly", (T("2010-02-01"), T("2010-02-28"))),
        ("2012-02-11", "monthly", (T("2012-02-01"), T("2012-02-29"))),
        ("2010-12-31", "monthly", (T("2010-12-01"), T("2010-12-31"))),
        ("2010-01-01", "8day", (T("2010-01-01"), T("2010-01-08"))),
        ("2010-01-09", "8day", (T("2010-01-09"), T("2010-01-16"))),
        ("2010-12-30", "8day", (T("2010-12-27"), T("2010-12-31"))),
        ("2012-12-31", "8day", (T("2012-12-26"), T("2012-12-31"))),
        ("2010-07-04", "climatology", (T("2010-07-01"), T("2010-07-31"))),
    ],
)
def test_period(dtm, timetype, expected):
    assert timetypes.period(dtm, timetype) == expected
    assert timetypes.period_start(dtm, timetype) == expected[0]


def test_period_static_raises():
    with pytest.raises(ValueError):
        timetypes.period("2010-01-01", "static")


@pytest.mark.parametrize("year", [2010, 2012])
def test_8day_periods_tile_the_year(year):
    days = pd.date_range(f"{year}-01-01", f"{year}-12-31")
    periods = {timetypes.period(d, "8day") for d in days}
    assert len(periods) == 46
    covered = sum((end - start).days + 1 for start, end in periods)
    assert covered == len(days)


@pytest.mark.parametrize("timetype", ["mo", "DAY", "8D"])
def test_period_matches_earthdata_temporal_range(timetype):
    # The legacy OBPG search window must agree with the canonical periods.
    for dtm in pd.date_range("2011-01-01", "2012-12-31", freq="5D"):
        start, end = timetypes.period(dtm, timetype)
        legacy = earthdata._temporal_range(dtm, timetype)
        assert legacy == (start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d"))


def test_date_range_monthly_starts_before_start():
    idx = timetypes.date_range("2010-01-20", "2010-03-05", "monthly")
    assert list(idx) == [T("2010-01-01"), T("2010-02-01"), T("2010-03-01")]


def test_date_range_8day_crosses_year():
    idx = timetypes.date_range("2010-12-20", "2011-01-12", "8day")
    assert list(idx) == [
        T("2010-12-19"),
        T("2010-12-27"),
        T("2011-01-01"),
        T("2011-01-09"),
    ]


def test_date_range_hourly():
    idx = timetypes.date_range("2020-01-01 22:30", "2020-01-02 01:00", "hourly")
    assert len(idx) == 4
    assert idx[0] == T("2020-01-01 22:00")

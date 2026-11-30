"""Quick tests for seagrid.inventory (ported from tracmass_jax)."""

import pandas as pd
import pytest

from seagrid import inventory


def _days(start, end, downloaded):
    """Bool daily series, True on the dates in *downloaded* (a DatetimeIndex)."""
    idx = pd.date_range(start, end)
    return pd.Series(idx.isin(downloaded), index=idx)


def test_full_and_missing_years_collapse_to_one_line():
    avail = _days("2006-01-01", "2010-12-31", pd.date_range("2007-01-01", "2008-12-31"))
    lines = inventory.summary(avail, "X").splitlines()
    assert lines[0] == "X, 2006-01-01 to 2010-12-31: 731 of 1,826 days downloaded"
    assert lines[1:] == [
        "2006         missing",
        "2007-2008    downloaded",
        "2009-2010    missing",
    ]


def test_partial_year_by_month_and_partial_month_by_day():
    got = pd.date_range("2007-06-01", "2007-08-31").union(
        pd.DatetimeIndex(["2007-09-01", "2007-09-02", "2007-09-03", "2007-09-07"])
    )
    lines = inventory.summary(_days("2007-01-01", "2007-12-31", got)).splitlines()
    assert lines[1:] == [
        "2007         partial (96 of 365 days)",
        "  Jan-May    missing",
        "  Jun-Aug    downloaded",
        "  Sep        partial (4 of 30 days)",
        "    downloaded  1-3, 7",
        "    missing     4-6, 8-30",
        "  Oct-Dec    missing",
    ]


def test_neighbouring_partial_years_and_months_stay_separate():
    got = pd.DatetimeIndex(["2007-03-01", "2007-04-01", "2008-01-01"])
    text = inventory.summary(_days("2007-01-01", "2008-12-31", got))
    assert "2007         partial (2 of 365 days)" in text
    assert "2008         partial (1 of 366 days)" in text
    assert "  Mar        partial (1 of 31 days)" in text
    assert "  Apr        partial (1 of 30 days)" in text


def test_range_not_starting_on_january_first():
    avail = _days("2007-06-15", "2007-07-31", pd.date_range("2007-07-01", "2007-07-31"))
    lines = inventory.summary(avail).splitlines()
    assert lines[1:] == [
        "2007         partial (31 of 47 days)",
        "  Jun        missing",
        "  Jul        downloaded",
    ]


def test_date_range_defaults_skip_empty_year_dirs(tmp_path):
    for year in ("2007", "2010", "2012", "notayear"):
        (tmp_path / year).mkdir()
    (tmp_path / "2010" / "f").write_text("x")
    (tmp_path / "2012" / "f").write_text("x")
    dates = inventory.date_range(None, None, tmp_path.iterdir())
    assert dates[0] == pd.Timestamp("2010-01-01")
    assert dates[-1] == pd.Timestamp("2012-12-31")
    assert len(inventory.date_range("2010-02-01", "2010-02-03", [])) == 3
    assert len(inventory.date_range(None, None, [])) == 0


def test_date_range_stops_at_today(tmp_path):
    year = pd.Timestamp.today().year
    (tmp_path / str(year)).mkdir()
    (tmp_path / str(year) / "f").write_text("x")
    dates = inventory.date_range(None, None, tmp_path.iterdir())
    assert dates[-1] == pd.Timestamp.today().normalize()


def test_record_is_trusted_and_keeps_newest(tmp_path):
    db = tmp_path / "x_inventory.sqlite"
    path = tmp_path / "2007" / "f.zarr"
    inventory.record(db, "2007-03-01", "uvel", path)
    inventory.record(db, "2007-03-01", "uvel", path)  # re-download
    rows = inventory.records(db)
    assert rows[["path", "data_var"]].values.tolist() == [["2007/f.zarr", "uvel"]]
    table = inventory.scan(
        pd.date_range("2007-03-01", "2007-03-02"),
        ["uvel"],
        lambda d, v: tmp_path / "2007" / f"f{'' if d.day == 1 else d.day}.zarr",
        lambda p, v: True,
        db=db,
    )
    assert table["uvel"].tolist() == [True, False]


def test_records_of_missing_inventory_is_empty(tmp_path):
    assert inventory.records(tmp_path / "none.sqlite").empty
    assert not (tmp_path / "none.sqlite").exists()


def test_unwritable_inventory_warns_but_does_not_fail(tmp_path):
    db = tmp_path / "no_such_dir" / "x.sqlite"
    with pytest.warns(UserWarning, match="could not record"):
        inventory.record(db, "2007-03-01", "uvel", tmp_path / "f")


def test_scan_without_db_checks_files(tmp_path):
    (tmp_path / "2007").mkdir()
    (tmp_path / "2007" / "f1").write_text("x")
    table = inventory.scan(
        pd.date_range("2007-03-01", "2007-03-02"),
        ["sst"],
        lambda d, v: tmp_path / "2007" / f"f{d.day}",
        lambda p, v: True,
    )
    assert table["sst"].tolist() == [True, False]


def test_report_requires_every_variable(capsys):
    idx = pd.date_range("2007-01-01", "2007-01-03")
    table = pd.DataFrame(
        {"u": [True, True, False], "v": [True, False, False]}, index=idx
    )
    days = inventory.report(table, "X")
    assert days.tolist() == [True, False, False]
    assert "only some of the variables" in capsys.readouterr().out

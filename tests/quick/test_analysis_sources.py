"""regrid, match and climatology through a DataSource (a local source on tmp_path).

Daily files on a 10° grid hold ``sst = day of month + 100 * (month - 1)``
for January and February of 2001 and 2002 (2002 is 1000 warmer), so monthly
means and medians over the years are easy to predict.  2001-02-15 is missing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from seagrid import climatology, grids
from seagrid.sources import LocalSource

GRID = grids.regular_latlon(10.0)
COARSE = grids.regular_latlon(30.0)
DAYS = pd.date_range("2001-01-01", "2002-02-28")
DAYS = DAYS[DAYS.month <= 2]
MISSING = pd.Timestamp("2001-02-15")


def value(day: pd.Timestamp) -> float:
    return day.day + 100.0 * (day.month - 1) + (1000.0 if day.year == 2002 else 0.0)


class Daily(LocalSource, register=False):
    name = "_daily_test"
    title = "Daily test source"
    family = "sst"
    default_data_var = "sst"


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    root = tmp_path_factory.mktemp("daily")
    for day in DAYS:
        if day == MISSING:
            continue
        sst = np.full((1, *GRID.shape), value(day))
        sst[0, 0, 0] = np.nan
        ds = xr.Dataset(
            {"sst": (("time", "lat", "lon"), sst, {"units": "degC"})},
            coords={"time": [day], "lat": GRID.lat, "lon": GRID.lon},
        )
        ds.to_netcdf(root / f"d_{day:%Y%m%d}.nc")
    return root


@pytest.fixture
def src(files, tmp_path):
    return Daily(
        datadir=str(files),
        filename="d_{yyyymmdd}.nc",
        dtm_min="2001-01-01",
        dtm_max="2002-02-28",
        timetypes=["daily"],
        data_vars=["sst"],
        grid={"dlat": 10.0},
    )


def test_source_regrid(src):
    ds = src.regrid(COARSE, "2001-02-03")
    assert ds.sst.dims == ("time", "lat", "lon")
    assert ds.sst.shape == (1, *COARSE.shape)
    np.testing.assert_allclose(ds.sst, 103.0)
    assert "regridded to" in ds.attrs["seagrid_history"]
    count = src.regrid(COARSE, "2001-02-03", "sst", stat="count")
    assert float(count.sst[0, 0, 0]) == 8 and float(count.sst[0, 1, 1]) == 9


def test_source_match_daily_and_monthly(src, monkeypatch):
    opened = []
    real = Daily.open_dataset

    def spy(self, dtm=None, *args, **kwargs):
        opened.append((pd.Timestamp(dtm), kwargs.get("timetype")))
        return real(self, dtm, *args, **kwargs)

    monkeypatch.setattr(Daily, "open_dataset", spy)
    times = pd.DatetimeIndex(["2001-02-03 10:00", "2001-02-03 22:00", "2001-02-05"])
    vals = src.match([10.0, 20.0, 30.0], [5.0, 5.0, 5.0], times)
    np.testing.assert_allclose(vals, [103.0, 103.0, 105.0])
    assert len(opened) == 2, "one open per day"

    opened.clear()
    january = pd.DatetimeIndex(["2001-01-03", "2001-01-30 12:00"])
    monthly = src.match([10.0, 20.0], [5.0, 5.0], january, timetype="monthly")
    np.testing.assert_allclose(monthly, np.mean([value(d) for d in DAYS[:31]]))
    monthly_opens = [o for o in opened if o[1] == "monthly"]
    assert monthly_opens == [(pd.Timestamp("2001-01-01"), "monthly")]


def test_monthly_mean_skips_missing_day(src):
    with pytest.warns(UserWarning, match="27 of 28 daily files"):
        ds = src.open_dataset("2001-02-01", timetype="monthly")
    feb = [value(d) for d in DAYS if d.month == 2 and d.year == 2001 and d != MISSING]
    np.testing.assert_allclose(ds.sst.squeeze()[1, 1], np.mean(feb), rtol=1e-6)
    assert ds.attrs["seagrid_missing"] == "2001-02-15"


def test_source_match_window_and_missing_day(src):
    vals = src.match([10.0], [5.0], ["2001-02-14"], days_behind=1, days_ahead=1)
    assert vals.shape == (1, 3)
    np.testing.assert_allclose(vals[0], [113.0, 114.0, np.nan])


def test_module_style_source_works_with_match(src):
    from seagrid.match import Match

    class Module:  # stands in for seagrid.<name>
        @staticmethod
        def source():
            return src

    mt = Match(Module)
    assert mt.source is src and mt.grid == GRID


def test_climatology_median_and_mean(src):
    kw = dict(grid=COARSE, timetype="daily", errors="ignore")
    clim = src.climatology(stat="median", **kw)
    assert clim.dims == ("month", "lat", "lon") and clim.shape == (12, *COARSE.shape)
    # Median over the Januaries of two years: days 1..31 and 1001..1031
    expected = np.median([value(d) for d in DAYS if d.month == 1])
    np.testing.assert_allclose(clim.sel(month=1), expected)
    assert int(clim.n_steps.sel(month=2)) == 55  # 2 × 28 minus the missing day
    assert np.isnan(clim.sel(month=3)).all() and int(clim.n_steps.sel(month=3)) == 0
    assert clim.attrs["seagrid_source"] == "_daily_test"
    mean = src.climatology(stat="mean", cache=False, start="2001-02-01", **kw)
    expected = np.mean([value(d) for d in DAYS if d.month == 2 and d != MISSING])
    np.testing.assert_allclose(mean.sel(month=2), expected)


def test_climatology_is_cached(src, monkeypatch):
    first = climatology.build(
        src, grid=COARSE, timetype="daily", start="2001-01-01", end="2001-02-28"
    )
    path = climatology.cache_path(
        src,
        "sst",
        COARSE,
        "daily",
        "median",
        pd.Timestamp("2001-01-01"),
        pd.Timestamp("2001-02-28"),
    )
    assert path.exists() and path.parent.name == "climatology"

    def fail(*a, **k):
        raise AssertionError("should read the cache")

    monkeypatch.setattr(Daily, "open_dataarray", fail)
    again = climatology.build(
        src, grid=COARSE, timetype="daily", start="2001-01-01", end="2001-02-28"
    )
    xr.testing.assert_allclose(first, again)
    assert np.isnan(again.sel(month=5)).all()


def test_climatology_same_grid_and_errors(src):
    clim = climatology.build(
        src,
        grid=GRID,
        timetype="daily",
        start="2001-02-14",
        end="2001-02-16",
        cache=False,
    )
    np.testing.assert_allclose(clim.sel(month=2)[1:, 1:], 115.0)
    assert np.isnan(clim.sel(month=2)[0, 0])
    with pytest.raises(FileNotFoundError):
        climatology.build(
            src, timetype="daily", start="2001-02-15", end="2001-02-15", cache=False
        )
    with pytest.raises(FileNotFoundError):
        climatology.build(
            src,
            timetype="daily",
            start="2001-02-15",
            end="2001-02-15",
            cache=False,
            errors="raise",
        )
    with pytest.raises(ValueError, match="stat"):
        climatology.build(src, stat="max")
    with pytest.raises(TypeError):
        climatology.build(42)


def test_monthly_dataarray_and_2x_helpers():
    import seagrid

    da = climatology.monthly_dataarray(np.ones(COARSE.shape), COARSE, name="x")
    assert da.shape == (12, *COARSE.shape) and list(da.month.values) == list(
        range(1, 13)
    )
    with pytest.raises(ValueError, match="12 months"):
        climatology.monthly_dataarray(np.ones((3, *COARSE.shape)), COARSE)
    assert seagrid.array2da(np.zeros((360, 720))).dims == ("month", "lat", "lon")
    cl = climatology.CBIOMES_Global_HalfDeg()
    fine = grids.regular_latlon(0.25)
    out = cl.coarsegrid(fine.geometry, np.ones(fine.shape))
    np.testing.assert_allclose(out, 1.0)
    out = seagrid.coarsegrid(fine, np.ones(fine.shape), grids.cbiomes_halfdeg())
    np.testing.assert_allclose(out, 1.0)

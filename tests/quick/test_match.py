import numpy as np
import pandas as pd

from seagrid import match, synthetic

latvec = np.arange(-80, 80, 2)
lonvec = np.arange(-80, 80, 2)
dtmvec = pd.date_range("2011-01-01", periods=80)


def test_datasource():
    mt = match.Match(data_source=synthetic)
    lat = mt.sameday(lonvec, latvec, dtmvec, data_var="lats")
    assert all((latvec - lat) == 0)
    lon = mt.sameday(lonvec, latvec, dtmvec, data_var="lons")
    assert all((lonvec - lon) == 0)


def test_sameday_df():
    df = pd.DataFrame({"lon": lonvec, "lat": latvec}, index=dtmvec)
    mt = match.Match(data_source=synthetic)
    mt.sameday_df(df, data_var="lats")
    assert all((df["lats"] - latvec) == 0)


def test_setup_grid_fallback_from_callable():
    # data_source without a setup_grid attribute: Match falls back to
    # building its own grid from the dataset returned by the callable.
    mt = match.Match(data_source=synthetic.open_dataset)
    assert mt.grid.shape == synthetic.setup_grid().shape
    for attr in ("ivec", "jvec", "iarr", "jarr"):
        assert hasattr(mt.grid, attr)


def test_ll2ij_kd_matches_ll2ij_ball():
    mt = match.Match(data_source=synthetic)
    i_ball, j_ball = mt.ll2ij(lonvec, latvec, ball=True)
    i_kd, j_kd = mt.ll2ij(lonvec, latvec, ball=False)
    # Since 2.5 both are the same great-circle search, with shape (n,).
    assert i_ball.shape == lonvec.shape
    assert np.array_equal(i_ball, i_kd)
    assert np.array_equal(j_ball, j_kd)


def test_nearest_nei_picks_nearest_valid_neighbour():
    mt = match.Match(data_source=synthetic)
    # columns ordered nearest -> farthest neighbour
    data = np.array([[1.0, np.nan, 3.0], [np.nan, np.nan, 5.0]])
    result = mt.nearest_nei(data)
    np.testing.assert_allclose(result, [1.0, 5.0])


def test_multiday():
    mt = match.Match(data_source=synthetic)
    result = mt.multiday(
        lonvec, latvec, dtmvec, data_var="lats", days_ahead=1, days_behind=1
    )
    assert result.shape == (len(latvec), 3)
    expected = np.tile(latvec[:, None], (1, 3))
    np.testing.assert_allclose(result, expected)


# -- seagrid 2.5: Match on Grid and DataSource ---------------------------------------

import pytest  # noqa: E402
import xarray as xr  # noqa: E402

from seagrid import grids  # noqa: E402
from seagrid.pp import read_pp  # noqa: E402


def test_ll2ij_function_and_max_distance():
    g = grids.regular_latlon(10.0, lat_range=(0, 30), lon_range=(0, 30))
    i, j, dist = match.ll2ij(g, [5.0, 100.0], [5.0, 5.0], max_distance=50_000)
    assert (i[0], j[0]) == (0, 0) and dist[0] == 0
    assert (i[1], j[1]) == (-1, -1)


def test_max_distance_gives_nan():
    mt = match.Match(synthetic, max_distance=1.0)
    vals = mt.sameday(
        [1.0, 2.0], [1.0, 2.0], pd.DatetimeIndex(["2011-01-01"] * 2), "lats"
    )
    assert np.isnan(vals[0]) and vals[1] == 2.0


def test_sample_all_nei_and_nearest_finite():
    calls = []

    def open_dataset(dtm=None, data_var=None):
        calls.append(dtm)
        ds = synthetic.open_dataset()
        ds["lats"] = ds.lats.where(ds.lats != 40)  # hole at lat 40
        return ds

    mt = match.Match(open_dataset)
    times = pd.DatetimeIndex(["2011-01-01"])
    vals = mt.sample([10.0], [40.0], times, "lats", nei=4, all_nei=True)
    assert vals.shape == (1, 4) and np.isnan(vals[0, 0])
    nearest_finite = mt.sample([10.0], [40.0], times, "lats", nei=4)
    assert nearest_finite.shape == (1,) and nearest_finite[0] in (38.0, 42.0)


def test_multiday_skips_missing_days_and_counts_them(caplog):
    def open_dataset(dtm=None, data_var=None):
        if dtm == pd.Timestamp("2011-01-02"):
            raise OSError("broken file")  # 2.x used the previous day's data here
        return synthetic.open_dataset()

    mt = match.Match(open_dataset)
    out = mt.multiday(
        [10.0], [40.0], pd.DatetimeIndex(["2011-01-01"]), "lats", days_ahead=2, nei=1
    )
    np.testing.assert_array_equal(np.isnan(out[0]), [False, True, False])
    assert "1 time steps had no data" in caplog.text


def test_sample_extra_dimension_is_kept():
    def open_dataset(dtm=None, data_var=None):
        ds = synthetic.open_dataset()
        return xr.Dataset({"lats": ds.lats.expand_dims(depth=[0.0, 10.0])})

    mt = match.Match(open_dataset)
    vals = mt.sample([10.0, 20.0], [40.0, 50.0], ["2011-01-01"] * 2, "lats")
    assert vals.shape == (2, 2)
    np.testing.assert_array_equal(vals[:, 1], [40.0, 50.0])


def test_match_rejects_non_sources():
    with pytest.raises(TypeError):
        match.Match(42)


def test_read_pp_ll2ij_no_longer_shifts_west():
    lon = np.arange(-180, 180, 1.0)
    lat = np.arange(-90, 90, 1.0)
    i, j = read_pp.ll2ij(np.array([10.2, -170.4]), np.array([20.1, -5.3]), lon, lat)
    np.testing.assert_array_equal(lon[i], [10.0, -170.0])
    np.testing.assert_array_equal(lat[j], [20.0, -5.0])
    i, j, dist = read_pp.ll2ij(
        np.array([10.2]), np.array([20.1]), lon, lat, return_dist=True, cutoff=0.1
    )
    assert i[0] == -999 and dist[0] == pytest.approx(np.hypot(0.2, 0.1))

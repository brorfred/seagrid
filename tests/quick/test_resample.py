"""Tests for seagrid.resample.coarsegrid and kdquery."""

import numpy as np
import pyresample as pr

from seagrid import resample


def _grid(lonvec, latvec):
    lons, lats = np.meshgrid(lonvec, latvec)
    return pr.geometry.GridDefinition(lons=lons, lats=lats)


# A 4x4 source grid split into four homogeneous quadrants, and a 2x2
# target grid where each cell should collect exactly one quadrant.
SOURCE = _grid(np.array([-3.0, -1.0, 1.0, 3.0]), np.array([-3.0, -1.0, 1.0, 3.0]))
TARGET = _grid(np.array([-2.0, 2.0]), np.array([-2.0, 2.0]))
QUADRANT_DATA = np.array(
    [
        [10.0, 10.0, 20.0, 20.0],
        [10.0, 10.0, 20.0, 20.0],
        [30.0, 30.0, 40.0, 40.0],
        [30.0, 30.0, 40.0, 40.0],
    ]
)


def test_kdquery_shape_and_nearest_match():
    dist, ij = resample.kdquery(SOURCE, TARGET)
    assert dist.shape == (16,)
    assert ij.shape == (16,)
    # every source point in the bottom-left quadrant is nearest to
    # target index 0 (the bottom-left target cell)
    assert set(ij[:2]) == {0}


def test_coarsegrid_averages_each_quadrant():
    result = resample.coarsegrid(SOURCE, QUADRANT_DATA, TARGET, coarse_fill=False)
    assert result.shape == (2, 2)
    np.testing.assert_allclose(result, [[10.0, 20.0], [30.0, 40.0]])


def test_coarsegrid_reuses_precomputed_ij():
    ij = resample.kdquery(SOURCE, TARGET)[1]
    result = resample.coarsegrid(
        SOURCE, QUADRANT_DATA, TARGET, ij=ij, coarse_fill=False
    )
    np.testing.assert_allclose(result, [[10.0, 20.0], [30.0, 40.0]])


SPARSE_SOURCE = _grid(np.array([-3.0, 3.0]), np.array([-3.0, 3.0]))
SPARSE_DATA = np.array([[10.0, 20.0], [30.0, 40.0]])


def test_coarsegrid_leaves_nan_for_empty_target_cells_without_fill():
    # A 3x3 target grid has more cells than the 4 source points, so at
    # least one target cell receives no source data.
    sparse_target = _grid(np.array([-3.0, 0.0, 3.0]), np.array([-3.0, 0.0, 3.0]))
    result = resample.coarsegrid(
        SPARSE_SOURCE, SPARSE_DATA, sparse_target, coarse_fill=False
    )
    assert np.isnan(result).any()


def test_coarsegrid_fills_empty_target_cells_when_requested():
    sparse_target = _grid(np.array([-3.0, 0.0, 3.0]), np.array([-3.0, 0.0, 3.0]))
    result = resample.coarsegrid(
        SPARSE_SOURCE, SPARSE_DATA, sparse_target, coarse_fill=True
    )
    assert not np.isnan(result).any()


# -- BinResampler / regrid on seagrid Grids ---------------------------------------

import pandas as pd  # noqa: E402
import pytest  # noqa: E402
import xarray as xr  # noqa: E402

from seagrid import grids  # noqa: E402

FINE = grids.regular_latlon(2.0)
COARSE = grids.regular_latlon(10.0)


def _noisy(shape, seed=0, gaps=0.3):
    rng = np.random.default_rng(seed)
    data = rng.normal(size=shape)
    data[rng.random(shape) < gaps] = np.nan
    return data


def test_bin_resampler_matches_2x_kdtree_binning():
    """BucketResampler gives the 2.x coarsegrid result (regression test)."""
    data = _noisy(FINE.shape)
    ij = resample.kdquery(FINE, COARSE)[1]
    legacy = resample.coarsegrid(FINE, data, COARSE, ij=ij, coarse_fill=False)
    new = resample.BinResampler(FINE, COARSE).average(data)
    np.testing.assert_allclose(new, legacy, equal_nan=True, atol=1e-12)
    np.testing.assert_allclose(
        resample.coarsegrid(FINE, data, COARSE, coarse_fill=False), legacy, atol=1e-12
    )


@pytest.mark.parametrize("stat", ["mean", "sum", "count", "min", "max"])
def test_bin_stats_agree_between_bucket_and_curvilinear_paths(stat):
    data = _noisy(FINE.shape, seed=1)
    curvilinear = grids.Grid(COARSE.lats, COARSE.lons)  # no area_def
    assert curvilinear.area_def is None
    a = resample.BinResampler(FINE, COARSE).stat(data, stat)
    b = resample.BinResampler(FINE, curvilinear).stat(data, stat)
    np.testing.assert_allclose(a, b, equal_nan=True, atol=1e-12)


def test_bin_max_ignores_nan():
    # pyresample's get_max lets NaN win; seagrid works around it.
    data = _noisy(FINE.shape, seed=2, gaps=0.5)
    out = resample.BinResampler(FINE, COARSE).stat(data, "max")
    assert np.isfinite(out).all()


def test_bin_count_and_sum_of_ones():
    rs = resample.BinResampler(FINE, COARSE)
    ones = np.ones(FINE.shape)
    np.testing.assert_array_equal(rs.count(ones), 25)
    np.testing.assert_array_equal(rs.sum(ones), 25)


def test_bin_wraps_source_longitudes_0_360():
    src = grids.regular_latlon(2.0, lon_range=(0, 360))
    data = np.broadcast_to(src.lon[None, :], src.shape).copy()
    out = resample.BinResampler(src, COARSE).average(data)
    assert np.isfinite(out).all()
    # source longitudes 181..199 land in the target cell centred on -175
    np.testing.assert_allclose(out[0, COARSE.lon == -175.0], 185.0)


def test_bin_wrong_shape_raises():
    with pytest.raises(ValueError, match="does not match"):
        resample.BinResampler(FINE, COARSE).average(np.ones((3, 3)))
    with pytest.raises(ValueError, match="stat"):
        resample.BinResampler(FINE, COARSE).stat(np.ones(FINE.shape), "median")


def test_average_fill_fills_cells_without_source_cells():
    # Coarse to fine: most target cells contain no source cell centre.
    data = np.arange(COARSE.size, dtype=float).reshape(COARSE.shape)
    rs = resample.BinResampler(COARSE, FINE)
    assert np.isnan(rs.average(data)).mean() > 0.9
    filled = rs.average(data, fill=True)
    assert np.isfinite(filled).all()
    np.testing.assert_array_equal(filled, resample.nearest(data, COARSE, FINE))


def test_nearest_coarse_to_fine_and_area_order():
    data = np.arange(COARSE.size, dtype=float).reshape(COARSE.shape)
    out = resample.nearest(data, COARSE, FINE)
    assert out.shape == FINE.shape
    # the fine cell at (-89, -179) is inside the coarse cell (0, 0)
    assert out[0, 0] == 0.0
    assert out[-1, -1] == data[-1, -1]


def test_nearest_integer_data_and_fill_value():
    data = np.ones(COARSE.shape, dtype=int)
    regional = grids.regular_latlon(1.0, lat_range=(0, 10), lon_range=(0, 10))
    out = resample.nearest(data, COARSE, regional, fill_value=0)
    assert out.dtype.kind == "i" and (out == 1).all()


def test_regrid_dataarray_keeps_leading_dims():
    time = pd.date_range("2000-01-01", periods=3)
    data = np.stack([np.full(FINE.shape, k, dtype=float) for k in range(3)])
    da = FINE.data_array(data, name="chl", dims=("time",), time=time)
    da.attrs["units"] = "mg m-3"
    out = resample.regrid(da, COARSE)
    assert out.dims == ("time", "lat", "lon")
    assert out.shape == (3, *COARSE.shape)
    np.testing.assert_allclose(out.isel(time=2), 2.0)
    assert (out.time.values == time.values).all()
    assert out.attrs["units"] == "mg m-3"
    assert "regridded to regular_10x10 (bin mean)" in out.attrs["seagrid_history"]
    assert "seagrid_history" not in da.attrs


def test_regrid_dataset_keeps_unrelated_and_drops_partial_vars():
    da = FINE.data_array(np.ones(FINE.shape), name="sst")
    ds = xr.Dataset(
        {
            "sst": da,
            "scalar": ((), 1.0),
            "zonal": (("lat",), np.zeros(FINE.shape[0])),
        }
    )
    out = resample.regrid(ds, COARSE, method="nearest")
    assert set(out.data_vars) == {"sst", "scalar"}
    assert out.sst.shape == COARSE.shape


def test_regrid_errors():
    da = FINE.data_array(np.ones(FINE.shape), name="sst")
    with pytest.raises(ValueError, match="method"):
        resample.regrid(da, COARSE, method="bilinear")
    with pytest.raises(ValueError, match="span the source grid"):
        resample.regrid(da, COARSE, source=COARSE)
    with pytest.raises(ValueError, match="no variable"):
        resample.regrid(xr.Dataset({"x": ((), 1.0)}), COARSE, source=FINE)


def test_regrid_accepts_grid_name_and_pyresample_geometry():
    da = FINE.data_array(np.ones(FINE.shape), name="sst")
    assert resample.regrid(da, "cbiomes_halfdeg").shape == (360, 720)
    out = resample.regrid(da, COARSE.area_def)
    assert out.shape == COARSE.shape and float(out.lat[0]) == -85.0

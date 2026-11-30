"""Quick tests for seagrid.grids: the Grid type, factories and metrics."""

from __future__ import annotations

import numpy as np
import pyresample as pr
import pytest
import xarray as xr

from seagrid import grids
from seagrid.grids import Grid, metrics
from seagrid.utils.grids import setup_latlon_grid, setup_nasa_grid

SPHERE = 4 * np.pi * metrics.EARTH_RADIUS**2


# -- metrics ------------------------------------------------------------------


def test_great_circle_one_degree_on_equator():
    d = metrics.great_circle(0, 0, 1, 0)
    assert d == pytest.approx(metrics.EARTH_RADIUS * np.pi / 180)


def test_great_circle_across_dateline():
    assert metrics.great_circle(179.5, 0, -179.5, 0) == pytest.approx(
        metrics.great_circle(0, 0, 1, 0)
    )


def test_cell_bounds():
    np.testing.assert_allclose(metrics.cell_bounds([0.5, 1.5, 2.5]), [0, 1, 2, 3])
    with pytest.raises(ValueError):
        metrics.cell_bounds([1.0])


@pytest.mark.parametrize("step", [0.25, 1.0, 5.0])
def test_rectilinear_area_sums_to_sphere(step):
    g = grids.regular_latlon(step)
    assert g.area.sum() == pytest.approx(SPHERE, rel=1e-10)


def test_rectilinear_dx_dy():
    g = grids.regular_latlon(1.0)
    one_deg = metrics.EARTH_RADIUS * np.pi / 180
    j_eq = np.argmin(np.abs(g.lat))
    assert g.dy[0, 0] == pytest.approx(one_deg)
    assert g.dx[j_eq, 0] == pytest.approx(one_deg * np.cos(np.radians(g.lat[j_eq])))
    assert g.dx[0, 0] < g.dx[j_eq, 0]


def test_curvilinear_metrics_agree_with_rectilinear():
    rect = grids.regular_latlon(1.0, lat_range=(-60, 60), lon_range=(-30, 30))
    curv = Grid(rect.lats, rect.lons)
    assert not curv.is_rectilinear
    np.testing.assert_allclose(curv.dy, rect.dy, rtol=1e-3)
    np.testing.assert_allclose(curv.dx, rect.dx, rtol=1e-3)
    np.testing.assert_allclose(curv.area.sum(), rect.area.sum(), rtol=1e-3)


def test_curvilinear_dx_across_dateline():
    lon = np.array([178.5, 179.5, -179.5, -178.5])
    lat = np.array([-1.0, 0.0, 1.0])
    curv = Grid(*np.meshgrid(lat, lon, indexing="ij"))
    np.testing.assert_allclose(curv.dx, curv.dx[1, 1], rtol=1e-3)


# -- Grid construction ----------------------------------------------------------


def test_grid_rejects_bad_shapes():
    with pytest.raises(ValueError):
        Grid(np.zeros((3, 4)), np.zeros(4))
    with pytest.raises(ValueError):
        Grid(np.zeros(1), np.zeros(4))


def test_coordinates_are_read_only():
    g = grids.regular_latlon(10.0)
    with pytest.raises(ValueError):
        g.lat[0] = 0


def test_regular_latlon():
    g = grids.regular_latlon(0.25, lat_range=(-80, 90))
    assert g.shape == (680, 1440)
    assert g.lat[0] == -79.875
    assert g.lat_ascending and g.is_regular
    assert g.resolution == (0.25, 0.25)
    with pytest.raises(ValueError, match="whole number"):
        grids.regular_latlon(0.7)


def test_regular_latlon_descending():
    g = grids.regular_latlon(1.0, lat_ascending=False)
    assert g.lat[0] == 89.5
    assert not g.lat_ascending


@pytest.mark.parametrize("res", ["18km", "9km"])
def test_nasa_l3_matches_legacy_setup_nasa_grid(res):
    g = grids.nasa_l3(res)
    assert g.shape == (grids.NASA_L3_COLUMNS[res] // 2, grids.NASA_L3_COLUMNS[res])
    legacy = setup_nasa_grid(res)
    np.testing.assert_allclose(legacy.lats, g.lats)
    np.testing.assert_allclose(legacy.lons, g.lons)


def test_nasa_l3_unknown_resolution():
    with pytest.raises(ValueError, match="Unknown NASA L3 resolution"):
        grids.nasa_l3("3km")


def test_cbiomes_halfdeg():
    g = grids.cbiomes_halfdeg()
    np.testing.assert_allclose(g.lat, np.arange(-89.75, 90, 0.5))
    np.testing.assert_allclose(g.lon, np.arange(-179.75, 180, 0.5))


# -- pyresample views -------------------------------------------------------------


@pytest.mark.parametrize("lat_ascending", [True, False])
def test_area_order_matches_area_def(lat_ascending):
    g = grids.regular_latlon(2.0, lat_ascending=lat_ascending)
    lons, lats = g.area_def.get_lonlats()
    np.testing.assert_allclose(g.to_area_order(g.lats), lats)
    np.testing.assert_allclose(g.to_area_order(g.lons), lons)
    data = np.random.default_rng(0).random((3, *g.shape))
    np.testing.assert_array_equal(g.from_area_order(g.to_area_order(data)), data)


def test_area_order_rejects_wrong_shape():
    g = grids.regular_latlon(10.0)
    with pytest.raises(ValueError):
        g.to_area_order(np.zeros((3, 3)))


def test_irregular_grid_has_no_area_def():
    g = Grid([-60.0, -10.0, 0.0, 40.0], [0.0, 1.0, 2.0])
    assert g.is_rectilinear and not g.is_regular
    assert g.area_def is None
    with pytest.raises(ValueError):
        g.to_area_order(np.zeros(g.shape))


def test_geometry_is_match_compatible():
    g = grids.regular_latlon(10.0)
    geo = g.geometry
    assert isinstance(geo, pr.geometry.GridDefinition)
    np.testing.assert_allclose(geo.lats, g.lats)
    for attr in ("ivec", "jvec", "iarr", "jarr"):
        np.testing.assert_array_equal(getattr(geo, attr), getattr(g, attr))
    assert g.iarr.shape == g.jarr.shape == g.shape


def test_resample_nearest_through_area_def():
    src = grids.regular_latlon(1.0)
    dst = grids.regular_latlon(2.0)
    field = src.lats.copy()  # latitude itself, so the answer is known
    out = pr.kd_tree.resample_nearest(
        src.area_def, src.to_area_order(field), dst.area_def, radius_of_influence=2e5
    )
    np.testing.assert_allclose(dst.from_area_order(out), dst.lats, atol=0.5)


# -- other factories ----------------------------------------------------------------


def test_from_dataset_rectilinear_keeps_order():
    ds = xr.Dataset(
        coords={
            "latitude": np.arange(89.5, -90, -1),
            "longitude": np.arange(-179.5, 180),
        }
    )
    g = grids.from_dataset(ds)
    assert not g.lat_ascending
    assert g.shape == (180, 360)
    assert np.allclose(g.to_area_order(g.lats), g.area_def.get_lonlats()[1])


def test_from_dataset_curvilinear():
    lats, lons = np.meshgrid(
        np.linspace(-10, 10, 5), np.linspace(0, 20, 6), indexing="ij"
    )
    ds = xr.Dataset(
        coords={"nav_lat": (("y", "x"), lats), "nav_lon": (("y", "x"), lons)}
    )
    g = grids.from_dataset(ds)
    assert not g.is_rectilinear
    assert g.dims == ("y", "x")
    assert g.shape == (5, 6)


def test_from_dataset_missing_coords():
    with pytest.raises(KeyError):
        grids.from_dataset(xr.Dataset(coords={"foo": [1, 2]}))


def test_from_dataset_matches_legacy_setup_latlon_grid():
    ds = grids.regular_latlon(5.0).to_dataset(metrics=False)
    np.testing.assert_allclose(setup_latlon_grid(ds).lats, grids.from_dataset(ds).lats)


def test_from_settings_named_and_regular():
    assert grids.from_settings("nasa_l3_9km") == grids.nasa_l3("9km")
    g = grids.from_settings({"dlat": 0.5, "lat_range": [-80, 80], "name": "x"})
    assert g.shape == (320, 720) and g.name == "x"
    with pytest.raises(ValueError):
        grids.from_settings("nope")
    with pytest.raises(ValueError):
        grids.from_settings({"foo": 1})


def test_from_settings_area_def_longlat():
    g = grids.from_settings(
        {
            "projection": "EPSG:4326",
            "shape": [180, 360],
            "area_extent": [-180, -90, 180, 90],
            "units": "degrees",
        }
    )
    assert g.is_rectilinear and g.lat_ascending
    assert g == grids.regular_latlon(1.0)
    np.testing.assert_allclose(g.to_area_order(g.lats), g.area_def.get_lonlats()[1])


def test_from_settings_projected():
    g = grids.from_settings(
        {
            "projection": "EPSG:3413",
            "shape": [44, 30],
            "area_extent": [-3850000, -5350000, 3750000, 5850000],
        }
    )
    assert not g.is_rectilinear
    assert g.area_def.shape == g.shape
    np.testing.assert_array_equal(g.to_area_order(g.lats), g.lats)


# -- xarray and subsetting -------------------------------------------------------


def test_to_dataset():
    g = grids.regular_latlon(10.0, name="ten")
    ds = g.to_dataset()
    assert set(ds.data_vars) == {"dx", "dy", "area"}
    assert ds.area.attrs["units"] == "m2"
    assert ds.attrs["grid_name"] == "ten"
    assert grids.from_dataset(ds) == g


def test_data_array():
    g = grids.cbiomes_halfdeg()
    da = g.data_array(
        np.zeros((12, *g.shape)), name="x", dims=("month",), month=range(1, 13)
    )
    assert da.dims == ("month", "lat", "lon")
    assert da.month.values[-1] == 12
    with pytest.raises(ValueError):
        g.data_array(np.zeros((3, 3)))


def test_subset_and_bbox_slices():
    g = grids.nasa_l3("9km")
    sub = g.subset(lat_bounds=(30, 60), lon_bounds=(-40, 0))
    assert sub.shape == (360, 480)
    assert sub.lat.min() > 30 and sub.lat.max() < 60
    j, i = g.bbox_slices(lat_bounds=(30, 60), lon_bounds=(-40, 0))
    np.testing.assert_array_equal(g.lat[j], sub.lat)
    with pytest.raises(ValueError):
        g.bbox_slices(lat_bounds=(91, 95))


def test_subset_curvilinear():
    rect = grids.regular_latlon(1.0, lat_range=(-10, 10), lon_range=(0, 20))
    curv = Grid(rect.lats, rect.lons)
    sub = curv.subset(lat_bounds=(-2, 2), lon_bounds=(5, 8))
    assert sub.shape == (4, 3)


def test_repr_and_equality():
    a = grids.regular_latlon(1.0, name="a")
    assert "regular" in repr(a) and "'a'" in repr(a)
    assert a == grids.regular_latlon(1.0)
    assert a != grids.regular_latlon(2.0)
    with pytest.raises(TypeError):
        hash(a)


def test_match_accepts_a_grid():
    from seagrid import match

    g = grids.regular_latlon(10.0)

    class Source:
        @staticmethod
        def setup_grid():
            return g

        @staticmethod
        def open_dataset(**kw):
            return g.to_dataset()

    mt = match.Match(Source)
    i, j = mt.ll2ij(np.array([5.0, -175.0]), np.array([5.0, -85.0]))
    i, j = np.ravel(i), np.ravel(j)
    np.testing.assert_array_equal(g.lons[j, i], [5.0, -175.0])
    np.testing.assert_array_equal(g.lats[j, i], [5.0, -85.0])


# -- nearest cells and as_grid ------------------------------------------------------


def test_nearest_regular_fast_path_is_the_containing_cell():
    g = grids.regular_latlon(1.0)
    rng = np.random.default_rng(3)
    lon, lat = rng.uniform(-200, 200, 5000), rng.uniform(-90, 90, 5000)
    j, i, dist = g.nearest(lon, lat)
    wrapped = (lon + 180) % 360 - 180
    assert (np.abs(g.lat[j] - lat) <= 0.5 + 1e-9).all()
    dlon = (wrapped - g.lon[i] + 180) % 360 - 180
    assert (np.abs(dlon) <= 0.5 + 1e-9).all()
    assert (dist < 80_000).all()


def test_nearest_tree_path_agrees_with_fast_path_away_from_corners():
    g = grids.regular_latlon(1.0)
    curvilinear = grids.Grid(g.lats, g.lons)
    rng = np.random.default_rng(4)
    lon, lat = rng.uniform(-180, 180, 5000), rng.uniform(-60, 60, 5000)
    fast = g.nearest(lon, lat)
    tree = curvilinear.nearest(lon, lat)
    same = (fast[0] == tree[0]) & (fast[1] == tree[1])
    assert same.mean() > 0.999
    np.testing.assert_allclose(fast[2][same], tree[2][same], atol=1e-3)


def test_nearest_across_antimeridian_on_curvilinear_grid():
    lons, lats = np.meshgrid(np.arange(170, 191, 2.0), np.arange(-10, 11, 2.0))
    lons = (lons + 180) % 360 - 180  # jumps from 178 to -180
    g = grids.Grid(lats, lons)
    j, i, dist = g.nearest([179.4, -179.4], [0.0, 0.0])
    assert g.lons[j[0], i[0]] == 180 - 2 or g.lons[j[0], i[0]] == -180
    assert (dist < 120_000).all()


def test_nearest_k_neighbours_sorted_and_nan_input():
    g = grids.regular_latlon(10.0)
    j, i, dist = g.nearest([5.0, np.nan], [5.0, 0.0], k=4)
    assert j.shape == (2, 4)
    assert (np.diff(dist[0]) >= 0).all()
    assert (j[1] == -1).all() and np.isnan(dist[1]).all()
    with pytest.raises(ValueError):
        g.nearest([0.0], [0.0, 1.0])
    with pytest.raises(ValueError):
        g.nearest([0.0], [0.0], k=0)


def test_nearest_regional_grid_clips_and_handles_wrapped_lons():
    g = grids.regular_latlon(1.0, lat_range=(30, 40), lon_range=(170, 190))
    j, i, _ = g.nearest([-175.2, 0.0], [35.2, 35.0])
    assert g.lon[i[0]] == 184.5 and g.lat[j[0]] == 35.5
    assert i[1] in (0, g.shape[1] - 1)  # outside: an edge cell


def test_as_grid_conversions():
    g = grids.regular_latlon(10.0)
    assert grids.as_grid(g) is g
    assert grids.as_grid(g.geometry) == g
    assert grids.as_grid(g.geometry).is_rectilinear
    assert grids.as_grid(g.area_def) == g
    assert grids.as_grid(g.to_dataset()) == g
    assert grids.as_grid("cbiomes_halfdeg") == grids.cbiomes_halfdeg()

    class Source:
        def grid(self):
            return g

    assert grids.as_grid(Source()) is g
    with pytest.raises(TypeError):
        grids.as_grid(42)

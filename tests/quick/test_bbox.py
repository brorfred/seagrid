"""Quick tests for bounding boxes: ``bbox``, ``subset_download`` and file names.

The download back ends are mocked; the fake files are on a 10° grid.
"""

from __future__ import annotations

import pathlib
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import seagrid
from seagrid import grids
from seagrid.download import opendap
from seagrid.sources.base import DataSource, bbox_tag, check_bbox, snap_to_grid

DLAT = 10.0
GRID = grids.regular_latlon(DLAT)
BOX = {"latmin": 30, "latmax": 60, "lonmin": -40, "lonmax": 0}


def field(time: pd.Timestamp | None = None, name: str = "analysed_sst") -> xr.Dataset:
    """A global field on GRID whose values encode the cell position."""
    values = GRID.lats * 1000 + GRID.lons
    ds = xr.Dataset(
        {name: (("lat", "lon"), values.astype("float64"), {"units": "kelvin"})},
        coords={"lat": GRID.lat, "lon": GRID.lon},
    )
    if time is not None:
        ds = ds.expand_dims(time=[time])
    return ds


def write(ds: xr.Dataset, dest: pathlib.Path) -> pathlib.Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.suffix == ".zarr":
        ds.to_zarr(dest, mode="w")
    else:
        ds.to_netcdf(dest)
    return dest


def source(name: str, tmp_path: pathlib.Path, **kw) -> DataSource:
    return seagrid.get_source(
        name, datadir=str(tmp_path / name), grid={"dlat": DLAT}, **kw
    )


# -- the box itself --------------------------------------------------------------


def test_check_bbox():
    assert check_bbox((30, 60, -40, 0)) == (30.0, 60.0, -40.0, 0.0)
    assert check_bbox(None) is None
    assert check_bbox((-90, 90, -180, 180)) is None
    with pytest.raises(ValueError, match="dateline"):
        check_bbox((0, 10, 170, -170))
    with pytest.raises(ValueError, match="latmin"):
        check_bbox((60, 30, 0, 10))
    with pytest.raises(ValueError, match="latmin, latmax"):
        check_bbox((1, 2, 3))


def test_box_tag_goes_before_all_data_extensions(tmp_path):
    src = source("oc_cci", tmp_path, subset_download=True, **BOX)
    name = src.filename("2010-01-01", "chlor_a", timetype="monthly")
    assert name.endswith("-fv6.0_N30-N60_W40-E0.nc.zarr")


def test_cells_on_the_box_edge_are_inside():
    lat = np.arange(-80, 90.01, 1 / 12)  # 30.0 is stored as 29.99999...
    grid = grids.Grid(lat, np.arange(-180, 180, 1 / 12))
    j, _ = grid.bbox_slices((30, 31), None)
    assert grid.lat[j].size == 13


def test_bbox_tag():
    assert bbox_tag((30, 60, -40, 0)) == "N30-N60_W40-E0"
    assert bbox_tag((-12.5, -5, 100.25, 120)) == "S12p5-S5_E100p25-E120"


def test_bbox_from_settings_and_attribute(tmp_path):
    src = source("acspo", tmp_path, **BOX)
    assert src.bbox == (30.0, 60.0, -40.0, 0.0)
    assert "bbox=N30-N60_W40-E0" in repr(src)
    assert src.describe()["bbox"] == src.bbox
    src.bbox = (0, 20, 0, 20)
    assert src.grid().shape == (2, 2)
    src.bbox = (0, 10, 0, 10)
    with pytest.raises(ValueError, match="2 x 2 cells"):
        src.grid()
    src.bbox = None
    assert src.grid().shape == GRID.shape
    with pytest.raises(ValueError):
        src.bbox = (0, 10, 20, 10)


def test_global_settings_box_means_no_box(tmp_path):
    assert source("acspo", tmp_path).bbox is None


def test_project_box_from_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("SEAGRID_LATMIN", "30")
    monkeypatch.setenv("SEAGRID_LATMAX", "60")
    src = source("acspo", tmp_path)
    assert src.bbox == (30.0, 60.0, -180.0, 180.0)


def test_model_sources_ignore_the_box(tmp_path):
    src = seagrid.get_source("glorys", latmin=30, latmax=60)
    assert src.bbox is None
    with pytest.raises(ValueError, match="whole model grid"):
        src.bbox = (30, 60, -40, 0)


# -- whole files, cut when opening ------------------------------------------------


def fake_http(url, dest, **kw):
    ds = field(pd.Timestamp("2020-01-01"), "sea_surface_temperature")
    return write(ds, pathlib.Path(dest))


def test_box_is_cut_from_whole_files(tmp_path):
    src = source("acspo", tmp_path, subset_download=True, **BOX)
    name = src.filename("2020-01-01")
    assert "N30" not in name  # an HTTP server cannot send a region
    with patch("seagrid.sources.base.http.fetch", side_effect=fake_http):
        ds = src.open_dataset("2020-01-01")
    assert ds.lat.values.tolist() == [35.0, 45.0, 55.0]
    assert ds.lon.values.tolist() == [-35.0, -25.0, -15.0, -5.0]
    assert src.grid().shape == (3, 4)
    assert src.grid(full=True).shape == GRID.shape
    assert src.lats().shape == (3, 4) and src.area().shape == (3, 4)
    # The same file opened without the box.
    src.bbox = None
    assert src.open_dataset("2020-01-01").sizes["lat"] == GRID.shape[0]


def test_call_bounds_override_the_box(tmp_path):
    src = source("acspo", tmp_path, **BOX)
    with patch("seagrid.sources.base.http.fetch", side_effect=fake_http):
        ds = src.open_dataset("2020-01-01", lat_bounds=(-90, 90))
    assert ds.sizes["lat"] == GRID.shape[0] and ds.sizes["lon"] == 4


def test_monthly_mean_is_built_on_the_box(tmp_path):
    src = source("acspo", tmp_path, dtm_max="2020-03-01", **BOX)
    path = src.local_path("2020-01-01", timetype="monthly")
    assert path.name.endswith("_N30-N60_W40-E0.zarr")
    with patch("seagrid.sources.base.http.fetch", side_effect=fake_http):
        ds = src.open_dataset("2020-01-01", timetype="monthly")
    assert ds.sizes["lat"] == 3 and ds.sizes["lon"] == 4
    assert xr.open_dataset(path).sizes["lat"] == 3


# -- servers that send the box only ------------------------------------------------


def test_copernicus_subset_download(tmp_path):
    src = source("ostia", tmp_path, method="subset", subset_download=True, **BOX)
    calls = []

    def fake_subset(dataset_id, dest, **kw):
        calls.append(kw)
        (s, n), (w, e) = kw["lat_bounds"], kw["lon_bounds"]
        ds = field(pd.Timestamp("2010-06-01"))
        ds = ds.sel(lat=slice(s, n), lon=slice(w, e))
        return write(ds, pathlib.Path(dest))

    with patch("seagrid.download.copernicus.subset", side_effect=fake_subset):
        ds = src.open_dataset("2010-06-01")
    path = src.local_path("2010-06-01")
    assert "_N30-N60_W40-E0" in path.name and path.exists()
    # The request covers the cells inside the box, widened by a quarter cell.
    assert calls[0]["lat_bounds"] == (32.5, 57.5)
    assert calls[0]["lon_bounds"] == (-37.5, -2.5)
    assert "N30-N60" in src.inventory_db.name
    # Identical to cutting the whole file.
    whole = source("ostia", tmp_path / "whole", **BOX)

    def fake_get_files(dataset_id, dest_dir, **kw):
        dest = pathlib.Path(dest_dir) / whole.filename("2010-06-01")
        return [write(field(pd.Timestamp("2010-06-01")), dest)]

    with patch("seagrid.download.copernicus.get_files", side_effect=fake_get_files):
        cut = whole.open_dataset("2010-06-01")
    xr.testing.assert_equal(ds["sst"], cut["sst"])


def test_copernicus_files_method_cannot_subset(tmp_path):
    src = source("ostia", tmp_path, subset_download=True, **BOX)
    assert "N30" not in src.filename("2010-06-01")


def test_subset_download_off_keeps_names(tmp_path):
    src = source("ostia", tmp_path, method="subset", **BOX)
    assert "N30" not in src.filename("2010-06-01")


def test_opendap_subset_download(tmp_path):
    src = source("oc_cci", tmp_path, subset_download=True, **BOX)
    remote = field(name="chlor_a").isel(lat=slice(None, None, -1))  # north first
    with patch("seagrid.download.opendap.open_remote", return_value=remote):
        ds = src.open_dataset("2010-01-01", "chlor_a", timetype="monthly")
    store = src.local_path("2010-01-01", "chlor_a", timetype="monthly")
    assert "_N30-N60_W40-E0" in store.name
    assert xr.open_dataset(store, engine="zarr").sizes == {"lat": 3, "lon": 4}
    assert ds.lat.values.tolist() == [35.0, 45.0, 55.0]


def test_bbox_isel_0_360_longitudes():
    ds = xr.Dataset(coords={"lat": GRID.lat, "lon": GRID.lon % 360})
    out = opendap.bbox_isel(ds, (30, 60), (10, 30))
    assert out == {"lat": slice(12, 15), "lon": slice(19, 21)}
    with pytest.raises(ValueError, match="no lat"):
        opendap.bbox_isel(ds, (1, 2), None)


def test_snap_to_grid_of_a_box():
    ds = field().sel(lat=slice(30, 60), lon=slice(-40, 0))
    ds = ds.assign_coords(lat=ds.lat + 1e-5, lon=ds.lon - 1e-5)
    out = snap_to_grid(ds, GRID)
    assert out.lat.values.tolist() == [35.0, 45.0, 55.0]
    assert "snapped" in out.attrs["seagrid_history"]


# -- geographic fields and matching -------------------------------------------------


def fake_landmask(self, resolution):
    grid = self.grid(resolution)
    return grid.data_array(grid.lons < -30, name="landmask")


def test_fields_follow_the_box(tmp_path, monkeypatch):
    monkeypatch.setattr(DataSource, "_landmask", fake_landmask)
    src = source("acspo", tmp_path, **BOX)
    land = src.landmask()
    assert land.shape == (3, 4) and land.values[:, 0].all()
    assert any("N30-N60_W40-E0" in p.name for p in src.geodir().iterdir())
    dist = src.distance_from_land()
    whole = source("acspo", tmp_path).distance_from_land()
    expected = whole.sel(lat=slice(30, 60), lon=slice(-40, 0))
    np.testing.assert_array_equal(dist.values, expected.values)
    # Land west of the box counts: the westernmost column is land itself, so
    # the next one is about one cell away, not more.
    assert (dist.values[:, 1] > 0).all() and (dist.values[:, 1] < 1000).all()


def test_match_leaves_positions_outside_the_box_unmatched(tmp_path):
    src = source("acspo", tmp_path, **BOX)
    with patch("seagrid.sources.base.http.fetch", side_effect=fake_http):
        out = src.match(
            [-20.0, 100.0], [45.0, 45.0], ["2020-01-01", "2020-01-01"], "sst"
        )
    values = np.asarray(out)
    assert np.isfinite(values[0]) and np.isnan(values[1])


def test_climatology_cache_name_has_the_box(tmp_path):
    from seagrid import climatology

    src = source("acspo", tmp_path, **BOX)
    path = climatology.cache_path(
        src, "sst", GRID, "monthly", "mean", pd.Timestamp("2020"), pd.Timestamp("2021")
    )
    assert path.name.endswith("_N30-N60_W40-E0.zarr")


# -- source modules ---------------------------------------------------------------


def test_bbox_set_on_a_source_module(monkeypatch):
    from seagrid import ostia
    from seagrid.sources import module

    try:
        ostia.bbox = (30, 60, -40, 0)
        assert ostia.bbox == (30.0, 60.0, -40.0, 0.0)
        assert ostia.source.default().bbox == ostia.bbox
        assert ostia.grid().shape == (600, 800)
        assert ostia.source().bbox is None  # a separate object
        # Kept when the module's object is created again (changed settings).
        monkeypatch.setattr(module, "_key", lambda name: "changed settings")
        assert ostia.bbox == (30.0, 60.0, -40.0, 0.0)
        with pytest.raises(ValueError):
            ostia.bbox = (60, 30, 0, 10)
    finally:
        ostia.bbox = None
    assert ostia.bbox is None


def test_module_helpers_use_the_module_box():
    from seagrid import ostia

    try:
        ostia.bbox = (30, 60, -40, 0)
        with patch(
            "seagrid.sources.base.DataSource.open_dataset", autospec=True
        ) as opened:
            ostia.open_dataset("2010-06-01")
            ostia.open_dataset("2020-06-01", nrt=True)
        assert [call.args[0].bbox for call in opened.call_args_list] == [
            (30.0, 60.0, -40.0, 0.0)
        ] * 2
        assert opened.call_args_list[1].args[0].variant == "nrt"
    finally:
        ostia.bbox = None

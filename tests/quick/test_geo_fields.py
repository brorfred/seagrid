"""Geographic fields of every source: lats, lons, dx, dy, area, landmask, distance."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

import seagrid
from seagrid import geospatial, grids
from seagrid.sources import HTTPSource
from seagrid.sources.families import LocalSource

# GEBCO stand-in: 1° cells, land east of 0° and north of 60°N.
ELEV_LAT = np.arange(-89.5, 90, 1.0)
ELEV_LON = np.arange(-179.5, 180, 1.0)


def fake_elevation() -> xr.DataArray:
    land = (ELEV_LON[None, :] > 0) | (ELEV_LAT[:, None] > 60)
    return xr.DataArray(
        np.where(land, 100, -1000).astype("int16"),
        coords={"lat": ELEV_LAT, "lon": ELEV_LON},
        dims=("lat", "lon"),
        name="elevation",
    ).chunk({"lat": 45})


class Geo(HTTPSource, register=False):
    name = "_geo"
    title = "Geo test source"
    family = "sst"
    default_data_var = "sst"


class Local(LocalSource, register=False):
    name = "_geo_local"
    title = "Local geo test source"
    family = "sst"


def make(tmp_path, cls=Geo, **kw):
    settings = dict(
        host="http://127.0.0.1:9",
        remotedir="",
        filename="f_{yyyymmdd}.nc",
        datadir=str(tmp_path / "data"),
        basedatadir=str(tmp_path),
        timetypes=["daily"],
        dtm_min="2020-01-01",
        dtm_max="2020-01-31",
        data_vars=["sst"],
        grid={"dlat": 10.0},
    )
    settings.update(kw)
    return cls(**settings)


@pytest.fixture
def gebco(monkeypatch):
    calls = []

    def fake():
        calls.append(1)
        return fake_elevation()

    monkeypatch.setattr("seagrid.sources.base._gebco_elevation", fake)
    return calls


# -- coordinates and metrics ----------------------------------------------------------


def test_coordinates_and_metrics_are_cached(tmp_path):
    src = make(tmp_path)
    lats = src.lats()
    assert lats.shape == (18, 36) and lats[0, 0] == -85.0
    assert src.lons()[0, 0] == -175.0
    assert src.lats() is lats and not lats.flags.writeable
    area = src.area()
    assert area.sum() == pytest.approx(4 * np.pi * 6371e3**2, rel=1e-3)
    assert src.dx().shape == src.dy().shape == (18, 36)
    assert set(src._cache) == {
        ("lats", None),
        ("lons", None),
        ("area", None),
        ("dx", None),
        ("dy", None),
    }


def test_cache_false_computes_and_keeps_nothing(tmp_path):
    src = make(tmp_path)
    area = src.area(cache=False)
    assert area.flags.writeable and src._cache == {}
    np.testing.assert_allclose(area, src.area())
    assert src.area(cache=False) is not src.area()


def test_module_has_the_fields():
    for name in (
        "lats",
        "lons",
        "dx",
        "dy",
        "area",
        "landmask",
        "distance_from_land",
        "clear_cache",
        "geodir",
    ):
        assert callable(getattr(seagrid.ostia, name))


def test_rectilinear_lats_take_no_memory():
    grid = grids.regular_latlon(1.0)
    assert grid.lats.base is not None and grid.lats.strides[1] == 0


# -- land mask from GEBCO -----------------------------------------------------------


def test_landmask_from_gebco_is_stored(tmp_path, gebco):
    src = make(tmp_path)
    land = src.landmask()
    assert land.dtype == bool and land.shape == (18, 36)
    assert bool(land.sel(lat=5, lon=5)) and not bool(land.sel(lat=5, lon=-5))
    assert bool(land.sel(lat=85, lon=-5))
    assert (tmp_path / "data" / "geo" / "landmask.zarr").is_dir()
    assert src.landmask() is land and len(gebco) == 1
    # A new source object reads the stored mask: GEBCO is not opened again.
    again = make(tmp_path).landmask()
    assert len(gebco) == 1
    np.testing.assert_array_equal(again.values, land.values)


def test_stored_field_from_another_grid_is_rebuilt(tmp_path, gebco):
    make(tmp_path).landmask()
    other = make(tmp_path, grid={"dlat": 20.0}).landmask()
    assert other.shape == (9, 18) and len(gebco) == 2


def test_landmask_cache_false_neither_reads_nor_writes(tmp_path, gebco):
    src = make(tmp_path)
    src.landmask(cache=False)
    assert not (tmp_path / "data" / "geo").exists() and src._cache == {}


def test_distance_from_land(tmp_path, gebco):
    src = make(tmp_path)
    dist = src.distance_from_land()
    assert dist.dtype == np.float32 and dist.attrs["units"] == "km"
    assert float(dist.sel(lat=5, lon=5)) == 0.0
    # 10° west of the nearest land cell centre (5°E)
    assert float(dist.sel(lat=5, lon=-5)) == pytest.approx(1108, abs=5)
    assert (tmp_path / "data" / "geo" / "distance_from_land.zarr").is_dir()


def test_distance_without_land_is_nan(tmp_path, monkeypatch):
    src = make(tmp_path)
    monkeypatch.setattr(
        type(src),
        "_landmask",
        lambda self, res: self.grid(res).data_array(
            np.zeros(self.grid(res).shape, bool), name="landmask"
        ),
    )
    with pytest.warns(UserWarning, match="no land"):
        dist = src.distance_from_land(cache=False)
    assert np.isnan(dist).all()


def test_clear_cache(tmp_path, gebco):
    src = make(tmp_path)
    src.landmask()
    src.area()
    src.clear_cache()
    assert src._cache == {} and (tmp_path / "data" / "geo").exists()
    src.clear_cache(disk=True)
    assert not (tmp_path / "data" / "geo").exists()


# -- land from the source itself ------------------------------------------------------


def _fake_open(field, name):
    def open_dataset(self, dtm=None, data_var=None, **kw):
        g = self.grid()
        return xr.Dataset(
            {name: (("time", *g.dims), field[None])},
            coords={"time": [np.datetime64("2020-01-01")], **g.coords},
        )

    return open_dataset


def test_landmask_from_ghrsst_flags(tmp_path, monkeypatch, gebco):
    src = make(tmp_path)
    flags = np.ones((18, 36))
    flags[:, 18:] = 2  # land
    flags[0, 0] = 4  # lake: not land
    flags[1, 0] = np.nan
    monkeypatch.setattr(type(src), "land_from", "flags")
    monkeypatch.setattr(type(src), "open_dataset", _fake_open(flags, "mask"))
    land = src.landmask()
    assert land.values[:, 18:].all() and not land.values[:, :18].any()
    assert not gebco


def test_landmask_from_model_gaps(tmp_path, monkeypatch):
    src = make(tmp_path)
    field = np.ones((18, 36))
    field[3, 4] = np.nan
    monkeypatch.setattr(type(src), "land_from", "nan")
    monkeypatch.setattr(type(src), "open_dataset", _fake_open(field, "sst"))
    land = src.landmask()
    assert land.values.sum() == 1 and land.values[3, 4]


def test_sources_with_their_own_land():
    assert seagrid.get_source("ostia").land_from == "flags"
    assert seagrid.get_source("mur25").land_from == "flags"
    assert seagrid.get_source("smoc").land_from == "nan"
    assert seagrid.get_source("modis_a").land_from == "gebco"


# -- where fields are stored ---------------------------------------------------------


def test_geodir(tmp_path):
    assert make(tmp_path).geodir() == tmp_path / "data" / "geo"
    assert make(tmp_path, geodir=str(tmp_path / "g")).geodir() == tmp_path / "g"
    local = make(tmp_path, cls=Local, datadir="/nonexistent/{year}")
    assert local.geodir() == tmp_path / "geo" / "_geo_local"


def test_geodir_is_a_known_setting():
    from seagrid import config

    assert "geodir" in config.OPTIONAL_KEYS


# -- geospatial helpers ------------------------------------------------------------


def test_landmask_from_elevation_exact_blocks():
    land = geospatial.landmask_from_elevation(
        fake_elevation(), grids.regular_latlon(10.0)
    )
    expected = (land.lon > 0) | (land.lat > 60)
    np.testing.assert_array_equal(land.values, expected.transpose("lat", "lon").values)


def test_landmask_from_elevation_threshold():
    elev = fake_elevation().load()
    # Three of the ten 1° columns of the 10° cell -10..0 are land.
    elev[:, (ELEV_LON > -10) & (ELEV_LON < -7)] = 100
    grid = grids.regular_latlon(10.0)
    strict = geospatial.landmask_from_elevation(elev, grid)
    loose = geospatial.landmask_from_elevation(elev, grid, threshold=0.25)
    assert not bool(strict.sel(lat=5, lon=-5)) and bool(loose.sel(lat=5, lon=-5))
    assert not bool(loose.sel(lat=5, lon=-15))


def test_landmask_from_elevation_curvilinear():
    lat, lon = np.meshgrid([-5.0, 5.0], [-20.0, 20.0, 179.9], indexing="ij")
    grid = grids.Grid(lat, lon)
    land = geospatial.landmask_from_elevation(fake_elevation(), grid)
    assert land.values.tolist() == [[False, True, True], [False, True, True]]


def test_landmask_from_flags():
    assert geospatial.landmask_from_flags([1, 2, 3, 4, 8, 10]).tolist() == [
        False,
        True,
        True,
        False,
        False,
        True,
    ]

"""Longhurst provinces: both versions, download (with mirror), and source methods."""

from __future__ import annotations

import json
import warnings
import zipfile

import numpy as np
import pytest
import xarray as xr
from shapely.geometry import box, mapping

import seagrid
from seagrid import geospatial, grids
from seagrid.download import DownloadError
from seagrid.sources import HTTPSource
from seagrid.sources.static import longhurst as lh

# 1995: province n (1-based, table order) is the 6°-wide band 60°S-60°N
# starting at 180°W + 6(n-1); east of 144°E there is no province.
CODES_1995 = [code for code, *_ in lh.PROVINCES]


def band(n: int):
    x0 = -180.0 + 6 * (n - 1)
    return box(x0, -60.0, x0 + 6.0, 60.0)


def geojson(order=None) -> dict:
    order = order or list(range(1, len(CODES_1995) + 1))
    return {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"provcode": CODES_1995[n - 1], "provdescr": "x"},
                "geometry": mapping(band(n)),
            }
            for n in order
        ],
    }


def source_1995():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return seagrid.get_source("longhurst", variant="1995")


@pytest.fixture
def polygons_file(basedatadir):
    path = source_1995().local_path(None)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Reversed order: the source must sort by the table, not the file.
    path.write_text(json.dumps(geojson(list(range(len(CODES_1995), 0, -1)))))
    return path


@pytest.fixture
def grid_2007(basedatadir):
    """A fake Longhurst_Regions_2007.nc: west raw 1 (BPRL), NE raw 30 (MONS)."""
    lat = 90 - 1 / 12 - np.arange(1080) / 6  # descending, as in the file
    lon = -180 + 1 / 12 + np.arange(2160) / 6
    regs = np.where(lon[None, :] < 0, 1, np.where(lat[:, None] > 0, 30, 0))
    regs[lat > 80] = 99
    path = seagrid.get_source("longhurst").local_path(None)
    path.parent.mkdir(parents=True, exist_ok=True)
    xr.Dataset(
        {"regs": (("lat", "lon"), regs.astype("int16"))},
        coords={"lat": lat.astype("float32"), "lon": lon.astype("float32")},
    ).to_netcdf(path)
    return path


class Geo(HTTPSource, register=False):
    name = "_geo_lh"
    title = "Geo test source"
    family = "sst"


def make(tmp_path, **kw):
    settings = dict(
        host="http://127.0.0.1:9",
        remotedir="",
        filename="f_{yyyymmdd}.nc",
        datadir=str(tmp_path / "data"),
        timetypes=["daily"],
        dtm_min="2020-01-01",
        dtm_max="2020-01-31",
        data_vars=["sst"],
        grid={"dlat": 2.0},
    )
    settings.update(kw)
    return Geo(**settings)


@pytest.fixture
def ocean_south_of_80n(monkeypatch):
    """Land only north of 80°N (via a fake GEBCO)."""
    lat = np.arange(-89.5, 90, 1.0)
    lon = np.arange(-179.5, 180, 1.0)
    elev = xr.DataArray(
        np.where(lat[:, None] > 80, 100, -1000) * np.ones((1, lon.size)),
        coords={"lat": lat, "lon": lon},
        dims=("lat", "lon"),
    )
    monkeypatch.setattr("seagrid.sources.base._gebco_elevation", lambda: elev)


@pytest.fixture
def no_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        yield


# -- tables ------------------------------------------------------------------------


@pytest.mark.parametrize(("version", "n"), [(None, 57), ("2007", 57), ("1995", 54)])
def test_province_tables(version, n):
    table = lh.province_table(version)
    assert len(table) == n and table["Code"].is_unique
    assert table["ID"].tolist() == list(range(1, n + 1))
    assert set(table["Biome"]) == {"Coastal", "Polar", "Trades", "Westerlies"}
    assert set(table["Basin"]) == {
        "Arctic",
        "Atlantic",
        "Indian",
        "Pacific",
        "Southern",
    }


def test_2007_numbering():
    table = lh.province_table().set_index("Code")
    assert table.loc["CHSB", "ID"] == 19 and table.loc["OCAL", "ID"] == 38
    assert lh.regions_2007(np.array([0, 19, 57, 83, 99])).tolist() == [0, 19, 38, 57, 0]
    assert lh.lookup(np.array([0, 1, 57]), "basin").tolist() == [0, 1, 5]


def test_unknown_version():
    with pytest.raises(ValueError, match="2007"):
        lh.province_table("1998")


# -- 2007: the grid --------------------------------------------------------------------


def test_open_dataset_2007(grid_2007, no_warnings):
    ds = seagrid.get_source("longhurst").open_dataset()
    assert ds.sizes == {"lat": 1080, "lon": 2160} and ds.lat[0] < ds.lat[-1]
    assert int(ds.regions.sel(lat=10, lon=-100, method="nearest")) == 1
    assert int(ds.regions.sel(lat=10, lon=100, method="nearest")) == 23
    assert int(ds.regions.sel(lat=-10, lon=100, method="nearest")) == 0
    assert int(ds.regions.sel(lat=85, lon=-100, method="nearest")) == 0
    assert int(ds.basins.sel(lat=10, lon=100, method="nearest")) == lh.BASINS["Indian"]
    assert ds.attrs["longhurst_version"] == "2007"


def test_2007_without_the_file(basedatadir, monkeypatch):
    def gone(url, dest, **kw):
        raise DownloadError(f"{url}: HTTP 404")

    monkeypatch.setattr("seagrid.sources.static.longhurst.http.fetch", gone)
    src = seagrid.get_source("longhurst")
    with pytest.raises(FileNotFoundError, match="Copy Longhurst_Regions_2007.nc"):
        src.open_dataset()


def test_2007_has_no_polygons(grid_2007):
    with pytest.raises(ValueError, match="1995"):
        seagrid.get_source("longhurst").polygons()


# -- 1995: the polygons ----------------------------------------------------------------


def test_open_dataset_1995_warns(polygons_file):
    with pytest.warns(UserWarning, match="1995"):
        ds = source_1995().open_dataset()
    assert int(ds.regions.sel(lat=0, lon=-177, method="nearest")) == 1
    assert int(ds.regions.sel(lat=0, lon=170, method="nearest")) == 0
    assert ds.attrs["longhurst_version"] == "1995"


def test_polygons_follow_the_table(polygons_file):
    polygons = source_1995().polygons()
    assert len(polygons) == 54
    assert polygons[0].bounds == (-180.0, -60.0, -174.0, 60.0)


def test_missing_province_is_an_error(basedatadir):
    src = source_1995()
    path = src.local_path(None)
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(geojson(list(range(1, 54)))))
    with pytest.raises(ValueError, match="APLR"):
        src.polygons()


def test_fetch_falls_back_to_the_mirror(basedatadir, tmp_path, monkeypatch):
    import shapefile

    shp = tmp_path / "shp" / "provinces"
    shp.parent.mkdir()
    with shapefile.Writer(str(shp), shapeType=shapefile.POLYGON) as w:
        w.field("ProvCode", "C")
        w.field("ProvDescr", "C")
        for n, code in enumerate(CODES_1995, 1):
            x0, y0, x1, y1 = band(n).bounds
            w.poly([[[x0, y0], [x0, y1], [x1, y1], [x1, y0], [x0, y0]]])
            w.record(code, "x")
    zipped = tmp_path / "lh.zip"
    with zipfile.ZipFile(zipped, "w") as zf:
        for f in shp.parent.iterdir():
            zf.write(f, f.name)

    def fake_fetch(url, dest, **kw):
        if "vliz" in url:
            raise DownloadError("WFS down")
        dest.write_bytes(zipped.read_bytes())
        return dest

    monkeypatch.setattr("seagrid.sources.static.longhurst.http.fetch", fake_fetch)
    src = source_1995()
    polygons = src.polygons()
    assert len(polygons) == 54 and polygons[53].bounds[0] == pytest.approx(138.0)
    assert src.local_path(None).suffix == ".geojson"
    assert not src.local_path(None).with_suffix(".zip").exists()


# -- module ---------------------------------------------------------------------------


def test_module_resample(grid_2007, polygons_file, no_warnings):
    grid = grids.regular_latlon(2.0)
    regions = seagrid.longhurst.resample(grid)
    assert regions.shape == grid.shape and set(np.unique(regions)) == {0, 1, 23}
    basins = seagrid.longhurst.resample(grid, "basins")
    assert set(np.unique(basins)) == {0, 1, 3}
    with pytest.raises(ValueError):
        seagrid.longhurst.resample(grid, "nope")
    with pytest.warns(UserWarning, match="1995"):
        old = seagrid.longhurst.resample(grid, version="1995")
    assert old.max() == 54


# -- methods of every source -----------------------------------------------------------


def test_provinces_2007_by_default(grid_2007, tmp_path, no_warnings):
    src = make(tmp_path)
    prov = src.longhurst_provinces(fill=False)
    assert prov.dtype == np.int16 and prov.shape == (90, 180)
    assert int(prov.sel(lat=11, lon=-99)) == 1 and int(prov.sel(lat=11, lon=99)) == 23
    assert prov.attrs["longhurst_version"] == "2007"
    assert prov.attrs["flag_meanings"].split()[5] == "NAST_W"
    assert (tmp_path / "data" / "geo" / "longhurst_provinces_2007_nofill.zarr").is_dir()
    assert src.longhurst_provinces(fill=False) is prov


def test_provinces_1995_warn_and_are_stored_apart(grid_2007, polygons_file, tmp_path):
    src = make(tmp_path)
    with pytest.warns(UserWarning, match="1995"):
        old = src.longhurst_provinces(version="1995", fill=False)
    assert int(old.sel(lat=1, lon=-179)) == 1 and old.max() == 54
    assert (tmp_path / "data" / "geo" / "longhurst_provinces_1995_nofill.zarr").is_dir()
    with pytest.warns(UserWarning, match="1995"):
        assert src.longhurst_provinces(version="1995", fill=False) is old
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        assert src.longhurst_provinces(fill=False).max() == 23


def test_provinces_filled_from_the_nearest(polygons_file, tmp_path, ocean_south_of_80n):
    src = make(tmp_path)
    with pytest.warns(UserWarning, match="1995"):
        prov = src.longhurst_provinces(version="1995")
    # East of 144°E: the nearest band, 54 (138-144°E) or, across 180°, 1.
    assert int(prov.sel(lat=1, lon=145)) == 54
    assert int(prov.sel(lat=1, lon=179)) == 1
    assert int(prov.sel(lat=85, lon=-179)) == 0  # land
    assert (prov.values[prov.lat.values < 80] > 0).all()


def test_biomes_and_basins(grid_2007, polygons_file, tmp_path):
    src = make(tmp_path)
    for version in ("2007", "1995"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            prov = src.longhurst_provinces(version=version, fill=False)
            biomes = src.longhurst_biomes(version=version, fill=False)
            basins = src.longhurst_basins(version=version, fill=False)
        np.testing.assert_array_equal(
            biomes.values, lh.lookup(prov.values, "biome", version)
        )
        np.testing.assert_array_equal(
            basins.values, lh.lookup(prov.values, "basin", version)
        )
    assert biomes.attrs["flag_meanings"] == "Land Coastal Polar Trades Westerlies"


def test_cache_false_keeps_nothing(grid_2007, tmp_path):
    src = make(tmp_path)
    src.longhurst_basins(fill=False, cache=False)
    assert src._cache == {} and not (tmp_path / "data" / "geo").exists()


def test_every_source_has_the_methods():
    for name in ("longhurst_provinces", "longhurst_biomes", "longhurst_basins"):
        assert callable(getattr(seagrid.ostia, name))
        assert callable(getattr(seagrid.glorys, name))


# -- geospatial helpers --------------------------------------------------------------


def test_rasterize_curvilinear_and_0_360():
    lat, lon = np.meshgrid([0.0, 10.0], [10.0, 200.0, 350.0], indexing="ij")
    out = geospatial.rasterize(
        [box(-180, -5, 0, 5), box(0, -5, 180, 5)], grids.Grid(lat, lon)
    )
    assert out.values.tolist() == [[2, 1, 1], [0, 0, 0]]


def test_sample_nearest_curvilinear():
    lat, lon = np.meshgrid([-10.0, 10.0], [10.0, 200.0, 350.0], indexing="ij")
    field = np.array([[1, 2], [3, 4]])
    out = geospatial.sample_nearest(
        field, [-45.0, 45.0], [-90.0, 90.0], grids.Grid(lat, lon)
    )
    assert out.tolist() == [[2, 1, 1], [4, 3, 3]]


def test_fill_nearest_only_where_asked():
    lons, lats = np.meshgrid(np.arange(5.0), [0.0])
    out = geospatial.fill_nearest([[3, 0, 0, 0, 4]], lons, lats, [[1, 1, 0, 1, 1]])
    assert out.tolist() == [[3, 3, 0, 4, 4]]

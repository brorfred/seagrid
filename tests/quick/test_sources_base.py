"""Quick tests for the DataSource interface, using a fake source on a local server.

The fake source serves one small netCDF file per day (latitude descending,
SST in kelvin equal to 273.15 + day of month), so every generic feature can
be checked end to end: naming, download, caching, inventory, opening with
post-processing, bounding boxes, time series, monthly/8-day means, remote
checks, variants and the registry.
"""

from __future__ import annotations

import re
import threading
from http import server as http_server

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import seagrid
from seagrid import grids
from seagrid.download import DownloadError
from seagrid.sources import DataSource, HTTPSource, registry
from seagrid.sources.base import add_history, ascending_lat, kelvin_to_celsius

LAT = np.array([67.5, 22.5, -22.5, -67.5])  # descending, as in many files
LON = np.arange(-157.5, 180, 45.0)
MISSING_DAY = pd.Timestamp("2020-01-15")


def day_file(day: pd.Timestamp) -> bytes:
    sst = np.full((1, LAT.size, LON.size), 273.15 + day.day)
    if day.day == 2:
        sst[0, 0, 0] = np.nan  # one gap, to check NaN-aware means
    ds = xr.Dataset(
        {"sst": (("time", "lat", "lon"), sst, {"units": "K"})},
        coords={"time": [day], "lat": LAT, "lon": LON},
    )
    return ds.to_netcdf()


class Handler(http_server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        m = re.search(r"fake_(\d{8})\.nc$", self.path)
        day = pd.Timestamp(m.group(1)) if m else None
        if day is None or day == MISSING_DAY:
            self.send_response(404)
            self.end_headers()
            return
        body = day_file(day)
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command == "GET":
            self.wfile.write(body)


@pytest.fixture(scope="module")
def server():
    srv = http_server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


class Fake(HTTPSource, register=False):
    name = "_fake"
    title = "Fake test source"
    family = "sst"
    default_data_var = "sst"

    def _postprocess(self, ds, **ctx):
        ds = super()._postprocess(ds, **ctx)
        return kelvin_to_celsius(ds, "sst")


@pytest.fixture
def src(server, tmp_path):
    return Fake(
        host=server,
        remotedir="/{year}/{month:02}",
        filename="fake_{yyyymmdd}.nc",
        datadir=str(tmp_path / "fake"),
        timetypes=["daily"],
        dtm_min="2020-01-01",
        dtm_max="2020-03-31",
        data_vars=["sst"],
        grid={"dlat": 45.0},
        variants={
            "nrt": {"remotedir": "/nrt/{year}/{month:02}", "dtm_min": "2020-02-01"}
        },
    )


# -- description ------------------------------------------------------------------


def test_description(src):
    assert src.native_timetypes == ("daily",)
    assert src.timetypes == ("daily", "8day", "monthly")
    assert src.resolutions == ()
    assert src.variants == ("nrt",)
    assert src.time_range() == (pd.Timestamp("2020-01-01"), pd.Timestamp("2020-03-31"))
    info = src.describe()
    assert info["name"] == "_fake" and info["time_range"] == (
        "2020-01-01",
        "2020-03-31",
    )
    assert "Fake test source" in repr(src)


def test_settings_are_read_only(src):
    with pytest.raises(TypeError):
        src.settings["datadir"] = "/elsewhere"


def test_variant_overrides_settings(monkeypatch, tmp_path):
    from types import SimpleNamespace

    section = {
        "HOST": "http://x",
        "REMOTEDIR": "/{year}",
        "FILENAME": "f_{yyyymmdd}.nc",
        "DATADIR": str(tmp_path),
        "DTM_MIN": "2020-01-01",
        "DTM_MAX": "2020-12-31",
        "VARIANTS": {"nrt": {"remotedir": "/nrt/{year}", "dtm_min": "2020-02-01"}},
    }
    fake = SimpleNamespace(as_dict=lambda: dict(section))
    monkeypatch.setattr(
        "seagrid.sources.base.config.source_settings", lambda name: fake
    )
    assert "/2020/f_" in Fake().remote_url("2020-02-03")
    nrt = Fake(variant="NRT")
    assert nrt.variant == "nrt" and nrt.variants == ("nrt",)
    assert nrt.remote_url("2020-02-03") == "http://x/nrt/2020/f_20200203.nc"
    assert nrt.time_range()[0] == pd.Timestamp("2020-02-01")
    # Explicit overrides win over the variant.
    assert "/pinned/" in Fake(variant="nrt", remotedir="/pinned").remote_url(
        "2020-02-03"
    )
    with pytest.raises(ValueError, match="no variant"):
        Fake(variant="nope")


def test_argument_validation(src):
    with pytest.raises(ValueError, match="hourly"):
        src.filename("2020-01-01", timetype="hourly")
    with pytest.raises(ValueError, match="Unknown timetype"):
        src.filename("2020-01-01", timetype="weekly")


def test_dtm_vec(src):
    assert len(src.dtm_vec()) == 91
    assert list(src.dtm_vec("monthly")) == list(
        pd.date_range("2020-01-01", periods=3, freq="MS")
    )
    assert len(src.dtm_vec(start="2020-02-01", end="2020-02-03")) == 3


# -- naming and download ---------------------------------------------------------------


def test_naming(src, server, tmp_path):
    assert src.filename("2020-01-02") == "fake_20200102.nc"
    assert src.remote_url("2020-01-02") == f"{server}/2020/01/fake_20200102.nc"
    assert src.local_path("2020-01-02") == tmp_path / "fake" / "fake_20200102.nc"
    monthly = src.local_path("2020-01-17", timetype="monthly")
    assert monthly.parent.name == "derived" and "20200101" in monthly.name
    with pytest.raises(ValueError, match="built locally"):
        src.remote_url("2020-01-01", timetype="monthly")


def test_download_caches_and_records(src):
    path = src.download("2020-01-02")
    assert path.is_file() and path == src.local_path("2020-01-02")
    mtime = path.stat().st_mtime_ns
    assert src.download("2020-01-02") == path
    assert path.stat().st_mtime_ns == mtime  # cached: not downloaded again
    rows = seagrid.inventory.records(src.inventory_db)
    assert rows["path"].tolist() == ["fake_20200102.nc"]
    src.download("2020-01-02", force=True)
    assert path.stat().st_mtime_ns >= mtime


def test_download_missing_raises_and_leaves_nothing(src):
    with pytest.raises(DownloadError, match="404"):
        src.download(MISSING_DAY)
    assert not src.local_path(MISSING_DAY).exists()


def test_download_outside_range_warns(src):
    with pytest.warns(UserWarning, match="outside"):
        src.download("2021-06-01")


def test_download_range(src):
    paths = src.download_range("2020-01-13", "2020-01-17", errors="ignore")
    assert len(paths) == 4
    with pytest.warns(UserWarning, match="2020-01-15"):
        src.download_range("2020-01-14", "2020-01-16", errors="warn")
    with pytest.raises(DownloadError):
        src.download_range("2020-01-14", "2020-01-16")


def test_check_remote(src):
    assert src.check_remote("2020-01-03")
    assert not src.check_remote(MISSING_DAY)
    with pytest.raises(ValueError):
        src.check_remote("2020-01-03", timetype="monthly")


def test_downloaded(src, capsys):
    src.download_range("2020-01-01", "2020-01-05")
    days = src.downloaded("2020-01-01", "2020-01-10")
    assert days.sum() == 5
    assert "5 of 10 days downloaded" in capsys.readouterr().out


# -- opening ---------------------------------------------------------------------------


def test_open_dataset_conventions(src):
    ds = src.open_dataset("2020-01-03")
    assert ds.lat.values[0] < ds.lat.values[-1]  # ascending
    assert ds.sst.attrs["units"] == "degree_Celsius"
    np.testing.assert_allclose(ds.sst.values, 3.0)
    assert ds.attrs["seagrid_source"] == "_fake"
    assert "kelvin" in ds.attrs["seagrid_history"]
    assert "latitude reversed" in ds.attrs["seagrid_history"]
    assert "time" in ds.coords


def test_open_dataset_bbox_and_data_var(src):
    ds = src.open_dataset("2020-01-03", "sst", lat_bounds=(0, 90), lon_bounds=(-90, 0))
    assert list(ds.data_vars) == ["sst"]
    assert ds.sizes["lat"] == 2 and ds.sizes["lon"] == 2
    assert (ds.lat > 0).all() and (ds.lon < 0).all()
    with pytest.raises(KeyError):
        src.open_dataset("2020-01-03", "chl")


def test_bbox_from_settings(server, tmp_path):
    regional = Fake(
        host=server,
        remotedir="/{year}",
        filename="fake_{yyyymmdd}.nc",
        datadir=str(tmp_path),
        dtm_min="2020-01-01",
        dtm_max="2020-01-31",
        latmin=0,
        latmax=90,
        lonmin=-180,
        lonmax=180,
    )
    assert regional.open_dataset("2020-01-03").sizes["lat"] == 2


def test_open_dataarray(src):
    da = src.open_dataarray("2020-01-04")
    assert da.name == "sst" and float(da.mean()) == pytest.approx(4.0)


def test_open_mfdataset(src):
    ds = src.open_mfdataset("2020-01-01", "2020-01-05")
    assert ds.sizes["time"] == 5
    np.testing.assert_allclose(ds.sst.mean(("lat", "lon")), [1, 2, 3, 4, 5])
    with pytest.raises(DownloadError):
        src.open_mfdataset("2020-01-14", "2020-01-16")
    assert (
        src.open_mfdataset("2020-01-14", "2020-01-16", errors="ignore").sizes["time"]
        == 2
    )


def test_old_netcdf_mean_is_still_used(src):
    # Means cached by seagrid < 2.8 are netCDF; they are not rebuilt.
    path = src.local_path("2020-03-10", timetype="monthly")
    assert path.suffix == ".zarr"
    legacy = path.with_suffix(".nc")
    legacy.parent.mkdir(parents=True, exist_ok=True)
    old = src.open_dataset("2020-01-03").isel(time=0, drop=True)
    old.assign_coords(time=np.datetime64("2020-03-01")).to_netcdf(legacy)
    assert src.local_path("2020-03-10", timetype="monthly") == legacy
    assert src.download("2020-03-10", timetype="monthly") == legacy
    assert not path.exists()


def test_monthly_mean_from_daily(src):
    ds = src.open_dataset("2020-02-10", timetype="monthly")
    days = np.arange(1, 30)  # February 2020
    expected = days.mean()
    assert float(ds.sst[1, 1]) == pytest.approx(expected, rel=1e-5)
    # The day-2 gap is skipped, not counted as zero.
    no_day2 = days[days != 2].mean()
    gap_lat, gap_lon = float(LAT[0]), float(LON[0])
    assert float(ds.sst.sel(lat=gap_lat, lon=gap_lon)) == pytest.approx(
        no_day2, rel=1e-5
    )
    assert ds.time.values == np.datetime64("2020-02-01")
    assert "monthly mean of 29 daily files" in ds.attrs["seagrid_history"]
    assert ds.sst.attrs["units"] == "degree_Celsius"
    # The mean is cached.
    path = src.local_path("2020-02-10", timetype="monthly")
    assert path.suffix == ".zarr" and path.is_dir()
    assert src.download("2020-02-20", timetype="monthly") == path


def test_8day_mean_and_missing_day(src):
    ds = src.open_dataset("2020-01-03", timetype="8day")
    assert float(ds.sst[1, 1]) == pytest.approx(np.mean(np.arange(1, 9)), rel=1e-5)
    # The period 9–16 lacks the 15th: the mean uses the other 7 days.
    with pytest.warns(UserWarning, match="7 of 8 daily files; missing: 2020-01-15"):
        ds = src.open_dataset("2020-01-15", timetype="8day")
    days = [d for d in range(9, 17) if d != 15]
    assert float(ds.sst[1, 1]) == pytest.approx(np.mean(days), rel=1e-5)
    assert ds.attrs["seagrid_n_files"] == 7
    assert ds.attrs["seagrid_missing"] == "2020-01-15"
    assert "missing 1" in ds.attrs["seagrid_history"]


def test_derived_mean_refuses_incomplete_period(src):
    # The range ends 2020-03-31; the 8-day period from 2020-03-29 ends 5 April.
    with pytest.raises(FileNotFoundError, match="not complete"):
        src.open_dataset("2020-03-30", timetype="8day")


# -- grid ------------------------------------------------------------------------------


def test_grid_from_settings_matches_data(src):
    grid = src.grid()
    assert grid == grids.regular_latlon(45.0)
    assert grid.name == "_fake"
    assert grids.from_dataset(src.open_dataset("2020-01-03")) == grid
    assert src.setup_grid() is grid


def test_grid_read_from_file_without_setting(server, tmp_path):
    plain = Fake(
        host=server,
        remotedir="/{year}",
        filename="fake_{yyyymmdd}.nc",
        datadir=str(tmp_path),
        dtm_min="2020-01-01",
        dtm_max="2020-01-31",
    )
    assert plain.grid() == grids.regular_latlon(45.0)


def test_match_works_with_a_source(src):
    from seagrid import match

    mt = match.Match(src)
    vals = mt.sameday(
        np.array([20.0]), np.array([20.0]), pd.DatetimeIndex(["2020-01-03"]), "sst"
    )
    np.testing.assert_allclose(np.ravel(vals), 3.0)


# -- helpers and registry --------------------------------------------------


def test_postprocess_helpers():
    ds = xr.Dataset(
        {"t": (("lat",), [280.0, 290.0], {"units": "kelvin"})},
        coords={"lat": [10, -10]},
    )
    ds = kelvin_to_celsius(ascending_lat(ds), "t")
    assert ds.lat.values.tolist() == [-10, 10]
    np.testing.assert_allclose(ds.t, [16.85, 6.85])
    assert kelvin_to_celsius(ds, "t").t.attrs["units"] == "degree_Celsius"  # idempotent
    add_history(ds, "x")
    assert ds.attrs["seagrid_history"].endswith("x")


def test_registry(monkeypatch):
    monkeypatch.setattr(registry, "_REGISTRY", dict(registry._REGISTRY))

    class Registered(HTTPSource):
        name = "_registered"
        aliases = ("_reg",)

    assert registry.source_class("_REG") is Registered
    assert "_registered" in seagrid.list_sources()
    assert isinstance(seagrid.get_source("_reg"), Registered)
    with pytest.raises(ValueError, match="already used"):

        class Clash(HTTPSource):
            name = "_reg"

    with pytest.raises(KeyError, match="Unknown data source"):
        seagrid.get_source("nope")


def test_builtin_sources_resolve():
    for name in ("modis", "modis_a", "oc_cci", "occci", "ostia", "acspo"):
        assert isinstance(seagrid.get_source(name), DataSource)
    assert {"modis_a", "oc_cci", "ostia", "acspo"} <= set(seagrid.list_sources())


def test_base_class_needs_a_name():
    with pytest.raises(TypeError):
        DataSource()


def test_dtm_defaults_to_first_date(monkeypatch):
    import seagrid

    src = seagrid.get_source("ostia")
    first = src.time_range()[0]
    assert src.filename() == src.filename(first)
    assert src.remote_url() == src.remote_url(first)

    def fake_download(self, dtm, *args, **kwargs):
        raise RuntimeError(str(dtm))

    monkeypatch.setattr(type(src), "download", fake_download)
    with pytest.raises(RuntimeError, match=str(first.date())):
        src.open_dataset()

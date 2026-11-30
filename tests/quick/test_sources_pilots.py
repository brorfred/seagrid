"""Quick tests for the pilot sources (MODIS, OSTIA, OC-CCI, ACSPO) and their
legacy module wrappers.  The download back ends are mocked, so no network is
used; the fake files mimic the real ones on a coarse grid.
"""

from __future__ import annotations

import pathlib
import warnings
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import seagrid
from seagrid.download import DownloadError

LAT_DESC = np.array([67.5, 22.5, -22.5, -67.5])
LON = np.arange(-157.5, 180, 45.0)


def write(ds: xr.Dataset, dest: pathlib.Path) -> pathlib.Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.suffix == ".zarr":
        ds.to_zarr(dest, mode="w")
    else:
        ds.to_netcdf(dest)
    return dest


def coarse(name: str, tmp_path, **kw):
    """A pilot source on a 45° grid with its cache in *tmp_path*."""
    return seagrid.get_source(
        name, datadir=str(tmp_path / name), grid={"dlat": 45.0}, **kw
    )


# -- MODIS -------------------------------------------------------------------------


def obpg_file(var: str) -> xr.Dataset:
    return xr.Dataset(
        {
            var: (("lat", "lon"), np.ones((4, 8))),
            "palette": (("rgb", "eightbitcolor"), np.zeros((3, 4))),
        },
        coords={"lat": LAT_DESC, "lon": LON},
    )


def test_modis_paths_match_the_2x_layout(tmp_path):
    src = seagrid.get_source("modis", datadir=str(tmp_path))
    path = src.local_path("2023-06-01", "par", timetype="mo", resolution="9km")
    assert (
        path == tmp_path / "9km" / "AQUA_MODIS.20230601_20230630.L3m.MO.PAR.par.9km.nc"
    )
    assert src.remote_url("2023-06-01", "par", timetype="day").endswith(
        "/getfile/AQUA_MODIS.20230601.L3m.DAY.PAR.par.4km.nc"
    )
    assert src.native_timetypes == ("daily", "8day", "monthly")
    with pytest.raises(ValueError, match="resolution"):
        src.filename("2023-06-01", resolution="1km")


def test_modis_download_open_and_check(tmp_path):
    src = coarse("modis", tmp_path)

    def fake_fetch(url, dest, **kw):
        assert "PAR.par" in url
        return write(obpg_file("par"), pathlib.Path(dest))

    with patch("seagrid.download.earthdata.fetch", side_effect=fake_fetch) as fetch:
        ds = src.open_dataset("2023-06-01", "par", timetype="monthly")
        src.open_dataset("2023-06-01", "par", timetype="monthly")  # cached
    assert fetch.call_count == 1
    assert list(ds.data_vars) == ["par"]
    assert ds.lat.values[0] < 0
    with patch("seagrid.download.earthdata.exists", return_value=True) as exists:
        assert src.check_remote("2023-06-01", "par", timetype="monthly")
    args = exists.call_args.args
    assert args[0] == "MODISA_L3m_PAR" and args[1].startswith(
        "AQUA_MODIS.20230601_20230630"
    )


def test_modis_default_variable_file_is_used(tmp_path):
    src = coarse("modis", tmp_path)
    assert "CHL.chlor_a" in src.filename("2023-06-01")


# -- OSTIA -------------------------------------------------------------------------


def ostia_file(day: pd.Timestamp) -> xr.Dataset:
    return xr.Dataset(
        {
            "analysed_sst": (
                ("time", "lat", "lon"),
                np.full((1, 4, 8), 283.15),
                {"units": "kelvin"},
            )
        },
        coords={
            "time": [day],
            "lat": (LAT_DESC[::-1] + 1e-5).astype("float32"),
            "lon": (LON + 1e-5).astype("float32"),
        },
    )


def test_ostia_open_dataset(tmp_path):
    src = coarse("ostia", tmp_path)

    def fake_get_files(dataset_id, dest_dir, **kw):
        assert dataset_id == "METOFFICE-GLO-SST-L4-REP-OBS-SST"
        assert kw["filter"] == "*20100601*"
        dest = pathlib.Path(dest_dir) / src.filename("2010-06-01")
        return [write(ostia_file(pd.Timestamp("2010-06-01")), dest)]

    with patch("seagrid.download.copernicus.get_files", side_effect=fake_get_files):
        ds = src.open_dataset("2010-06-01")
    assert "sst" in ds and "analysed_sst" not in ds
    np.testing.assert_allclose(ds.sst, 10.0)
    assert ds.sst.attrs["units"] == "degree_Celsius"
    np.testing.assert_array_equal(ds.lat, src.grid().lat)  # snapped to the exact grid
    assert "snapped" in ds.attrs["seagrid_history"]


def test_ostia_nrt_variant(tmp_path):
    nrt = seagrid.get_source("ostia", variant="nrt", grid={"dlat": 45.0})
    assert nrt.settings["dataset_id"] == "METOFFICE-GLO-SST-L4-NRT-OBS-SST-V2"
    assert nrt.datadir().name == "NRT"
    today = pd.Timestamp.now().normalize()
    # A rolling two-year archive published with a two-day delay.
    assert nrt.time_range() == (
        today - pd.Timedelta(days=720),
        today - pd.Timedelta(days=2),
    )
    assert "GLOB-v02.0" in nrt.filename("2024-01-01")


def test_copernicus_wrong_file_name_is_reported(tmp_path):
    src = coarse("ostia", tmp_path)

    def other_name(dataset_id, dest_dir, **kw):
        return [
            write(
                ostia_file(pd.Timestamp("2010-06-01")), pathlib.Path(dest_dir) / "x.nc"
            )
        ]

    with patch("seagrid.download.copernicus.get_files", side_effect=other_name):
        with pytest.raises(DownloadError, match="filestamp"):
            src.download("2010-06-01")


def test_copernicus_wildcard_filter_renames_newest_run(tmp_path):
    src = coarse(
        "ostia",
        tmp_path,
        filestamp="SMOC_{dtm}.nc",
        file_filter="SMOC_%Y%m%d_R*",
    )
    seen = {}

    def runs(dataset_id, dest_dir, **kw):
        seen.update(kw)
        day = ostia_file(pd.Timestamp("2010-06-01"))
        return [
            write(day, pathlib.Path(dest_dir) / f"SMOC_20100601_R{run}.nc")
            for run in ("20100601", "20100615")
        ]

    with patch("seagrid.download.copernicus.get_files", side_effect=runs):
        path = src.download("2010-06-01")
    assert seen["filter"] == "*SMOC_20100601_R**"
    assert path.name == "SMOC_20100601.nc" and path.exists()
    assert sorted(p.name for p in path.parent.glob("SMOC_*")) == ["SMOC_20100601.nc"]


def test_copernicus_dataset_per_timetype(tmp_path):
    src = coarse(
        "ostia",
        tmp_path,
        dataset_id={"daily": "day-id", "monthly": "month-id"},
        filestamp_format={"daily": "%Y%m%d", "monthly": "%Y%m"},
    )
    assert src._dataset("monthly") == ("month-id", None)
    assert src._filter(pd.Timestamp("2010-06-15"), "monthly") == "*201006*"
    assert src.remote_url("2010-06-15").startswith("copernicusmarine://day-id/")


# -- OC-CCI ----------------------------------------------------------------------------


def cci_file() -> xr.Dataset:
    return xr.Dataset(
        {
            "chlor_a": (("time", "lat", "lon"), np.full((1, 4, 8), 0.3)),
            "chlor_a_log10_bias": (("time", "lat", "lon"), np.zeros((1, 4, 8))),
        },
        coords={"time": [pd.Timestamp("2010-01-01")], "lat": LAT_DESC, "lon": LON},
    )


def test_oc_cci_names():
    src = seagrid.get_source("oc_cci")
    assert src.remote_url("2010-01-15", "Rrs_443", timetype="monthly").endswith(
        "/monthly/rrs/2010/ESACCI-OC-L3S-RRS-MERGED-1M_MONTHLY_4km_GEO_PML_RRS-201001-fv6.0.nc"
    )
    with pytest.raises(ValueError, match="resolution"):
        src.filename("2010-01-15", resolution="1km")
    assert "fv6.0_1km" in seagrid.get_source(
        "oc_cci", resolutions=["1km", "4km"]
    ).filename("2010-01-15", resolution="1km")


def test_oc_cci_caches_variables_in_one_store(tmp_path):
    src = coarse("oc_cci", tmp_path)
    with patch(
        "seagrid.download.opendap.open_remote", return_value=cci_file()
    ) as remote:
        ds = src.open_dataset("2010-01-01", "chlor_a", timetype="monthly")
        ds2 = src.open_dataset("2010-01-01", "chlor_a_log10_bias", timetype="monthly")
    assert remote.call_count == 2
    store = src.local_path("2010-01-01", "chlor_a", timetype="monthly")
    assert store == src.local_path(
        "2010-01-01", "chlor_a_log10_bias", timetype="monthly"
    )
    assert set(xr.open_dataset(store, engine="zarr").data_vars) == {
        "chlor_a",
        "chlor_a_log10_bias",
    }
    assert list(ds.data_vars) == ["chlor_a"] and list(ds2.data_vars) == [
        "chlor_a_log10_bias"
    ]
    assert ds.lat.values[0] < 0 and "time" not in ds.dims


# -- ACSPO -----------------------------------------------------------------------------


def acspo_file() -> xr.Dataset:
    return xr.Dataset(
        {
            "sea_surface_temperature": (
                ("time", "lat", "lon"),
                np.full((1, 4, 8), 300.0),
                {"units": "kelvin"},
            ),
            "wind_speed": (("time", "lat", "lon"), np.ones((1, 4, 8))),
        },
        coords={"time": [pd.Timestamp("2020-01-01")], "lat": LAT_DESC, "lon": LON},
    )


def test_acspo_open_dataset(tmp_path):
    src = coarse("acspo", tmp_path)
    with patch(
        "seagrid.sources.base.http.fetch",
        side_effect=lambda url, dest, **kw: write(acspo_file(), pathlib.Path(dest)),
    ) as fetch:
        ds = src.open_dataset("2020-01-01", "sst")
    assert "/ran/l3s/leo/daily/2020/001/" in fetch.call_args.args[0]
    assert list(ds.data_vars) == ["sst"]
    np.testing.assert_allclose(ds.sst, 26.85)
    assert ds.lat.values[0] < 0


# -- source modules --------------------------------------------------------------------


def test_source_modules_import_and_call_without_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        from seagrid import acspo, modis, oc_cci, ostia

        assert (
            modis.filename("2010-01-01", "par", timetype="monthly")
            == "AQUA_MODIS.20100101_20100131.L3m.MO.PAR.par.4km.nc"
        )
        assert oc_cci.thredds_url("2010-01-01", timetype="monthly").endswith(
            "-201001-fv6.0.nc"
        )
        assert acspo.remotedir("2020-02-01").endswith("/2020/032")
        assert ostia.filename("2010-06-01").startswith("20100601120000")
        assert modis.setup_grid("9km").shape == (2160, 4320)
        assert modis.settings["sensor"] == "MODIS"


def test_source_module_delegates_every_member():
    from seagrid import ostia
    from seagrid.sources.sst.ostia import OSTIA

    public = {m for m in dir(OSTIA) if not m.startswith("_")}
    assert public <= set(dir(ostia))
    assert "source" in dir(ostia)
    assert ostia.name == "ostia"
    assert ostia.time_range() == seagrid.get_source("ostia").time_range()
    with pytest.raises(AttributeError, match="no attribute 'nope'"):
        ostia.nope  # noqa: B018


def test_source_module_reuses_default_until_settings_change(monkeypatch):
    from seagrid import config, modis

    grid = modis.grid()
    assert modis.grid() is grid  # same object, grid cached
    section = dict(config.source_settings("modis_a").as_dict(), DATADIR="/elsewhere")

    class Fake:
        def as_dict(self):
            return section

        def __getattr__(self, key):
            return section.get(key.upper())

    monkeypatch.setattr(config, "source_settings", lambda name: Fake())
    assert modis.grid() is not grid


def test_source_module_source_returns_variants():
    from seagrid import acspo, ostia

    assert ostia.source(variant="nrt").variant == "nrt"
    assert str(acspo.source(datadir="/scratch").datadir()) == "/scratch"


def test_package_attributes_are_source_modules():
    import types

    assert isinstance(seagrid.ostia, types.ModuleType)
    assert seagrid.ostia.name == "ostia"
    assert {"acspo", "modis", "oc_cci", "ostia"} <= set(dir(seagrid))
    with pytest.raises(AttributeError):
        seagrid.not_a_source  # noqa: B018


def test_ostia_module_picks_nrt_variant():
    from seagrid import ostia

    with patch(
        "seagrid.sources.base.DataSource.open_dataset",
        autospec=True,
        side_effect=lambda self, *a, **k: self.variant,
    ):
        assert ostia.open_dataset("2010-01-01", nrt=True) == "nrt"
        assert ostia.open_dataset("2010-01-01") is None
        assert ostia.open_dataset("2005-01-01", nrt=True) is None  # before NRT


def test_top_level_open_dataset():
    with patch("seagrid.sources.base.DataSource.open_dataset", return_value="ok") as op:
        assert seagrid.open_dataset("ostia", "2010-06-01", timetype="monthly") == "ok"
    assert op.call_args.kwargs["timetype"] == "monthly"

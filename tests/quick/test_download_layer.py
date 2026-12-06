"""Quick tests for seagrid.download: cache, obpg, copernicus (mocked), opendap."""

from __future__ import annotations

import pathlib
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from seagrid.download import (
    DownloadError,
    cache,
    copernicus,
    obpg,
    obpg_filedata,
    opendap,
)


def small_ds() -> xr.Dataset:
    return xr.Dataset(
        {"sst": (("lat", "lon"), np.arange(12.0).reshape(3, 4))},
        coords={"lat": [0.0, 1.0, 2.0], "lon": [0.0, 1.0, 2.0, 3.0]},
    )


# -- cache ------------------------------------------------------------------------


def test_partial_and_finish(tmp_path):
    dest = tmp_path / "x.nc"
    tmp = cache.partial(dest)
    assert tmp.name == "x.nc.partial"
    with pytest.raises(FileNotFoundError):
        cache.finish(dest)
    tmp.write_bytes(b"new")
    dest.write_bytes(b"old")
    assert cache.finish(dest) == dest
    assert dest.read_bytes() == b"new" and not tmp.exists()


def test_finish_replaces_directory(tmp_path):
    dest = tmp_path / "x.zarr"
    (dest / "old").mkdir(parents=True)
    (cache.partial(dest) / "new").mkdir(parents=True)
    cache.finish(dest)
    assert (dest / "new").is_dir() and not (dest / "old").exists()


def test_discard(tmp_path):
    dest = tmp_path / "x.zarr"
    (cache.partial(dest) / "a").mkdir(parents=True)
    cache.discard(dest)
    assert not cache.partial(dest).exists()
    cache.discard(dest)  # nothing to remove: no error


def test_is_complete_netcdf(tmp_path):
    path = tmp_path / "a.nc"
    assert not cache.is_complete(path)
    small_ds().to_netcdf(path)
    assert cache.is_complete(path)
    assert cache.is_complete(path, "sst")
    assert not cache.is_complete(path, "chl")
    (tmp_path / "bad.nc").write_bytes(b"garbage")
    assert not cache.is_complete(tmp_path / "bad.nc")
    (tmp_path / "empty.csv").touch()
    assert not cache.is_complete(tmp_path / "empty.csv")


def test_is_complete_zarr(tmp_path):
    store = tmp_path / "a.zarr"
    small_ds().to_zarr(store, consolidated=False)
    assert cache.has_zarr_data(store)
    assert cache.is_complete(store, "sst")
    assert not cache.is_complete(store, "chl")
    meta_only = tmp_path / "meta.zarr"
    # Only dask-backed arrays are deferred by compute=False.
    small_ds().chunk().to_zarr(meta_only, compute=False, consolidated=False)
    assert not cache.has_zarr_data(meta_only, "sst")


def test_cached_warns_on_incomplete(tmp_path):
    bad = tmp_path / "bad.nc"
    bad.write_bytes(b"garbage")
    with pytest.warns(UserWarning, match="incomplete"):
        assert not cache.cached(bad)
    good = tmp_path / "good.nc"
    small_ds().to_netcdf(good)
    assert cache.cached(good)
    assert not cache.cached(good, force=True)


# -- obpg ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        (
            ("2010-01-15", "par", "mo"),
            "AQUA_MODIS.20100101_20100131.L3m.MO.PAR.par.4km.nc",
        ),
        (("2010-03-15", "par", "DAY"), "AQUA_MODIS.20100315.L3m.DAY.PAR.par.4km.nc"),
        (
            ("2010-01-05", "chlor_a", "8D"),
            "AQUA_MODIS.20100101_20100108.L3m.8D.CHL.chlor_a.4km.nc",
        ),
        (
            ("2010-12-30", "chlor_a", "8day"),
            "AQUA_MODIS.20101227_20101231.L3m.8D.CHL.chlor_a.4km.nc",
        ),
        (
            ("2010-01-01", "kd_490", "DAY"),
            "AQUA_MODIS.20100101.L3m.DAY.KD.Kd_490.4km.nc",
        ),
        (("2010-01-01", "sst", "DAY"), "AQUA_MODIS.20100101.L3m.DAY.SST.sst.4km.nc"),
    ],
)
def test_obpg_filename(args, expected):
    assert obpg.filename(*args) == expected


def test_obpg_filename_sensors_and_options():
    assert obpg.filename(
        "2001-06-01", "chlor_a", "mo", sensor="SeaWiFS", resolution="9km"
    ) == ("SEASTAR_SEAWIFS_GAC.20010601_20010630.L3m.MO.CHL.chlor_a.9km.nc")
    assert obpg.filename(
        "2023-01-01", "par", "day", sensor="noaa20", nrt=True
    ).endswith("JPSS1_VIIRS.20230101.L3m.DAY.PAR.par.4km.NRT.nc"[-20:])
    assert obpg.filename("2015-07-04", "chlor_a", "MC", clim_years=(2002, 2021)) == (
        "AQUA_MODIS.20020701_20210731.L3m.MC.CHL.chlor_a.4km.nc"
    )


def test_obpg_errors():
    with pytest.raises(ValueError, match="Unknown OB.DAAC variable"):
        obpg.filename("2010-01-01", "nope")
    with pytest.raises(ValueError, match="Unknown OB.DAAC sensor"):
        obpg.filename("2010-01-01", sensor="AVHRR")
    with pytest.raises(ValueError, match="hourly"):
        obpg.filename("2010-01-01", timetype="hourly")
    with pytest.raises(ValueError, match="clim_years"):
        obpg.filename("2010-01-01", timetype="MC")
    with pytest.raises(ValueError, match="Unknown OB.DAAC sensor"):
        obpg.cmr_short_name("chlor_a", "AVHRR")


def test_obpg_rrs_names():
    assert obpg.product("Rrs_443") == ("RRS", "Rrs_443")
    assert obpg.product("rrs_667") == ("RRS", "Rrs_667")
    assert obpg.filename("2023-06-15", "Rrs_489", "MO", sensor="NOAA20") == (
        "JPSS1_VIIRS.20230601_20230630.L3m.MO.RRS.Rrs_489.4km.nc"
    )
    assert obpg.cmr_short_name("Rrs_412", "SeaWiFS") == "SEAWIFS_L3m_RRS"
    assert obpg.cmr_short_name("Rrs_709", "OLCIB") == "OLCIS3B_L3m_ERR_RRS"
    with pytest.raises(ValueError, match="Rrs_<nm>"):
        obpg.product("Rrs_44")


def test_obpg_olci_names():
    assert obpg.cmr_short_name("chlor_a", "OLCI") == "OLCIS3A_L3m_ERR_CHL"
    assert obpg.cmr_short_name("kd_490", "OLCIB") == "OLCIS3B_L3m_ERR_KD"
    assert obpg.filename("2020-05-01", sensor="OLCIB") == (
        "S3B_OLCI_ERRNT.20200501.L3m.DAY.CHL.chlor_a.4km.nc"
    )


def test_obpg_cmr_and_url():
    assert obpg.cmr_short_name("par") == "MODISA_L3m_PAR"
    assert obpg.cmr_short_name("chlor_a", "VIIRS") == "VIIRSN_L3m_CHL"
    assert obpg.url("f.nc") == "https://oceandata.sci.gsfc.nasa.gov/getfile/f.nc"


def test_legacy_obpg_filedata_delegates():
    assert obpg_filedata.generate_filename("par", "mo", "2010-01-01") == obpg.filename(
        "2010-01-01", "par", "mo"
    )
    lat, lon = obpg_filedata.latlon_vecs("9km")
    assert lat[0] > lat[-1] and lon.size == 4320


# -- copernicus (copernicusmarine mocked) ----------------------------------------


def _response(names):
    return SimpleNamespace(files=[SimpleNamespace(filename=n) for n in names])


@patch("seagrid.download.copernicus.copernicusmarine.get")
def test_get_files(mock_get, tmp_path):
    out = tmp_path / "out"

    def fake_get(**kw):
        if not kw.get("dry_run"):
            (out / "a_20100101.nc").write_bytes(b"x")
        return _response(["a_20100101.nc"])

    mock_get.side_effect = fake_get
    files = copernicus.get_files("DS", out, filter="*20100101*", username="u")
    assert files == [out / "a_20100101.nc"]
    listing, download = mock_get.call_args_list
    assert listing.kwargs["dry_run"] is True
    kw = download.kwargs
    assert kw["dataset_id"] == "DS" and kw["filter"] == "*20100101*"
    assert kw["no_directories"] and kw["overwrite"] and kw["username"] == "u"
    assert "skip_existing" not in kw  # mutually exclusive with no_directories
    # Cached now: only the listing runs.
    mock_get.reset_mock()
    copernicus.get_files("DS", out, filter="*20100101*")
    assert mock_get.call_count == 1 and mock_get.call_args.kwargs["dry_run"]


@patch("seagrid.download.copernicus.copernicusmarine.get")
def test_get_files_reports_unwritten_file(mock_get, tmp_path):
    mock_get.return_value = _response(["a.nc"])
    with pytest.raises(DownloadError, match="did not write"):
        copernicus.get_files("DS", tmp_path, filter="*a*")


@patch("seagrid.download.copernicus.copernicusmarine.get")
def test_get_files_no_match(mock_get, tmp_path):
    mock_get.return_value = _response([])
    with pytest.raises(DownloadError, match="no file"):
        copernicus.get_files("DS", tmp_path, filter="*x*")


@patch(
    "seagrid.download.copernicus.copernicusmarine.get", side_effect=RuntimeError("boom")
)
def test_get_files_wraps_errors(mock_get, tmp_path):
    with pytest.raises(DownloadError, match="boom") as info:
        copernicus.get_files("DS", tmp_path, filter="*")
    assert isinstance(info.value.__cause__, RuntimeError)


@patch("seagrid.download.copernicus.copernicusmarine.get")
def test_exists_uses_dry_run(mock_get):
    mock_get.return_value = _response(["f.nc"])
    assert copernicus.exists("DS", filter="*f*")
    assert mock_get.call_args.kwargs["dry_run"] is True
    mock_get.return_value = _response([])
    assert not copernicus.exists("DS", filter="*g*")


@patch("seagrid.download.copernicus.copernicusmarine.get")
def test_legacy_get_uses_settings_and_optional_credentials(mock_get, tmp_path):
    mock_get.return_value = _response(["x.nc"])
    (tmp_path / "x.nc").write_bytes(b"x")
    settings = {"dataset_id": "DS", "datadir": str(tmp_path), "file_filter": "%Y%m%d"}
    copernicus.get("2010-01-02", settings)
    kw = mock_get.call_args.kwargs
    assert kw["filter"] == "*20100102*"
    assert kw["username"] is None and kw["password"] is None
    copernicus.get("2010-01-02", {**settings, "username": "u", "password": "p"})
    assert mock_get.call_args.kwargs["password"] == "p"


@patch("seagrid.download.copernicus.copernicusmarine.subset")
def test_subset_writes_via_partial(mock_subset, tmp_path):
    def fake_subset(**kw):
        small_ds().to_netcdf(
            pathlib.Path(kw["output_directory"]) / kw["output_filename"]
        )

    mock_subset.side_effect = fake_subset
    dest = tmp_path / "sub.nc"
    out = copernicus.subset(
        "DS",
        dest,
        variables=["sst"],
        start="2010-01-01",
        lat_bounds=(0, 10),
        lon_bounds=(-5, 5),
    )
    assert out == dest and cache.is_complete(dest, "sst")
    kw = mock_subset.call_args.kwargs
    assert kw["output_filename"] == "sub.nc.partial"
    assert kw["minimum_latitude"] == 0.0 and kw["maximum_longitude"] == 5.0
    assert (
        kw["start_datetime"]
        == kw["end_datetime"]
        == pd.Timestamp("2010-01-01").isoformat()
    )
    assert kw["file_format"] == "netcdf"
    mock_subset.reset_mock()
    copernicus.subset("DS", dest)  # cached: no new request
    mock_subset.assert_not_called()


@patch("seagrid.download.copernicus.copernicusmarine.subset")
def test_subset_zarr_name_with_appended_suffix(mock_subset, tmp_path):
    """The toolbox writes ``x.zarr.partial.zarr`` when asked for ``x.zarr.partial``."""

    def fake_subset(**kw):
        name = kw["output_filename"]
        assert kw["file_format"] == "zarr"
        small_ds().to_zarr(pathlib.Path(kw["output_directory"]) / (name + ".zarr"))

    mock_subset.side_effect = fake_subset
    dest = tmp_path / "sub.zarr"
    assert copernicus.subset("DS", dest, start="2010-01-01") == dest
    assert cache.is_complete(dest, "sst")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["sub.zarr"]


@patch(
    "seagrid.download.copernicus.copernicusmarine.subset", side_effect=ValueError("bad")
)
def test_subset_failure_leaves_nothing(mock_subset, tmp_path):
    with pytest.raises(DownloadError):
        copernicus.subset("DS", tmp_path / "s.zarr")
    assert list(tmp_path.iterdir()) == []


# -- opendap (local data, no server) -------------------------------------------------


def test_cache_dataset_netcdf_and_zarr(tmp_path):
    for name in ("a.nc", "a.zarr"):
        dest = tmp_path / name
        assert opendap.cache_dataset(small_ds(), dest) == dest
        assert cache.is_complete(dest, "sst")
        assert not cache.partial(dest).exists()
        xr.testing.assert_identical(xr.open_dataset(dest).load(), small_ds())


def test_cache_dataset_deferred(tmp_path):
    ds = small_ds().chunk()
    writes = [
        opendap.cache_dataset(ds, tmp_path / f"{n}.zarr", compute=False) for n in "ab"
    ]
    assert all(isinstance(w, opendap.PendingWrite) for w in writes)
    assert not (tmp_path / "a.zarr").exists()
    done = opendap.compute_all(writes)
    assert done == [tmp_path / "a.zarr", tmp_path / "b.zarr"]
    assert all(cache.is_complete(p, "sst") for p in done)
    # Cached now: deferred call returns None.
    assert opendap.cache_dataset(ds, tmp_path / "a.zarr", compute=False) is None


def test_open_remote_and_retrieve_with_netcdf4_engine(tmp_path):
    src = tmp_path / "remote.nc"
    small_ds().to_netcdf(src)
    ds = opendap.open_remote(str(src), engine="netcdf4")
    assert "sst" in ds
    out = opendap.retrieve(
        str(src),
        tmp_path / "local.nc",
        engine="netcdf4",
        variables=["sst"],
        isel={"lat": slice(0, 2)},
    )
    assert xr.open_dataset(out).sizes["lat"] == 2


def test_open_remote_errors(tmp_path):
    with pytest.raises(ValueError, match="engine"):
        opendap.open_remote("x", engine="nope")
    with pytest.raises(DownloadError):
        opendap.open_remote(str(tmp_path / "missing.nc"), engine="netcdf4")


def test_copernicus_errors_are_never_empty():
    from seagrid.download import AuthenticationError, copernicus

    class CouldNotConnectToAuthenticationSystem(Exception):
        pass

    err = copernicus._wrap(CouldNotConnectToAuthenticationSystem(), "query of X")
    assert isinstance(err, AuthenticationError)
    assert "CouldNotConnectToAuthenticationSystem" in str(err)
    assert "copernicusmarine login" in str(err)
    other = copernicus._wrap(RuntimeError(), "query of X")
    assert type(other).__name__ == "DownloadError" and "RuntimeError" in str(other)


@patch("seagrid.download.copernicus.copernicusmarine.subset")
def test_covers_asks_the_subset_service(mock_subset):
    import copernicusmarine

    assert copernicus.covers("DS", "2010-01-01", variable="CHL", point=(40, -30))
    kw = mock_subset.call_args.kwargs
    assert kw["dry_run"] is True and kw["variables"] == ["CHL"]
    assert kw["minimum_latitude"] == 40 and kw["maximum_longitude"] == -29.5
    assert kw["start_datetime"] == pd.Timestamp("2010-01-01").isoformat()
    mock_subset.side_effect = copernicusmarine.CoordinatesOutOfDatasetBounds("x")
    assert not copernicus.covers("DS", "1990-01-01")
    mock_subset.side_effect = copernicusmarine.NoServiceAvailable("no subset")
    with pytest.raises(DownloadError, match="subset query of DS"):
        copernicus.covers("DS", "2010-01-01")


# -- regions of original files (read_box) -------------------------------------------


def original_file() -> xr.Dataset:
    """A GlobColour-like original file: descending lat, two variables."""
    lat = np.arange(89.5, -90, -1.0)
    lon = np.arange(-179.5, 180, 1.0)
    values = np.add.outer(lat * 1000, lon)[None].astype("float32")
    return xr.Dataset(
        {
            "RRS443": (("time", "lat", "lon"), values, {"units": "sr-1"}),
            "RRS490": (("time", "lat", "lon"), values),
        },
        coords={"time": [pd.Timestamp("2020-06-01")], "lat": lat, "lon": lon},
    )


def listing(*names):
    files = [
        SimpleNamespace(s3_url=f"s3://b/{n}", https_url=f"https://h/b/{n}")
        for n in names
    ]
    return SimpleNamespace(files=files)


@patch("seagrid.download.copernicus._open_remote")
@patch("seagrid.download.copernicus.copernicusmarine.get")
def test_read_box_cuts_one_original_file(mock_get, mock_open, tmp_path):
    mock_get.return_value = listing("20200601_x_P1D.nc")
    mock_open.return_value = original_file()
    dest = tmp_path / "box.zarr"
    out = copernicus.read_box(
        "DS",
        dest,
        filter="*20200601_*",
        variables=["RRS443"],
        lat_bounds=(39.75, 42.25),
        lon_bounds=(-30.25, -27.75),
    )
    assert out == dest and cache.is_complete(dest, "RRS443")
    assert mock_get.call_args.kwargs["dry_run"] is True
    assert mock_open.call_args.args == ("https://h/b/20200601_x_P1D.nc",)
    ds = xr.open_zarr(dest)
    assert list(ds.data_vars) == ["RRS443"]
    assert ds.lat.values.tolist() == [41.5, 40.5]  # the file's order is kept
    assert ds.lon.values.tolist() == [-29.5, -28.5]
    assert ds.RRS443.attrs["units"] == "sr-1"
    mock_open.reset_mock()
    copernicus.read_box("DS", dest, filter="*20200601_*")  # cached
    mock_open.assert_not_called()


@patch("seagrid.download.copernicus.copernicusmarine.get")
def test_read_box_needs_exactly_one_file(mock_get, tmp_path):
    mock_get.return_value = listing()
    with pytest.raises(FileNotFoundError, match="no file matches"):
        copernicus.read_box("DS", tmp_path / "a.zarr", filter="*x*")
    mock_get.return_value = listing("a.nc", "b.nc")
    with pytest.raises(DownloadError, match="several files: a.nc, b.nc"):
        copernicus.read_box("DS", tmp_path / "a.zarr", filter="*x*")


def test_remote_reads_fall_back_to_netcdf4(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "h5py", None)
    with patch("seagrid.download.copernicus.xr.open_dataset") as opened:
        copernicus._open_remote("https://h/b/f.nc")
    assert opened.call_args.args == ("https://h/b/f.nc#mode=bytes",)
    assert opened.call_args.kwargs["engine"] == "netcdf4"


def test_no_service_is_its_own_error():
    import copernicusmarine

    err = copernicus._wrap(copernicusmarine.NoServiceAvailable("none"), "subset of DS")
    assert isinstance(err, copernicus.NoSubsetService)
    assert isinstance(err, DownloadError)

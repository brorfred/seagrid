"""Quick tests for the primary-production sources (Oregon State Ocean Productivity,
PSM), the GLORYS12 reanalysis source and the EUMETSAT back end.  No network: the
downloads are mocked and the files are synthetic.
"""

from __future__ import annotations

import gzip
import pathlib
import struct
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import seagrid
from seagrid.download import AuthenticationError, eumetsat
from seagrid.sources.base import rename_vars
from seagrid.sources.pp.ocean_productivity import HDF4_MAGIC, read_hdf_gz


def hdf_gz(path: pathlib.Path, data: np.ndarray) -> pathlib.Path:
    """Write *data* as an Ocean Productivity file: one big-endian float32 SDS."""
    raw = np.asarray(data, dtype=">f4").tobytes()
    head = HDF4_MAGIC + struct.pack(">HI", 2, 0)
    dds = struct.pack(">HHII", 720, 1, 0, 0)  # an unrelated tag
    dds += struct.pack(">HHII", 702, 2, len(head) + 24, len(raw))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(head + dds + raw))
    return path


NORTH_UP = np.array([[1.0, 2, 3, 4, 5, 6, 7, 8], [-9999.0] * 8, [3.0] * 8, [4.0] * 8])


def test_read_hdf_gz(tmp_path):
    ds = read_hdf_gz(hdf_gz(tmp_path / "x.hdf.gz", NORTH_UP))
    np.testing.assert_array_equal(ds["npp"].values[0], NORTH_UP[0])
    assert np.isnan(ds["npp"].values[1]).all()


def test_read_hdf_gz_refuses_other_files(tmp_path):
    bad = tmp_path / "bad.hdf.gz"
    bad.write_bytes(gzip.compress(b"not hdf"))
    with pytest.raises(ValueError, match="HDF4"):
        read_hdf_gz(bad)


@pytest.mark.parametrize(
    ("name", "modis_dir", "seawifs_dir"),
    [
        ("vgpm", "vgpm.r2022.m.chl.m.sst", "vgpm.r2022.s.chl.a.sst"),
        ("eppley", "eppley.r2022.m.chl.m.sst", "eppley.r2022.s.chl.a.sst"),
        ("cbpm", "cbpm2.modis.r2022", "cbpm2.seawifs.r2022"),
        ("cafe", "cafe.modis.r2022", "cafe.seawifs.r2022"),
    ],
)
def test_ocean_productivity_urls_and_ranges(name, modis_dir, seawifs_dir):
    prefix = "cbpm" if name == "cbpm" else name
    modis = seagrid.get_source(name)
    assert modis.filename("2010-07-15") == f"{prefix}.2010182.hdf.gz"
    assert modis.remote_url("2010-07-01").endswith(
        f"/1x2/monthly/{modis_dir}/hdf/{prefix}.2010182.hdf.gz"
    )
    assert modis.time_range()[0] == pd.Timestamp("2002-07-01")
    seawifs = seagrid.get_source(name, variant="seawifs")
    assert f"/{seawifs_dir}/hdf/" in seawifs.remote_url("2000-03-01")
    assert seawifs.time_range()[0] == pd.Timestamp("1997-10-01")
    assert seawifs.datadir() != modis.datadir()


def test_ocean_productivity_download_and_open(tmp_path):
    src = seagrid.get_source("vgpm", datadir=str(tmp_path), grid={"dlat": 45.0})

    def fake_fetch(url, dest, **kw):
        assert url.endswith("vgpm.2010182.hdf.gz")
        return hdf_gz(pathlib.Path(dest), NORTH_UP)

    with patch("seagrid.download.http.fetch", side_effect=fake_fetch) as fetch:
        da = src.open_dataarray("2010-07-01")
        src.open_dataarray("2010-07-01")  # cached
    assert fetch.call_count == 1
    assert (tmp_path / "vgpm.2010182.hdf.gz").is_file()  # kept as downloaded
    assert da.name == "npp" and da.attrs["units"] == "mg C m-2 d-1"
    assert da.lat.values[0] < da.lat.values[-1]
    np.testing.assert_array_equal(da.values[-1], NORTH_UP[0])  # north row last


def test_cafe_module_keeps_2x_import():
    from seagrid.sources.pp.cafe import CAFE
    from seagrid.sources.pp.ocean_productivity import CAFE as CAFE2

    assert CAFE is CAFE2


def psm_file() -> xr.Dataset:
    lat = np.array([-67.5, -22.5, 22.5, 67.5], dtype="float32")
    lon = np.arange(-157.5, 180, 45.0, dtype="float32")
    return xr.Dataset(
        {
            "pp": (("time", "lat", "lon"), np.ones((1, 4, 8))),
            "latitude": ("lat", lat),
            "longitude": ("lon", lon),
        },
        coords={"time": [pd.Timestamp("2010-07-01")], "lat": lat, "lon": lon},
    )


def test_psm_downloads_from_ceda_and_opens(tmp_path):
    src = seagrid.get_source("psm", datadir=str(tmp_path))
    assert src.remote_url("2010-07-01").startswith(
        "https://dap.ceda.ac.uk/neodc/bicep/data/marine_primary_production/"
        "v4.2/monthly/2010/BICEP_NCEO_PP_"
    )

    def fake_fetch(url, dest, **kw):
        psm_file().to_netcdf(dest)
        return pathlib.Path(dest)

    with patch("seagrid.download.http.fetch", side_effect=fake_fetch):
        ds = src.open_dataset("2010-07-01")
    assert list(ds.data_vars) == ["pp"]  # latitude/longitude dropped
    assert "time" not in ds.dims


def test_rename_vars_drops_duplicate_coordinates():
    ds = rename_vars(psm_file())
    assert "latitude" not in ds.variables and "lat" in ds.coords
    assert "dropped latitude, longitude" in ds.attrs["seagrid_history"]


def test_glorys_phy_subsets_one_month(tmp_path):
    src = seagrid.get_source("glorys_phy", datadir=str(tmp_path))
    assert src.filename("2010-07-01", timetype="monthly") == "glorys12_my_201007.zarr"
    assert src.remote_url("2010-07-01", timetype="monthly").startswith(
        "copernicusmarine://cmems_mod_glo_phy_my_0.083deg_P1M-m?time=2010-07-01"
    )
    grid = src.grid()
    assert (np.asarray(grid.lat).size, np.asarray(grid.lon).size) == (2041, 4320)
    assert np.asarray(grid.lat)[0] == pytest.approx(-80.0)
    calls = {}

    def fake_subset(dataset_id, dest, **kw):
        calls.update(kw, dataset_id=dataset_id)
        raise seagrid.download.DownloadError("stop here")

    with (
        patch("seagrid.download.copernicus.subset", side_effect=fake_subset),
        pytest.raises(seagrid.download.DownloadError),
    ):
        src.download("2010-07-01", timetype="monthly")
    assert calls["dataset_id"] == "cmems_mod_glo_phy_my_0.083deg_P1M-m"
    assert calls["variables"] == ["mlotst"]
    assert calls["start"] == pd.Timestamp("2010-07-01")


# -- EUMETSAT ----------------------------------------------------------------------


@pytest.fixture
def no_eumetsat_key(tmp_path, monkeypatch):
    monkeypatch.delenv(eumetsat.ENV_KEY, raising=False)
    monkeypatch.delenv(eumetsat.ENV_SECRET, raising=False)
    monkeypatch.setattr(eumetsat, "_credentials_file", lambda: tmp_path / "none")
    return tmp_path


def test_eumetsat_credentials_from_env(no_eumetsat_key, monkeypatch):
    monkeypatch.setenv(eumetsat.ENV_KEY, "k")
    monkeypatch.setenv(eumetsat.ENV_SECRET, "s")
    assert eumetsat.credentials() == ("k", "s")


def test_eumetsat_credentials_from_eumdac_file(no_eumetsat_key, monkeypatch):
    file = no_eumetsat_key / "credentials"
    file.write_text("key,secret\n")
    monkeypatch.setattr(eumetsat, "_credentials_file", lambda: file)
    assert eumetsat.credentials() == ("key", "secret")


def test_eumetsat_credentials_missing(no_eumetsat_key):
    with pytest.raises(AuthenticationError, match="EUMETSAT"):
        eumetsat.credentials()


class FakeProduct:
    def __init__(self, fail: bool = False) -> None:
        self.opened: list[str] = []
        self.fail = fail

    def __str__(self) -> str:
        return "S3A_OL_2_WFR____20160510"

    def open(self, entry: str):
        import io

        if self.fail:
            raise OSError("connection reset")
        self.opened.append(entry)
        return io.BytesIO(b"data of " + entry.encode())


def test_eumetsat_fetch_entries(tmp_path):
    product = FakeProduct()
    entries = ["xfdumanifest.xml", "tie_geometries.dat"]
    files = eumetsat.fetch_entries(product, entries, tmp_path)
    assert [f.name for f in files] == entries
    assert files[0].read_bytes() == b"data of S3A_OL_2_WFR____20160510/xfdumanifest.xml"
    eumetsat.fetch_entries(product, entries[:1], tmp_path)  # cached
    assert len(product.opened) == 2


def test_eumetsat_fetch_entries_failure_leaves_nothing(tmp_path):
    with pytest.raises(seagrid.download.DownloadError, match="connection reset"):
        eumetsat.fetch_entries(FakeProduct(fail=True), ["wqsf.nc"], tmp_path)
    assert list(tmp_path.iterdir()) == []

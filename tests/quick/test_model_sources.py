"""Quick tests for the ocean-model sources (GLORYS, ECCO2, Scripps GoG).

The remote back ends are mocked: OPeNDAP opens return small synthetic
datasets laid out like the real ones, and HTTP downloads write small files.
"""

from __future__ import annotations

import pathlib
import re
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import seagrid
from seagrid import geospatial
from seagrid.download import DownloadError
from seagrid.sources.model import ecco2 as ecco2_mod
from seagrid.sources.model import glorys as glorys_mod
from seagrid.sources.model import scrippsgog as gog_mod

FILL = 9.96921e36
DAYS = pd.date_range("2010-01-01", "2010-01-05")

# -- GLORYS ----------------------------------------------------------------------------


def glorys_remote(url: str, **kw) -> xr.Dataset:
    """A remote GLORYS dataset (4 x 6 cells, 3 levels, five days)."""
    key = url[-1]
    name = dict(glorys_mod.Glorys().variables.values())[key]
    depth = "depthw" if key == "W" else "deptht"
    data = np.arange(len(DAYS) * 3 * 4 * 6, dtype="float64").reshape(-1, 3, 4, 6)
    data[:, :, 0, 0] = FILL  # land
    lon, lat = np.meshgrid(np.arange(6.0), np.arange(4.0))
    return xr.Dataset(
        {name: (("time_counter", depth, "y", "x"), data)},
        coords={
            "time_counter": DAYS + pd.Timedelta(hours=12),
            depth: [1.0, 5.0, 10.0],
            "nav_lat": (("y", "x"), lat),
            "nav_lon": (("y", "x"), lon),
        },
    ).chunk({"time_counter": 1})


@pytest.fixture
def glorys(tmp_path):
    src = seagrid.get_source("glorys", datadir=str(tmp_path))
    with (
        patch.object(glorys_mod.Glorys, "check_auth", return_value=True),
        patch(
            "seagrid.sources.model.ocean_model.opendap.open_remote",
            side_effect=glorys_remote,
        ) as remote,
    ):
        src.remote = remote
        yield src


def test_glorys_paths_match_tracmass_layout(glorys, tmp_path):
    assert glorys.local_path("2010-01-02", "wvel") == (
        tmp_path / "2010" / "GLORYS12V1_2010-01-02_gridW.zarr"
    )
    assert glorys.remote_url("2010-01-02", "temp") == (
        "dap2://tds.mercator-ocean.fr/thredds/dodsC/glorys12v1-daily-gridT"
    )
    assert glorys.inventory_db == tmp_path / "glorys_inventory.sqlite"


def test_glorys_open_dataset_velocities_and_tracers(glorys):
    ds = glorys.open_dataset("2010-01-02", tracers=True)
    assert sorted(ds.data_vars) == ["salt", "temp", "uvel", "vvel", "wvel"]
    assert ds.sizes == {"z": 3, "y": 4, "x": 6}
    assert {"lat_u", "lon_u", "lat_w", "lon_t"} <= set(ds.coords)
    assert ds.attrs["timestep"] == pd.Timedelta("1D")
    assert pd.Timestamp(ds.time.item()) == pd.Timestamp("2010-01-02")
    # land: velocities 0, tracers NaN; day 2 is index 1 of the remote record
    assert float(ds.uvel[0, 0, 0]) == 0.0 and np.isnan(float(ds.temp[0, 0, 0]))
    assert float(ds.uvel[0, 0, 1]) == 72 + 1
    assert glorys.remote.call_count == 5
    glorys.open_dataset("2010-01-02", tracers=True)  # cached
    assert glorys.remote.call_count == 5
    assert glorys.downloaded("2010-01-01", "2010-01-03", show=False).tolist() == [
        False,
        True,
        False,
    ]


def test_glorys_single_variable_keeps_its_depth_and_unmasked_fill(glorys):
    ds = glorys.open_dataset("2010-01-02", "wvel", mask=False)
    assert list(ds.data_vars) == ["wvel"] and "depthw" in ds.dims
    assert float(ds.wvel[0, 0, 0]) == pytest.approx(FILL, rel=1e-6)
    assert float(glorys.mask_fill(ds.wvel)[0, 0, 0]) == 0.0


def test_glorys_day_not_on_server(glorys):
    with pytest.raises(FileNotFoundError, match="not on the server"):
        glorys.download("2010-01-09", "uvel")
    assert not glorys.local_path("2010-01-09", "uvel").exists()


def test_glorys_download_range_retries_and_reports_failures(glorys):
    calls = []
    real = glorys_mod.Glorys._open_day

    def flaky(self, ts, var):
        calls.append(ts)
        if ts == pd.Timestamp("2010-01-03") and calls.count(ts) == 1:
            raise DownloadError("dropped")
        if ts == pd.Timestamp("2010-01-04"):
            raise DownloadError("always")
        return real(self, ts, var)

    with (
        patch.object(glorys_mod.Glorys, "_open_day", flaky),
        pytest.warns(UserWarning, match="1 day"),
    ):
        failed = glorys.download_range(
            "2010-01-02", "2010-01-04", data_vars=["uvel"], retries=1, retry_wait=0
        )
    assert failed == [pd.Timestamp("2010-01-04")]
    assert glorys.local_path("2010-01-03", "uvel").is_dir()


def test_glorys_auth_message(tmp_path, monkeypatch):
    monkeypatch.setenv("NETRC", str(tmp_path / "none"))

    class Redirect:
        status_code = 302
        is_redirect = True
        headers = {"Location": "https://tds.mercator-ocean.fr/auth/login"}

    src = seagrid.get_source("glorys", datadir=str(tmp_path))
    with patch("seagrid.sources.model.glorys.requests.get", return_value=Redirect()):
        with pytest.raises(glorys_mod.AuthError, match="does not exist"):
            src.check_auth()
        assert src.check_auth(raise_error=False) is False
    assert isinstance(glorys_mod.AuthError("x"), PermissionError)


def test_glorys_grid_definition_from_mesh_files(tmp_path):
    hgr = xr.Dataset(
        {
            "e1v": (("t", "y", "x"), np.full((1, 2, 3), 1000.0)),
            "e2u": (("t", "y", "x"), np.full((1, 2, 3), 2000.0)),
            "nav_lon": (("y", "x"), [[0.0, 1, 2], [0, 1, 2]]),
            "nav_lat": (("y", "x"), [[0.0, 0, 0], [1, 1, 1]]),
        }
    )
    zgr = xr.Dataset(
        {
            "e3t_0": (("t", "z"), [[10.0, 20.0, 30.0]]),
            "e3t_ps": (("t", "y", "x"), np.full((1, 2, 3), 7.0)),
            "mbathy": (("t", "y", "x"), [[[0, 1, 2], [3, 3, 3]]]),
        },
        coords={"nav_lev": ("z", [5.0, 20.0, 45.0])},
    )
    hgr.to_netcdf(tmp_path / "ext-PSY4V3R1_mesh_hgr.nc")
    zgr.to_netcdf(tmp_path / "ext-PSY4V3R1_mesh_zgr.nc")
    src = seagrid.get_source("glorys", datadir=str(tmp_path))
    gd = src.grid_definition(dask=False)
    assert (tmp_path / "trm_glorys12v1_grid_def.zarr").is_dir()
    assert gd.dzt[:, 0, 1].values.tolist() == [7.0, 0.0, 0.0]
    assert gd.dzt[:, 0, 2].values.tolist() == [10.0, 7.0, 0.0]
    assert float(gd.dxdy[0, 0, 0]) == 2e6
    land = src.landmask()
    assert land.values.tolist() == [[True, False, False], [False, False, False]]
    assert src.landmask(k=3).values[0].tolist() == [True, True, True]
    dist = src.distance_to_land()
    assert dist.dtype == np.float32 and float(dist[0, 0]) == 0.0
    assert float(dist[0, 1]) == pytest.approx(111.2, abs=0.1)
    assert dist.name == "distance_to_land"
    assert (tmp_path / "geo" / "distance_from_land_k1.zarr").is_dir()
    assert (tmp_path / "geo" / "landmask_k3.zarr").is_dir()
    again = seagrid.get_source("glorys", datadir=str(tmp_path)).distance_from_land()
    assert again.name == "distance_from_land"
    np.testing.assert_array_equal(again.values, dist.values)


def test_glorys_module_and_2x_location():
    from seagrid.gcm import glorys as old

    assert old.source is seagrid.glorys.source
    assert seagrid.glorys.velocity_vars == ("uvel", "vvel", "wvel")
    assert callable(old.retrieve) and old.AuthError is glorys_mod.AuthError


# -- ECCO2 -----------------------------------------------------------------------------


def ecco2_remote(url: str, **kw) -> xr.Dataset:
    """ECCO2 on 4 x 8 cells with longitudes 0-360 and land at depth."""
    name = url.rsplit("/", 1)[-1]
    lon = np.arange(22.5, 360, 45.0)
    data = np.ones((len(DAYS), 3, 4, 8))
    data[:, 2, :, :4] = 0.0  # below the sea floor in the west (0-180)
    data[:, :, 0, 0] = 0.0  # land
    return xr.Dataset(
        {name: (("time", "lev", "lat", "lon"), data * lon)},
        coords={
            "time": DAYS,
            "lev": [5.0, 15.0, 30.0],
            "lat": [-67.5, -22.5, 22.5, 67.5],
            "lon": lon,
        },
    )


def test_ecco2_rolls_longitudes_and_builds_grid(tmp_path):
    src = seagrid.get_source(
        "ecco2", datadir=str(tmp_path), grid_reference_date="2010-01-03"
    )
    with patch(
        "seagrid.sources.model.ocean_model.opendap.open_remote",
        side_effect=ecco2_remote,
    ):
        ds = src.open_dataset("2010-01-03")
        gd = src.grid_definition(dask=False)
    assert sorted(ds.data_vars) == ["uvel", "vvel"]
    assert ds.sizes == {"z": 3, "y": 4, "x": 8}
    assert ds.x.values.tolist() == [
        -157.5,
        -112.5,
        -67.5,
        -22.5,
        22.5,
        67.5,
        112.5,
        157.5,
    ]
    assert float(ds.uvel[0, 1, 0]) == 202.5  # the value served at lon 202.5
    assert gd.kmt.values[1].tolist() == [3, 3, 3, 3, 2, 2, 2, 2]
    assert gd.kmt.values[0, 4] == 0  # served at lon 22.5, index 0
    assert gd.dzt.values[:, 1, 0].tolist() == [10.0, 12.5, 15.0]
    assert src.local_path("2010-01-03", "vvel").name == "CUBE92_2010-01-03_vvel.zarr"
    assert src.grid().shape == (4, 8)


def test_ecco2_helpers():
    assert ecco2_mod.cell_edges(np.array([1.0, 2.0])).tolist() == [0.5, 1.5, 2.5]
    dxv, dyu = ecco2_mod.calc_grid_spacing(np.array([0.0, 60.0]), np.array([0.0, 1.0]))
    assert dxv[1, 0] == pytest.approx(dxv[0, 0] / 2)
    assert dyu.flags["C_CONTIGUOUS"]


# -- Scripps GoG -----------------------------------------------------------------------


def gog_file(day: pd.Timestamp) -> xr.Dataset:
    """A GoG velocity file on 3 x 4 T-cells, 2 layers."""
    nz, ny, nx = 2, 3, 4
    return xr.Dataset(
        {
            "UVEL": (("time", "Z", "YC", "XG"), np.ones((1, nz, ny, nx))),
            "VVEL": (("time", "Z", "YG", "XC"), np.ones((1, nz, ny + 1, nx)) * 2),
            "drF": (("Z",), [10.0, 20.0]),
            "dyG": (("YC", "XG"), np.full((ny, nx), 1000.0)),
            "dxG": (("YG", "XC"), np.full((ny + 1, nx), 1500.0)),
            "hFacW": (("Z", "YC", "XG"), np.ones((nz, ny, nx))),
            "hFacS": (("Z", "YG", "XC"), np.ones((nz, ny + 1, nx))),
        },
        coords={
            "time": [day],
            "Z": [-5.0, -20.0],
            "YC": [2.0, 3.0, 4.0],
            "XC": [0.0, 1.0, 2.0, 3.0],
        },
    )


def test_scrippsgog_open_whole_velocity_file(tmp_path):
    src = seagrid.get_source("scrippsgog", datadir=str(tmp_path))
    urls = []

    def fake_fetch(url, dest, **kw):
        urls.append(url)
        day = pd.Timestamp(re.search(r"\d{4}-\d{2}-\d{2}", url)[0])
        dest = pathlib.Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        gog_file(day).to_netcdf(dest)
        return dest

    with patch("seagrid.sources.base.http.fetch", side_effect=fake_fetch):
        ds = src.open_dataset("2024-03-01")
        src.open_dataset("2024-03-01", "vvel")  # same file, cached
    assert urls == [
        "https://sose.ucsd.edu/GoG/DATA/PRELIM/daily/"
        "GG_i001_2024-03-01_1day_UVEL_VVEL_top200m.nc"
    ]
    assert {"uvel", "vvel", "drF", "hFacW", "dyG"} <= set(ds.variables)
    assert ds.uvel.dims == ("z", "YC", "XG")
    assert pd.Timestamp(ds.time.item()) == pd.Timestamp("2024-03-01")
    assert src.local_path("2024-03-01").parent == tmp_path / "daily" / "2024"
    rows = seagrid.inventory.records(src.inventory_db)
    assert sorted(rows["data_var"]) == ["uvel", "vvel"]  # one file, both recorded


def test_scrippsgog_partial_cells_and_meta(tmp_path):
    hfac = gog_mod.calc_hfac(
        np.array([[0.0, 0.5, 12.0, 100.0]]), np.array([10.0, 20.0])
    )
    np.testing.assert_allclose(hfac[:, 0], [[0, 0, 1, 1], [0, 0, 0.2, 1]], rtol=1e-6)
    kmt, dzt = gog_mod.calc_kmt_dzt(hfac, np.array([10.0, 20.0]))
    assert kmt.tolist() == [[0, 0, 2, 2]] and dzt[1, 0, 2] == pytest.approx(4.0)
    meta = tmp_path / "Depth.meta"
    meta.write_text(
        " nDims = [   2 ];\n dimList = [\n  1376,    1, 1376,\n"
        "   385,    1,  385\n ];\n"
    )
    assert gog_mod.read_meta_shape(meta) == (385, 1376)


def test_scrippsgog_check_hfac_detects_mismatch():
    hfac_ext = np.ones((1, 4, 3), dtype="float32")
    ref = xr.Dataset(
        {
            "hFacW": (("z", "YC", "XG"), np.ones((1, 2, 3))),
            "hFacS": (("z", "YG", "XC"), np.ones((1, 3, 3))),
        }
    )
    gog_mod.check_hfac(hfac_ext, ref)
    ref["hFacS"][0, 0, 0] = 0.5
    with pytest.raises(ValueError, match="hfac_min"):
        gog_mod.check_hfac(hfac_ext, ref)


# -- shared ----------------------------------------------------------------------------


def test_distance_to_mask_wraps_in_x():
    # Land in the first column only; the last column is next to it across the seam.
    lons, lats = np.meshgrid(np.arange(0.0, 360.0, 10.0), [0.0, 10.0])
    land = np.zeros(lons.shape, bool)
    land[:, 0] = True
    dist = geospatial.distance_to_mask(lons, lats, land) / 1000
    assert dist[0, -1] == pytest.approx(dist[0, 1])


def test_model_sources_registered():
    names = seagrid.list_sources()
    assert {"glorys", "ecco2", "scrippsgog"} <= set(names)
    assert seagrid.get_source("gog").name == "scrippsgog"


# -- cases ported from tracmass_jax's tests --------------------------------------------


class _Response:
    def __init__(self, status, location=None):
        self.status_code = status
        self.headers = {"Location": location} if location else {}
        self.is_redirect = status in (301, 302, 303, 307, 308)


LOGIN_PAGE = "https://tds.mercator-ocean.fr/auth/?rd=https://tds.mercator-ocean.fr/"


@pytest.fixture
def auth(tmp_path, monkeypatch):
    """A glorys source with a fresh login state; returns (src, set_netrc, serve)."""
    monkeypatch.setattr(glorys_mod.Glorys, "_auth_ok", set())
    calls = []

    def set_netrc(text=None):
        path = tmp_path / "netrc"
        if text is not None:
            path.write_text(text)
            path.chmod(0o600)
        monkeypatch.setenv("NETRC", str(path))
        return path

    def serve(response):
        def get(url, **kwargs):
            calls.append((url, kwargs))
            if isinstance(response, Exception):
                raise response
            return response

        monkeypatch.setattr(glorys_mod.requests, "get", get)
        return calls

    src = seagrid.get_source("glorys", datadir=str(tmp_path))
    return src, set_netrc, serve


def test_glorys_login_ok_and_checked_once(auth):
    src, set_netrc, serve = auth
    set_netrc("machine tds.mercator-ocean.fr login u password p\n")
    calls = serve(_Response(200))
    assert src.check_auth() is True
    src._require_auth()
    src._require_auth()
    assert len(calls) == 1
    url, kwargs = calls[0]
    assert url.startswith("https://tds.mercator-ocean.fr/thredds/dodsC/")
    assert kwargs["allow_redirects"] is False


@pytest.mark.parametrize(
    ("netrc", "response", "match"),
    [
        (None, _Response(302, LOGIN_PAGE), "does not exist"),
        (
            "machine example.com login a password b\n",
            _Response(302, LOGIN_PAGE),
            "no entry for machine tds.mercator-ocean.fr",
        ),
        (
            "machine tds.mercator-ocean.fr login someone password x\n",
            _Response(401),
            "rejected the login for user 'someone'",
        ),
    ],
)
def test_glorys_login_problems_are_explained(auth, netrc, response, match):
    src, set_netrc, serve = auth
    path = set_netrc(netrc)
    serve(response)
    with pytest.raises(glorys_mod.AuthError, match=match) as err:
        src.check_auth()
    msg = str(err.value)
    assert "machine tds.mercator-ocean.fr login <username> password <password>" in msg
    assert str(path) in msg and src.settings["account_email"] in msg


def test_glorys_unreachable_server_is_not_a_login_error(auth):
    import requests

    src, set_netrc, serve = auth
    set_netrc()
    serve(requests.ConnectionError("down"))
    with pytest.raises(DownloadError) as err:
        src.check_auth()
    assert not isinstance(err.value, glorys_mod.AuthError)


def test_glorys_failed_login_stops_before_opening_opendap(auth):
    src, set_netrc, serve = auth
    set_netrc()
    serve(_Response(302, LOGIN_PAGE))
    with (
        patch(
            "seagrid.sources.model.ocean_model.opendap.open_remote",
            side_effect=AssertionError("opened OPeNDAP without a working login"),
        ),
        pytest.raises(glorys_mod.AuthError),
    ):
        src.open_dataset("2020-01-01")
    # ... and download_range does not retry a login error.
    with pytest.raises(glorys_mod.AuthError):
        src.download_range("2020-01-01", "2020-01-02", retry_wait=0)


def test_glorys_download_range_skips_cached_days_and_checks_names(glorys):
    glorys.fetch_day("2010-01-02", ["temp", "salt"])
    calls = []
    real = glorys_mod.Glorys.fetch_day

    def spy(self, dtm, data_vars, **kw):
        calls.append((pd.Timestamp(dtm), tuple(data_vars)))
        return real(self, dtm, data_vars, **kw)

    with patch.object(glorys_mod.Glorys, "fetch_day", spy):
        assert (
            glorys.download_range(
                "2010-01-01", "2010-01-03", data_vars=["temp", "salt"]
            )
            == []
        )
        glorys.download_range("2010-01-04")
    days = [c[0] for c in calls]
    assert days == pd.to_datetime(["2010-01-01", "2010-01-03", "2010-01-04"]).tolist()
    assert calls[-1][1] == ("uvel", "vvel", "wvel")
    with pytest.raises(ValueError, match="no variable 'temperature'"):
        glorys.download_range("2010-01-01", data_vars=["temperature"])


def test_glorys_empty_store_is_downloaded_again(glorys):
    path = glorys.local_path("2010-01-02", "uvel")
    xr.Dataset({"vozocrtx": ("x", np.zeros(3))}).chunk().to_zarr(path, compute=False)
    with pytest.warns(UserWarning, match="glorys"):
        ds = glorys.open_dataset("2010-01-02", "uvel")
    assert glorys.remote.call_count == 1 and float(ds.uvel[0, 0, 1]) == 73

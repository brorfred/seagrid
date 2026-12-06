"""Quick tests: the Copernicus-GlobColour source (copernicusmarine mocked).

The datasets and variable names are those of the Copernicus Marine catalogue
(OCEANCOLOUR_GLO_BGC_L3_MY_009_103 and _L4_MY_009_104, checked 2026-12-04).
"""

from __future__ import annotations

import pathlib
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import seagrid

DLAT = 5.0
BOX = {"latmin": 30, "latmax": 60, "lonmin": -40, "lonmax": 0}
L3 = "cmems_obs-oc_glo_bgc-{}_my_l3-multi-4km_P1D"
L4 = "cmems_obs-oc_glo_bgc-{}_my_l4-multi-4km_P1M"


def source(tmp_path: pathlib.Path, variant: str | None = None, **kw):
    return seagrid.get_source(
        "globcolour",
        variant=variant,
        datadir=str(tmp_path / "gc"),
        grid={"dlat": DLAT},
        **kw,
    )


@pytest.mark.parametrize(
    ("variant", "data_var", "timetype", "dataset_id"),
    [
        (None, "chlor_a", "monthly", L4.format("plankton")),
        (None, "Rrs_443", "daily", L3.format("reflectance")),
        (None, "zsd", "monthly", L4.format("transp")),
        (None, "bbp", "daily", L3.format("optics")),
        (None, "poc", "daily", L3.format("car") + "-m"),
        (None, "doc", "monthly", L4.format("car") + "-m"),
        (None, "pp", "monthly", L4.format("pp")),
        (
            "gapfree",
            "chlor_a",
            "daily",
            "cmems_obs-oc_glo_bgc-plankton_my_l4-gapfree-multi-4km_P1D",
        ),
        (
            "olci",
            "Rrs_709",
            "daily",
            "cmems_obs-oc_glo_bgc-reflectance_my_l3-olci-4km_P1D",
        ),
    ],
)
def test_the_variable_picks_the_dataset(
    tmp_path, variant, data_var, timetype, dataset_id
):
    src = source(tmp_path, variant)
    url = src.remote_url("2017-06-15", data_var, timetype=timetype)
    assert url.startswith(f"copernicusmarine://{dataset_id}?time=")


def test_names(tmp_path):
    src = source(tmp_path)
    assert src.default_timetype == "monthly"
    assert src.filename("2010-06-15", "pp") == "globcolour_pp_201006.zarr"
    assert (
        src.filename("2010-06-15", timetype="daily")
        == "globcolour_chlor_a_20100615.zarr"
    )
    assert seagrid.get_source("globcolour").grid().shape == (4320, 8640)


def test_missing_combinations_say_what_exists(tmp_path):
    src = source(tmp_path)
    with pytest.raises(ValueError, match="no 'daily' pp; time types: monthly"):
        src.remote_url("2010-06-15", "pp", timetype="daily")
    with pytest.raises(ValueError, match="no variable 'Rrs_709'"):
        src.remote_url("2010-06-15", "Rrs_709")
    olci = source(tmp_path, "olci")
    with pytest.raises(ValueError, match=r"\(variant 'olci'\) has no variable 'diato'"):
        olci.remote_url("2017-06-15", "diato")


def fake_file(name: str, kw: dict) -> xr.Dataset:
    """A GlobColour subset: latitude/longitude, one time step, product name."""
    lat = np.arange(-90 + DLAT / 2, 90, DLAT)
    lon = np.arange(-180 + DLAT / 2, 180, DLAT)
    if kw.get("lat_bounds"):
        (s, n), (w, e) = kw["lat_bounds"], kw["lon_bounds"]
        lat, lon = lat[(lat >= s) & (lat <= n)], lon[(lon >= w) & (lon <= e)]
    values = np.add.outer(lat * 1000, lon)[None].astype("float32")
    return xr.Dataset(
        {name: (("time", "latitude", "longitude"), values, {"units": "mg m-2 d-1"})},
        coords={"time": [kw["start"]], "latitude": lat, "longitude": lon},
    )


def test_open_renames_and_subsets_one_variable(tmp_path):
    src = source(tmp_path)
    calls = []

    def fake_subset(dataset_id, dest, **kw):
        calls.append(dict(kw, dataset_id=dataset_id))
        fake_file("PP", kw).to_zarr(dest, mode="w")
        return pathlib.Path(dest)

    with patch("seagrid.download.copernicus.subset", side_effect=fake_subset):
        da = src.open_dataarray("2010-06-15", "pp")
        assert src.downloaded("2010-06-01", "2010-06-30", "pp").size == 1
        src.open_dataarray("2010-06-15", "pp")  # cached: no new request
    assert len(calls) == 1
    assert calls[0]["dataset_id"] == L4.format("pp")
    assert calls[0]["variables"] == ["PP"]
    assert calls[0]["lat_bounds"] is None
    assert da.name == "pp" and da.dims == ("lat", "lon")
    assert da.shape == (36, 72)
    assert da.attrs["units"] == "mg m-2 d-1"


def test_subset_download_fetches_the_box(tmp_path):
    src = source(tmp_path, subset_download=True, **BOX)

    def fake_subset(dataset_id, dest, **kw):
        fake_file("RRS443", kw).to_zarr(dest, mode="w")
        return pathlib.Path(dest)

    with patch("seagrid.download.copernicus.subset", side_effect=fake_subset) as sub:
        ds = src.open_dataset("2010-06-15", "Rrs_443", timetype="daily")
    assert sub.call_args.kwargs["variables"] == ["RRS443"]
    assert sub.call_args.kwargs["lat_bounds"] == (31.25, 58.75)
    path = src.local_path("2010-06-15", "Rrs_443", timetype="daily")
    assert path.name == "globcolour_Rrs_443_20100615_N30-N60_W40-E0.zarr"
    assert list(ds.data_vars) == ["Rrs_443"]
    assert float(ds.lat.min()) == 32.5 and float(ds.lon.max()) == -2.5


def test_check_remote_asks_the_subset_service(tmp_path):
    src = source(tmp_path)
    with patch("seagrid.download.copernicus.covers", return_value=True) as covers:
        assert src.check_remote("2010-06-15", "pp")
        assert covers.call_args.args == (L4.format("pp"), pd.Timestamp("2010-06-01"))
        assert covers.call_args.kwargs["variable"] == "PP"
        src.check_remote("2010-06-15", "kd_490", timetype="daily")
        assert covers.call_args.args[0] == L3.format("transp")
        assert covers.call_args.kwargs["variable"] == "KD490"


def test_daily_means_build_8day(tmp_path):
    src = source(tmp_path)
    assert src.timetypes == ("daily", "8day", "monthly")
    assert src.native_timetypes == ("daily", "monthly")
    assert pd.Timestamp(src.time_range("daily")[0]) == pd.Timestamp("1997-09-04")


# -- near real time --------------------------------------------------------------


@pytest.mark.parametrize(
    ("variant", "data_var", "timetype", "dataset_id"),
    [
        ("nrt", "chlor_a", "daily", "plankton_nrt_l3-multi-4km_P1D"),
        ("nrt", "pp", "monthly", "pp_nrt_l4-multi-4km_P1M"),
        ("nrt", "poc", "daily", "car_nrt_l3-multi-4km_P1D-m"),
        ("gapfree_nrt", "zsd", "daily", "transp_nrt_l4-gapfree-multi-4km_P1D"),
        ("olci_nrt", "Rrs_709", "monthly", "reflectance_nrt_l4-olci-4km_P1M"),
        ("olci_300m", "diato", "daily", "plankton_my_l3-olci-300m_P1D"),
        ("olci_300m", "Rrs_443", "monthly", "reflectance_my_l4-olci-300m_P1M"),
        # These two have no subset service: read from the original files.
        ("olci_300m", "Rrs_443", "daily", "reflectance_my_l3-olci-300m_P1D"),
        ("olci_300m", "chlor_a", "monthly", "plankton_my_l4-olci-300m_P1M"),
        (None, "chlor_a", "daily", "plankton_my_l3-multi-4km_P1D"),
        ("olci_300m_nrt", "Rrs_443", "daily", "reflectance_nrt_l3-olci-300m_P1D"),
        ("olci_300m_nrt", "chlor_a", "monthly", "plankton_nrt_l4-olci-300m_P1M"),
    ],
)
def test_nrt_and_300m_datasets(variant, data_var, timetype, dataset_id):
    src = seagrid.get_source("globcolour", variant=variant)
    dtm = src.time_range(timetype)[1]
    url = src.remote_url(dtm, data_var, timetype=timetype)
    assert url.startswith(f"copernicusmarine://cmems_obs-oc_glo_bgc-{dataset_id}?")


def test_nrt_is_a_rolling_window():
    src = seagrid.get_source("globcolour", variant="nrt")
    start, end = src.time_range("daily")
    today = pd.Timestamp.now().normalize()
    assert start == today - pd.Timedelta("20D")
    assert end == today - pd.Timedelta("2D")


def olci_300m(tmp_path, **kw):
    return seagrid.get_source(
        "globcolour", variant="olci_300m", datadir=str(tmp_path / "o300"), **kw
    )


def test_300m_needs_a_box(tmp_path):
    src = olci_300m(tmp_path)
    assert src.grid().shape == (32400, 64800)
    with (
        patch("seagrid.download.copernicus.subset") as sub,
        pytest.raises(ValueError, match="too large to download whole"),
    ):
        src.download("2020-06-01", timetype="daily")
    sub.assert_not_called()


def test_300m_always_downloads_the_box(tmp_path):
    box = {"latmin": 40, "latmax": 41, "lonmin": -30, "lonmax": -29}
    src = olci_300m(tmp_path, **box)  # no subset_download setting
    assert not src.settings.get("subset_download")
    assert src.check_box_size() == 180 * 180

    def fake_subset(dataset_id, dest, **kw):
        assert kw["lat_bounds"][0] == pytest.approx(40 + 1 / 360 - 1 / 720)
        assert kw["variables"] == ["CHL"]
        return pathlib.Path(dest)

    with patch("seagrid.download.copernicus.subset", side_effect=fake_subset) as sub:
        src.download("2020-06-01", timetype="daily")
    assert sub.call_count == 1
    assert "_N40-N41_W30-W29" in src.local_path("2020-06-01", timetype="daily").name


def test_300m_box_size_limits(tmp_path):
    big = olci_300m(tmp_path, latmin=-50, latmax=30, lonmin=-80, lonmax=20)
    with pytest.raises(ValueError, match="more than max_box_cells"):
        big.check_box_size()
    with (
        patch("seagrid.download.copernicus.subset") as sub,
        pytest.raises(ValueError, match="max_box_cells"),
    ):
        big.download("2020-06-01", timetype="daily")
    sub.assert_not_called()
    medium = olci_300m(tmp_path, latmin=0, latmax=30, lonmin=-40, lonmax=0)
    with pytest.warns(UserWarning, match="warn_box_cells"):
        assert medium.check_box_size() == 5400 * 7200
    raised = olci_300m(
        tmp_path, latmin=-50, latmax=30, lonmin=-80, lonmax=20, max_box_cells=10**9
    )
    msg = "50°S to 30°N, 80°W to 20°E .* about 1,037 MB per variable"
    with pytest.warns(UserWarning, match=msg):
        raised.check_box_size()


def test_box_limits_are_off_elsewhere(tmp_path):
    src = source(tmp_path)
    assert src.check_box_size() == -1


# -- datasets without a subset service ---------------------------------------------


@pytest.fixture
def no_subset_memory():
    from seagrid.sources import families

    families._NO_SUBSET_SERVICE.clear()
    yield families._NO_SUBSET_SERVICE
    families._NO_SUBSET_SERVICE.clear()


def test_no_subset_service_reads_the_original_file(tmp_path, no_subset_memory):
    src = source(tmp_path, subset_download=True, **BOX)
    reads = []

    def fake_read_box(dataset_id, dest, **kw):
        reads.append(dict(kw, dataset_id=dataset_id))
        fake_file("CHL", {"start": pd.Timestamp("2010-06-15"), **kw}).to_zarr(dest)
        return pathlib.Path(dest)

    no_service = seagrid.download.copernicus.NoSubsetService("none")
    with (
        patch("seagrid.download.copernicus.subset", side_effect=no_service) as sub,
        patch("seagrid.download.copernicus.read_box", side_effect=fake_read_box),
    ):
        ds = src.open_dataset("2010-06-15", "chlor_a", timetype="daily")
        src.open_dataset("2010-06-16", "chlor_a", timetype="daily")
    assert sub.call_count == 1  # remembered for the session
    assert reads[0]["dataset_id"] == L3.format("plankton")
    assert reads[0]["filter"] == "*20100615_*"
    assert reads[0]["variables"] == ["CHL"]
    assert reads[0]["lat_bounds"] == (31.25, 58.75)
    assert reads[1]["filter"] == "*20100616_*"
    assert list(ds.data_vars) == ["chlor_a"]
    assert L3.format("plankton") in no_subset_memory


def test_check_remote_lists_files_without_subset_service(tmp_path, no_subset_memory):
    src = source(tmp_path)
    no_service = seagrid.download.copernicus.NoSubsetService("none")
    with (
        patch("seagrid.download.copernicus.covers", side_effect=no_service),
        patch("seagrid.download.copernicus.exists", return_value=True) as exists,
    ):
        assert src.check_remote("2010-06-15", "pp")
    assert exists.call_args.kwargs["filter"] == "*20100601-*"

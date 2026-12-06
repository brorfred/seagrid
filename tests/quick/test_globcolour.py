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
        (None, "chlor_a", "daily", L3.format("plankton")),
        (None, "diato", "daily", L3.format("plankton")),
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


def test_check_remote_matches_the_original_files(tmp_path):
    src = source(tmp_path)
    with patch("seagrid.download.copernicus.exists", return_value=True) as exists:
        assert src.check_remote("2010-06-15", "pp")
        assert exists.call_args.args == (L4.format("pp"),)
        assert exists.call_args.kwargs["filter"] == "*20100601-*"
        src.check_remote("2010-06-15", "kd_490", timetype="daily")
        assert exists.call_args.args == (L3.format("transp"),)
        assert exists.call_args.kwargs["filter"] == "*20100615_*"


def test_daily_means_build_8day(tmp_path):
    src = source(tmp_path)
    assert src.timetypes == ("daily", "8day", "monthly")
    assert src.native_timetypes == ("daily", "monthly")
    assert pd.Timestamp(src.time_range("daily")[0]) == pd.Timestamp("1997-09-04")

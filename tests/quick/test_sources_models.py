"""Model sources (SMOC, CMEMS BGC, GLORYS carbon) with Copernicus mocked."""

from __future__ import annotations

import pathlib
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import seagrid
from seagrid import config


def write(ds: xr.Dataset, dest: pathlib.Path) -> pathlib.Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(dest)
    return dest


def coarse(name: str, tmp_path, **kw):
    """A model source on a 45° grid with its cache in *tmp_path*."""
    return seagrid.get_source(
        name, datadir=str(tmp_path / name), grid={"dlat": 45.0}, **kw
    )


def latlon() -> dict[str, np.ndarray]:
    return {
        "latitude": np.arange(-67.5, 90, 45.0),
        "longitude": np.arange(-157.5, 180, 45.0),
    }


def smoc_file(day: str) -> xr.Dataset:
    time = pd.date_range(day, periods=24, freq="h")
    u = np.arange(24, dtype=float)[:, None, None] * np.ones((24, 4, 8))
    return xr.Dataset(
        {
            "utotal": (("time", "latitude", "longitude"), u),
            "vtotal": (("time", "latitude", "longitude"), -u),
        },
        coords={"time": time, **latlon()},
    )


def bgc_file(dtm: pd.Timestamp) -> xr.Dataset:
    return xr.Dataset(
        {"no3": (("time", "depth", "latitude", "longitude"), np.ones((1, 2, 4, 8)))},
        coords={"time": [dtm], "depth": [0.5, 10.0], **latlon()},
    )


def fake_get_files(make, seen):
    def get_files(dataset_id, dest_dir, **kw):
        seen.append((dataset_id, kw["filter"]))
        name = kw["filter"].strip("*")
        return [write(make(name), pathlib.Path(dest_dir) / f"{name}.nc")]

    return get_files


# -- SMOC ------------------------------------------------------------------------------


def test_smoc_hour_and_daily_mean(tmp_path):
    src = coarse("smoc", tmp_path, filestamp="SMOC_{dtm}.nc", file_filter="SMOC_%Y%m%d")
    seen: list = []
    with patch(
        "seagrid.download.copernicus.get_files",
        side_effect=fake_get_files(lambda name: smoc_file("2023-01-01"), seen),
    ):
        hour = src.open_dataset("2023-01-01 06:00")
        day = src.open_dataset("2023-01-01", timetype="daily")
    assert len(seen) == 1, "hourly and daily share one file"
    assert seen[0][1] == "*SMOC_20230101*"
    assert {"uvel", "vvel"} <= set(hour.data_vars)
    assert "utotal" not in hour and "lat" in hour.coords
    np.testing.assert_allclose(hour.uvel, 6.0)
    np.testing.assert_allclose(day.uvel, 11.5)
    assert pd.Timestamp(day.time.values) == pd.Timestamp("2023-01-01")
    assert "utotal to uvel" in hour.attrs["seagrid_history"]


def test_smoc_module_c_grid(tmp_path, monkeypatch):
    from seagrid import smoc

    a_grid = xr.Dataset(
        {
            "uvel": (("lat", "lon"), np.arange(8.0)[None, :].repeat(4, 0)),
            "vvel": (("lat", "lon"), np.zeros((4, 8))),
        },
        coords={"lat": np.arange(4.0), "lon": np.arange(8.0)},
    )
    monkeypatch.setattr(
        type(smoc.source()), "open_dataset", lambda self, *a, **k: a_grid
    )
    c_grid = smoc.open_dataset("2023-01-01", c_grid=True)
    np.testing.assert_allclose(c_grid.uvel[0, :2], [0.5, 1.5])
    assert smoc.open_dataset("2023-01-01") is a_grid


def test_smoc_grid_is_exact_twelfth_degree():
    grid = seagrid.get_source("smoc").grid()
    assert grid.shape == (2041, 4320)
    np.testing.assert_allclose(grid.lat[[0, -1]], [-80.0, 90.0], atol=1e-9)
    np.testing.assert_allclose(grid.lon[[0, -1]], [-180.0, 180 - 1 / 12], atol=1e-9)


# -- CMEMS BGC -------------------------------------------------------------------------


def test_cmems_globgc_dataset_per_timetype(tmp_path):
    # The fake server writes <filter>.nc, so point filestamp at that name.
    src = coarse("cmems_globgc", tmp_path, filestamp="global_mean_{dtm}..nc")
    seen: list = []
    with patch(
        "seagrid.download.copernicus.get_files",
        side_effect=fake_get_files(
            lambda name: bgc_file(pd.Timestamp("2010-06-01")), seen
        ),
    ):
        ds = src.open_dataset("2010-06-01")
        src.open_dataset("2010-06-15", timetype="monthly")
    assert seen[0] == ("cmems_mod_glo_bgc_my_0.25deg_P1D-m", "*global_mean_20100601.*")
    assert seen[1] == ("cmems_mod_glo_bgc_my_0.25deg_P1M-m", "*global_mean_201006.*")
    assert "time" not in ds.dims and {"lat", "lon", "depth"} <= set(ds.coords)
    assert src.filename("2010-06-15", timetype="monthly") == "global_mean_201006..nc"


def test_cmems_globgc_reads_legacy_credentials(monkeypatch):
    real = config.source_settings

    class Section(dict):
        def as_dict(self):
            return dict(self)

    def fake(name):
        if name == "cmems-globgc":
            return Section(username="old-user", password="old-pass")
        return real(name)

    monkeypatch.setattr(config, "source_settings", fake)
    src = seagrid.get_source("cmems_globgc")
    if "username" in real("cmems_globgc").as_dict():
        pytest.skip("the user's settings define [cmems_globgc] credentials")
    assert src.settings["username"] == "old-user"
    assert seagrid.get_source("cmems-globgc").name == "cmems_globgc"


# -- GLORYS carbon ---------------------------------------------------------------------


def test_glorys_carb_files_and_subset(tmp_path):
    src = coarse("glorys_carb", tmp_path, filestamp="global_mean_car_{dtm}..nc")
    seen: list = []
    with patch(
        "seagrid.download.copernicus.get_files",
        side_effect=fake_get_files(
            lambda name: bgc_file(pd.Timestamp("2024-01-01")), seen
        ),
    ):
        ds = src.open_dataset("2024-01-01")
    assert seen == [
        ("cmems_mod_glo_bgc-car_anfc_0.25deg_P1D-m", "*global_mean_car_20240101.*")
    ]
    assert "lat" in ds.coords

    sub = coarse(
        "glorys_carb",
        tmp_path,
        method="subset",
        filestamp="carb_{dtm}.zarr",
        depth_bounds=[0.4, 100.0],
    )
    with patch("seagrid.download.copernicus.subset") as subset:
        subset.side_effect = lambda dataset_id, dest, **kw: pathlib.Path(dest)
        sub.download("2024-01-02")
    kw = subset.call_args.kwargs
    assert subset.call_args.args[0] == "cmems_mod_glo_bgc-car_anfc_0.25deg_P1D-m"
    assert subset.call_args.args[1].name == "carb_20240102.zarr"
    assert kw["variables"] == ["dissic", "ph", "talk"]
    assert kw["depth_bounds"] == (0.4, 100.0)
    assert pd.Timestamp(kw["start"]) == pd.Timestamp("2024-01-02")

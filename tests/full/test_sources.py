"""Full-level tests: every data source can be reached for its whole time range.

The cases are generated from the source registry, so a new source is tested
automatically.  For every source, variant and native time type:

- :meth:`~seagrid.sources.DataSource.check_remote` must find the first and
  the last configured date on the server (nothing is downloaded);
- the last date is downloaded into a temporary directory and opened, and its
  coordinates must match :meth:`~seagrid.sources.DataSource.grid`.

A failure means the server is down, the product moved, credentials are
missing, or the time range or grid in ``settings_template.toml`` is wrong.

Local sources (:class:`~seagrid.sources.families.LocalSource`) are skipped
where their data directory does not exist.  Downloads larger than about
100 MB per file (:data:`LARGE_DOWNLOADS`) run only with
``SEAGRID_TEST_LARGE=1``; their remote checks always run.
"""

from __future__ import annotations

import os
import pathlib

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import seagrid
from seagrid import grids
from seagrid.sources.families import LocalSource

#: Sources whose server is known not to serve the data, with the reason, by
#: name, or "name-variant" for one variant.  The tests are expected
#: failures, and fail if the source starts working, so the list cannot go
#: stale.
KNOWN_UNAVAILABLE: dict[str, str] = {
    "longhurst": "no server offers the 2007 grid (rsg.pml.ac.uk 404 since 2026-11)",
    "ecco2": "apdrc.soest.hawaii.edu/dods returns 404 (since 2026-11-21)",
}

#: Downloads of about 100 MB or more per file; run with SEAGRID_TEST_LARGE=1.
LARGE_DOWNLOADS: dict[str, str] = {
    "acspo": "~460 MB per day",
    "smoc": "~1 GB per day",
    "cmems_globgc": "~400 MB per day",
    "glorys_carb": "~150 MB per day",
    "tiho_psd": "~900 MB per month",
    "gebco": "~7.5 GB",
    "glorys": "~2.6 GB per variable and day",
    "ecco2": "~200 MB per variable and day",
}


#: Box downloaded by sources whose server can send a region (see _source).
TEST_BOX = {"latmin": 40, "latmax": 41, "lonmin": -30, "lonmax": -29}


def _source(name, variant, timetype, **kw):
    """Return the source, with :data:`TEST_BOX` if its server can send a region.

    Products too large to download whole (``require_bbox``) need a box, and
    for the others it keeps the download small.
    """
    src = seagrid.get_source(name, variant, **kw)
    if src.supports_bbox and src._can_subset_download(timetype):
        src = seagrid.get_source(name, variant, subset_download=True, **TEST_BOX, **kw)
    return src


def _data_var(src, timetype: str) -> str | None:
    """Return a variable that exists in *timetype* files of *src*.

    Sources with variables in several datasets (``variables``, e.g.
    GlobColour) may lack the default variable in some time types.
    """
    from seagrid.sources.families import CopernicusSource

    if not (isinstance(src, CopernicusSource) and src.settings.get("variables")):
        return None
    for var in src.data_vars:
        try:
            src._dataset(timetype, var)
        except ValueError:
            continue
        return var
    return None


def _has_files(path: pathlib.Path) -> bool:
    """Return True if *path* holds at least one file (stops at the first)."""
    return path.is_dir() and any(p.is_file() for p in path.rglob("*"))


def _prepare(src, download: bool = False) -> None:
    """Skip or xfail a case that cannot run here."""
    if isinstance(src, LocalSource) and not _has_files(src.datadir()):
        pytest.skip(f"local data not present: {src.datadir()}")
    if (
        download
        and src.name in LARGE_DOWNLOADS
        and not os.environ.get("SEAGRID_TEST_LARGE")
    ):
        pytest.skip(
            f"large download ({LARGE_DOWNLOADS[src.name]}); SEAGRID_TEST_LARGE=1"
        )
    key = f"{src.name}-{src.variant}" if src.variant else src.name
    if key in KNOWN_UNAVAILABLE:
        pytest.xfail(KNOWN_UNAVAILABLE[key])


# Servers publish recent data with a delay; do not test dates newer than this.
LATENCY = {
    "hourly": pd.Timedelta(days=3),
    "daily": pd.Timedelta(days=7),
    "8day": pd.Timedelta(days=20),
    "monthly": pd.Timedelta(days=45),
}


def _cases(all_resolutions: bool) -> list:
    """One case per source, variant, native time type and resolution.

    With *all_resolutions* False only the default resolution is used (for
    the tests that download data).
    """
    cases = []
    for name in seagrid.list_sources():
        base = seagrid.get_source(name)
        for variant in (None, *base.variants):
            src = seagrid.get_source(name, variant)
            default = src.default_resolution or (
                src.resolutions[0] if src.resolutions else None
            )
            resolutions = (
                (src.resolutions or (None,)) if all_resolutions else (default,)
            )
            for tt in src.native_timetypes:
                for res in resolutions:
                    label = "-".join(p for p in (name, variant, tt, res) if p)
                    cases.append(pytest.param(name, variant, tt, res, id=label))
    return cases


CHECK_CASES = _cases(all_resolutions=True)
#: Time steps searched back from the end of a rolling archive (see latency).
ROLLING_STEPS = 4
DOWNLOAD_CASES = _cases(all_resolutions=False)


def _edges(src, timetype: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    first, last = src.time_range(timetype)
    newest = pd.Timestamp.now().normalize() - LATENCY.get(
        timetype, pd.Timedelta(days=7)
    )
    steps = src.dtm_vec(timetype, first, min(last, newest))
    return steps[0], steps[-1]


def _newest_available(
    src, timetype: str, resolution: str | None, data_var: str | None = None
) -> pd.Timestamp:
    """Return the last time step, or for rolling archives the newest one found.

    Rolling archives (those with a ``latency``) have gaps near their end
    (missing days or 8-day files), so the newest file within
    :data:`ROLLING_STEPS` time steps of the end is accepted.
    """
    if timetype == "static":
        return seagrid.sources.base.STATIC_DTM
    first, last = _edges(src, timetype)
    if not src.settings.get("latency"):
        return last
    for candidate in src.dtm_vec(timetype, first, last)[-ROLLING_STEPS:][::-1]:
        if src.check_remote(
            candidate, data_var, timetype=timetype, resolution=resolution
        ):
            return candidate
    return last


@pytest.fixture(autouse=True)
def _in_tmp_cwd(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    """Run in a temporary directory, so stray relative writes don't land in the repo."""
    monkeypatch.chdir(tmp_path)


@pytest.mark.parametrize("edge", ["first", "last"])
@pytest.mark.parametrize(("name", "variant", "timetype", "resolution"), CHECK_CASES)
def test_time_range_on_server(name, variant, timetype, resolution, edge):
    src = seagrid.get_source(name, variant)
    _prepare(src)
    if timetype == "static":
        if edge == "last":
            pytest.skip("static products have one file")
        assert src.check_remote(None, timetype="static", resolution=resolution), (
            f"{src.remote_url(None, timetype='static')} not found"
        )
        return
    var = _data_var(src, timetype)
    dtm = _edges(src, timetype)[0 if edge == "first" else 1]
    if edge == "last":
        dtm = _newest_available(src, timetype, resolution, var)
    assert src.check_remote(dtm, var, timetype=timetype, resolution=resolution), (
        f"{src.remote_url(dtm, timetype=timetype, resolution=resolution)} not found: "
        f"check dtm_min/dtm_max of [{name}] in settings_template.toml"
    )


@pytest.mark.parametrize(("name", "variant", "timetype", "resolution"), DOWNLOAD_CASES)
def test_download_open_and_grid(name, variant, timetype, resolution, tmp_path):
    src = seagrid.get_source(name, variant)
    _prepare(src, download=True)
    if not isinstance(src, LocalSource):
        src = _source(name, variant, timetype, datadir=str(tmp_path / name))
    var = _data_var(src, timetype)
    dtm = _newest_available(src, timetype, resolution, var)
    ds = src.open_dataset(dtm, var, timetype=timetype, resolution=resolution)
    assert isinstance(ds, xr.Dataset) and len(ds.data_vars) > 0
    path = src.local_path(dtm, var, timetype=timetype, resolution=resolution)
    assert path.exists()
    grid = src.grid(resolution)
    if hasattr(src, "grid_definition"):
        # Model sources: the grid comes from the cell metrics, on T-cells.
        assert grid.shape == src.grid_definition()["kmt"].shape
        return
    data_grid = grids.from_dataset(ds)
    assert data_grid.shape == grid.shape, "grid setting does not match the files"
    np.testing.assert_allclose(data_grid.lat, grid.lat, atol=1e-3)
    np.testing.assert_allclose(data_grid.lon, grid.lon, atol=1e-3)
    assert data_grid.lat_ascending

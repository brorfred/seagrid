"""Quick tests: refreshing provisional (near-real-time) files and the DUACS source."""

from __future__ import annotations

import os
import pathlib
import time
from unittest.mock import patch

import pandas as pd
import pytest

import seagrid


def nrt(tmp_path, **kw):
    return seagrid.get_source(
        "duacs", variant="nrt", datadir=str(tmp_path / "duacs"), **kw
    )


def fake_subset(dataset_id, dest, **kw):
    pathlib.Path(dest).mkdir(parents=True)
    (pathlib.Path(dest) / "zarr.json").write_text("{}")
    return pathlib.Path(dest)


def age(path: pathlib.Path, hours: float) -> None:
    then = time.time() - hours * 3600
    os.utime(path, (then, then))


@pytest.fixture
def complete():
    with patch("seagrid.download.cache.is_complete", return_value=True):
        yield


def test_recent_files_are_downloaded_again_when_old(tmp_path, complete):
    src = nrt(tmp_path)
    day = pd.Timestamp.now().normalize() - pd.Timedelta("2D")
    with patch("seagrid.download.copernicus.subset", side_effect=fake_subset) as sub:
        path = src.download(day)
        assert sub.call_count == 1
        src.download(day)  # fresh: cached
        assert sub.call_count == 1
        age(path, 13)  # older than refresh = 12h
        fake = sub.side_effect

        def again(dataset_id, dest, **kw):
            import shutil

            shutil.rmtree(dest)
            return fake(dataset_id, dest, **kw)

        sub.side_effect = again
        src.download(day)
        assert sub.call_count == 2
        assert time.time() - path.stat().st_mtime < 60


def test_old_dates_are_final(tmp_path, complete):
    src = nrt(tmp_path)
    day = pd.Timestamp.now().normalize() - pd.Timedelta("30D")
    with patch("seagrid.download.copernicus.subset", side_effect=fake_subset) as sub:
        path = src.download(day)
        age(path, 24 * 20)
        src.download(day)
    assert sub.call_count == 1


def test_no_refresh_without_the_setting(tmp_path, complete):
    src = seagrid.get_source("duacs", datadir=str(tmp_path / "my"), dtm_max="today")
    day = pd.Timestamp.now().normalize() - pd.Timedelta("2D")
    with patch("seagrid.download.copernicus.subset", side_effect=fake_subset) as sub:
        path = src.download(day)
        age(path, 24 * 5)
        src.download(day)
    assert sub.call_count == 1


def test_duacs():
    src = seagrid.get_source("duacs")
    assert src.grid().shape == (1440, 2880)
    assert src.data_vars[:4] == ("adt", "sla", "ugos", "vgos")
    with patch("seagrid.download.copernicus.covers", return_value=True) as covers:
        src.check_remote("2010-06-01")
    assert covers.call_args.args[0] == (
        "cmems_obs-sl_glo_phy-ssh_my_allsat-l4-duacs-0.125deg_P1D"
    )
    assert covers.call_args.kwargs["variable"] == "adt"
    nrt_src = seagrid.get_source("duacs", variant="nrt")
    assert nrt_src.time_range()[1] == pd.Timestamp.now().normalize()

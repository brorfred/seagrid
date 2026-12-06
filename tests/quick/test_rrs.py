"""Quick tests: remote-sensing reflectances (Rrs) of the ocean-colour sources.

The band lists are those of the archives (NASA CMR, the OC-CCI THREDDS
server and the Copernicus Marine catalogue, checked 2026-12-04); a change
here should follow a check there.
"""

from __future__ import annotations

import pathlib
from unittest.mock import patch

import numpy as np
import pytest
import xarray as xr

import seagrid

BANDS = {
    ("modis_a", None): [412, 443, 469, 488, 531, 547, 555, 645, 667, 678],
    ("viirs", None): [410, 443, 486, 551, 671],
    ("viirs", "noaa20"): [411, 445, 489, 556, 667],
    ("seawifs", None): [412, 443, 490, 510, 555, 670],
    ("olci", None): [400, 412, 443, 490, 510, 560, 620, 665, 674, 681, 709],
    ("olci", "s3b"): [400, 412, 443, 490, 510, 560, 620, 665, 674, 681, 709],
    ("oc_cci", None): [412, 443, 490, 510, 560, 665],
    ("oc_cci_local", None): [412, 443, 490, 510, 560, 665],
    ("globcolour", None): [412, 443, 490, 555, 670],
    ("globcolour", "olci"): [400, 412, 443, 490, 510, 560, 620, 665, 674, 681, 709],
}
#: Sources named by the NASA L3 file rules.
NASA = [k for k in BANDS if k[0] in {"modis_a", "viirs", "seawifs", "olci"}]


@pytest.mark.parametrize(("name", "variant"), list(BANDS))
def test_every_rrs_band_is_a_data_var(name, variant):
    src = seagrid.get_source(name, variant=variant)
    rrs = [v for v in src.data_vars if v.startswith("Rrs_")]
    assert rrs == [f"Rrs_{b}" for b in BANDS[(name, variant)]]
    assert "chlor_a" in src.data_vars


@pytest.mark.parametrize(("name", "variant"), NASA)
def test_rrs_file_names(name, variant):
    src = seagrid.get_source(name, variant=variant)
    band = f"Rrs_{BANDS[(name, variant)][0]}"
    filename = src.filename("2005-06-01", band, timetype="monthly")
    assert f".L3m.MO.RRS.{band}." in filename


def obpg_file(var: str) -> xr.Dataset:
    return xr.Dataset(
        {var: (("lat", "lon"), np.ones((4, 8)), {"units": "m^-1"})},
        coords={
            "lat": np.array([67.5, 22.5, -22.5, -67.5]),
            "lon": np.arange(-157.5, 180, 45.0),
        },
    )


@pytest.mark.parametrize(
    ("data_var", "in_file"), [("kd_490", "Kd_490"), ("Rrs_443", "Rrs_443")]
)
def test_obpg_variable_named_as_in_seagrid(tmp_path, data_var, in_file):
    src = seagrid.get_source("modis_a", datadir=str(tmp_path), grid={"dlat": 45.0})

    def fake_fetch(url, dest, **kw):
        assert url.endswith(f".{in_file}.4km.nc")
        dest = pathlib.Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        obpg_file(in_file).to_netcdf(dest)
        return dest

    with patch("seagrid.download.earthdata.fetch", side_effect=fake_fetch) as fetch:
        ds = src.open_dataset("2023-06-01", data_var, timetype="monthly")
        src.open_dataset("2023-06-01", data_var, timetype="monthly")
    assert fetch.call_count == 1  # the cached file is recognised as complete
    assert list(ds.data_vars) == [data_var]
    assert src.downloaded(
        "2023-06-01", "2023-06-01", [data_var], timetype="monthly", show=False
    ).all()

"""GHRSST Level-4 SST analyses from NASA PO.DAAC: AVHRR OI and MUR25."""

from __future__ import annotations

import pandas as pd
import xarray as xr

from seagrid.sources.base import kelvin_to_celsius, rename_vars, snap_to_grid
from seagrid.sources.families import EarthdataSource

__all__ = ["AVHRR", "GHRSSTL4", "MUR25"]


class GHRSSTL4(EarthdataSource, register=False):
    """A GHRSST L4 analysis: one global file per day, ``analysed_sst``.

    Returns ``sst`` in °C (from ``analysed_sst``), on ``lat``/``lon`` with
    latitude ascending and the exact grid coordinates.
    """

    family = "sst"
    default_data_var = "sst"
    land_from = "flags"

    def _postprocess(
        self,
        ds: xr.Dataset,
        *,
        dtm: pd.Timestamp,
        data_var: str | None,
        timetype: str,
        resolution: str | None,
    ) -> xr.Dataset:
        ds = rename_vars(ds, {"analysed_sst": "sst"})
        if "time" in ds.dims and ds.sizes["time"] == 1:
            ds = ds.isel(time=0)
        ds = super()._postprocess(
            ds, dtm=dtm, data_var=data_var, timetype=timetype, resolution=resolution
        )
        ds = kelvin_to_celsius(ds, "sst")
        return snap_to_grid(ds, self.grid(resolution, full=True))


class AVHRR(GHRSSTL4):
    """NOAA daily Optimum Interpolation SST (AVHRR only), 1/4°.

    Version 2.1 (from 2016, the default) or ``variant="v2.0"`` (1981-09-01
    to 2020-04-04).  Settings section ``[avhrr]``.  Earthdata login.

    Examples
    --------
    >>> import seagrid
    >>> seagrid.get_source("avhrr").filename("2020-01-01")
    '20200101120000-NCEI-L4_GHRSST-SSTblend-AVHRR_OI-GLOB-v02.0-fv02.1.nc'
    >>> url = seagrid.get_source("avhrr", variant="v2.0").remote_url("1990-02-01")
    >>> url.split("v2.0/")[1]
    '1990/032/19900201120000-NCEI-L4_GHRSST-SSTblend-AVHRR_OI-GLOB-v02.0-fv02.0.nc'
    """

    name = "avhrr"
    aliases = ("avhrr_oi", "oisst")
    title = "NOAA daily OI SST, AVHRR only, 1/4° (GHRSST L4, PO.DAAC)"


class MUR25(GHRSSTL4):
    """JPL Multi-scale Ultra-high Resolution SST, 1/4° version.

    Settings section ``[mur25]`` (2.x module ``seagrid.ghrsst``).  Earthdata
    login.

    Examples
    --------
    >>> import seagrid
    >>> seagrid.get_source("mur25").filename("2010-01-01")
    '20100101090000-JPL-L4_GHRSST-SSTfnd-MUR25-GLOB-v02.0-fv04.2.nc'
    """

    name = "mur25"
    aliases = ("ghrsst", "mur")
    title = "JPL MUR SST, 1/4° (GHRSST L4, PO.DAAC)"

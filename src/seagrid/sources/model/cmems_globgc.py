"""Copernicus global ocean biogeochemistry reanalysis (PISCES, 1/4°)."""

from __future__ import annotations

import pandas as pd
import xarray as xr

from seagrid.sources.base import rename_vars, snap_to_grid
from seagrid.sources.families import CopernicusSource

__all__ = ["CMEMSGlobGC"]


class CMEMSGlobGC(CopernicusSource):
    """Global ocean biogeochemistry multi-year reanalysis, daily and monthly.

    Nutrients, chlorophyll, phytoplankton, oxygen, primary production and
    carbonate system on a 1/4° grid with 75 depth levels.  The daily and
    monthly means are separate Copernicus datasets, selected by *timetype*.

    Settings section ``[cmems_globgc]`` (2.x: ``[cmems-globgc]``).
    Copernicus Marine login.  DOI 10.48670/moi-00019.

    Examples
    --------
    >>> import seagrid
    >>> bgc = seagrid.get_source("cmems_globgc")
    >>> bgc.filename("2010-06-15", timetype="monthly")
    'mercatorfreebiorys2v4_global_mean_201006.nc'
    """

    name = "cmems_globgc"
    land_from = "nan"
    aliases = ("cmems-globgc",)
    title = "Copernicus global ocean biogeochemistry reanalysis (1/4°)"
    family = "model"
    legacy_sections = ("cmems-globgc", "cmems-globgc-monthly")

    def _postprocess(
        self,
        ds: xr.Dataset,
        *,
        dtm: pd.Timestamp,
        data_var: str | None,
        timetype: str,
        resolution: str | None,
    ) -> xr.Dataset:
        ds = rename_vars(ds)
        if "time" in ds.dims and ds.sizes["time"] == 1:
            ds = ds.isel(time=0)
        ds = super()._postprocess(
            ds, dtm=dtm, data_var=data_var, timetype=timetype, resolution=resolution
        )
        return snap_to_grid(ds, self.grid(resolution, full=True))

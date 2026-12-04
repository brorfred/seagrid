"""MIMOC monthly mixed-layer climatology."""

from __future__ import annotations

import pandas as pd
import xarray as xr

from seagrid.sources.base import add_history, lon_to_180, snap_to_grid
from seagrid.sources.families import HTTPSource

__all__ = ["MIMOC"]


class MIMOC(HTTPSource):
    """Monthly Isopycnal and Mixed-layer Ocean Climatology, mixed layer.

    Mixed-layer depth, potential temperature and salinity on a 0.5° grid,
    one file per calendar month (``timetype="climatology"``; only the month
    of *dtm* matters).  Returned as ``mld``, ``theta`` and ``salt`` on
    ``lat``/``lon`` with longitude in -180–180.

    Settings section ``[mimoc]``.  Schmidtko et al. (2013),
    doi:10.1002/jgrc.20122.

    Examples
    --------
    >>> import seagrid
    >>> seagrid.get_source("mimoc").filename("2000-03-01")
    'MIMOC_ML_v2.2_PT_S_MLP_month03.nc'
    """

    name = "mimoc"
    title = "MIMOC monthly mixed-layer climatology (0.5°)"
    family = "model"
    default_timetype = "climatology"
    default_data_var = None

    def _postprocess(
        self,
        ds: xr.Dataset,
        *,
        dtm: pd.Timestamp,
        data_var: str | None,
        timetype: str,
        resolution: str | None,
    ) -> xr.Dataset:
        if "LATITUDE" in ds and "LAT" in ds.dims:
            ds = (
                ds.set_coords(["LATITUDE", "LONGITUDE"])
                .swap_dims({"LAT": "LATITUDE", "LONG": "LONGITUDE"})
                .rename(
                    {
                        "LATITUDE": "lat",
                        "LONGITUDE": "lon",
                        "DEPTH_MIXED_LAYER": "mld",
                        "POTENTIAL_TEMPERATURE_MIXED_LAYER": "theta",
                        "SALINITY_MIXED_LAYER": "salt",
                    }
                )
            )
            add_history(ds, "renamed MIMOC variables to lat, lon, mld, theta, salt")
        ds = lon_to_180(ds)
        ds = super()._postprocess(
            ds, dtm=dtm, data_var=data_var, timetype=timetype, resolution=resolution
        )
        units = {"mld": "dbar", "theta": "degree_Celsius", "salt": "1e-3"}
        for var, unit in units.items():
            if var in ds:
                ds[var].attrs.setdefault("units", unit)
        return snap_to_grid(ds, self.grid(resolution, full=True))

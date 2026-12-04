"""Copernicus global ocean carbonate system analysis and forecast (1/4°)."""

from __future__ import annotations

import pandas as pd
import xarray as xr

from seagrid.sources.base import rename_vars, snap_to_grid
from seagrid.sources.families import CopernicusSource

__all__ = ["GlorysCarb"]


class GlorysCarb(CopernicusSource):
    """Daily carbonate system from the global biogeochemical analysis.

    Dissolved inorganic carbon, pH and alkalinity (``dissic``, ``ph``,
    ``talk``), analysis and forecast, 1/4°, 50 depth levels.

    Settings section ``[glorys_carb]``.  Copernicus Marine login.

    Examples
    --------
    >>> import seagrid
    >>> carb = seagrid.get_source("glorys_carb")
    >>> carb.filename("2024-01-01")
    'mercatorbiomer4v2r1_global_mean_car_20240101.nc'
    """

    name = "glorys_carb"
    land_from = "nan"
    title = "Copernicus global ocean carbonate system (1/4°, analysis/forecast)"
    family = "model"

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

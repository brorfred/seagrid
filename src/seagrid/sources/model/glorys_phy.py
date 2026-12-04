"""GLORYS12 physical reanalysis on its regular 1/12° grid (Copernicus Marine)."""

from __future__ import annotations

import pandas as pd
import xarray as xr

from seagrid.sources.base import rename_vars, snap_to_grid
from seagrid.sources.families import CopernicusSource

__all__ = ["GlorysPhy"]


class GlorysPhy(CopernicusSource):
    """Daily or monthly fields of the GLORYS12 multi-year reanalysis, 1/12°.

    Subsets of ``cmems_mod_glo_phy_my_0.083deg_P1D-m`` / ``_P1M-m``, one
    Zarr store per time step with the variables in ``data_vars`` (default
    the mixed-layer depth ``mlotst``, m, density criterion 0.03 kg m-3 from
    10 m) and the depths in ``depth_bounds``.  Use the ``glorys`` source
    for the model grid read by tracmass.

    Settings section ``[glorys_phy]``.  Copernicus Marine login.

    Examples
    --------
    >>> import seagrid
    >>> seagrid.get_source("glorys_phy").filename("2010-07-01", timetype="monthly")
    'glorys12_my_201007.zarr'
    """

    name = "glorys_phy"
    aliases = ("glorys12_my",)
    title = "GLORYS12 physical reanalysis, regular 1/12° grid (Copernicus Marine)"
    family = "model"
    land_from = "nan"
    default_timetype = "monthly"
    default_data_var = "mlotst"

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

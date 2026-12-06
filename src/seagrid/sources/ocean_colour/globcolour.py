"""Copernicus-GlobColour merged ocean colour (Copernicus Marine, 4 km)."""

from __future__ import annotations

import pandas as pd
import xarray as xr

from seagrid.sources.base import rename_vars, snap_to_grid
from seagrid.sources.families import CopernicusSource

__all__ = ["GlobColour"]


class GlobColour(CopernicusSource):
    """Merged multi-sensor ocean colour from Copernicus-GlobColour, 4 km.

    Daily L3 fields (not gap-filled) and monthly L4 fields on a global 1/24°
    grid: chlorophyll (``chlor_a``) and phytoplankton groups, reflectance
    (``Rrs_412`` ...), ``kd_490``, Secchi depth (``zsd``), suspended matter
    (``spm``), backscatter (``bbp``), CDOM (``cdm``), ``poc``, ``doc`` and
    primary production (``pp``, monthly only).  Each variable and time step
    is one Zarr store, a ``copernicusmarine subset`` of the dataset of the
    variable's group, so ``subset_download`` fetches only the bounding box.
    Variables keep the seagrid (SeaDAS) names; ``variables`` in the settings
    gives the name in the dataset (``CHL``, ``RRS443``, ``PP``, ...).

    Variants: ``gapfree`` (daily gap-free L4 ``chlor_a``, ``kd_490``,
    ``zsd``) and ``olci`` (Sentinel-3 OLCI alone, from 2016, eleven Rrs
    bands).

    Settings section ``[globcolour]``.  Copernicus Marine login.  DOI
    10.48670/moi-00281 (L4) and 10.48670/moi-00280 (L3).

    Examples
    --------
    >>> import seagrid
    >>> gc = seagrid.get_source("globcolour")
    >>> gc.filename("2010-06-15", "pp")
    'globcolour_pp_201006.zarr'
    >>> gc.filename("2010-06-15", "Rrs_443", timetype="daily")
    'globcolour_Rrs_443_20100615.zarr'
    """

    name = "globcolour"
    title = "Copernicus-GlobColour merged ocean colour (4 km)"
    family = "ocean_colour"
    one_var_per_file = True
    default_data_var = "chlor_a"
    default_timetype = "monthly"

    def _postprocess(
        self,
        ds: xr.Dataset,
        *,
        dtm: pd.Timestamp,
        data_var: str | None,
        timetype: str,
        resolution: str | None,
    ) -> xr.Dataset:
        """Name the variable as in seagrid (``CHL`` -> ``chlor_a``), one time step."""
        dv = data_var or self.default_data_var
        name = self._cache_var(dv)
        ds = rename_vars(ds, {name: dv} if dv and name and name != dv else None)
        if "time" in ds.dims and ds.sizes["time"] == 1:
            ds = ds.isel(time=0)
        ds = super()._postprocess(
            ds, dtm=dtm, data_var=data_var, timetype=timetype, resolution=resolution
        )
        return snap_to_grid(ds, self.grid(resolution, full=True))

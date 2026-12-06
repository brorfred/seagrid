"""DUACS gridded sea level and geostrophic currents (Copernicus Marine)."""

from __future__ import annotations

import pandas as pd
import xarray as xr

from seagrid.sources.base import rename_vars, snap_to_grid
from seagrid.sources.families import CopernicusSource

__all__ = ["DUACS"]


class DUACS(CopernicusSource):
    """Daily L4 sea level and geostrophic currents from multi-mission altimetry.

    Absolute dynamic topography (``adt``, m), sea-level anomaly (``sla``,
    m), geostrophic velocities (``ugos``, ``vgos``) and their anomalies
    (``ugosa``, ``vgosa``, m s-1) and the formal error of ``sla``
    (``err_sla``) on a 1/8° grid.  One Zarr store per day with the
    variables in ``data_vars``, a ``copernicusmarine subset``, so
    ``subset_download`` fetches only the bounding box.

    Variant ``nrt``: the near-real-time product (from 2024-07), whose last
    week is recomputed every day; cached files of those days are refreshed
    (settings ``provisional`` and ``refresh``).

    Settings section ``[duacs]``.  Copernicus Marine login.  DOI
    10.48670/moi-00148 (reprocessed), 10.48670/moi-00149 (near real time).

    Examples
    --------
    >>> import seagrid
    >>> seagrid.get_source("duacs").filename("2010-06-01")
    'duacs_20100601.zarr'
    >>> seagrid.get_source("duacs", variant="nrt").remote_url("2025-06-01")
    'copernicusmarine://cmems_obs-sl_glo_phy-ssh_nrt_allsat-l4-duacs-0.125deg_P1D?time=2025-06-01T00:00:00'
    """

    name = "duacs"
    title = "DUACS L4 sea level and geostrophic currents, 1/8° (Copernicus Marine)"
    family = "sealevel"
    default_data_var = "adt"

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

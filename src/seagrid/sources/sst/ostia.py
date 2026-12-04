"""OSTIA global L4 SST from Copernicus Marine (UK Met Office)."""

from __future__ import annotations

import pandas as pd
import xarray as xr

from seagrid.sources.base import add_history, kelvin_to_celsius, snap_to_grid
from seagrid.sources.families import CopernicusSource

__all__ = ["OSTIA"]


class OSTIA(CopernicusSource):
    """OSTIA daily 0.05° foundation SST and sea-ice analysis.

    Variants: the reprocessed record (default) and ``"nrt"``
    (near real time).  ``analysed_sst`` is returned as ``sst`` in °C and the
    coordinates are snapped to the exact 0.05° grid.

    Settings section ``[ostia]`` (and ``[ostia.variants.nrt]``).

    Examples
    --------
    >>> import seagrid
    >>> seagrid.get_source("ostia").filename("2010-06-01")
    '20100601120000-UKMO-L4_GHRSST-SSTfnd-OSTIA-GLOB_REP-v02.0-fv02.0.nc'
    """

    name = "ostia"
    title = "OSTIA global L4 SST (UK Met Office, Copernicus Marine)"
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
        ds = super()._postprocess(
            ds, dtm=dtm, data_var=data_var, timetype=timetype, resolution=resolution
        )
        if "analysed_sst" in ds:
            ds = ds.rename({"analysed_sst": "sst"})
            add_history(ds, "analysed_sst renamed to sst")
        ds = kelvin_to_celsius(ds, "sst")
        # The files store coordinates with float32 rounding; use the exact grid.
        return snap_to_grid(ds, self.grid(resolution, full=True))

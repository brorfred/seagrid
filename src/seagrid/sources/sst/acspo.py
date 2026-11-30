"""ACSPO L3S-LEO daily gridded SST from NOAA CoastWatch."""

from __future__ import annotations

import pandas as pd
import xarray as xr

from seagrid.sources.base import kelvin_to_celsius, rename_vars
from seagrid.sources.families import HTTPSource

__all__ = ["ACSPO"]


class ACSPO(HTTPSource):
    """NOAA STAR ACSPO super-collated L3S SST from low-Earth-orbit sensors.

    Variants: reanalysis (default) and ``"nrt"``.  The SST is returned as
    ``sst`` in °C and the wind speed as ``wind``.

    Settings section ``[acspo]`` (and ``[acspo.variants.nrt]``).

    Examples
    --------
    >>> import seagrid
    >>> src = seagrid.get_source("acspo")
    >>> src.remote_url("2020-02-01").split("/daily/")[1][:9]
    '2020/032/'
    """

    name = "acspo"
    title = "ACSPO L3S-LEO daily SST (NOAA CoastWatch)"
    family = "sst"
    default_data_var = "sst"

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
        ds = rename_vars(ds, {"sea_surface_temperature": "sst", "wind_speed": "wind"})
        return kelvin_to_celsius(ds, "sst")

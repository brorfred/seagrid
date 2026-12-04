"""BICEP primary production of Kulk et al. (2020), from CEDA."""

from __future__ import annotations

import pandas as pd
import xarray as xr

from seagrid.sources.base import rename_vars
from seagrid.sources.families import HTTPSource

__all__ = ["PSM"]


class PSM(HTTPSource):
    """BICEP/Kulk et al. (2020) monthly primary production, 9 km (1/12°).

    The Platt-Sathyendranath spectral model applied to OC-CCI v4.2,
    1998-2020, variable ``pp`` in mg C m-2 d-1.  Downloaded from the CEDA
    archive (doi:10.5285/69b2c9c6c4714517ba10dab3515e4ee6); point
    ``datadir`` at an existing copy to use it without downloading.

    Settings section ``[psm]`` (2.x modules ``seagrid.pp.psm`` and
    ``seagrid.pp.read_pp.kulk2020``).

    Examples
    --------
    >>> import seagrid
    >>> seagrid.get_source("psm").filename("2010-01-15")
    'BICEP_NCEO_PP_ESA-OC-L3S-MERGED-1M_MONTHLY_9km_mapped_201001-fv4.2.nc'
    """

    name = "psm"
    aliases = ("kulk2020",)
    title = "BICEP primary production, Kulk et al. (2020), monthly 9 km"
    family = "pp"
    default_timetype = "monthly"
    default_data_var = "pp"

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
        return super()._postprocess(
            ds, dtm=dtm, data_var=data_var, timetype=timetype, resolution=resolution
        )

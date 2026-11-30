"""Sources that read files from a local or mounted disk.

Their ``datadir`` settings point at site-specific directories; set them in
your own ``seagrid.toml``.  Nothing is downloaded.
"""

from __future__ import annotations

from typing import Any, ClassVar

import pandas as pd
import xarray as xr

from seagrid.sources.base import rename_vars
from seagrid.sources.families import LocalSource

__all__ = ["IFADO", "KdCCI", "Mercator12", "OCCCILocal", "PSM"]


class _Renaming(LocalSource, register=False):
    """A local source whose files use ``latitude``/``longitude``."""

    renames: ClassVar[dict[str, str]] = {}

    def _postprocess(
        self,
        ds: xr.Dataset,
        *,
        dtm: pd.Timestamp,
        data_var: str | None,
        timetype: str,
        resolution: str | None,
    ) -> xr.Dataset:
        ds = rename_vars(ds, self.renames)
        if "time" in ds.dims and ds.sizes["time"] == 1:
            ds = ds.isel(time=0)
        return super()._postprocess(
            ds, dtm=dtm, data_var=data_var, timetype=timetype, resolution=resolution
        )


class IFADO(_Renaming):
    """iFADO daily primary production fields (S05 model), local files.

    Settings section ``[ifado]``.  The 2.x module ``seagrid.pp.s05`` reads
    the same files.

    Examples
    --------
    >>> import seagrid
    >>> seagrid.get_source("ifado").filename("2010-01-02")
    '20100102.nc'
    """

    name = "ifado"
    aliases = ("s05",)
    title = "iFADO daily primary production (S05), local files"
    family = "pp"
    default_data_var = "PP"


class PSM(_Renaming):
    """BICEP/Kulk et al. (2020) monthly primary production, 9 km, local files.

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
    title = "Primary production, Kulk et al. (2020), monthly 9 km, local files"
    family = "pp"
    default_timetype = "monthly"
    default_data_var = "pp"


class OCCCILocal(_Renaming):
    """A local copy of the OC-CCI all-products files (daily and monthly).

    Settings section ``[oc_cci_local]`` (2.x: ``[oc-cci-local]``).

    Examples
    --------
    >>> import seagrid
    >>> seagrid.get_source("oc_cci_local").filename("2010-01-15", timetype="monthly")
    'ESACCI-OC-L3S-OC_PRODUCTS-MERGED-1M_MONTHLY_4km_GEO_PML_OCx_QAA-201001-fv6.0.nc'
    """

    name = "oc_cci_local"
    aliases = ("oc-cci-local",)
    title = "ESA OC-CCI all products, local copy"
    family = "ocean_colour"
    default_data_var = "chlor_a"

    def _fields(
        self, dtm: pd.Timestamp, data_var: str | None, timetype: str
    ) -> dict[str, Any]:
        fields = super()._fields(dtm, data_var, timetype)
        monthly = timetype == "monthly"
        fields["period"] = "1M_MONTHLY" if monthly else "1D_DAILY"
        fields["date"] = f"{dtm:%Y%m}" if monthly else f"{dtm:%Y%m%d}"
        return fields


class KdCCI(_Renaming):
    """A local copy of the OC-CCI v4.2 monthly Kd(490) files.

    Settings section ``[kd_cci]``.

    Examples
    --------
    >>> import seagrid
    >>> seagrid.get_source("kd_cci").filename("2010-01-15")
    'ESACCI-OC-L3S-K_490-MERGED-1M_MONTHLY_4km_GEO_PML_KD490_Lee-201001-fv4.2.nc'
    """

    name = "kd_cci"
    title = "ESA OC-CCI v4.2 monthly Kd(490), local copy"
    family = "ocean_colour"
    default_timetype = "monthly"
    default_data_var = "kd_490"


class Mercator12(_Renaming):
    """Mercator PSY4 1/12° daily model fields on the C grid, local files.

    One file per day and variable group (``gridT``, ``gridS``, ``gridU``,
    ``gridV``, ``gridW``), found by a wildcard because the file names include
    a run date.  ``data_var`` is ``temp``, ``salt``, ``uvel``, ``vvel`` or
    ``wvel``.  2-D coordinates are returned as ``lat``/``lon``.

    Settings section ``[mercator12]``.
    """

    name = "mercator12"
    title = "Mercator PSY4 1/12° daily model fields, local files"
    family = "model"
    default_data_var = "temp"
    land_from = "nan"
    one_var_per_file = True

    #: seagrid name -> (file group, variable in the file).
    VARIABLES: ClassVar[dict[str, tuple[str, str]]] = {
        "temp": ("gridT", "votemper"),
        "salt": ("gridS", "vosaline"),
        "uvel": ("gridU", "vozocrtx"),
        "vvel": ("gridV", "vomecrty"),
        "wvel": ("gridW", "vovecrtz"),
    }

    def _fields(
        self, dtm: pd.Timestamp, data_var: str | None, timetype: str
    ) -> dict[str, Any]:
        fields = super()._fields(dtm, data_var, timetype)
        fields["group"] = self.VARIABLES[data_var or "temp"][0]
        return fields

    def _postprocess(
        self,
        ds: xr.Dataset,
        *,
        dtm: pd.Timestamp,
        data_var: str | None,
        timetype: str,
        resolution: str | None,
    ) -> xr.Dataset:
        names = {"nav_lat": "lat", "nav_lon": "lon", "time_counter": "time"}
        names.update({v: k for k, (_, v) in self.VARIABLES.items()})
        ds = rename_vars(ds, names)
        return super()._postprocess(
            ds, dtm=dtm, data_var=data_var, timetype=timetype, resolution=resolution
        )

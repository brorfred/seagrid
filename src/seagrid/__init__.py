"""Download, cache, open, regrid and match gridded ocean data.

A geophysical data processing package for working with satellite, model,
and observational ocean datasets in a unified way.

Provides tools for downloading, opening, resampling, and analyzing data
from various ocean colour, SST, model, and bathymetry sources.
"""

import importlib
from importlib.metadata import PackageNotFoundError, version
from types import ModuleType
from typing import Any

import numpy as np
import xarray as xr

from seagrid import climatology, config, geospatial, grids
from seagrid.climatology import array2da
from seagrid.config import init
from seagrid.match import Match
from seagrid.resample import regrid
from seagrid.sources import DataSource, get_source, list_sources

try:
    __version__ = version("seagrid")
except PackageNotFoundError:  # running from a source tree without install
    __version__ = "0+unknown"

#: Data-source modules by attribute, imported on first access:
#: ``seagrid.ostia.open_dataset()``.
SOURCE_MODULES: dict[str, str] = {
    "acspo": "seagrid.acspo",
    "avhrr": "seagrid.avhrr",
    "bicep_cp": "seagrid.bicep.bicep_cp",
    "bicep_poc": "seagrid.bicep.bicep_poc",
    "cafe": "seagrid.pp.cafe",
    "cbpm": "seagrid.pp.cbpm",
    "cmems_globgc": "seagrid.cmems_globgc",
    "duacs": "seagrid.duacs",
    "ecco2": "seagrid.ecco2",
    "eppley": "seagrid.pp.eppley",
    "gebco": "seagrid.gebco",
    "ghrsst": "seagrid.ghrsst",
    "globcolour": "seagrid.globcolour",
    "glorys": "seagrid.glorys",
    "glorys_carb": "seagrid.gcm.glorys_carb",
    "glorys_phy": "seagrid.gcm.glorys_phy",
    "ifado": "seagrid.ifado",
    "kd_cci": "seagrid.kd_cci",
    "longhurst": "seagrid.longhurst",
    "mercator12": "seagrid.mercator12",
    "mimoc": "seagrid.mimoc",
    "modis": "seagrid.modis",
    "oc_cci": "seagrid.oc_cci",
    "oc_cci_local": "seagrid.oc_cci_local",
    "olci": "seagrid.olci",
    "ostia": "seagrid.ostia",
    "psm": "seagrid.pp.psm",
    "scrippsgog": "seagrid.scrippsgog",
    "seawifs": "seagrid.seawifs",
    "smoc": "seagrid.gcm.smoc",
    "tiho_psd": "seagrid.tiho_psd",
    "vgpm": "seagrid.pp.vgpm",
    "viirs": "seagrid.viirs",
}

__all__ = [
    "DataSource",
    "Match",
    "__version__",
    "acspo",
    "array2da",
    "avhrr",
    "bicep_cp",
    "bicep_poc",
    "cafe",
    "cbpm",
    "climatology",
    "cmems_globgc",
    "config",
    "duacs",
    "ecco2",
    "eppley",
    "gebco",
    "geospatial",
    "get_source",
    "ghrsst",
    "globcolour",
    "glorys",
    "glorys_carb",
    "glorys_phy",
    "grids",
    "ifado",
    "init",
    "kd_cci",
    "list_sources",
    "longhurst",
    "mercator12",
    "mimoc",
    "modis",
    "oc_cci",
    "oc_cci_local",
    "olci",
    "open_dataset",
    "ostia",
    "psm",
    "regrid",
    "scrippsgog",
    "seawifs",
    "smoc",
    "tiho_psd",
    "vgpm",
    "viirs",
]


def __getattr__(name: str) -> ModuleType:
    if name in SOURCE_MODULES:
        return importlib.import_module(SOURCE_MODULES[name])
    raise AttributeError(f"module 'seagrid' has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(SOURCE_MODULES))


#: Directory for derived CBIOMES arrays.  Not created at import; the
#: functions that write there create it.
array_dir = "./data_arrays"


def open_dataset(
    source: str, dtm=None, data_var=None, *, variant=None, **kwargs
) -> xr.Dataset:
    """Open one time step of a data source.

    Shortcut for ``get_source(source, variant).open_dataset(dtm, data_var, **kwargs)``.

    Parameters
    ----------
    source : str
        Source name or alias, e.g. ``"ostia"`` (see :func:`list_sources`).
    dtm : str, pandas.Timestamp, numpy.datetime64 or datetime, optional
        Any time in the time step.  Default: the first available date.
    data_var : str, optional
        Variable.
    variant : str, optional
        Product variant, e.g. ``"nrt"``.
    **kwargs
        Passed to :meth:`seagrid.sources.DataSource.open_dataset`, e.g.
        ``timetype="monthly"``.

    Returns
    -------
    xarray.Dataset

    Examples
    --------
    >>> import seagrid
    >>> ds = seagrid.open_dataset(  # doctest: +SKIP
    ...     "ostia", "2010-06-01", timetype="monthly"
    ... )
    """
    return get_source(source, variant).open_dataset(dtm, data_var, **kwargs)


def create_landmask(path: str = "cbiomes_landmask.nc") -> xr.Dataset:
    """Write a CBIOMES 0.5° land/ocean mask from the ``global-land-mask`` package.

    Parameters
    ----------
    path : str, optional
        Output netCDF file.  Default ``"cbiomes_landmask.nc"``.

    Returns
    -------
    xarray.Dataset
        ``landmask``, True over the *ocean* (as in 2.x).

    See Also
    --------
    seagrid.geospatial.global_land_mask : True over land, on any grid.
    """
    ds = (~geospatial.global_land_mask()).to_dataset(name="landmask")
    ds.to_netcdf(path)
    return ds


def coarsegrid(source_geo_def: Any, data: Any, target_geo_def: Any) -> np.ndarray:
    """Bin *data* onto a coarser grid by mean, without filling (2.x interface).

    See :func:`seagrid.resample.coarsegrid` and :func:`seagrid.regrid`.
    """
    from seagrid.resample import coarsegrid as _coarsegrid

    return _coarsegrid(source_geo_def, data, target_geo_def, coarse_fill=False)

"""GEBCO global bathymetry (15 arc-second grid)."""

from __future__ import annotations

import pathlib
from typing import Any

import xarray as xr

from seagrid.sources.families import HTTPSource

__all__ = ["GEBCO"]


class GEBCO(HTTPSource):
    """GEBCO global ocean and land elevation, 15 arc-second grid.

    Static: ``dtm`` is ignored.  ``elevation`` is in metres, positive up.
    The file is about 7.5 GB; it is opened lazily with dask.

    Settings section ``[gebco]``.

    Examples
    --------
    >>> import seagrid
    >>> gebco = seagrid.get_source("gebco")
    >>> gebco.filename()
    'GEBCO_2024_CF.nc'
    >>> gebco.grid().shape
    (43200, 86400)
    """

    name = "gebco"
    title = "GEBCO global bathymetry, 15 arc-second"
    family = "static"
    default_timetype = "static"
    default_data_var = "elevation"

    def _open_file(self, path: pathlib.Path, **xr_kwargs: Any) -> xr.Dataset:
        xr_kwargs.setdefault("chunks", {})
        return xr.open_dataset(path, **xr_kwargs)

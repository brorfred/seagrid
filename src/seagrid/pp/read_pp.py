"""Readers for primary-production products (2.x interface).

New code uses the sources directly (``seagrid.get_source("psm")``,
``seagrid.ifado``) and :class:`seagrid.match.Match`.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import xarray as xr
from numpy.typing import ArrayLike

from seagrid.grids import Grid
from seagrid.typing import DatetimeLike

__all__ = ["ifado", "kulk2020", "ll2ij"]


def kulk2020(dtm: DatetimeLike = "2000-01-01") -> xr.Dataset:
    """Open one month of Kulk et al. (2020) PP.

    See :class:`~seagrid.sources.pp.psm.PSM`.
    """
    from seagrid.sources import get_source

    return get_source("psm").open_dataset(dtm)


def ifado(dtm: DatetimeLike = "2000-01-01", data_var: str | None = None) -> xr.Dataset:
    """Open one day of iFADO PP (see :class:`seagrid.sources.local.IFADO`)."""
    from seagrid.sources import get_source

    return get_source("ifado").open_dataset(dtm, data_var)


def ll2ij(
    obslonvec: ArrayLike,
    obslatvec: ArrayLike,
    gridlonarr: ArrayLike,
    gridlatarr: ArrayLike,
    cutoff: float | None = None,
    nei: int = 1,
    all_nei: bool = False,
    return_dist: bool = False,
) -> tuple[Any, ...]:
    """Return the grid columns and rows nearest to observations.

    Parameters
    ----------
    obslonvec, obslatvec : array_like
        Observation positions in decimal degrees.
    gridlonarr, gridlatarr : array_like
        Grid longitudes and latitudes, 1-D vectors or 2-D arrays.
    cutoff : float, optional
        With ``nei=1``: index ``-999`` where the matched cell centre is more
        than *cutoff* degrees (in longitude/latitude) away.
    nei : int, optional
        Number of neighbours.  Default 1.
    all_nei : bool, optional
        With ``nei > 1``: return all neighbours, not only the *nei*-th.
    return_dist : bool, optional
        Also return the distance in degrees.

    Returns
    -------
    ivec, jvec : numpy.ndarray
    dist : numpy.ndarray, optional

    Notes
    -----
    The 2.x version shifted every match one cell west (``ij - 1``).  The
    search is now on the sphere (:meth:`seagrid.grids.Grid.nearest`).
    """
    lon = np.asarray(obslonvec, dtype=float)
    lat = np.asarray(obslatvec, dtype=float)
    grid = Grid(gridlatarr, gridlonarr)
    jvec, ivec, _ = grid.nearest(lon, lat, k=nei)
    if nei > 1 and not all_nei:
        jvec, ivec = jvec[:, -1], ivec[:, -1]
    glon, glat = grid.lons[jvec, ivec], grid.lats[jvec, ivec]
    obs_lon = lon if jvec.ndim == 1 else lon[:, None]
    obs_lat = lat if jvec.ndim == 1 else lat[:, None]
    dlon = (obs_lon - glon + 180.0) % 360.0 - 180.0
    dist = np.hypot(dlon, obs_lat - glat)
    if cutoff is not None and nei == 1:
        far = dist > cutoff
        ivec[far] = -999
        jvec[far] = -999
    if return_dist:
        return ivec, jvec, dist
    return ivec, jvec

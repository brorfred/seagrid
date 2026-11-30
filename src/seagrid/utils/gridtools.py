"""Grid-spacing helpers (2.x interface), computed by :mod:`seagrid.grids.metrics`."""

from __future__ import annotations

from typing import Any

import numpy as np
import xarray as xr
from numpy.typing import NDArray

from seagrid.grids import as_grid
from seagrid.grids.metrics import curvilinear_dx, curvilinear_dy, great_circle

__all__ = ["dx_approx", "dy_approx", "haversine_area"]


def _latlon(
    lats: Any, lons: Any, grid: Any
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    if grid is not None:
        g = as_grid(grid)
        return g.lats, g.lons
    if lats is None or lons is None:
        raise TypeError("Both lats and lons must be provided")
    return np.asarray(lats, dtype=float), np.asarray(lons, dtype=float)


def dx_approx(*, lats: Any = None, lons: Any = None, grid: Any = None) -> NDArray[Any]:
    """Return the zonal cell width in metres from 2-D cell centres.

    Parameters
    ----------
    lats, lons : numpy.ndarray, optional
        2-D cell-centre coordinates.  Required without *grid*.
    grid : Grid or pyresample geometry, optional
        Grid; its coordinates are used instead.

    Returns
    -------
    numpy.ndarray

    Raises
    ------
    TypeError
        If neither *grid* nor both *lats* and *lons* are given.

    See Also
    --------
    seagrid.grids.Grid.dx
    """
    la, lo = _latlon(lats, lons, grid)
    return curvilinear_dx(la, lo)


def dy_approx(*, lats: Any = None, lons: Any = None, grid: Any = None) -> NDArray[Any]:
    """Return the meridional cell height in metres from 2-D cell centres.

    As :func:`dx_approx`.

    See Also
    --------
    seagrid.grids.Grid.dy
    """
    la, lo = _latlon(lats, lons, grid)
    return curvilinear_dy(la, lo)


def haversine_area(ds: xr.Dataset) -> NDArray[np.float64]:
    """Return cell areas in km² from the distances between neighbouring centres.

    Parameters
    ----------
    ds : xarray.Dataset
        With 1-D ``lat``/``lon`` coordinates or 2-D ``lats``/``lons``
        variables.

    Returns
    -------
    numpy.ndarray
        Edge cells are linearly extrapolated.

    See Also
    --------
    seagrid.geospatial.cell_area : exact spherical areas of any grid.
    """
    if "lat" in ds:
        lons, lats = np.meshgrid(ds.lon, ds.lat)
    else:
        lons, lats = ds.lons.data.copy(), ds.lats.data.copy()
    lons = np.where(lons > 180, lons - 360, lons)
    xdist = great_circle(lons[:, :-1], lats[:, :-1], lons[:, 1:], lats[:, 1:]) / 1e3
    ydist = great_circle(lons[:-1, :], lats[:-1, :], lons[1:, :], lats[1:, :]) / 1e3
    area = np.zeros(lats.shape)
    area[:-1, :] = ydist
    area[:, :-1] = area[:, :-1] * xdist
    area[-1, :-1] = 2 * area[-2, :-1] - area[-3, :-1]
    area[:, -1] = 2 * area[:, -2] - area[:, -3]
    return area

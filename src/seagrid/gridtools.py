"""Grid helpers from seagrid 2.x; new code uses :mod:`seagrid.grids`."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from seagrid.grids import Grid
from seagrid.utils.grids import setup_nasa_grid  # noqa: F401  (legacy re-export)
from seagrid.utils.gridtools import dx_approx, dy_approx


def setup_grid_from_latlon_vecs(latvec: Any, lonvec: Any, **kw: Any) -> Any:
    """Create a pyresample grid from 1-D latitude and longitude vectors.

    Parameters
    ----------
    latvec : array_like
        1-D array of latitude values.
    lonvec : array_like
        1-D array of longitude values.
    **kw : dict
        Additional keyword arguments (unused, reserved).

    Returns
    -------
    pyresample.geometry.GridDefinition
        Grid with ``ivec``, ``jvec``, ``iarr``, and ``jarr`` attributes.
    """
    return Grid(latvec, lonvec).geometry


def area(
    *, lats: Any = None, lons: Any = None, grid: Any = None
) -> NDArray[np.float64]:
    """Calculate the approximate area of each grid cell.

    Computes ``dx * dy`` from :func:`dx_approx` and :func:`dy_approx`.

    Parameters
    ----------
    lats : numpy.ndarray, optional
        2-D array of latitudes.
    lons : numpy.ndarray, optional
        2-D array of longitudes.
    grid : pyresample.geometry.GridDefinition, optional
        Grid definition.

    Returns
    -------
    numpy.ndarray
        Cell areas in square metres, same shape as the input grid.
    """
    dx = dx_approx(lats=lats, lons=lons, grid=grid)
    dy = dy_approx(lats=lats, lons=lons, grid=grid)
    return dx * dy

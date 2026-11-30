"""Great-circle distances (2.x interface).  All distances are in metres.

New code uses :func:`seagrid.grids.metrics.great_circle`.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from seagrid.grids.metrics import EARTH_RADIUS, great_circle

__all__ = [
    "distance_matrix",
    "earth_radius",
    "ll2dist",
    "ll2dist2vec",
    "lldist",
    "spherical_dist",
]

#: Mean Earth radius in metres.
earth_radius = EARTH_RADIUS


def lldist(lon: ArrayLike, lat: ArrayLike) -> NDArray[np.float64]:
    """Return the distance from each point of a track to the previous one.

    Parameters
    ----------
    lon, lat : array_like
        1-D track positions in decimal degrees.

    Returns
    -------
    numpy.ndarray
        Same length as the track; the first element is 0.
    """
    lon_arr, lat_arr = np.asarray(lon, dtype=float), np.asarray(lat, dtype=float)
    out = np.zeros_like(lon_arr)
    out[1:] = great_circle(lon_arr[:-1], lat_arr[:-1], lon_arr[1:], lat_arr[1:])
    return out


def ll2dist(lon: ArrayLike, lat: ArrayLike) -> NDArray[np.float64]:
    """Return the distance between row 0 and row 1 of 2-D coordinates, per column."""
    lon_arr, lat_arr = np.asarray(lon, dtype=float), np.asarray(lat, dtype=float)
    return great_circle(lon_arr[0], lat_arr[0], lon_arr[1], lat_arr[1])


def ll2dist2vec(
    lonvec1: ArrayLike, latvec1: ArrayLike, lonvec2: ArrayLike, latvec2: ArrayLike
) -> NDArray[np.float64]:
    """Return the distance between corresponding points of two sets."""
    return great_circle(lonvec1, latvec1, lonvec2, latvec2)


def spherical_dist(
    pos1: ArrayLike, pos2: ArrayLike, r: float = EARTH_RADIUS
) -> NDArray[np.float64]:
    """Return the distance between positions given as ``[..., (lat, lon)]``.

    Parameters
    ----------
    pos1, pos2 : array_like
        Latitude and longitude in decimal degrees along the last axis.
    r : float, optional
        Sphere radius in metres.  Default :data:`earth_radius`.  (In 2.x the
        default was 3958.75 but was ignored.)

    Returns
    -------
    numpy.ndarray
    """
    p1, p2 = np.asarray(pos1, dtype=float), np.asarray(pos2, dtype=float)
    return great_circle(p1[..., 1], p1[..., 0], p2[..., 1], p2[..., 0], radius=r)


def distance_matrix(lonvec: ArrayLike, latvec: ArrayLike) -> NDArray[np.float64]:
    """Return the matrix of distances between all pairs of points."""
    lon = np.asarray(lonvec, dtype=float)
    lat = np.asarray(latvec, dtype=float)
    return great_circle(lon[:, None], lat[:, None], lon[None, :], lat[None, :])

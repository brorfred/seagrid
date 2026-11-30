"""Cell metrics of horizontal grids: zonal and meridional widths and areas.

For rectilinear latitude/longitude grids the metrics are exact on a sphere of
radius :data:`EARTH_RADIUS`.  For curvilinear grids they are approximated from
great-circle distances between the midpoints of neighbouring cells, with
edge cells linearly extrapolated.

Attributes
----------
EARTH_RADIUS : float
    Mean Earth radius in metres (6 371 000 m, as in IUGG).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = [
    "EARTH_RADIUS",
    "cell_bounds",
    "chord_to_distance",
    "curvilinear_dx",
    "curvilinear_dy",
    "great_circle",
    "rectilinear_area",
    "rectilinear_dx",
    "rectilinear_dy",
    "unit_vectors",
]

EARTH_RADIUS: float = 6_371_000.0


def great_circle(
    lon1: ArrayLike,
    lat1: ArrayLike,
    lon2: ArrayLike,
    lat2: ArrayLike,
    radius: float = EARTH_RADIUS,
) -> NDArray[np.float64]:
    """Return the great-circle distance between points, in metres.

    Uses the haversine formula, which is accurate for small distances.

    Parameters
    ----------
    lon1, lat1, lon2, lat2 : array_like
        Coordinates in decimal degrees.  Broadcast against each other.
    radius : float, optional
        Sphere radius in metres.  Default :data:`EARTH_RADIUS`.

    Returns
    -------
    numpy.ndarray
        Distances in metres, with the broadcast shape of the inputs.

    Examples
    --------
    >>> round(float(great_circle(0, 0, 1, 0)) / 1000, 2)
    111.19
    """
    x1, y1, x2, y2 = (
        np.radians(np.asarray(a, dtype=float)) for a in (lon1, lat1, lon2, lat2)
    )
    hav = (
        np.sin((y2 - y1) / 2) ** 2
        + np.cos(y1) * np.cos(y2) * np.sin((x2 - x1) / 2) ** 2
    )
    return 2 * radius * np.arcsin(np.sqrt(np.clip(hav, 0, 1)))


def unit_vectors(lon: ArrayLike, lat: ArrayLike) -> NDArray[np.float64]:
    """Return points as Cartesian vectors on the unit sphere.

    Nearest-neighbour searches on these vectors are exact on the sphere and
    have no problem at the antimeridian or the poles.

    Parameters
    ----------
    lon, lat : array_like
        Coordinates in decimal degrees, of the same shape.

    Returns
    -------
    numpy.ndarray
        Array of shape ``(n, 3)`` for the *n* flattened points.

    See Also
    --------
    chord_to_distance : great-circle distance from a chord length.

    Examples
    --------
    >>> unit_vectors([0, 90], [0, 0]).round(12)
    array([[1., 0., 0.],
           [0., 1., 0.]])
    """
    x = np.radians(np.ravel(np.asarray(lon, dtype=float)))
    y = np.radians(np.ravel(np.asarray(lat, dtype=float)))
    return np.column_stack((np.cos(y) * np.cos(x), np.cos(y) * np.sin(x), np.sin(y)))


def chord_to_distance(
    chord: ArrayLike, radius: float = EARTH_RADIUS
) -> NDArray[np.float64]:
    """Return the great-circle distance for a chord of the unit sphere.

    Parameters
    ----------
    chord : array_like
        Straight-line distance between two :func:`unit_vectors`.
    radius : float, optional
        Sphere radius in metres.  Default :data:`EARTH_RADIUS`.

    Returns
    -------
    numpy.ndarray
        Distance in metres.
    """
    half = np.clip(np.asarray(chord, dtype=float) / 2, 0, 1)
    return 2 * radius * np.arcsin(half)


def cell_bounds(centres: ArrayLike) -> NDArray[np.float64]:
    """Return cell edges for 1-D cell centres.

    Inner edges lie halfway between neighbouring centres; the outer edges
    are half a cell beyond the first and last centre.

    Parameters
    ----------
    centres : array_like
        1-D, monotonic cell-centre coordinates with at least two values.

    Returns
    -------
    numpy.ndarray
        ``len(centres) + 1`` edges.

    Raises
    ------
    ValueError
        If *centres* is not 1-D with at least two values.

    Examples
    --------
    >>> cell_bounds([0.5, 1.5, 2.5])
    array([0., 1., 2., 3.])
    """
    c = np.asarray(centres, dtype=float)
    if c.ndim != 1 or c.size < 2:
        raise ValueError("centres must be 1-D with at least two values")
    mid = (c[:-1] + c[1:]) / 2
    return np.concatenate([[c[0] - (mid[0] - c[0])], mid, [c[-1] + (c[-1] - mid[-1])]])


def rectilinear_dx(
    lat: ArrayLike, lon: ArrayLike, radius: float = EARTH_RADIUS
) -> NDArray[np.float64]:
    """Return the zonal width of each cell of a rectilinear grid, in metres.

    The width is measured along the cell's central latitude:
    ``R cos(lat) Δlon``.

    Parameters
    ----------
    lat, lon : array_like
        1-D cell-centre latitudes and longitudes in degrees.
    radius : float, optional
        Sphere radius in metres.

    Returns
    -------
    numpy.ndarray
        Array of shape ``(len(lat), len(lon))``.
    """
    lat = np.asarray(lat, dtype=float)
    dlon = np.radians(np.abs(np.diff(cell_bounds(lon))))
    return radius * np.cos(np.radians(lat))[:, None] * dlon[None, :]


def rectilinear_dy(
    lat: ArrayLike, lon: ArrayLike, radius: float = EARTH_RADIUS
) -> NDArray[np.float64]:
    """Return the meridional height of each cell of a rectilinear grid, in metres.

    Parameters
    ----------
    lat, lon : array_like
        1-D cell-centre latitudes and longitudes in degrees.
    radius : float, optional
        Sphere radius in metres.

    Returns
    -------
    numpy.ndarray
        Array of shape ``(len(lat), len(lon))``.
    """
    lon = np.asarray(lon, dtype=float)
    edges = np.clip(cell_bounds(lat), -90, 90)
    dlat = np.radians(np.abs(np.diff(edges)))
    return np.broadcast_to(radius * dlat[:, None], (dlat.size, lon.size)).copy()


def rectilinear_area(
    lat: ArrayLike, lon: ArrayLike, radius: float = EARTH_RADIUS
) -> NDArray[np.float64]:
    """Return the exact spherical area of each cell of a rectilinear grid, in m².

    ``R² Δlon |sin(lat_north) - sin(lat_south)|``, with the outer latitude
    edges clipped to ±90°.  The areas of a global grid sum to ``4 π R²``.

    Parameters
    ----------
    lat, lon : array_like
        1-D cell-centre latitudes and longitudes in degrees.
    radius : float, optional
        Sphere radius in metres.

    Returns
    -------
    numpy.ndarray
        Array of shape ``(len(lat), len(lon))``.

    Examples
    --------
    >>> import numpy as np
    >>> lat, lon = np.arange(-89.5, 90), np.arange(-179.5, 180)
    >>> bool(np.isclose(rectilinear_area(lat, lon).sum(), 4 * np.pi * EARTH_RADIUS**2))
    True
    """
    lat_edges = np.radians(np.clip(cell_bounds(lat), -90, 90))
    dsin = np.abs(np.diff(np.sin(lat_edges)))
    dlon = np.radians(np.abs(np.diff(cell_bounds(lon))))
    return radius**2 * dsin[:, None] * dlon[None, :]


def _extrapolate_edges(arr: NDArray[np.float64], axis: int) -> None:
    """Fill the first and last slice along *axis* by linear extrapolation."""
    a = np.moveaxis(arr, axis, 0)
    a[0] = 2 * a[1] - a[2]
    a[-1] = 2 * a[-2] - a[-3]


def _mid_lon(a: NDArray[np.float64], b: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the midpoint longitude of *a* and *b*, correct across the dateline."""
    return a + ((b - a + 180) % 360 - 180) / 2


def curvilinear_dx(
    lats: ArrayLike, lons: ArrayLike, radius: float = EARTH_RADIUS
) -> NDArray[np.float64]:
    """Return approximate zonal cell widths of a curvilinear grid, in metres.

    The width of cell ``(j, i)`` is the great-circle distance between the
    midpoints towards its western and eastern neighbours.  The first and
    last column are extrapolated linearly.

    Parameters
    ----------
    lats, lons : array_like
        2-D cell-centre latitudes and longitudes in degrees, shape
        ``(ny, nx)`` with ``nx >= 3``.
    radius : float, optional
        Sphere radius in metres.

    Returns
    -------
    numpy.ndarray
        Array of shape ``(ny, nx)``.
    """
    lats = np.asarray(lats, dtype=float)
    lons = np.asarray(lons, dtype=float)
    mid_lat = (lats[:, :-1] + lats[:, 1:]) / 2
    mid_lon = _mid_lon(lons[:, :-1], lons[:, 1:])
    dx = np.full(lats.shape, np.nan)
    dx[:, 1:-1] = great_circle(
        mid_lon[:, :-1], mid_lat[:, :-1], mid_lon[:, 1:], mid_lat[:, 1:], radius
    )
    _extrapolate_edges(dx, axis=1)
    return dx


def curvilinear_dy(
    lats: ArrayLike, lons: ArrayLike, radius: float = EARTH_RADIUS
) -> NDArray[np.float64]:
    """Return approximate meridional cell heights of a curvilinear grid, in metres.

    The height of cell ``(j, i)`` is the great-circle distance between the
    midpoints towards its southern and northern neighbours.  The first and
    last row are extrapolated linearly.

    Parameters
    ----------
    lats, lons : array_like
        2-D cell-centre latitudes and longitudes in degrees, shape
        ``(ny, nx)`` with ``ny >= 3``.
    radius : float, optional
        Sphere radius in metres.

    Returns
    -------
    numpy.ndarray
        Array of shape ``(ny, nx)``.
    """
    lats = np.asarray(lats, dtype=float)
    lons = np.asarray(lons, dtype=float)
    mid_lat = (lats[:-1, :] + lats[1:, :]) / 2
    mid_lon = _mid_lon(lons[:-1, :], lons[1:, :])
    dy = np.full(lats.shape, np.nan)
    dy[1:-1, :] = great_circle(
        mid_lon[:-1, :], mid_lat[:-1, :], mid_lon[1:, :], mid_lat[1:, :], radius
    )
    _extrapolate_edges(dy, axis=0)
    return dy

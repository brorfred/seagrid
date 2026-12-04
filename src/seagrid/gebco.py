"""GEBCO global bathymetry, as a module.

Every member of :class:`seagrid.sources.static.gebco.GEBCO` is available as
a module attribute, plus the 2.x helpers for distance from land and CBIOMES
cell areas, which now wrap :mod:`seagrid.geospatial`::

    from seagrid import gebco

    elevation = gebco.open_dataarray()          # lazy, about 7.5 GB on disk

See :mod:`seagrid.sources.module`.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import xarray as xr
from numpy.typing import ArrayLike, NDArray

from seagrid import geospatial
from seagrid.climatology import monthly_dataarray
from seagrid.grids import cbiomes_halfdeg
from seagrid.grids.metrics import great_circle
from seagrid.resample import regrid
from seagrid.sources.module import bind

__all__ = [
    "areamask",
    "cbiomes",
    "cell_area",
    "distance_balltree",
    "haversine",
    "point_elevation",
    "source",
]

__getattr__, __dir__, source = bind(
    "gebco",
    extra=(
        "areamask",
        "cbiomes",
        "cell_area",
        "distance_balltree",
        "haversine",
        "point_elevation",
    ),
)


def haversine(
    lon1: ArrayLike, lat1: ArrayLike, lon2: ArrayLike, lat2: ArrayLike
) -> NDArray[np.float64]:
    """Return the great-circle distance between points, in km.

    Parameters
    ----------
    lon1, lat1, lon2, lat2 : float or array_like
        Coordinates in decimal degrees.

    Returns
    -------
    numpy.ndarray

    See Also
    --------
    seagrid.grids.metrics.great_circle : the same in metres.
    """
    return great_circle(lon1, lat1, lon2, lat2) / 1000.0


def distance_balltree(
    elev: xr.DataArray, roll: Any = False, units: str = "km"
) -> NDArray[np.float64]:
    """Return the distance from land (elevation >= 0) of every cell.

    Parameters
    ----------
    elev : xarray.DataArray
        Elevation with ``lat``/``lon`` coordinates (positive = land).
    roll : optional
        Ignored; kept for 2.x code.
    units : {"km", "radians"}, optional
        Default ``"km"``.

    Returns
    -------
    numpy.ndarray

    See Also
    --------
    seagrid.geospatial.distance_from_land

    Notes
    -----
    The 2.x version halved the longitudes and swapped latitude and
    longitude before the haversine search, so its distances were wrong
    away from the equator.
    """
    dist = np.asarray(geospatial.distance_from_land(elev >= 0))
    if units.lower() == "km":
        return dist
    return dist / 6371.0


def cell_area() -> xr.DataArray:
    """Return the area of the CBIOMES 0.5° cells in km², repeated for 12 months.

    Returns
    -------
    xarray.DataArray
        Dimensions ``(month, lat, lon)``.

    See Also
    --------
    seagrid.geospatial.cell_area
    """
    area = geospatial.cell_area(cbiomes_halfdeg(), units="km2")
    return monthly_dataarray(area.values)


def areamask() -> xr.DataArray:
    """Return a random CBIOMES-grid mask with density proportional to cell area.

    Returns
    -------
    xarray.DataArray
        Boolean, dimensions ``(month, lat, lon)``.

    See Also
    --------
    seagrid.geospatial.area_weighted_mask
    """
    return monthly_dataarray(geospatial.area_weighted_mask(cbiomes_halfdeg()).values)


def point_elevation() -> xr.DataArray:
    """Return GEBCO elevation at the CBIOMES half-degree cell centres.

    Returns
    -------
    xarray.DataArray
        Dimensions ``(month, lat, lon)``.
    """
    grid = cbiomes_halfdeg()
    elev = source.default().open_dataset()["elevation"]
    elev = elev.sel(lat=grid.lat, lon=grid.lon, method="nearest")
    return monthly_dataarray(np.asarray(elev))


def cbiomes() -> xr.DataArray:
    """Return GEBCO elevation binned to the CBIOMES half-degree grid.

    The 15" field is first reduced by a 10 × 10 median, then binned by mean
    (:func:`seagrid.resample.regrid`).

    Returns
    -------
    xarray.DataArray
        Dimensions ``(month, lat, lon)``.
    """
    elev = source.default().open_dataset()["elevation"].coarsen(lat=10, lon=10)
    elev = elev.median()  # type: ignore[attr-defined]  # generated method
    binned = regrid(elev, cbiomes_halfdeg(), fill=True)
    return monthly_dataarray(np.asarray(binned))

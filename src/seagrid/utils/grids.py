"""Legacy grid helpers, kept for the 2.x series.

These return pyresample geometries the way the data-source modules have
always done.  New code should use :mod:`seagrid.grids`, which these wrap.
They will emit :class:`DeprecationWarning` once all sources use
:class:`seagrid.grids.Grid` (refactoring phase 5) and will be removed in 3.0.
"""

from __future__ import annotations

from typing import Any

import pyresample as pr
import xarray as xr

from seagrid import grids

__all__ = ["setup_latlon_grid", "setup_nasa_grid", "setup_plate_carree_grid"]


def setup_plate_carree_grid(
    lon1: float,
    lon2: float,
    lat1: float,
    lat2: float,
    width: int,
    height: int,
    **kw: Any,
) -> pr.geometry.AreaDefinition:
    """Create a plate carrée (lat/lon) pyresample area definition.

    Parameters
    ----------
    lon1, lon2 : float
        Western and eastern edge of the area, in degrees.
    lat1, lat2 : float
        Southern and northern edge of the area, in degrees.
    width, height : int
        Number of columns and rows.
    **kw
        Unused, accepted for compatibility.

    Returns
    -------
    pyresample.geometry.AreaDefinition
        Rows run north to south, as in all pyresample area definitions.

    See Also
    --------
    seagrid.grids.regular_latlon
    """
    return pr.geometry.AreaDefinition(
        area_id="plate_carree",
        description="seagrid plate carrée lat/lon grid",
        proj_id="longlat_wgs84",
        projection=grids.grid.LONGLAT_PROJECTION,
        width=width,
        height=height,
        area_extent=(lon1, lat1, lon2, lat2),
    )


def setup_nasa_grid(resolution: str = "4km", **kw: Any) -> pr.geometry.GridDefinition:
    """Create the NASA OBPG equal-angle grid as a pyresample grid definition.

    Parameters
    ----------
    resolution : {"1deg", "18km", "9km", "4km", "2km", "1km"}, optional
        Grid resolution.  Default ``"4km"``.
    **kw
        Unused, accepted for compatibility.

    Returns
    -------
    pyresample.geometry.GridDefinition
        Latitude ascending, with the extra attributes ``ivec``, ``jvec``,
        ``iarr`` and ``jarr``.

    Raises
    ------
    ValueError
        If *resolution* is not supported.

    See Also
    --------
    seagrid.grids.nasa_l3
    """
    return grids.nasa_l3(resolution).geometry


def setup_latlon_grid(ds: xr.Dataset, **kw: Any) -> pr.geometry.GridDefinition:
    """Create a pyresample grid definition from a dataset's ``lat``/``lon``.

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset with ``lat`` and ``lon`` coordinates.
    **kw
        Unused, accepted for compatibility.

    Returns
    -------
    pyresample.geometry.GridDefinition
        In the dataset's row order, with the extra attributes ``ivec``,
        ``jvec``, ``iarr`` and ``jarr``.

    See Also
    --------
    seagrid.grids.from_dataset
    """
    return grids.from_dataset(ds, lat="lat", lon="lon").geometry

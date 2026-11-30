"""Functions that build :class:`~seagrid.grids.Grid` objects.

Data sources never build grids by hand.  They use one of these factories, or
describe their grid in the settings and call :func:`from_settings`.

Attributes
----------
NASA_L3_COLUMNS : dict
    Number of columns of the NASA OBPG Level-3 mapped (equal-angle) grids for
    each nominal resolution.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import pyresample as pr
import xarray as xr

from seagrid.grids.grid import Grid

__all__ = [
    "NASA_L3_COLUMNS",
    "NAMED_GRIDS",
    "as_grid",
    "cbiomes_halfdeg",
    "from_area_def",
    "from_dataset",
    "from_settings",
    "nasa_l3",
    "regular_latlon",
]

NASA_L3_COLUMNS: dict[str, int] = {
    "1deg": 360,
    "18km": 2160,
    "9km": 4320,
    "4km": 8640,
    "2km": 17280,
    "1km": 34560,
}

_LAT_NAMES = ("lat", "latitude", "nav_lat", "lats", "y")
_LON_NAMES = ("lon", "longitude", "nav_lon", "lons", "x")


def _n_cells(lo: float, hi: float, step: float, what: str) -> int:
    n = (hi - lo) / step
    if n < 1 or not np.isclose(n, round(n), rtol=0, atol=1e-6):
        raise ValueError(
            f"{what} range {lo}..{hi} is not a whole number of {step}° cells"
        )
    return int(round(n))


def regular_latlon(
    dlat: float,
    dlon: float | None = None,
    *,
    lat_range: tuple[float, float] = (-90.0, 90.0),
    lon_range: tuple[float, float] = (-180.0, 180.0),
    lat_ascending: bool = True,
    name: str | None = None,
) -> Grid:
    """Build a regular latitude/longitude grid from its cell size and extent.

    Cell centres are half a cell inside the edges of the ranges, so a global
    1° grid has centres at -89.5 ... 89.5 and -179.5 ... 179.5.

    Parameters
    ----------
    dlat : float
        Cell height in degrees of latitude.
    dlon : float, optional
        Cell width in degrees of longitude.  Default: *dlat*.
    lat_range : (float, float), optional
        Southern and northern edge of the grid.  Default ``(-90, 90)``.
    lon_range : (float, float), optional
        Western and eastern edge of the grid.  Default ``(-180, 180)``.
    lat_ascending : bool, optional
        Order rows south to north (seagrid's convention, the default) or
        north to south.
    name : str, optional
        Grid name.  Default ``"regular_<dlat>x<dlon>"``.

    Returns
    -------
    Grid

    Raises
    ------
    ValueError
        If a range is not a whole number of cells.

    Examples
    --------
    >>> grid = regular_latlon(0.25, lat_range=(-80, 90))
    >>> grid.shape, float(grid.lat[0]), float(grid.lat[-1])
    ((680, 1440), -79.875, 89.875)
    """
    dlon = dlat if dlon is None else dlon
    ny = _n_cells(*lat_range, dlat, "latitude")
    nx = _n_cells(*lon_range, dlon, "longitude")
    lat = lat_range[0] + (np.arange(ny) + 0.5) * dlat
    lon = lon_range[0] + (np.arange(nx) + 0.5) * dlon
    if not lat_ascending:
        lat = lat[::-1]
    return Grid(lat, lon, name=name or f"regular_{dlat:g}x{dlon:g}")


def nasa_l3(resolution: str = "4km") -> Grid:
    """Build a NASA OBPG Level-3 mapped (equal-angle, global) grid.

    Used by MODIS, VIIRS, SeaWiFS, OLCI and OC-CCI mapped products.

    Parameters
    ----------
    resolution : {"1deg", "18km", "9km", "4km", "2km", "1km"}, optional
        Nominal resolution.  Default ``"4km"`` (8640 × 4320 cells).

    Returns
    -------
    Grid
        Latitude ascending, longitude -180 ... 180.

    Raises
    ------
    ValueError
        If *resolution* is not one of :data:`NASA_L3_COLUMNS`.

    Notes
    -----
    The files themselves store latitude descending; the sources flip it on
    open so that data and grid agree.

    Examples
    --------
    >>> nasa_l3("9km").shape
    (2160, 4320)
    """
    try:
        nx = NASA_L3_COLUMNS[resolution]
    except KeyError:
        raise ValueError(
            f"Unknown NASA L3 resolution {resolution!r}; "
            f"use one of {', '.join(NASA_L3_COLUMNS)}"
        ) from None
    step = 360.0 / nx
    return regular_latlon(step, name=f"nasa_l3_{resolution}")


def cbiomes_halfdeg() -> Grid:
    """Build the CBIOMES global 0.5° climatology grid (360 × 720 cells).

    Returns
    -------
    Grid
        Centres at -89.75 ... 89.75 and -179.75 ... 179.75.
    """
    return regular_latlon(0.5, name="cbiomes_halfdeg")


def from_dataset(
    ds: xr.Dataset | xr.DataArray,
    lat: str | None = None,
    lon: str | None = None,
    *,
    name: str | None = None,
) -> Grid:
    """Build the grid of an xarray Dataset or DataArray from its coordinates.

    Parameters
    ----------
    ds : xarray.Dataset or xarray.DataArray
        Object with latitude and longitude coordinates (or variables), either
        1-D or 2-D.
    lat, lon : str, optional
        Names of the latitude and longitude variables.  Default: the first of
        ``lat``, ``latitude``, ``nav_lat``, ``lats`` (and the ``lon``
        equivalents) that exists.
    name : str, optional
        Grid name.

    Returns
    -------
    Grid
        In the dataset's own row and column order.

    Raises
    ------
    KeyError
        If no latitude or longitude variable is found.
    """

    def find(given: str | None, candidates: Sequence[str], what: str) -> str:
        if given is not None:
            return given
        for cand in candidates:
            if cand in ds.coords or (isinstance(ds, xr.Dataset) and cand in ds):
                return cand
        raise KeyError(f"no {what} coordinate found; pass {what}= explicitly")

    lat_name = find(lat, _LAT_NAMES, "lat")
    lon_name = find(lon, _LON_NAMES, "lon")
    lat_values = np.asarray(ds[lat_name].values, dtype=float)
    lon_values = np.asarray(ds[lon_name].values, dtype=float)
    # Drop size-1 leading dimensions (e.g. a time axis on 2-D nav_lat).
    while lat_values.ndim > 2 and lat_values.shape[0] == 1:
        lat_values = lat_values[0]
        lon_values = lon_values[0]
    return Grid(lat_values, lon_values, name=name)


def from_area_def(
    area_def: pr.geometry.AreaDefinition,
    *,
    lat_ascending: bool = True,
    name: str | None = None,
) -> Grid:
    """Build a grid from a pyresample area definition.

    Parameters
    ----------
    area_def : pyresample.geometry.AreaDefinition
        The area.  A plain latitude/longitude projection gives a rectilinear
        grid; any other projection gives a curvilinear grid that keeps
        *area_def* (rows north to south, as in pyresample).
    lat_ascending : bool, optional
        For a latitude/longitude area: order rows south to north (default)
        or keep pyresample's north-to-south order.
    name : str, optional
        Grid name.  Default: ``area_def.area_id``.

    Returns
    -------
    Grid
    """
    name = name or getattr(area_def, "area_id", None)
    lons, lats = area_def.get_lonlats()
    is_longlat = bool(area_def.crs.is_geographic)
    if is_longlat:
        lat = lats[:, 0]
        lon = lons[0, :]
        if lat_ascending and lat[0] > lat[-1]:
            lat = lat[::-1]
        return Grid(lat, lon, name=name, area_def=area_def)
    return Grid(lats, lons, name=name, area_def=area_def)


#: Grids that can be referred to by name in the settings (``grid = "<name>"``).
NAMED_GRIDS: dict[str, Callable[[], Grid]] = {
    "cbiomes_halfdeg": cbiomes_halfdeg,
    **{f"nasa_l3_{res}": functools.partial(nasa_l3, res) for res in NASA_L3_COLUMNS},
}


def from_settings(spec: str | Mapping[str, Any]) -> Grid:
    """Build a grid from a settings entry.

    A source's settings section describes its grid with a ``grid`` key in one
    of three forms:

    - a name from :data:`NAMED_GRIDS`::

          grid = "nasa_l3_4km"

    - a regular latitude/longitude grid::

          grid = { dlat = 0.05, lat_range = [-90, 90], lon_range = [-180, 180] }

    - a pyresample area definition, with the arguments of
      :func:`pyresample.create_area_def`::

          grid = { projection = "EPSG:3413", shape = [448, 304],
                   area_extent = [-3850000, -5350000, 3750000, 5850000] }

    Parameters
    ----------
    spec : str or mapping
        The ``grid`` entry.

    Returns
    -------
    Grid

    Raises
    ------
    ValueError
        If *spec* is not one of the forms above.

    Examples
    --------
    >>> from_settings("nasa_l3_9km").shape
    (2160, 4320)
    >>> from_settings({"dlat": 1.0}).shape
    (180, 360)
    """
    if isinstance(spec, str):
        try:
            return NAMED_GRIDS[spec.lower()]()
        except KeyError:
            raise ValueError(
                f"Unknown grid name {spec!r}; use one of {', '.join(NAMED_GRIDS)}"
            ) from None
    params = {str(k).lower(): v for k, v in dict(spec).items()}
    name = params.pop("name", None)
    if "dlat" in params:
        for key in ("lat_range", "lon_range"):
            if key in params:
                params[key] = tuple(params[key])
        return regular_latlon(name=name, **params)
    if "projection" in params:
        lat_ascending = params.pop("lat_ascending", True)
        for key in ("shape", "area_extent", "resolution", "center", "radius"):
            if key in params and isinstance(params[key], list):
                params[key] = tuple(params[key])
        area = pr.create_area_def(name or "seagrid_area", **params)
        return from_area_def(area, lat_ascending=lat_ascending, name=name)
    raise ValueError(
        "grid settings need a grid name, a 'dlat' key, or a pyresample "
        f"'projection' key; got {sorted(params)}"
    )


def as_grid(obj: Any, *, lat: str | None = None, lon: str | None = None) -> Grid:
    """Return *obj* as a :class:`Grid`, whatever kind of grid description it is.

    Parameters
    ----------
    obj : Grid, pyresample geometry, xarray.Dataset, xarray.DataArray or source
        A :class:`Grid` (returned as is); a
        :class:`pyresample.geometry.AreaDefinition`; a
        :class:`pyresample.geometry.GridDefinition` or anything else with 2-D
        ``lats``/``lons`` (rectilinear ones become 1-D grids); an xarray
        object (see :func:`from_dataset`); a grid name from
        :data:`NAMED_GRIDS`; or a data source (its ``grid()``).
    lat, lon : str, optional
        Coordinate names, for xarray objects.

    Returns
    -------
    Grid

    Raises
    ------
    TypeError
        If *obj* describes no grid.

    Examples
    --------
    >>> import numpy as np, pyresample as pr
    >>> lons, lats = np.meshgrid(np.arange(-179.5, 180), np.arange(-89.5, 90))
    >>> as_grid(pr.geometry.GridDefinition(lons=lons, lats=lats)).is_regular
    True
    """
    if isinstance(obj, Grid):
        return obj
    if isinstance(obj, str):
        return from_settings(obj)
    if isinstance(obj, pr.geometry.AreaDefinition):
        return from_area_def(obj)
    if isinstance(obj, xr.Dataset | xr.DataArray):
        return from_dataset(obj, lat=lat, lon=lon)
    if callable(getattr(obj, "grid", None)):
        return as_grid(obj.grid())
    if hasattr(obj, "lats") and hasattr(obj, "lons"):
        lats = np.asarray(obj.lats, dtype=float)
        lons = np.asarray(obj.lons, dtype=float)
        if (
            lats.ndim == 2
            and np.array_equal(lats, np.broadcast_to(lats[:, :1], lats.shape))
            and np.array_equal(lons, np.broadcast_to(lons[:1, :], lons.shape))
        ):
            return Grid(lats[:, 0], lons[0, :])
        return Grid(lats, lons)
    raise TypeError(f"cannot make a seagrid Grid from {type(obj).__name__}")

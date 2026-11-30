"""Land masks, distance from land and cell areas on any :class:`~seagrid.grids.Grid`.

Examples
--------
>>> import numpy as np
>>> from seagrid import geospatial, grids
>>> grid = grids.regular_latlon(10.0)
>>> land = grid.data_array(grid.lons > 150, name="land")
>>> dist = geospatial.distance_from_land(land)
>>> float(dist.sel(lat=5, lon=165))               # on land
0.0
>>> round(float(dist.sel(lat=5, lon=-175)))        # 10° east, across 180°, in km
1108
>>> round(float(dist.sel(lat=5, lon=135)))         # 20° west
2215
"""

from __future__ import annotations

from typing import Any

import numpy as np
import xarray as xr
from numpy.typing import ArrayLike, NDArray
from scipy import ndimage
from scipy.spatial import cKDTree

from seagrid.grids import Grid, as_grid
from seagrid.grids.metrics import chord_to_distance, unit_vectors

__all__ = [
    "area_weighted_mask",
    "cell_area",
    "distance_from_land",
    "distance_from_land_ds",
    "global_land_mask",
    "distance_to_mask",
    "fill_nearest",
    "landmask",
    "landmask_from_elevation",
    "landmask_from_flags",
    "landmask_from_kmt",
    "rasterize",
    "sample_nearest",
]

#: GHRSST L4 ``mask`` bit for land (``flag_masks = [1, 2, 4, 8, 16]``,
#: "water land optional_lake_surface sea_ice optional_river_surface").
GHRSST_LAND_BIT = 2


def _grid_of(obj: Any, grid: Any) -> Grid:
    if grid is not None:
        return as_grid(grid)
    if isinstance(obj, xr.DataArray | xr.Dataset):
        return as_grid(obj)
    raise ValueError("pass grid= for a plain array")


def landmask(
    elevation: ArrayLike | xr.DataArray, remove_islands: bool = False, keep: int = 6
) -> NDArray[np.bool_] | xr.DataArray:
    """Return a land mask (True on land) from elevation or bathymetry.

    Parameters
    ----------
    elevation : array_like or xarray.DataArray
        Elevation in metres, positive above sea level (GEBCO convention).
    remove_islands : bool, optional
        Keep only the *keep* largest connected land masses.  Default False.
    keep : int, optional
        Number of land masses kept by *remove_islands*.  Default 6.

    Returns
    -------
    numpy.ndarray or xarray.DataArray
        Boolean, the same type and shape as *elevation*.
    """
    values = np.asarray(elevation)
    mask = values > 0
    if remove_islands:
        labels, n = ndimage.label(mask)
        if n > keep:
            sizes = np.bincount(labels.ravel())[1:]
            largest = np.argsort(sizes)[::-1][:keep] + 1
            mask = np.isin(labels, largest)
    if isinstance(elevation, xr.DataArray):
        return elevation.copy(data=mask).rename("landmask")
    return mask


def distance_from_land(
    land: ArrayLike | xr.DataArray, grid: Any = None, *, units: str = "km"
) -> NDArray[np.float64] | xr.DataArray:
    """Return the great-circle distance from every cell to the nearest land cell.

    Distances are between cell centres on the sphere, so they are correct at
    the antimeridian and near the poles.

    Parameters
    ----------
    land : array_like or xarray.DataArray
        Boolean land mask (True on land), e.g. from :func:`landmask`.
    grid : Grid or pyresample geometry, optional
        Grid of *land*.  Default: from the DataArray's coordinates.
    units : {"km", "m"}, optional
        Default ``"km"``.

    Returns
    -------
    numpy.ndarray or xarray.DataArray
        Distance; 0 on land.  A DataArray if *land* is one.

    Raises
    ------
    ValueError
        If there is no land, or *units* is unknown.
    """
    if units not in ("km", "m"):
        raise ValueError(f"units must be 'km' or 'm', got {units!r}")
    g = _grid_of(land, grid)
    mask = np.asarray(land, dtype=bool)
    if mask.shape != g.shape:
        raise ValueError(f"mask shape {mask.shape} does not match the grid {g.shape}")
    if not mask.any():
        raise ValueError("the mask has no land")
    dist = distance_to_mask(g.lons, g.lats, mask)
    if units == "km":
        dist /= 1000.0
    if isinstance(land, xr.DataArray):
        return (
            land.copy(data=dist)
            .rename("distance_from_land")
            .assign_attrs(units=units, long_name="distance from land")
        )
    return dist


def distance_to_mask(
    lons: ArrayLike, lats: ArrayLike, mask: ArrayLike
) -> NDArray[np.float64]:
    """Return the great-circle distance in metres from every cell to the mask.

    Only mask cells next to a cell outside the mask (8 neighbours, with the
    last axis periodic) are searched, since any other mask cell is farther
    away.  The search is a KD-tree of unit vectors, so it is exact on
    curvilinear grids and across the antimeridian.

    Parameters
    ----------
    lons, lats : array_like
        Cell-centre coordinates in degrees, the shape of *mask*.
    mask : array_like
        Boolean, 2-D: True on the cells distances are measured to (land).

    Returns
    -------
    numpy.ndarray
        Distance in metres; 0 inside the mask.

    Raises
    ------
    ValueError
        If the mask is empty.

    Examples
    --------
    >>> import numpy as np
    >>> lons, lats = np.meshgrid([0.0, 1.0, 2.0], [0.0])
    >>> distance_to_mask(lons, lats, [[True, False, False]]).round(-3) / 1000
    array([[  0., 111., 222.]])
    """
    m = np.asarray(mask, dtype=bool)
    if not m.any():
        raise ValueError("the mask is empty")
    lons = np.broadcast_to(np.asarray(lons, dtype="float64"), m.shape)
    lats = np.broadcast_to(np.asarray(lats, dtype="float64"), m.shape)
    outside = ~m
    dist = np.zeros(m.shape)
    if not outside.any():
        return dist
    padded = np.pad(outside, ((1, 1), (1, 1)), mode="wrap")
    padded[0], padded[-1] = False, False  # rows are not periodic
    near = ndimage.binary_dilation(padded, structure=np.ones((3, 3), bool))
    edge = m & near[1:-1, 1:-1]
    tree = cKDTree(unit_vectors(lons[edge], lats[edge]))
    chord, _ = tree.query(unit_vectors(lons[outside], lats[outside]), workers=-1)
    dist[outside] = chord_to_distance(chord)
    return dist


def landmask_from_kmt(grid: xr.Dataset, k: int = 1) -> xr.DataArray:
    """Return the land mask of a model grid from its number of ocean levels.

    Parameters
    ----------
    grid : xarray.Dataset
        A model grid definition (e.g. ``glorys.grid_definition()``) with
        ``kmt``, the number of ocean levels in each column (0 on land), on
        ``(y, x)``, and ``lon``/``lat`` coordinates.
    k : int, optional
        1-based model level.  Default 1 (the surface): land is ``kmt == 0``.
        Deeper, the sea floor counts as land too: ``kmt < k``.

    Returns
    -------
    xarray.DataArray
        Boolean ``(y, x)``, True on land, with the grid's ``lon``/``lat``.

    Raises
    ------
    ValueError
        If *k* is below 1.

    Examples
    --------
    >>> import xarray as xr
    >>> grid = xr.Dataset({"kmt": (("y", "x"), [[0, 2, 5]])})
    >>> landmask_from_kmt(grid, k=3).values
    array([[ True,  True, False]])
    """
    if k < 1:
        raise ValueError(f"k is a 1-based level, got {k}")
    kmt = grid["kmt"]
    if "t" in kmt.dims:
        kmt = kmt.isel(t=0, drop=True)
    kmt = kmt.transpose("y", "x")
    mask = (kmt.astype("int32") < k).compute()
    mask = mask.assign_coords(
        {c: grid[c].compute() for c in ("lon", "lat") if c in grid.coords}
    )
    mask.name = "landmask"
    mask.attrs = {
        "long_name": "land mask",
        "level": int(k),
        "description": "True where the column has fewer than `level` ocean levels",
    }
    return mask


def rasterize(
    polygons: Any, grid: Any, values: ArrayLike | None = None, fill: int = 0
) -> xr.DataArray:
    """Return the polygon that contains each cell centre of *grid*.

    Parameters
    ----------
    polygons : sequence of shapely geometries
        Polygons or multipolygons in longitude/latitude degrees
        (-180–180).  Where they overlap, the later one wins.
    grid : Grid or anything :func:`seagrid.grids.as_grid` accepts
        The target grid; its longitudes may be in any range.
    values : array_like of int, optional
        Value of each polygon.  Default ``1, 2, ..., len(polygons)``.
    fill : int, optional
        Value of cells in no polygon.  Default 0.

    Returns
    -------
    xarray.DataArray
        int16 on *grid*.

    Examples
    --------
    >>> from shapely.geometry import box
    >>> from seagrid import grids
    >>> out = rasterize([box(-180, -90, 0, 90), box(0, 0, 180, 90)],
    ...                 grids.regular_latlon(90.0))
    >>> out.values.tolist()
    [[1, 1, 0, 0], [1, 1, 2, 2]]
    """
    import shapely

    g = as_grid(grid)
    vals = (
        np.arange(1, len(polygons) + 1)
        if values is None
        else np.asarray(values, dtype="int64")
    )
    out = np.full(g.shape, fill, dtype="int16")
    for geom, value in zip(polygons, vals, strict=True):
        shapely.prepare(geom)
        x0, y0, x1, y1 = geom.bounds
        if g.is_rectilinear:
            lon = (g.lon + 180.0) % 360.0 - 180.0
            j = np.flatnonzero((g.lat >= y0) & (g.lat <= y1))
            i = np.flatnonzero((lon >= x0) & (lon <= x1))
            if not (j.size and i.size):
                continue
            for rows in np.array_split(j, max(1, j.size // 256)):
                inside = shapely.contains_xy(
                    geom, lon[i][None, :], g.lat[rows][:, None]
                )
                block = out[np.ix_(rows, i)]
                block[inside] = value
                out[np.ix_(rows, i)] = block
        else:
            lons = (g.lons + 180.0) % 360.0 - 180.0
            cand = (g.lats >= y0) & (g.lats <= y1) & (lons >= x0) & (lons <= x1)
            jj, ii = np.nonzero(cand)
            for part in np.array_split(
                np.arange(jj.size), max(1, jj.size // 1_000_000)
            ):
                if part.size == 0:
                    continue
                pj, pi = jj[part], ii[part]
                inside = shapely.contains_xy(geom, lons[pj, pi], g.lats[pj, pi])
                out[pj[inside], pi[inside]] = value
    return g.data_array(out, name="region")


def fill_nearest(
    values: ArrayLike,
    lons: ArrayLike,
    lats: ArrayLike,
    where: ArrayLike,
    empty: int = 0,
) -> NDArray[Any]:
    """Fill cells from the nearest cell that has a value.

    Parameters
    ----------
    values : array_like
        2-D field; *empty* marks cells without a value.
    lons, lats : array_like
        Cell-centre coordinates in degrees, the shape of *values*.
    where : array_like of bool
        The cells to fill if they are empty (e.g. the ocean); other cells
        are left as they are.
    empty : int, optional
        The value of empty cells.  Default 0.

    Returns
    -------
    numpy.ndarray
        A copy of *values* with the empty cells in *where* set to the value
        of the nearest (great-circle) non-empty cell.

    Examples
    --------
    >>> lons, lats = np.meshgrid([0.0, 1.0, 2.0, 3.0], [0.0])
    >>> fill_nearest([[5, 0, 0, 7]], lons, lats, [[True, True, True, False]])
    array([[5, 5, 7, 7]])
    """
    vals = np.array(values)
    has = vals != empty
    todo = np.asarray(where, dtype=bool) & ~has
    if not todo.any() or not has.any():
        return vals
    lons = np.broadcast_to(np.asarray(lons, dtype="float64"), vals.shape)
    lats = np.broadcast_to(np.asarray(lats, dtype="float64"), vals.shape)
    # Only cells with a value next to an empty cell can be the nearest.
    padded = np.pad(~has, ((1, 1), (1, 1)), mode="wrap")
    padded[0], padded[-1] = False, False
    near = ndimage.binary_dilation(padded, structure=np.ones((3, 3), bool))
    edge = has & near[1:-1, 1:-1]
    tree = cKDTree(unit_vectors(lons[edge], lats[edge]))
    _, idx = tree.query(unit_vectors(lons[todo], lats[todo]), workers=-1)
    vals[todo] = vals[edge][idx]
    return vals


def landmask_from_flags(
    mask: ArrayLike, bit: int = GHRSST_LAND_BIT
) -> NDArray[np.bool_]:
    """Return a land mask from a bit-flag variable such as the GHRSST L4 ``mask``.

    Parameters
    ----------
    mask : array_like
        Flag values.  Missing values (NaN) count as not land.
    bit : int, optional
        The land bit.  Default 2, the GHRSST L4 land flag (lakes, bit 4,
        are not land, as in GEBCO, where a lake surface below sea level is
        not land either).

    Returns
    -------
    numpy.ndarray
        Boolean, True where the bit is set.

    Examples
    --------
    >>> landmask_from_flags([1, 2, 4, 10, np.nan])
    array([False,  True, False,  True, False])
    """
    arr = np.asarray(mask, dtype="float64")
    flags = np.where(np.isfinite(arr), arr, 0).astype("int64")
    return (flags & int(bit)) > 0


def sample_nearest(
    field: ArrayLike, lat: ArrayLike, lon: ArrayLike, grid: Any
) -> NDArray[Any]:
    """Return the value of the nearest cell of a regular lat/lon field on *grid*.

    Parameters
    ----------
    field : array_like
        2-D ``(lat, lon)`` field.
    lat, lon : array_like
        Its 1-D cell centres, ascending, longitude in -180–180.
    grid : Grid or anything :func:`seagrid.grids.as_grid` accepts
        Target grid; any longitude range.

    Returns
    -------
    numpy.ndarray
        The field on *grid* (the dtype of *field*).

    Examples
    --------
    >>> from seagrid import grids
    >>> field = np.array([[1, 2], [3, 4]])
    >>> sample_nearest(field, [-45.0, 45.0], [-90.0, 90.0],
    ...                grids.regular_latlon(90.0)).tolist()
    [[1, 1, 2, 2], [3, 3, 4, 4]]
    """
    g = as_grid(grid)
    values = np.asarray(field)
    clat = np.asarray(lat, dtype="float64")
    clon = np.asarray(lon, dtype="float64")
    if g.is_rectilinear:
        j = _nearest_index(clat, g.lat)
        i = _nearest_index(clon, (g.lon + 180.0) % 360.0 - 180.0)
        return values[np.ix_(j, i)]
    out = np.empty(g.shape, dtype=values.dtype)
    for row in range(g.shape[0]):
        j = _nearest_index(clat, g.lats[row])
        i = _nearest_index(clon, (g.lons[row] + 180.0) % 360.0 - 180.0)
        out[row] = values[j, i]
    return out


def _nearest_index(centres: NDArray[np.float64], points: NDArray[np.float64]) -> Any:
    """Index of the nearest of the sorted 1-D *centres* for each of *points*."""
    idx = np.clip(np.searchsorted(centres, points), 1, centres.size - 1)
    left = centres[idx - 1]
    right = centres[idx]
    return np.where(np.abs(points - left) <= np.abs(right - points), idx - 1, idx)


def landmask_from_elevation(
    elevation: xr.DataArray, grid: Any, *, threshold: float = 0.5
) -> xr.DataArray:
    """Return a land mask on *grid* from a high-resolution elevation field.

    The elevation (e.g. GEBCO's 15 arc-second grid) is reduced to the land
    fraction of blocks about the size of a cell of *grid* (one pass over
    the field with dask, so it never has to fit in memory), and each cell
    of *grid* takes the block nearest to its centre.  A cell is land when
    the fraction is above *threshold*.  When the cell size of *grid* is a
    whole multiple of the elevation's and the cells line up (all regular
    seagrid grids on GEBCO), the blocks are exactly the cells.

    Parameters
    ----------
    elevation : xarray.DataArray
        Elevation in metres, positive up, on 1-D ``lat`` and ``lon``
        (regular, ascending; may be dask-backed).
    grid : Grid or anything :func:`seagrid.grids.as_grid` accepts
        The grid of the mask.
    threshold : float, optional
        Land fraction above which a cell is land.  Default 0.5.

    Returns
    -------
    xarray.DataArray
        Boolean on *grid*, True on land.

    Examples
    --------
    >>> import numpy as np, xarray as xr
    >>> from seagrid import grids
    >>> lat = np.arange(-89.75, 90, 0.5)
    >>> lon = np.arange(-179.75, 180, 0.5)
    >>> elev = xr.DataArray(
    ...     np.where(lon > 0, 100.0, -100.0)[None, :].repeat(lat.size, 0),
    ...     coords={"lat": lat, "lon": lon}, dims=("lat", "lon"))
    >>> land = landmask_from_elevation(elev, grids.regular_latlon(10.0))
    >>> land.sel(lat=5, lon=[-5, 5]).values.tolist()
    [False, True]
    """
    g = as_grid(grid)
    elevation = elevation.transpose("lat", "lon")
    for dim in ("lat", "lon"):
        if elevation[dim].values[0] > elevation[dim].values[-1]:
            elevation = elevation.isel({dim: slice(None, None, -1)})
    lat = np.asarray(elevation["lat"], dtype="float64")
    step = float(abs(lat[1] - lat[0]))
    if g.resolution is not None:
        cell = min(g.resolution)
    else:
        # Cell size in degrees from the spacing of neighbouring centres.
        dlat = np.abs(np.diff(g.lats, axis=0))
        dlon = np.abs((np.diff(g.lons, axis=1) + 180.0) % 360.0 - 180.0)
        dlon = dlon * np.cos(np.deg2rad(g.lats[:, 1:]))
        cell = float(min(np.nanmedian(dlat), np.nanmedian(dlon)))
    f = max(1, int(round(cell / step)))
    land = elevation > 0
    if f > 1:
        if land.chunks is not None:
            rows = max(f, (2048 // f) * f)
            land = land.chunk({"lat": rows, "lon": -1})
        frac = land.coarsen(lat=f, lon=f, boundary="trim").mean()  # type: ignore[attr-defined]
        land = frac > threshold
    coarse = np.asarray(land.compute())
    values = sample_nearest(coarse, land["lat"].values, land["lon"].values, g)
    out = g.data_array(values, name="landmask")
    out.attrs = {
        "long_name": "land mask",
        "description": (
            f"True where more than {threshold:g} of the cell is above sea level"
        ),
    }
    return out


def distance_from_land_ds(ds: xr.Dataset, roll: int | bool = False) -> NDArray[Any]:
    """Return :func:`distance_from_land` of ``ds.landmask`` in km (the 2.x name).

    *roll* is ignored: distances on the sphere need no shift at the
    antimeridian.
    """
    return np.asarray(distance_from_land(ds["landmask"]))


def cell_area(grid: Any, units: str = "m2") -> xr.DataArray:
    """Return the area of every cell of a grid.

    Parameters
    ----------
    grid : Grid or pyresample geometry
    units : {"m2", "km2"}, optional
        Default ``"m2"``.

    Returns
    -------
    xarray.DataArray

    Examples
    --------
    >>> from seagrid import grids
    >>> area = cell_area(grids.cbiomes_halfdeg(), units="km2")
    >>> round(float(area.sum()) / 1e6)   # million km², the whole sphere
    510
    """
    if units not in ("m2", "km2"):
        raise ValueError(f"units must be 'm2' or 'km2', got {units!r}")
    g = as_grid(grid)
    area = g.area / (1e6 if units == "km2" else 1.0)
    return g.data_array(
        area, name="area", attrs={"units": units, "long_name": "cell area"}
    )


def area_weighted_mask(grid: Any, seed: int = 12345) -> xr.DataArray:
    """Return a random mask whose density in each row is proportional to cell area.

    Sampling the cells of a latitude/longitude grid where the mask is True
    gives each part of the globe a weight proportional to its area.

    Parameters
    ----------
    grid : Grid or pyresample geometry
        A rectilinear grid.
    seed : int, optional
        Seed of the random generator.  Default 12345 (as in 2.x).

    Returns
    -------
    xarray.DataArray
        Boolean.
    """
    g = as_grid(grid)
    if not g.is_rectilinear:
        raise ValueError("area_weighted_mask needs a rectilinear grid")
    ny, nx = g.shape
    row_area = g.area[:, 0]
    ratio = (row_area / row_area.max() * nx).astype(int)
    rng = np.random.default_rng(seed)
    mask = np.zeros(g.shape, dtype=bool)
    for row, n in enumerate(ratio):
        cols = np.arange(nx)
        rng.shuffle(cols)
        mask[row, cols[: n + 1]] = True
    return g.data_array(mask, name="areamask")


def global_land_mask(grid: Any = None) -> xr.DataArray:
    """Return a land mask from the optional ``global-land-mask`` package.

    Parameters
    ----------
    grid : Grid or pyresample geometry, optional
        Default: the CBIOMES 0.5° grid.

    Returns
    -------
    xarray.DataArray
        True on land.

    Raises
    ------
    ImportError
        If ``global-land-mask`` is not installed.
    """
    try:
        from global_land_mask import globe
    except ImportError as err:
        raise ImportError(
            "global_land_mask needs the 'global-land-mask' package: "
            "uv add global-land-mask"
        ) from err
    from seagrid.grids import cbiomes_halfdeg

    g = cbiomes_halfdeg() if grid is None else as_grid(grid)
    return g.data_array(globe.is_land(g.lats, g.lons), name="landmask")

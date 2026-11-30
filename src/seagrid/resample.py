"""Resample gridded data from one :class:`~seagrid.grids.Grid` to another.

Two methods, both from pyresample:

``"bin"``
    Every source cell is put in the target cell that contains its centre,
    and the target value is a statistic (mean, sum, count, min, max) of the
    finite source values in it (:class:`pyresample.bucket.BucketResampler`).
    Use it from a finer to a coarser grid.
``"nearest"``
    Every target cell takes the value of the nearest source cell within a
    search radius (:func:`pyresample.kd_tree.resample_nearest`).  Use it from
    a coarser to a finer grid, or for categorical fields.

The main entry point is :func:`regrid`, which works on xarray objects and
keeps leading dimensions such as ``time`` or ``depth``.  Data sources offer
the same as :meth:`seagrid.sources.DataSource.regrid`::

    from seagrid import grids, ostia

    sst = ostia.regrid(grids.cbiomes_halfdeg(), "2010-06-01")

Examples
--------
>>> import numpy as np, xarray as xr
>>> from seagrid import grids
>>> from seagrid.resample import regrid
>>> fine = grids.regular_latlon(1.0)
>>> da = fine.data_array(np.ones(fine.shape), name="chl")
>>> regrid(da, grids.regular_latlon(10.0)).shape
(18, 36)
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pyresample as pr
import xarray as xr
from numpy.typing import ArrayLike, NDArray
from scipy.spatial import cKDTree as KDTree

from seagrid.grids import Grid, as_grid
from seagrid.grids.metrics import EARTH_RADIUS
from seagrid.sources.base import add_history

if TYPE_CHECKING:
    from pyresample.bucket import BucketResampler

__all__ = ["BinResampler", "coarsegrid", "kdquery", "nearest", "regrid"]

log = logging.getLogger("seagrid.resample")

Method = Literal["bin", "nearest"]
Stat = Literal["mean", "sum", "count", "min", "max"]
_STATS = ("mean", "sum", "count", "min", "max")

#: Chunk size of the dask arrays handed to pyresample's bucket resampler.
_CHUNK = 2048


def default_radius(grid: Grid) -> float:
    """Return a search radius for nearest-neighbour lookups on *grid*, in metres.

    One and a half times the largest cell diagonal (at the equator for
    regular grids), so that every target cell finds a neighbour inside the
    grid but not across large gaps.

    Parameters
    ----------
    grid : Grid

    Returns
    -------
    float
    """
    if grid.resolution is not None:
        step = max(grid.resolution)
        return float(1.5 * np.radians(step) * EARTH_RADIUS * np.sqrt(2))
    return float(1.5 * np.nanmax(np.hypot(grid.dx, grid.dy)))


class BinResampler:
    """Bin data from a source grid onto a target grid, reusing the bin indices.

    The cell that each source cell falls into is computed once, so applying
    the resampler to many fields on the same grids (every day of a time
    series) is cheap.  With a target :attr:`~seagrid.grids.Grid.area_def`
    (regular or projected grids) this is pyresample's
    :class:`~pyresample.bucket.BucketResampler`; for curvilinear targets each
    source cell goes to the target cell with the nearest centre.

    Parameters
    ----------
    source, target : Grid or pyresample geometry
        Grids of the input data and of the result (see
        :func:`seagrid.grids.as_grid`).

    Examples
    --------
    >>> import numpy as np
    >>> from seagrid import grids
    >>> rs = BinResampler(grids.regular_latlon(1.0), grids.regular_latlon(30.0))
    >>> data = np.ones(rs.source.shape)
    >>> rs.average(data).shape, int(rs.count(data).max())
    ((6, 12), 900)
    """

    def __init__(self, source: Any, target: Any) -> None:
        self.source = as_grid(source)
        self.target = as_grid(target)
        self._bucket: BucketResampler | None = None
        self._index: NDArray[np.int_] | None = None
        if self.target.area_def is not None:
            self._bucket = self._make_bucket()
        else:
            j, i, _ = self.target.nearest(self.source.lons, self.source.lats)
            self._index = np.where(j >= 0, j * self.target.shape[1] + i, -1)

    def _make_bucket(self) -> BucketResampler:
        import dask.array as da
        from pyresample.bucket import BucketResampler

        area = self.target.area_def
        src = self.source
        if src.is_rectilinear:
            lon_vec, lat_vec = src.lon, src.lat
            lons = da.broadcast_to(da.from_array(lon_vec)[None, :], src.shape)
            lats = da.broadcast_to(da.from_array(lat_vec)[:, None], src.shape)
        else:
            lons, lats = da.from_array(src.lons), da.from_array(src.lats)
        lons = lons.rechunk(_CHUNK)
        lats = lats.rechunk(_CHUNK)
        if area is not None and area.crs.is_geographic:
            # The area only covers its own longitude range: wrap into it.
            west = area.area_extent[0]
            lons = (lons - west) % 360.0 + west
        return BucketResampler(area, lons, lats)

    def _check(self, data: ArrayLike) -> NDArray[np.float64]:
        arr = np.asarray(data, dtype=float)
        if arr.shape != self.source.shape:
            raise ValueError(
                f"data shape {arr.shape} does not match the source grid "
                f"{self.source.shape}"
            )
        return arr

    def _bucket_stat(self, name: str, arr: NDArray[np.float64]) -> NDArray[Any]:
        import dask.array as da

        assert self._bucket is not None
        darr = da.from_array(arr, chunks=_CHUNK)
        if name == "count":
            out = self._bucket.get_sum(da.isfinite(darr).astype(float))
        elif name == "sum":
            out = self._bucket.get_sum(darr, skipna=True)
        elif name == "mean":
            out = self._bucket.get_average(darr, skipna=True)
        elif name == "min":
            out = self._bucket.get_min(darr, skipna=True)
        else:
            # get_max ignores skipna (pyresample 1.35): NaN in a bucket wins.
            out = -self._bucket.get_min(-darr, skipna=True)
        return self.target.from_area_order(np.asarray(out.compute(), dtype=float))

    def _index_stat(self, name: str, arr: NDArray[np.float64]) -> NDArray[Any]:
        assert self._index is not None
        size = self.target.size
        idx = self._index.ravel()
        vals = arr.ravel()
        ok = (idx >= 0) & np.isfinite(vals)
        count = np.bincount(idx[ok], minlength=size).astype(float)
        if name == "count":
            out = count
        elif name in ("sum", "mean"):
            out = np.bincount(idx[ok], weights=vals[ok], minlength=size)
            if name == "mean":
                with np.errstate(invalid="ignore", divide="ignore"):
                    out = out / count
        else:
            fill = np.inf if name == "min" else -np.inf
            out = np.full(size, fill)
            (np.fmin if name == "min" else np.fmax).at(out, idx[ok], vals[ok])
            out[count == 0] = np.nan
        if name == "sum":
            out[count == 0] = np.nan
        return out.reshape(self.target.shape)

    def stat(self, data: ArrayLike, stat: Stat = "mean") -> NDArray[np.float64]:
        """Return a statistic of the finite source values in each target cell.

        Parameters
        ----------
        data : array_like
            Field on the source grid, in the source grid's order.
        stat : {"mean", "sum", "count", "min", "max"}, optional
            Default ``"mean"``.

        Returns
        -------
        numpy.ndarray
            Field on the target grid; NaN in cells without finite source
            values (0 for ``"count"``).

        Raises
        ------
        ValueError
            If *stat* is unknown or *data* has the wrong shape.
        """
        if stat not in _STATS:
            raise ValueError(f"stat must be one of {_STATS}, got {stat!r}")
        arr = self._check(data)
        if self._bucket is not None:
            out = self._bucket_stat(stat, arr)
            if stat == "count":
                out = np.nan_to_num(out)
            return out
        return self._index_stat(stat, arr)

    def average(self, data: ArrayLike, fill: bool = False) -> NDArray[np.float64]:
        """Return the mean of the finite source values in each target cell.

        Parameters
        ----------
        data : array_like
            Field on the source grid.
        fill : bool, optional
            Fill target cells that got no value with the nearest source
            value (within :func:`default_radius` of the source grid).
            Default False.

        Returns
        -------
        numpy.ndarray
        """
        out = self.stat(data, "mean")
        if fill and np.isnan(out).any():
            near = nearest(data, self.source, self.target)
            out = np.where(np.isnan(out), near, out)
        return out

    def count(self, data: ArrayLike) -> NDArray[np.float64]:
        """Return the number of finite source values in each target cell."""
        return self.stat(data, "count")

    def sum(self, data: ArrayLike) -> NDArray[np.float64]:
        """Return the sum of the finite source values in each target cell."""
        return self.stat(data, "sum")


def _geometry(grid: Grid) -> tuple[Any, bool]:
    """Return the cheapest pyresample geometry of *grid*, and whether it is an area."""
    if grid.area_def is not None:
        return grid.area_def, True
    return grid.geometry, False


def nearest(
    data: ArrayLike,
    source: Any,
    target: Any,
    radius_of_influence: float | None = None,
    fill_value: float | None = np.nan,
) -> NDArray[Any]:
    """Resample a field by nearest neighbour.

    Parameters
    ----------
    data : array_like
        Field on the *source* grid, in the source grid's order.
    source, target : Grid or pyresample geometry
        Grids (see :func:`seagrid.grids.as_grid`).
    radius_of_influence : float, optional
        Search radius in metres.  Default :func:`default_radius` of the
        source grid.
    fill_value : float or None, optional
        Value of target cells without a neighbour.  Default NaN (integer
        data is then returned as float).  None returns a masked array.

    Returns
    -------
    numpy.ndarray
        Field on the target grid, in the target grid's order.
    """
    src = as_grid(source)
    tgt = as_grid(target)
    arr = np.asarray(data)
    if arr.shape != src.shape:
        raise ValueError(
            f"data shape {arr.shape} does not match the source grid {src.shape}"
        )
    if fill_value is not None and np.isnan(fill_value) and arr.dtype.kind in "iub":
        arr = arr.astype(float)
    src_geo, src_area = _geometry(src)
    tgt_geo, tgt_area = _geometry(tgt)
    if src_area:
        arr = src.to_area_order(arr)
    radius = default_radius(src) if radius_of_influence is None else radius_of_influence
    out = pr.kd_tree.resample_nearest(
        src_geo, arr, tgt_geo, radius_of_influence=radius, fill_value=fill_value
    )
    return tgt.from_area_order(out) if tgt_area else out


def _grid_dims(da: xr.DataArray, grid: Grid) -> tuple[str, str] | None:
    """Return the two dimensions of *da* that span *grid*, or None."""
    if da.ndim >= 2 and tuple(da.shape[-2:]) == grid.shape:
        return str(da.dims[-2]), str(da.dims[-1])
    return None


def _regrid_array(
    da: xr.DataArray,
    target: Grid,
    dims: tuple[str, str],
    func: Any,
    label: str,
) -> xr.DataArray:
    lead_dims = [d for d in da.dims if d not in dims]
    da = da.transpose(*lead_dims, *dims)
    arr = np.asarray(da.values)
    lead_shape = arr.shape[:-2]
    out = np.empty((*lead_shape, *target.shape), dtype=float)
    for idx in np.ndindex(*lead_shape):
        out[idx] = func(arr[idx])
    coords = {
        name: coord
        for name, coord in da.coords.items()
        if set(coord.dims) <= set(lead_dims)
    }
    result = target.data_array(
        out,
        name=None if da.name is None else str(da.name),
        dims=tuple(str(d) for d in lead_dims),
        attrs=da.attrs,
    ).assign_coords(coords)
    return add_history(result, f"regridded to {target.name or 'target grid'} ({label})")


def regrid(
    obj: xr.DataArray | xr.Dataset,
    target: Any,
    *,
    source: Any = None,
    method: Method = "bin",
    stat: Stat = "mean",
    fill: bool = False,
    radius_of_influence: float | None = None,
) -> xr.DataArray | xr.Dataset:
    """Resample an xarray object onto another grid.

    Parameters
    ----------
    obj : xarray.DataArray or xarray.Dataset
        Data whose last two dimensions span the source grid.  Leading
        dimensions (``time``, ``depth``, ...) are kept.  In a Dataset,
        variables that do not span the grid are kept unchanged if they share
        no dimension with it, and dropped otherwise.
    target : Grid, pyresample geometry or grid name
        Grid of the result (see :func:`seagrid.grids.as_grid`).
    source : Grid or pyresample geometry, optional
        Grid of *obj*.  Default: built from its coordinates
        (:func:`seagrid.grids.from_dataset`).
    method : {"bin", "nearest"}, optional
        See the module description.  Default ``"bin"``.
    stat : {"mean", "sum", "count", "min", "max"}, optional
        Statistic for ``method="bin"``.  Default ``"mean"``.
    fill : bool, optional
        For ``method="bin"``: fill empty target cells by nearest neighbour.
        Default False.
    radius_of_influence : float, optional
        Search radius in metres for ``method="nearest"`` and *fill*.
        Default :func:`default_radius` of the source grid.

    Returns
    -------
    xarray.DataArray or xarray.Dataset
        On *target*, with ``lat``/``lon`` coordinates and the regridding
        recorded in ``attrs["seagrid_history"]``.

    Raises
    ------
    ValueError
        If *method* or *stat* is unknown, or *obj* does not span the source
        grid.

    See Also
    --------
    BinResampler, nearest
    """
    tgt = as_grid(target)
    src = as_grid(obj) if source is None else as_grid(source)
    if method == "bin":
        if stat not in _STATS:
            raise ValueError(f"stat must be one of {_STATS}, got {stat!r}")
        resampler = BinResampler(src, tgt)

        def func(a: NDArray[Any]) -> NDArray[Any]:
            if stat == "mean":
                return resampler.average(a, fill=fill)
            return resampler.stat(a, stat)

        label = f"bin {stat}"
    elif method == "nearest":

        def func(a: NDArray[Any]) -> NDArray[Any]:
            return nearest(a, src, tgt, radius_of_influence)

        label = "nearest"
    else:
        raise ValueError(f"method must be 'bin' or 'nearest', got {method!r}")

    if isinstance(obj, xr.DataArray):
        dims = _grid_dims(obj, src)
        if dims is None:
            raise ValueError(
                f"the last two dimensions of {obj.name!r} {obj.dims} do not "
                f"span the source grid {src.shape}"
            )
        return _regrid_array(obj, tgt, dims, func, label)

    out: dict[str, xr.DataArray] = {}
    grid_dims: tuple[str, str] | None = None
    for name, var in obj.data_vars.items():
        dims = _grid_dims(var, src)
        if dims is not None:
            grid_dims = dims
            out[str(name)] = _regrid_array(var, tgt, dims, func, label)
    if grid_dims is None:
        raise ValueError(
            f"no variable of the dataset spans the source grid {src.shape}"
        )
    for name, var in obj.data_vars.items():
        if str(name) not in out and not set(var.dims) & set(grid_dims):
            out[str(name)] = var
    ds = xr.Dataset(out, attrs=obj.attrs)
    return add_history(ds, f"regridded to {tgt.name or 'target grid'} ({label})")


# -- 2.x functions -----------------------------------------------------------------


def coarsegrid(
    source_geo_def: Any,
    data: ArrayLike,
    target_geo_def: Any,
    ij: NDArray[np.int_] | None = None,
    coarse_fill: bool = True,
) -> NDArray[np.float64]:
    """Bin a field onto a coarser grid by mean (the 2.x interface).

    Parameters
    ----------
    source_geo_def, target_geo_def : Grid or pyresample geometry
        Source and target grids.
    data : numpy.ndarray
        2-D field on the source grid.
    ij : numpy.ndarray, optional
        Flat target index of every source cell, from :func:`kdquery`.  When
        given, the binning uses it instead of :class:`BinResampler`.
    coarse_fill : bool, optional
        Fill target cells without data by nearest neighbour.  Default True.

    Returns
    -------
    numpy.ndarray
        Field on the target grid.

    See Also
    --------
    regrid : the same for xarray objects.
    BinResampler : reuses the bin indices between calls.
    """
    if ij is None:
        return BinResampler(source_geo_def, target_geo_def).average(
            data, fill=coarse_fill
        )
    target = as_grid(target_geo_def)
    vec = np.asarray(data, dtype=float).ravel()
    ok = np.flatnonzero(np.isfinite(vec))
    total = np.bincount(ij[ok], weights=vec[ok], minlength=target.size)
    count = np.bincount(ij[ok], minlength=target.size)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = (total / count).reshape(target.shape)
    if coarse_fill and np.isnan(out).any():
        near = nearest(data, source_geo_def, target, radius_of_influence=1e6)
        out = np.where(np.isnan(out), near, out)
    return out


def kdquery(
    source_geo_def: Any, target_geo_def: Any
) -> tuple[NDArray[np.float64], NDArray[np.int_]]:
    """Return the nearest target cell of every source cell (2.x helper).

    Distances are in degrees of longitude and latitude, as in 2.x.

    Parameters
    ----------
    source_geo_def, target_geo_def : Grid or pyresample geometry

    Returns
    -------
    dist : numpy.ndarray
        Distance to the nearest target cell centre, in degrees.
    ij : numpy.ndarray
        Flat index of that target cell.
    """
    src, tgt = as_grid(source_geo_def), as_grid(target_geo_def)
    kd = KDTree(np.column_stack((tgt.lons.ravel(), tgt.lats.ravel())))
    return kd.query(np.column_stack((src.lons.ravel(), src.lats.ravel())))

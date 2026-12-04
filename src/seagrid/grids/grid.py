"""The :class:`Grid` type: one definition of a horizontal grid for all of seagrid."""

from __future__ import annotations

from collections.abc import Hashable, Mapping
from functools import cached_property
from typing import Any

import numpy as np
import pyresample as pr
import xarray as xr
from numpy.typing import ArrayLike, NDArray

from seagrid.grids import metrics as _metrics

__all__ = ["Grid"]

# Relative tolerance for treating coordinate spacing as uniform.
_UNIFORM_RTOL = 1e-6

#: pyresample projection used for regular latitude/longitude grids.
LONGLAT_PROJECTION: dict[str, Any] = {
    "proj": "longlat",
    "datum": "WGS84",
    "no_defs": True,
}


class Grid:
    """A horizontal grid: cell-centre coordinates, metrics and pyresample geometry.

    A grid is *rectilinear* when it is defined by 1-D latitude and longitude
    vectors, and *curvilinear* when it is defined by 2-D arrays (model grids
    such as GLORYS' ORCA grid).  The row and column order is always the
    order of the data arrays the grid describes.  seagrid's own sources
    return latitude ascending (south to north), but a grid built with
    :func:`~seagrid.grids.from_dataset` keeps whatever order the dataset has.

    pyresample counts rows from the north, so a :class:`Grid` gives two
    views:

    - :attr:`geometry`: a :class:`pyresample.geometry.GridDefinition` in
      the grid's own row order.  It is always safe to use with data arrays
      but holds the full 2-D coordinates in memory.
    - :attr:`area_def`: a :class:`pyresample.geometry.AreaDefinition`,
      exact and cheap, for regular latitude/longitude or projected grids.
      Its rows run north to south; use :meth:`to_area_order` and
      :meth:`from_area_order` to convert data between the two orders.

    Parameters
    ----------
    lat, lon : array_like
        Cell-centre latitudes and longitudes in degrees.  Either both 1-D
        (rectilinear grid of shape ``(len(lat), len(lon))``) or both 2-D
        with the same shape (curvilinear grid).
    name : str, optional
        Short identifier, e.g. ``"nasa_l3_4km"``.
    area_def : pyresample.geometry.AreaDefinition, optional
        The grid's area definition, for projected grids that are not regular
        in latitude/longitude.  Its shape must match the grid.  Regular
        latitude/longitude grids get one automatically.
    attrs : mapping, optional
        Free-form metadata, copied to :meth:`to_dataset`.

    Raises
    ------
    ValueError
        If the coordinate shapes are inconsistent, or *area_def* has the
        wrong shape.

    See Also
    --------
    seagrid.grids.regular_latlon, seagrid.grids.nasa_l3,
    seagrid.grids.from_dataset, seagrid.grids.from_area_def

    Examples
    --------
    >>> import numpy as np
    >>> from seagrid.grids import Grid
    >>> grid = Grid(np.arange(-89.5, 90), np.arange(-179.5, 180), name="one_deg")
    >>> grid.shape, grid.is_rectilinear, grid.resolution
    ((180, 360), True, (1.0, 1.0))
    >>> grid.area_def.shape
    (180, 360)
    """

    def __init__(
        self,
        lat: ArrayLike,
        lon: ArrayLike,
        *,
        name: str | None = None,
        area_def: pr.geometry.AreaDefinition | None = None,
        attrs: Mapping[str, Any] | None = None,
    ) -> None:
        lat_arr = np.asarray(lat, dtype=float)
        lon_arr = np.asarray(lon, dtype=float)
        if lat_arr.ndim == 1 and lon_arr.ndim == 1:
            shape = (lat_arr.size, lon_arr.size)
        elif lat_arr.ndim == 2 and lat_arr.shape == lon_arr.shape:
            shape = lat_arr.shape
        else:
            raise ValueError(
                "lat and lon must both be 1-D, or both 2-D with the same shape; "
                f"got shapes {lat_arr.shape} and {lon_arr.shape}"
            )
        if min(shape) < 2:
            raise ValueError(
                f"a grid needs at least 2 cells in each direction: {shape}"
            )
        if area_def is not None and tuple(area_def.shape) != tuple(shape):
            raise ValueError(
                f"area_def shape {area_def.shape} does not match grid shape {shape}"
            )
        lat_arr.flags.writeable = False
        lon_arr.flags.writeable = False
        self._lat = lat_arr
        self._lon = lon_arr
        self._shape: tuple[int, int] = (int(shape[0]), int(shape[1]))
        self._area_def_given = area_def
        self.name = name
        self.attrs: dict[str, Any] = dict(attrs or {})

    # -- basic properties -------------------------------------------------------

    @property
    def shape(self) -> tuple[int, int]:
        """Number of cells ``(ny, nx)``."""
        return self._shape

    @property
    def size(self) -> int:
        """Total number of cells."""
        return self._shape[0] * self._shape[1]

    @property
    def is_rectilinear(self) -> bool:
        """True if the grid is defined by 1-D latitude and longitude vectors."""
        return self._lat.ndim == 1

    @property
    def lat(self) -> NDArray[np.float64]:
        """Cell-centre latitudes: 1-D for rectilinear grids, else 2-D (read-only)."""
        return self._lat

    @property
    def lon(self) -> NDArray[np.float64]:
        """Cell-centre longitudes: 1-D for rectilinear grids, else 2-D (read-only)."""
        return self._lon

    @property
    def dims(self) -> tuple[str, str]:
        """Dimension names: ``("lat", "lon")`` if rectilinear, else ``("y", "x")``."""
        return ("lat", "lon") if self.is_rectilinear else ("y", "x")

    @cached_property
    def lats(self) -> NDArray[np.float64]:
        """2-D cell-centre latitudes of shape :attr:`shape` (read-only).

        For a rectilinear grid this is a broadcast view of :attr:`lat`, so
        it takes no memory.
        """
        if self.is_rectilinear:
            return np.broadcast_to(self._lat[:, None], self._shape)
        return self._lat

    @cached_property
    def lons(self) -> NDArray[np.float64]:
        """2-D cell-centre longitudes of shape :attr:`shape` (read-only).

        For a rectilinear grid this is a broadcast view of :attr:`lon`, so
        it takes no memory.
        """
        if self.is_rectilinear:
            return np.broadcast_to(self._lon[None, :], self._shape)
        return self._lon

    @property
    def lat_ascending(self) -> bool:
        """True if latitude increases with the row index."""
        return bool(self.lats[-1, 0] > self.lats[0, 0])

    @property
    def lon_ascending(self) -> bool:
        """True if longitude increases with the column index."""
        return bool(self.lons[0, -1] > self.lons[0, 0])

    # Index arrays used by seagrid.match.Match.

    @property
    def ivec(self) -> NDArray[np.int_]:
        """Column indices ``0 .. nx-1``."""
        return np.arange(self._shape[1])

    @property
    def jvec(self) -> NDArray[np.int_]:
        """Row indices ``0 .. ny-1``."""
        return np.arange(self._shape[0])

    @cached_property
    def iarr(self) -> NDArray[np.int_]:
        """2-D column index of every cell."""
        return np.meshgrid(self.ivec, self.jvec)[0]

    @cached_property
    def jarr(self) -> NDArray[np.int_]:
        """2-D row index of every cell."""
        return np.meshgrid(self.ivec, self.jvec)[1]

    # -- regularity ------------------------------------------------------------------

    @staticmethod
    def _uniform_step(vec: NDArray[np.float64]) -> float | None:
        step = np.diff(vec)
        if np.allclose(step, step[0], rtol=_UNIFORM_RTOL, atol=1e-9):
            return float(abs(step[0]))
        return None

    @property
    def is_regular(self) -> bool:
        """True for a rectilinear grid with uniform latitude and longitude spacing."""
        return self.resolution is not None

    @cached_property
    def resolution(self) -> tuple[float, float] | None:
        """Cell size ``(dlat, dlon)`` in degrees of a regular grid, else None."""
        if not self.is_rectilinear:
            return None
        dlat = self._uniform_step(self._lat)
        dlon = self._uniform_step(self._lon)
        if dlat is None or dlon is None:
            return None
        return (dlat, dlon)

    # -- pyresample ------------------------------------------------------------------

    @cached_property
    def area_def(self) -> pr.geometry.AreaDefinition | None:
        """The pyresample area definition, or None for irregular/curvilinear grids.

        Rows of the area definition run north to south and columns west to
        east, whatever the grid's own order.  Convert data with
        :meth:`to_area_order` and :meth:`from_area_order`.
        """
        if self._area_def_given is not None:
            return self._area_def_given
        if not self.is_regular:
            return None
        lat_edges = _metrics.cell_bounds(np.sort(self._lat))
        lon_edges = _metrics.cell_bounds(np.sort(self._lon))
        name = self.name or "seagrid_grid"
        return pr.geometry.AreaDefinition(
            area_id=name,
            description=f"seagrid regular lat/lon grid {name}",
            proj_id="longlat_wgs84",
            projection=LONGLAT_PROJECTION,
            width=self._shape[1],
            height=self._shape[0],
            area_extent=(lon_edges[0], lat_edges[0], lon_edges[-1], lat_edges[-1]),
        )

    @cached_property
    def _area_flips(self) -> tuple[bool, bool]:
        """``(flip_rows, flip_cols)`` from the grid's order to the area order."""
        area = self.area_def
        if area is None:
            raise ValueError("this grid has no area definition")
        if self._area_def_given is None:
            return self.lat_ascending, not self.lon_ascending
        ny, nx = self._shape
        ours = (self.lats[0, 0], self.lons[0, 0], self.lats[-1, -1], self.lons[-1, -1])
        for flip_rows in (False, True):
            for flip_cols in (False, True):
                r = ny - 1 if flip_rows else 0
                c = nx - 1 if flip_cols else 0
                lon0, lat0 = area.get_lonlat(r, c)
                lon1, lat1 = area.get_lonlat(ny - 1 - r, nx - 1 - c)
                dlat = np.subtract((ours[0], ours[2]), (lat0, lat1))
                dlon = (np.subtract((ours[1], ours[3]), (lon0, lon1)) + 180) % 360 - 180
                if np.allclose(dlat, 0, atol=1e-6) and np.allclose(dlon, 0, atol=1e-6):
                    return flip_rows, flip_cols
        raise ValueError("grid coordinates do not match its area definition")

    def to_area_order(self, data: ArrayLike) -> NDArray[Any]:
        """Reorder data from the grid's row/column order to :attr:`area_def` order.

        Parameters
        ----------
        data : array_like
            Array whose last two dimensions have the grid's shape.

        Returns
        -------
        numpy.ndarray
            A view of *data* with the rows (and if needed the columns)
            reversed, so that row 0 is the northernmost.

        Raises
        ------
        ValueError
            If the grid has no area definition, or *data* has the wrong shape.
        """
        arr = np.asarray(data)
        if arr.shape[-2:] != self._shape:
            raise ValueError(f"data shape {arr.shape} does not end in {self._shape}")
        flip_rows, flip_cols = self._area_flips
        if flip_rows:
            arr = arr[..., ::-1, :]
        if flip_cols:
            arr = arr[..., :, ::-1]
        return arr

    def from_area_order(self, data: ArrayLike) -> NDArray[Any]:
        """Reorder data from :attr:`area_def` order to the grid's own order.

        The inverse of :meth:`to_area_order`.

        Parameters
        ----------
        data : array_like
            Array whose last two dimensions have the grid's shape.

        Returns
        -------
        numpy.ndarray
            A view of *data* in the grid's order.
        """
        return self.to_area_order(data)

    @cached_property
    def geometry(self) -> pr.geometry.GridDefinition:
        """A :class:`pyresample.geometry.GridDefinition` in the grid's own order.

        The definition also carries the ``ivec``, ``jvec``, ``iarr`` and
        ``jarr`` index arrays, so it can be used anywhere the old
        ``setup_grid()`` result was used.  It holds the full 2-D
        coordinates, which is about 600 MB for a global 4 km grid.
        """
        geo = pr.geometry.GridDefinition(
            lons=np.array(self.lons), lats=np.array(self.lats)
        )
        for attr in ("ivec", "jvec", "iarr", "jarr"):
            setattr(geo, attr, getattr(self, attr))
        return geo

    # -- nearest cells ----------------------------------------------------------------

    @cached_property
    def _kdtree(self) -> tuple[Any, NDArray[np.int_]]:
        """KD-tree of the finite cell centres as unit vectors, and their flat index."""
        from scipy.spatial import cKDTree

        lats, lons = self.lats.ravel(), self.lons.ravel()
        valid = np.flatnonzero(np.isfinite(lats) & np.isfinite(lons))
        return cKDTree(_metrics.unit_vectors(lons[valid], lats[valid])), valid

    def _regular_index(
        self, lon: NDArray[np.float64], lat: NDArray[np.float64]
    ) -> tuple[NDArray[np.int_], NDArray[np.int_]]:
        """Row and column of the cell containing each point, on a regular grid."""
        ny, nx = self._shape
        lat0, dlat = self._lat[0], self._lat[1] - self._lat[0]
        lon0, dlon = self._lon[0], self._lon[1] - self._lon[0]
        j = np.clip(np.rint((lat - lat0) / dlat), 0, ny - 1)
        if np.isclose(nx * abs(dlon), 360.0):
            dist = ((lon - lon0) * np.sign(dlon)) % 360.0
            i = np.rint(dist / abs(dlon)) % nx
        else:
            mid = (self._lon[0] + self._lon[-1]) / 2
            lon = (lon - mid + 180.0) % 360.0 - 180.0 + mid
            i = np.clip(np.rint((lon - lon0) / dlon), 0, nx - 1)
        return j.astype(np.intp), i.astype(np.intp)

    def nearest(
        self, lon: ArrayLike, lat: ArrayLike, k: int = 1
    ) -> tuple[NDArray[np.int_], NDArray[np.int_], NDArray[np.float64]]:
        """Return the row, column and distance of the nearest cell centres.

        On a regular latitude/longitude grid with ``k=1`` this is the cell
        that contains the point, found by arithmetic.  Otherwise a KD-tree
        of the cell centres on the unit sphere is searched (built once per
        grid), so distances are great-circle distances and the antimeridian
        needs no special care.

        Parameters
        ----------
        lon, lat : array_like
            Positions in decimal degrees, of the same shape (flattened).
        k : int, optional
            Number of neighbours.  Default 1.

        Returns
        -------
        j, i : numpy.ndarray of int
            Rows and columns, shape ``(n,)`` for ``k=1`` and ``(n, k)``
            (nearest first) otherwise.  ``-1`` for positions that are not
            finite.
        dist : numpy.ndarray
            Great-circle distance to each cell centre, in metres (NaN where
            the index is ``-1``).

        Examples
        --------
        >>> from seagrid.grids import regular_latlon
        >>> grid = regular_latlon(10.0)
        >>> j, i, dist = grid.nearest([179.0, -179.0], [5.0, 5.0])
        >>> grid.lon[i].tolist(), grid.lat[j].tolist()
        ([175.0, -175.0], [5.0, 5.0])
        """
        lon_arr = np.ravel(np.asarray(lon, dtype=float))
        lat_arr = np.ravel(np.asarray(lat, dtype=float))
        if lon_arr.shape != lat_arr.shape:
            raise ValueError("lon and lat must have the same number of points")
        if k < 1:
            raise ValueError(f"k must be at least 1, got {k}")
        ok = np.isfinite(lon_arr) & np.isfinite(lat_arr)
        out_shape = (lon_arr.size,) if k == 1 else (lon_arr.size, k)
        j = np.full(out_shape, -1, dtype=np.intp)
        i = np.full(out_shape, -1, dtype=np.intp)
        dist = np.full(out_shape, np.nan)
        if not ok.any():
            return j, i, dist
        if k == 1 and self.is_regular:
            jj, ii = self._regular_index(lon_arr[ok], lat_arr[ok])
            j[ok], i[ok] = jj, ii
            dist[ok] = _metrics.great_circle(
                lon_arr[ok], lat_arr[ok], self._lon[ii], self._lat[jj]
            )
            return j, i, dist
        tree, valid = self._kdtree
        k_eff = min(k, valid.size)
        chord, idx = tree.query(_metrics.unit_vectors(lon_arr[ok], lat_arr[ok]), k_eff)
        if k > 1:
            chord = np.reshape(chord, (-1, k_eff))
            idx = np.reshape(idx, (-1, k_eff))
        jj, ii = np.unravel_index(valid[idx], self._shape)
        if k > 1 and k_eff < k:  # fewer cells than neighbours asked for
            j[ok, :k_eff], i[ok, :k_eff] = jj, ii
            dist[ok, :k_eff] = _metrics.chord_to_distance(chord)
        else:
            j[ok], i[ok] = jj, ii
            dist[ok] = _metrics.chord_to_distance(chord)
        return j, i, dist

    # -- metrics --------------------------------------------------------------------

    @cached_property
    def dx(self) -> NDArray[np.float64]:
        """Zonal cell width in metres, shape :attr:`shape`."""
        if self.is_rectilinear:
            return _metrics.rectilinear_dx(self._lat, self._lon)
        return _metrics.curvilinear_dx(self._lat, self._lon)

    @cached_property
    def dy(self) -> NDArray[np.float64]:
        """Meridional cell height in metres, shape :attr:`shape`."""
        if self.is_rectilinear:
            return _metrics.rectilinear_dy(self._lat, self._lon)
        return _metrics.curvilinear_dy(self._lat, self._lon)

    @cached_property
    def area(self) -> NDArray[np.float64]:
        """Cell area in m², shape :attr:`shape`.

        Exact spherical areas for rectilinear grids, ``dx * dy`` otherwise.
        """
        if self.is_rectilinear:
            return _metrics.rectilinear_area(self._lat, self._lon)
        return self.dx * self.dy

    # -- xarray ---------------------------------------------------------------------

    @property
    def coords(self) -> dict[Hashable, Any]:
        """Coordinates for building xarray objects on this grid."""
        lat_attrs = {"units": "degrees_north", "standard_name": "latitude"}
        lon_attrs = {"units": "degrees_east", "standard_name": "longitude"}
        if self.is_rectilinear:
            return {
                "lat": ("lat", np.array(self._lat), lat_attrs),
                "lon": ("lon", np.array(self._lon), lon_attrs),
            }
        return {
            "lat": (("y", "x"), np.array(self._lat), lat_attrs),
            "lon": (("y", "x"), np.array(self._lon), lon_attrs),
        }

    def to_dataset(self, metrics: bool = True) -> xr.Dataset:
        """Return the grid as an :class:`xarray.Dataset`.

        Parameters
        ----------
        metrics : bool, optional
            Include ``dx``, ``dy`` and ``area`` data variables.  Default True.

        Returns
        -------
        xarray.Dataset
            Dataset with ``lat``/``lon`` coordinates on :attr:`dims`.
        """
        ds = xr.Dataset(coords=self.coords, attrs=dict(self.attrs))
        if self.name:
            ds.attrs["grid_name"] = self.name
        if metrics:
            ds["dx"] = (
                self.dims,
                self.dx,
                {"units": "m", "long_name": "zonal cell width"},
            )
            ds["dy"] = (
                self.dims,
                self.dy,
                {"units": "m", "long_name": "meridional cell height"},
            )
            ds["area"] = (
                self.dims,
                self.area,
                {"units": "m2", "long_name": "cell area"},
            )
        return ds

    def data_array(
        self,
        data: ArrayLike,
        name: str | None = None,
        dims: tuple[str, ...] | None = None,
        attrs: Mapping[str, Any] | None = None,
        **coords: Any,
    ) -> xr.DataArray:
        """Wrap an array on this grid in an :class:`xarray.DataArray`.

        Parameters
        ----------
        data : array_like
            Array whose last two dimensions have the grid's shape.
        name : str, optional
            Name of the DataArray.
        dims : tuple of str, optional
            Names of the leading (non-grid) dimensions, e.g. ``("time",)``.
            Default ``("dim_0", ...)``.
        attrs : mapping, optional
            Attributes of the DataArray.
        **coords
            Coordinates of the leading dimensions, e.g. ``month=range(1, 13)``.

        Returns
        -------
        xarray.DataArray

        Examples
        --------
        >>> from seagrid.grids import cbiomes_halfdeg
        >>> import numpy as np
        >>> grid = cbiomes_halfdeg()
        >>> da = grid.data_array(np.zeros((12, 360, 720)), dims=("month",),
        ...                      month=range(1, 13))
        >>> da.dims
        ('month', 'lat', 'lon')
        """
        arr = np.asarray(data)
        if arr.shape[-2:] != self._shape:
            raise ValueError(f"data shape {arr.shape} does not end in {self._shape}")
        lead = arr.ndim - 2
        if dims is None:
            dims = tuple(f"dim_{n}" for n in range(lead))
        if len(dims) != lead:
            raise ValueError(f"expected {lead} leading dimension names, got {dims}")
        return xr.DataArray(
            arr,
            dims=(*dims, *self.dims),
            coords={**self.coords, **coords},
            name=name,
            attrs=dict(attrs or {}),
        )

    # -- subsetting -----------------------------------------------------------------

    def isel(self, j: slice | None = None, i: slice | None = None) -> Grid:
        """Return the sub-grid of rows *j* and columns *i*.

        Parameters
        ----------
        j, i : slice, optional
            Row and column slices.  Default: all.

        Returns
        -------
        Grid
        """
        j = slice(None) if j is None else j
        i = slice(None) if i is None else i
        if self.is_rectilinear:
            return Grid(self._lat[j], self._lon[i], name=self.name, attrs=self.attrs)
        return Grid(self._lat[j, i], self._lon[j, i], name=self.name, attrs=self.attrs)

    def bbox_slices(
        self,
        lat_bounds: tuple[float, float] | None = None,
        lon_bounds: tuple[float, float] | None = None,
    ) -> tuple[slice, slice]:
        """Return the row and column slices of the cells inside a bounding box.

        For a curvilinear grid the slices are those of the smallest index box
        that contains every cell whose centre is inside the bounding box.

        Parameters
        ----------
        lat_bounds : (float, float), optional
            ``(south, north)`` in degrees, inclusive (cell centres within
            1e-6° of an edge count as inside).  Default: no limit.
        lon_bounds : (float, float), optional
            ``(west, east)`` in degrees, inclusive.  Default: no limit.

        Returns
        -------
        j, i : slice
            Row and column slices.

        Raises
        ------
        ValueError
            If no cell lies inside the bounding box.
        """
        lat_lo, lat_hi = lat_bounds if lat_bounds is not None else (-np.inf, np.inf)
        lon_lo, lon_hi = lon_bounds if lon_bounds is not None else (-np.inf, np.inf)
        # Centres on an edge often differ from it by rounding (29.999999...).
        tol = 1e-6
        lat_lo, lon_lo = lat_lo - tol, lon_lo - tol
        lat_hi, lon_hi = lat_hi + tol, lon_hi + tol
        if self.is_rectilinear:
            jj = np.nonzero((self._lat >= lat_lo) & (self._lat <= lat_hi))[0]
            ii = np.nonzero((self._lon >= lon_lo) & (self._lon <= lon_hi))[0]
        else:
            inside = (
                (self._lat >= lat_lo)
                & (self._lat <= lat_hi)
                & (self._lon >= lon_lo)
                & (self._lon <= lon_hi)
            )
            jj = np.nonzero(inside.any(axis=1))[0]
            ii = np.nonzero(inside.any(axis=0))[0]
        if jj.size == 0 or ii.size == 0:
            raise ValueError("no grid cells inside the bounding box")
        return slice(int(jj[0]), int(jj[-1]) + 1), slice(int(ii[0]), int(ii[-1]) + 1)

    def subset(
        self,
        lat_bounds: tuple[float, float] | None = None,
        lon_bounds: tuple[float, float] | None = None,
    ) -> Grid:
        """Return the sub-grid inside a bounding box.

        Parameters
        ----------
        lat_bounds : (float, float), optional
            ``(south, north)`` in degrees, inclusive.
        lon_bounds : (float, float), optional
            ``(west, east)`` in degrees, inclusive.

        Returns
        -------
        Grid

        See Also
        --------
        bbox_slices : the index slices of the same box, for subsetting data.
        """
        j, i = self.bbox_slices(lat_bounds, lon_bounds)
        return self.isel(j, i)

    # -- dunder ---------------------------------------------------------------------

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Grid):
            return NotImplemented
        return (
            self.shape == other.shape
            and self.is_rectilinear == other.is_rectilinear
            and np.allclose(self._lat, other._lat)
            and np.allclose(self._lon, other._lon)
        )

    __hash__ = None  # type: ignore[assignment]

    def __repr__(self) -> str:
        kind = (
            "regular"
            if self.is_regular
            else ("rectilinear" if self.is_rectilinear else "curvilinear")
        )
        res = ""
        if self.resolution is not None:
            res = f", resolution={self.resolution[0]:g}°×{self.resolution[1]:g}°"
        lat_rng = f"{np.nanmin(self._lat):g}..{np.nanmax(self._lat):g}"
        lon_rng = f"{np.nanmin(self._lon):g}..{np.nanmax(self._lon):g}"
        name = f"{self.name!r}, " if self.name else ""
        return (
            f"<seagrid.Grid {name}{kind}, shape={self.shape}{res}, "
            f"lat={lat_rng}, lon={lon_rng}>"
        )

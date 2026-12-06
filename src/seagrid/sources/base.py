"""The :class:`DataSource` base class: one interface for every data source.

A data source knows how to name, download, open and describe one product.
The public methods here are the same for every source; a subclass only
fills in hooks (``_filename``, ``_remote_url``, ``_fetch``,
``_postprocess``, ...).  Shared behaviour therefore works for all of them:
caching, an inventory of downloads, temporal aggregation (monthly or 8-day
means from daily files), time series over a date range, bounding-box
subsetting, grids and remote availability checks.
"""

from __future__ import annotations

import logging
import os
import pathlib
import time
import types
import warnings
from collections.abc import Mapping
from typing import Any, ClassVar, Literal, TypeVar

import numpy as np
import pandas as pd
import xarray as xr
from numpy.typing import NDArray

from seagrid import config, grids, inventory, timetypes
from seagrid.download import cache, http
from seagrid.download.errors import DownloadError
from seagrid.sources import registry
from seagrid.typing import DatetimeLike

XrObj = TypeVar("XrObj", xr.Dataset, xr.DataArray)

__all__ = [
    "DataSource",
    "add_history",
    "ascending_lat",
    "kelvin_to_celsius",
    "lon_to_180",
    "parse_date",
    "rename_vars",
    "snap_to_grid",
]

log = logging.getLogger(__name__)


def _grid_fingerprint(grid: grids.Grid) -> str:
    """Return a short hash of the grid's coordinates."""
    import hashlib

    h = hashlib.sha1(usedforsecurity=False)
    for arr in (grid.lat, grid.lon):
        h.update(np.ascontiguousarray(arr, dtype="float64").tobytes())
    return h.hexdigest()[:16]


def _gebco_elevation() -> xr.DataArray:
    """Return GEBCO elevation (lazy), the reference for land masks."""
    return registry.get_source("gebco").open_dataarray(None, "elevation")


def _distance(land: xr.DataArray, lons: Any, lats: Any, label: str) -> xr.DataArray:
    """Return the distance (km, float32) to the True cells of *land*."""
    from seagrid import geospatial

    mask = np.asarray(land, dtype=bool)
    if mask.any():
        dist = (geospatial.distance_to_mask(lons, lats, mask) / 1000.0).astype(
            "float32"
        )
    else:
        warnings.warn(
            f"{label} grid has no land cells; distance_from_land is NaN",
            UserWarning,
            stacklevel=3,
        )
        dist = np.full(mask.shape, np.nan, dtype="float32")
    out = land.copy(data=dist).rename("distance_from_land")
    out.attrs = {"units": "km", "long_name": "distance from land"}
    return out


#: Time types that can be built by averaging a finer native time type.
AGGREGATABLE: tuple[str, ...] = ("daily", "8day", "monthly")
#: Time types from finest to coarsest (for choosing what to aggregate from).
_ORDER: tuple[str, ...] = ("hourly", "daily", "8day", "monthly")

Errors = Literal["raise", "warn", "ignore"]

#: Time types whose hooks receive the start of the period, not *dtm* itself.
_PERIOD_START: frozenset[str] = frozenset({"8day", "monthly", "climatology"})

#: The date used for static (time-invariant) products, whatever *dtm* is.
STATIC_DTM = pd.Timestamp("1970-01-01")

#: A bounding box ``(latmin, latmax, lonmin, lonmax)`` in degrees.
BBox = tuple[float, float, float, float]
_GLOBAL_BOX: BBox = (-90.0, 90.0, -180.0, 180.0)


def check_bbox(value: Any) -> BBox | None:
    """Validate a bounding box and return it as floats, or None if it is global.

    Parameters
    ----------
    value : sequence of 4 floats or None
        ``(latmin, latmax, lonmin, lonmax)`` in degrees, longitudes in
        -180–180.

    Returns
    -------
    tuple of float or None
        None for None or the whole globe.

    Raises
    ------
    ValueError
        If the box does not have four values, a value is out of range, or
        ``latmin > latmax`` or ``lonmin > lonmax``.  Boxes that cross the
        dateline are not supported yet.

    Examples
    --------
    >>> check_bbox((30, 60, -40, 0))
    (30.0, 60.0, -40.0, 0.0)
    >>> check_bbox((-90, 90, -180, 180)) is None
    True
    """
    if value is None:
        return None
    try:
        latmin, latmax, lonmin, lonmax = (float(v) for v in value)
    except (TypeError, ValueError) as err:
        raise ValueError(
            f"a bounding box is (latmin, latmax, lonmin, lonmax), not {value!r}"
        ) from err
    if not -90 <= latmin <= latmax <= 90:
        raise ValueError(
            f"need -90 <= latmin <= latmax <= 90, got latmin={latmin:g}, "
            f"latmax={latmax:g}"
        )
    if not -180 <= lonmin <= lonmax <= 180:
        raise ValueError(
            f"need -180 <= lonmin <= lonmax <= 180, got lonmin={lonmin:g}, "
            f"lonmax={lonmax:g} (boxes across the dateline are not supported yet)"
        )
    box = (latmin, latmax, lonmin, lonmax)
    return None if box == _GLOBAL_BOX else box


def write_zarr(ds: xr.Dataset, path: str | os.PathLike[str]) -> pathlib.Path:
    """Write a Dataset that seagrid generated (a mean, a cache) as a Zarr store.

    Zarr is the format of every file seagrid writes itself.  Encodings
    inherited from the input files (netCDF chunk sizes, compression, scale
    factors) are dropped first, so they cannot conflict with Zarr's.  The
    store is Zarr format 2 with consolidated metadata: readable by
    zarr-python 2 and 3, and opened without warnings.

    Parameters
    ----------
    ds : xarray.Dataset
    path : str or os.PathLike
        The store (replaced if it exists).

    Returns
    -------
    pathlib.Path

    Examples
    --------
    >>> import tempfile
    >>> ds = xr.Dataset({"x": ("t", [1.0, 2.0])})
    >>> ds["x"].encoding["chunksizes"] = (1,)
    >>> out = write_zarr(ds, pathlib.Path(tempfile.mkdtemp()) / "x.zarr")
    >>> float(xr.open_zarr(out)["x"].sum())
    3.0
    """
    clean = ds.copy()
    for var in clean.variables.values():
        var.encoding = {}
    clean.to_zarr(path, mode="w", zarr_format=2)
    return pathlib.Path(path)


def bbox_tag(box: BBox) -> str:
    """Return the file-name tag of a bounding box, e.g. ``"N30-N60_W40-E0"``.

    Parameters
    ----------
    box : (latmin, latmax, lonmin, lonmax)

    Returns
    -------
    str
        Hemisphere letters and degrees; a decimal point is written ``p``.

    Examples
    --------
    >>> bbox_tag((30, 60, -40, 0))
    'N30-N60_W40-E0'
    >>> bbox_tag((-12.5, 5, 100.25, 120))
    'S12p5-N5_E100p25-E120'
    """

    def deg(value: float, neg: str, pos: str) -> str:
        return f"{neg if value < 0 else pos}{abs(value):g}".replace(".", "p")

    latmin, latmax, lonmin, lonmax = box
    return (
        f"{deg(latmin, 'S', 'N')}-{deg(latmax, 'S', 'N')}_"
        f"{deg(lonmin, 'W', 'E')}-{deg(lonmax, 'W', 'E')}"
    )


#: File extensions kept after the box tag (``x.nc.zarr`` -> ``x_<tag>.nc.zarr``).
_DATA_SUFFIXES = frozenset(
    {".nc", ".nc4", ".zarr", ".hdf", ".h5", ".he5", ".gz", ".bz2", ".zip", ".tif"}
)


def _with_tag(name: str, tag: str) -> str:
    """Insert ``_<tag>`` before the data extensions of the file name in *name*.

    Examples
    --------
    >>> _with_tag("2010/a.b_20100601.nc.zarr", "N30-N60_W40-E0")
    '2010/a.b_20100601_N30-N60_W40-E0.nc.zarr'
    """
    path = pathlib.PurePosixPath(name)
    stem, ext = path.name, ""
    while pathlib.PurePosixPath(stem).suffix.lower() in _DATA_SUFFIXES:
        suffix = pathlib.PurePosixPath(stem).suffix
        stem, ext = stem[: -len(suffix)], suffix + ext
    return str(path.with_name(f"{stem}_{tag}{ext}"))


# -- helpers for _postprocess hooks ----------------------------------------------


def add_history(ds: XrObj, text: str) -> XrObj:
    """Append a line to ``ds.attrs["seagrid_history"]`` and return *ds*.

    Works on Datasets and DataArrays.
    """
    old = ds.attrs.get("seagrid_history", "")
    ds.attrs["seagrid_history"] = f"{old}\n{text}".strip()
    return ds


def ascending_lat(ds: xr.Dataset, lat: str = "lat") -> xr.Dataset:
    """Return *ds* with latitude ascending (south to north)."""
    if lat in ds.coords and ds[lat].ndim == 1 and ds[lat].size > 1:
        if float(ds[lat][0]) > float(ds[lat][-1]):
            ds = ds.isel({lat: slice(None, None, -1)})
            add_history(ds, "latitude reversed to ascending order")
    return ds


#: Coordinate names mapped to seagrid's by :func:`rename_vars`.
COORD_NAMES: dict[str, str] = {"latitude": "lat", "longitude": "lon"}


def rename_vars(ds: xr.Dataset, names: Mapping[str, str] | None = None) -> xr.Dataset:
    """Rename variables and coordinates that are present, recording it.

    Parameters
    ----------
    ds : xarray.Dataset
    names : mapping, optional
        ``{old: new}``, in addition to :data:`COORD_NAMES`
        (``latitude``/``longitude`` to ``lat``/``lon``).

    Returns
    -------
    xarray.Dataset

    Examples
    --------
    >>> ds = xr.Dataset({"utotal": ("latitude", [1.0])}, {"latitude": [0.0]})
    >>> list(rename_vars(ds, {"utotal": "uvel"}).variables)
    ['uvel', 'lat']

    A variable whose new name is already taken (e.g. a ``latitude`` data
    variable next to a ``lat`` coordinate) is dropped instead:

    >>> ds = xr.Dataset({"latitude": ("lat", [0.0])}, {"lat": [0.0]})
    >>> list(rename_vars(ds).variables)
    ['lat']
    """
    mapping = {
        old: new
        for old, new in {**COORD_NAMES, **dict(names or {})}.items()
        if old in ds.variables and old != new
    }
    taken = [old for old, new in mapping.items() if new in ds.variables]
    if taken:
        ds = ds.drop_vars(taken)
        add_history(ds, "dropped " + ", ".join(taken) + " (new name already present)")
        mapping = {old: new for old, new in mapping.items() if old not in taken}
    if mapping:
        ds = ds.rename(mapping)
        add_history(
            ds, "renamed " + ", ".join(f"{o} to {n}" for o, n in mapping.items())
        )
    return ds


def snap_to_grid(ds: xr.Dataset, grid: grids.Grid, atol: float = 1e-3) -> xr.Dataset:
    """Replace rounded ``lat``/``lon`` coordinates with the exact grid ones.

    Files often store coordinates in float32, or with small rounding errors.
    If *ds* has the shape of *grid* and its coordinates agree within *atol*,
    they are replaced by the grid's; if the shape matches but they disagree,
    a warning is issued and *ds* is returned unchanged.  A *ds* that covers
    a box of a rectilinear *grid* (a downloaded subset) is snapped to the
    matching part of the grid.

    Parameters
    ----------
    ds : xarray.Dataset
    grid : seagrid.grids.Grid
    atol : float, optional
        Tolerance in degrees.  Default 1e-3.

    Returns
    -------
    xarray.Dataset
    """
    if ds.sizes.get("lat") != grid.shape[0] or ds.sizes.get("lon") != grid.shape[1]:
        part = _matching_part(ds, grid, atol)
        if part is not None:
            ds = ds.assign_coords(lat=part.lat, lon=part.lon)
            add_history(ds, f"lat/lon snapped to the exact grid {grid.name}")
        return ds
    if np.allclose(ds["lat"], grid.lat, atol=atol) and np.allclose(
        ds["lon"], grid.lon, atol=atol
    ):
        ds = ds.assign_coords(lat=grid.lat, lon=grid.lon)
        add_history(ds, f"lat/lon snapped to the exact grid {grid.name}")
    else:
        warnings.warn(
            f"coordinates differ from the grid {grid.name}; check the grid setting",
            stacklevel=3,
        )
    return ds


def _matching_part(ds: xr.Dataset, grid: grids.Grid, atol: float) -> grids.Grid | None:
    """Return the box of rectilinear *grid* whose coordinates are *ds*'s, or None."""
    if not grid.is_rectilinear or "lat" not in ds.dims or "lon" not in ds.dims:
        return None
    lat = np.asarray(ds["lat"], dtype=float)
    lon = np.asarray(ds["lon"], dtype=float)
    glat = np.asarray(grid.lat, dtype=float)
    glon = np.asarray(grid.lon, dtype=float)
    if lat.size == 0 or lon.size == 0 or lat.size > glat.size or lon.size > glon.size:
        return None
    j0 = int(np.argmin(np.abs(glat - lat[0])))
    i0 = int(np.argmin(np.abs(glon - lon[0])))
    jj = slice(j0, j0 + lat.size)
    ii = slice(i0, i0 + lon.size)
    if glat[jj].size != lat.size or glon[ii].size != lon.size:
        return None
    if np.allclose(lat, glat[jj], atol=atol) and np.allclose(lon, glon[ii], atol=atol):
        return grid.isel(jj, ii)
    return None


def lon_to_180(ds: xr.Dataset, lon: str = "lon") -> xr.Dataset:
    """Return *ds* with a 1-D longitude in -180–180, sorted ascending.

    Examples
    --------
    >>> ds = xr.Dataset(coords={"lon": [0.0, 90.0, 180.0, 270.0]})
    >>> lon_to_180(ds).lon.values.tolist()
    [-180.0, -90.0, 0.0, 90.0]
    """
    if lon in ds.coords and ds[lon].ndim == 1 and float(ds[lon].max()) > 180:
        wrapped = ((ds[lon] + 180) % 360) - 180
        ds = ds.assign_coords({lon: wrapped}).sortby(lon)
        add_history(ds, "longitude wrapped to -180..180")
    return ds


def kelvin_to_celsius(ds: xr.Dataset, var: str) -> xr.Dataset:
    """Convert *var* from kelvin to degrees Celsius if its units say kelvin."""
    if var in ds and str(ds[var].attrs.get("units", "")).lower() in (
        "k",
        "kelvin",
        "kelvins",
    ):
        attrs = dict(ds[var].attrs, units="degree_Celsius")
        ds[var] = ds[var] - 273.15
        ds[var].attrs = attrs
        add_history(ds, f"{var} converted from kelvin to degrees Celsius")
    return ds


def parse_date(value: Any) -> pd.Timestamp:
    """Parse a configured date, allowing ``"today"`` and relative dates.

    Parameters
    ----------
    value : str, pandas.Timestamp or datetime
        A date (``"2010-01-01"``), ``"today"``/``"now"``, or a signed
        :class:`pandas.Timedelta` string relative to today (``"-720D"``).

    Returns
    -------
    pandas.Timestamp
        Normalized to midnight.

    Examples
    --------
    >>> parse_date("2010-01-01 12:00")
    Timestamp('2010-01-01 00:00:00')
    >>> parse_date("-1D") == pd.Timestamp.now().normalize() - pd.Timedelta(days=1)
    True
    """
    if isinstance(value, str) and value.strip()[:1] in "+-":
        return (pd.Timestamp.now() + pd.Timedelta(value.strip())).normalize()
    return pd.Timestamp(value).normalize()


def _merge_variants(
    template: Mapping[str, Any], table: Mapping[str, Any]
) -> dict[str, dict[str, Any]]:
    """Return the variants of a section, each key-wise over the template's.

    Settings files replace nested tables as a whole, so a user file that sets
    one key of a variant (``[vgpm.variants.seawifs] datadir = ...``) would
    otherwise lose the variant's other keys.

    Examples
    --------
    >>> template = {"nrt": {"host": "h", "datadir": "a"}}
    >>> _merge_variants(template, {"nrt": {"datadir": "b"}})
    {'nrt': {'host': 'h', 'datadir': 'b'}}
    """
    merged = {
        str(k).lower(): {str(kk).lower(): vv for kk, vv in dict(v).items()}
        for k, v in dict(template).items()
    }
    for name, keys in dict(table).items():
        own = {str(kk).lower(): vv for kk, vv in dict(keys).items()}
        merged[str(name).lower()] = {**merged.get(str(name).lower(), {}), **own}
    return merged


def _resolve(value: Any, st: Mapping[str, Any]) -> Any:
    """Resolve a Dynaconf ``@format`` string that was not resolved (overrides)."""
    if isinstance(value, str) and value.startswith("@format "):
        return value[len("@format ") :].format(
            this=types.SimpleNamespace(**st), env=os.environ
        )
    return value


class DataSource:
    """One data product, with the same interface for every source.

    Do not instantiate directly: use :func:`seagrid.get_source` or a
    subclass.  Each subclass reads the settings section named by its
    :attr:`name`.

    Parameters
    ----------
    variant : str, optional
        Product variant, a key of the section's ``variants`` table (e.g.
        ``"nrt"``).  Its keys replace the section's keys.
    **overrides
        Settings that replace the configured ones for this object only,
        e.g. ``datadir="/scratch/ostia"``.

    Attributes
    ----------
    name : str
        Registry name and settings section.
    aliases : tuple of str
        Other names the source is registered under.
    title : str
        Human-readable product name.
    family : str
        ``"ocean_colour"``, ``"sst"``, ``"model"``, ``"static"`` or ``"pp"``.
    default_data_var : str or None
        Variable used when none is given (required for sources with one
        variable per file).
    default_timetype : str
        Time type used when none is given.
    default_resolution : str or None
        Resolution used when none is given.
    one_var_per_file : bool
        True if the variable chooses the file (e.g. NASA L3 products).
    settings : mapping
        Read-only resolved settings of this source (and variant).
    variant : str or None
        The selected variant.

    Raises
    ------
    ValueError
        If *variant* is not one of :attr:`variants`.
    """

    name: ClassVar[str] = ""
    aliases: ClassVar[tuple[str, ...]] = ()
    title: ClassVar[str] = ""
    family: ClassVar[str] = ""
    default_data_var: ClassVar[str | None] = None
    default_timetype: ClassVar[str] = "daily"
    default_resolution: ClassVar[str | None] = None
    one_var_per_file: ClassVar[bool] = False
    #: Where :meth:`landmask` takes land from: ``"gebco"`` (GEBCO elevation
    #: on the source grid), ``"flags"`` (the GHRSST L4 ``mask`` variable) or
    #: ``"nan"`` (cells where a model's surface field is missing; models have
    #: no clouds, so only land is missing).
    land_from: ClassVar[str] = "gebco"
    #: Whether :attr:`bbox` applies.  False for the ocean models read by
    #: tracmass, which keep the whole model grid (global ``i``/``j``).
    supports_bbox: ClassVar[bool] = True
    #: 2.x settings sections of this source (e.g. ``"cmems-globgc"``), read
    #: for credentials only, so existing ``.secrets.toml`` files keep working.
    legacy_sections: ClassVar[tuple[str, ...]] = ()

    def __init_subclass__(cls, register: bool = True, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if register and "name" in cls.__dict__ and cls.name:
            registry.register(cls)

    def __init__(self, variant: str | None = None, **overrides: Any) -> None:
        if not self.name:
            raise TypeError(f"{type(self).__name__} has no source name")
        raw = config.source_settings(self.name).as_dict()
        st: dict[str, Any] = {
            str(k).lower(): v
            for k, v in raw.items()
            if not str(k).lower().endswith("_for_dynaconf")
            and str(k).lower() not in config.DYNACONF_KEYS
        }
        for key, value in self._legacy_credentials().items():
            st.setdefault(key, value)
        overrides = dict(overrides)
        table = overrides.pop("variants", None) or st.pop("variants", None) or {}
        st.pop("variants", None)
        variants = _merge_variants(
            config._template().get(self.name, {}).get("variants", {}), table
        )
        if variant is not None:
            key = variant.lower()
            if key not in variants:
                raise ValueError(
                    f"{self.name} has no variant {variant!r}; "
                    f"variants: {', '.join(variants) or 'none'}"
                )
            st.update({str(k).lower(): v for k, v in dict(variants[key]).items()})
        st.update({str(k).lower(): v for k, v in overrides.items()})
        st = {k: _resolve(v, st) for k, v in st.items()}
        self.variant = variant.lower() if variant is not None else None
        self._variants: tuple[str, ...] = tuple(variants)
        self.settings: Mapping[str, Any] = types.MappingProxyType(st)
        self._grids: dict[str | None, grids.Grid] = {}
        self._box_grids: dict[tuple[str | None, BBox], grids.Grid] = {}
        #: Geographic fields computed so far (lats, landmask, ...), by
        #: ``(field, tag)``; see :meth:`clear_cache`.
        self._cache: dict[tuple[str, str | None], Any] = {}
        self._bbox: BBox | None = None
        self._subset_noted = False
        if self.supports_bbox:
            self.bbox = (
                st.get("latmin", -90),
                st.get("latmax", 90),
                st.get("lonmin", -180),
                st.get("lonmax", 180),
            )

    # -- bounding box --------------------------------------------------------------

    @property
    def bbox(self) -> BBox | None:
        """The bounding box ``(latmin, latmax, lonmin, lonmax)``, or None.

        Set from the ``latmin``, ``latmax``, ``lonmin`` and ``lonmax``
        settings (or keywords of :func:`seagrid.get_source`), and can be
        changed later.  When set, :meth:`open_dataset` returns only the
        cells inside it, :meth:`grid` and the geographic fields (:meth:`lats`,
        :meth:`landmask`, :meth:`longhurst_provinces`, ...) cover only the
        box, and with the ``subset_download`` setting the servers that can
        cut out a region send only the box.  None (or the whole globe) means
        no box.  Sources read by tracmass (:attr:`supports_bbox` False)
        ignore the settings and are always global.

        Raises
        ------
        ValueError
            When set to an invalid box (see :func:`check_bbox`), or set on a
            source that does not support boxes.

        Examples
        --------
        >>> import seagrid
        >>> src = seagrid.get_source("ostia", latmin=30, latmax=60,
        ...                          lonmin=-40, lonmax=0)
        >>> src.bbox
        (30.0, 60.0, -40.0, 0.0)
        >>> src.bbox = None
        """
        return self._bbox

    @bbox.setter
    def bbox(self, value: Any) -> None:
        box = check_bbox(value)
        if box is not None and not self.supports_bbox:
            raise ValueError(
                f"{self.name} keeps the whole model grid; cut out a region "
                "after opening instead"
            )
        self._bbox = box

    def _box_tag(self) -> str | None:
        """Return the file-name tag of :attr:`bbox`, or None without a box."""
        return bbox_tag(self._bbox) if self._bbox is not None else None

    def _bbox_bounds(
        self,
    ) -> tuple[tuple[float, float] | None, tuple[float, float] | None]:
        """Return ``(lat_bounds, lon_bounds)`` of :attr:`bbox`."""
        if self._bbox is None:
            return None, None
        latmin, latmax, lonmin, lonmax = self._bbox
        return (latmin, latmax), (lonmin, lonmax)

    def _can_subset_download(self, timetype: str) -> bool:
        """Return True if the server can send only a region (hook).

        Default False.  Sources that return True pass the region from
        :meth:`_download_bounds` to their back end in :meth:`_fetch`.
        """
        return False

    def _subset_download(self, timetype: str) -> bool:
        """Return True if files of *timetype* are downloaded as :attr:`bbox` only.

        True with the ``subset_download`` setting, or always (given a box)
        for sources with ``require_bbox``.
        """
        wanted = self.settings.get("subset_download", False) or self._box_required
        if self._bbox is None or not wanted:
            return False
        if self._is_native(timetype) and self._can_subset_download(timetype):
            return True
        if not self._subset_noted:
            log.info(
                "%s: the server cannot send a region; downloading whole files "
                "and cutting out the box when opening",
                self.name,
            )
            self._subset_noted = True
        return False

    @property
    def _box_required(self) -> bool:
        """Whether the product is too large to download whole (``require_bbox``)."""
        return bool(self.settings.get("require_bbox", False))

    def _label(self) -> str:
        return self.name + (f" (variant {self.variant!r})" if self.variant else "")

    def check_box_size(self, resolution: str | None = None) -> int:
        """Check that :attr:`bbox` is small enough to download, and return its cells.

        Products too large to download whole (the ``require_bbox`` setting,
        e.g. GlobColour OLCI 300 m) need a box.  The ``warn_box_cells`` and
        ``max_box_cells`` settings limit its number of grid cells.  Called
        before every download; call it yourself to check a box first.

        Parameters
        ----------
        resolution : str, optional
            Default :attr:`default_resolution`.

        Returns
        -------
        int
            Grid cells in the box (of the whole grid without a box), or -1
            for sources with no limits (nothing is checked).

        Raises
        ------
        ValueError
            If the source needs a box and has none, if the server cannot
            send a region, or if the box has more than ``max_box_cells``
            cells.

        Warns
        -----
        UserWarning
            If the box has more than ``warn_box_cells`` cells.

        Examples
        --------
        >>> import seagrid
        >>> src = seagrid.get_source("globcolour", variant="olci_300m",
        ...                          latmin=40, latmax=42, lonmin=-30, lonmax=-28)
        >>> src.check_box_size()
        129600
        """
        res = resolution or self.default_resolution
        if res is None and self.resolutions:
            res = self.resolutions[0]
        if self._box_required:
            if self._bbox is None:
                raise ValueError(
                    f"{self._label()} is too large to download whole: give it a "
                    "bounding box (latmin, latmax, lonmin, lonmax in the settings "
                    "or as keywords, or src.bbox = (...))"
                )
            if not self._can_subset_download(self.default_timetype):
                raise ValueError(
                    f"{self._label()} needs a box but its server cannot send one"
                )
        limit = self.settings.get("max_box_cells")
        warn_at = self.settings.get("warn_box_cells")
        if not (limit or warn_at or self._box_required):
            return -1
        shape = self.grid(res).shape
        cells = int(np.prod(shape))
        if (limit or warn_at) and self._bbox is not None:
            latmin, latmax, lonmin, lonmax = self._bbox

            def deg(value: float, pos: str, neg: str) -> str:
                return f"{abs(value):g}°{pos if value >= 0 else neg}"

            what = (
                f"{self._label()}: the box {deg(latmin, 'N', 'S')} to "
                f"{deg(latmax, 'N', 'S')}, {deg(lonmin, 'E', 'W')} to "
                f"{deg(lonmax, 'E', 'W')} has {cells:,} grid cells ({shape[0]} x "
                f"{shape[1]}, about {cells * 4 / 1e6:,.0f} MB per variable and "
                "time step)"
            )
            if limit and cells > int(limit):
                raise ValueError(
                    f"{what}, more than max_box_cells = {int(limit):,}; choose a "
                    "smaller box, or raise max_box_cells in the settings"
                )
            if warn_at and cells > int(warn_at):
                warnings.warn(
                    f"{what}, more than warn_box_cells = {int(warn_at):,}",
                    UserWarning,
                    stacklevel=3,
                )
        return cells

    def _provisional(self, ts: pd.Timestamp, timetype: str) -> bool:
        """Return True if the period of *ts* may still be replaced on the server.

        Near-real-time products rewrite their latest days (DUACS recomputes
        each map for about a week).  The ``provisional`` setting (a
        :class:`pandas.Timedelta` string such as ``"7D"``) is how far back
        from today that happens.
        """
        window = self.settings.get("provisional")
        if not window or timetype == "static":
            return False
        end = timetypes.period(ts, timetype)[1]
        return bool(end >= pd.Timestamp.now().normalize() - pd.Timedelta(window))

    def _stale(self, path: pathlib.Path, ts: pd.Timestamp, timetype: str) -> bool:
        """Return True if *path* is provisional and cached longer than ``refresh``."""
        if not path.exists() or not self._provisional(ts, timetype):
            return False
        age = time.time() - path.stat().st_mtime
        stale = age > pd.Timedelta(self.settings.get("refresh", "12h")).total_seconds()
        if stale:
            log.info(
                "%s: %s is provisional and %.1f hours old; downloading it again",
                self.name,
                path.name,
                age / 3600,
            )
        return stale

    def _download_bounds(
        self, resolution: str | None
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        """Return the region to request from the server for :attr:`bbox`.

        The box is widened to the edges of the grid cells inside it (by a
        quarter of a cell), so the server sends the same cells that cutting
        a whole file gives.
        """
        full = self.grid(resolution, full=True)
        box = self.grid(resolution)
        lat = np.asarray(box.lat, dtype=float)
        lon = np.asarray(box.lon, dtype=float)

        def pad(centres: Any) -> float:
            steps = np.abs(np.diff(np.unique(np.asarray(centres, dtype=float))))
            return 0.25 * float(steps.min()) if steps.size else 1e-3

        if full.is_rectilinear:
            pad_lat, pad_lon = pad(full.lat), pad(full.lon)
        else:
            pad_lat = pad_lon = 1e-3
        return (
            (float(np.nanmin(lat)) - pad_lat, float(np.nanmax(lat)) + pad_lat),
            (float(np.nanmin(lon)) - pad_lon, float(np.nanmax(lon)) + pad_lon),
        )

    def _legacy_credentials(self) -> dict[str, Any]:
        """Return credential keys found only in :attr:`legacy_sections`."""
        found: dict[str, Any] = {}
        for section in self.legacy_sections:
            old = config.source_settings(section)
            for key in config.CREDENTIAL_KEYS:
                value = old.get(key)
                if value and key not in found:
                    found[key] = value
                    log.info(
                        "%s: using %s from the 2.x section [%s]; move it to [%s]",
                        self.name,
                        key,
                        section,
                        self.name,
                    )
        return found

    # -- description ---------------------------------------------------------------

    @property
    def variants(self) -> tuple[str, ...]:
        """Names of the product variants (e.g. ``("nrt",)``)."""
        return self._variants

    @property
    def data_vars(self) -> tuple[str, ...]:
        """Configured variables (``data_vars`` setting)."""
        configured = tuple(self.settings.get("data_vars") or ())
        if configured:
            return configured
        return (self.default_data_var,) if self.default_data_var else ()

    @property
    def native_timetypes(self) -> tuple[str, ...]:
        """Time types available as files on the server (``timetypes`` setting)."""
        names = self.settings.get("timetypes") or [self.default_timetype]
        return tuple(dict.fromkeys(timetypes.normalize(t) for t in names))

    @property
    def timetypes(self) -> tuple[str, ...]:
        """All time types: the native ones plus those built by averaging.

        Coarser time types in :data:`AGGREGATABLE` are available whenever a
        finer one is native, e.g. ``"8day"`` and ``"monthly"`` from daily files.
        """
        native = self.native_timetypes
        finest = min((_ORDER.index(t) for t in native if t in _ORDER), default=None)
        derived = []
        if finest is not None:
            derived = [
                t for t in AGGREGATABLE if _ORDER.index(t) > finest and t not in native
            ]
        ordered = [t for t in timetypes.TIMETYPES if t in native or t in derived]
        return tuple(ordered)

    @property
    def resolutions(self) -> tuple[str, ...]:
        """Configured spatial resolutions (``resolutions`` setting)."""
        configured = tuple(self.settings.get("resolutions") or ())
        if configured:
            return configured
        return (self.default_resolution,) if self.default_resolution else ()

    def describe(self) -> dict[str, Any]:
        """Return a summary of the source for listings and documentation.

        Returns
        -------
        dict
            Name, title, family, variants, variables, time types, resolutions,
            time range of the default time type, DOI and reference URL.
        """
        try:
            start, end = self.time_range()
            span: tuple[str, str] | None = (str(start.date()), str(end.date()))
        except ValueError:
            span = None
        if self.default_timetype == "static":
            span = None
        return {
            "name": self.name,
            "title": self.title,
            "family": self.family,
            "variant": self.variant,
            "variants": self.variants,
            "data_vars": self.data_vars,
            "native_timetypes": self.native_timetypes,
            "timetypes": self.timetypes,
            "resolutions": self.resolutions,
            "time_range": span,
            "bbox": self.bbox,
            "doi": self.settings.get("doi") or self.settings.get("ref-doi"),
            "url": self.settings.get("ref-url"),
        }

    def __repr__(self) -> str:
        variant = f", variant={self.variant!r}" if self.variant else ""
        box = f", bbox={self._box_tag()}" if self._bbox is not None else ""
        title = self.title or type(self).__name__
        return f"<seagrid source {self.name!r}{variant}{box}: {title}>"

    # -- argument handling -----------------------------------------------------------

    def _args(
        self,
        data_var: str | None,
        timetype: str | None,
        resolution: str | None,
    ) -> tuple[str | None, str, str | None]:
        """Apply defaults to and validate ``(data_var, timetype, resolution)``."""
        tt = timetypes.normalize(timetype or self.default_timetype)
        if tt not in self.timetypes:
            raise ValueError(
                f"{self.name} has no {tt!r} data; "
                f"time types: {', '.join(self.timetypes)}"
            )
        res = resolution or self.default_resolution
        if resolution is None and self.resolutions and res not in self.resolutions:
            res = self.resolutions[0]
        if res is not None and self.resolutions and res not in self.resolutions:
            raise ValueError(
                f"{self.name} has no resolution {res!r}; "
                f"resolutions: {', '.join(self.resolutions)}"
            )
        dv = data_var
        if dv is None and self.one_var_per_file:
            dv = self.default_data_var or (
                self.data_vars[0] if self.data_vars else None
            )
            if dv is None:
                raise ValueError(f"{self.name} needs a data_var")
        return dv, tt, res

    def _is_native(self, timetype: str) -> bool:
        return timetype in self.native_timetypes

    # -- time ----------------------------------------------------------------------

    def time_range(
        self, timetype: str | None = None
    ) -> tuple[pd.Timestamp, pd.Timestamp]:
        """Return the first and last date of the configured time range.

        Uses ``time_ranges[timetype]`` if set, else ``dtm_min``/``dtm_max``
        (see :func:`parse_date`: ``"today"`` and relative dates such as
        ``"-720D"`` are allowed, for rolling archives).  A ``latency``
        setting (a :class:`pandas.Timedelta` string such as ``"70D"``) ends
        the range that long before today, for products published with a
        delay.

        Parameters
        ----------
        timetype : str, optional
            Time type.  Default :attr:`default_timetype`.

        Returns
        -------
        start, end : pandas.Timestamp

        Raises
        ------
        ValueError
            If the source has no configured time range.
        """
        tt = timetypes.normalize(timetype or self.default_timetype)
        ranges = self.settings.get("time_ranges") or {}
        if tt in ranges:
            lo, hi = ranges[tt]
        else:
            lo, hi = self.settings.get("dtm_min"), self.settings.get("dtm_max")
        if lo is None or hi is None:
            raise ValueError(f"{self.name} has no configured time range")
        first, last = parse_date(lo), parse_date(hi)
        latency = self.settings.get("latency")
        if latency:
            last = min(last, pd.Timestamp.now().normalize() - pd.Timedelta(latency))
        return first, last

    def _dtm(self, dtm: DatetimeLike | None, timetype: str) -> pd.Timestamp:
        """Return *dtm* as a timestamp; None means the first available date.

        The first date is the default (rather than the latest) because it
        never changes, so repeated calls reuse one cached file.
        """
        if timetype == "static":
            return STATIC_DTM
        ts = self.time_range(timetype)[0] if dtm is None else pd.Timestamp(dtm)
        if timetype in _PERIOD_START:
            # Any time in the period names the period; hooks see its start.
            ts = timetypes.period_start(ts, timetype)
        return ts

    def dtm_vec(
        self,
        timetype: str | None = None,
        start: DatetimeLike | None = None,
        end: DatetimeLike | None = None,
    ) -> pd.DatetimeIndex:
        """Return the start of every time step in a range.

        Parameters
        ----------
        timetype : str, optional
            Time type.  Default :attr:`default_timetype`.
        start, end : str, pandas.Timestamp, numpy.datetime64 or datetime, optional
            Range.  Default: :meth:`time_range`, ending no later than today.

        Returns
        -------
        pandas.DatetimeIndex
        """
        tt = timetypes.normalize(timetype or self.default_timetype)
        lo, hi = self.time_range(tt)
        today = pd.Timestamp.now().normalize()
        first = pd.Timestamp(start) if start is not None else lo
        last = pd.Timestamp(end) if end is not None else min(hi, today)
        return timetypes.date_range(first, last, tt)

    def _check_date(self, ts: pd.Timestamp, timetype: str) -> None:
        if timetype == "static":
            return
        try:
            lo, hi = self.time_range(timetype)
        except ValueError:
            return
        if not lo <= ts <= hi + pd.Timedelta(days=1):
            warnings.warn(
                f"{ts.date()} is outside the configured {self.name} time range "
                f"{lo.date()} – {hi.date()}",
                UserWarning,
                stacklevel=3,
            )

    # -- naming --------------------------------------------------------------------

    def datadir(
        self, timetype: str | None = None, resolution: str | None = None
    ) -> pathlib.Path:
        """Return the local directory of the cached files (not created).

        Parameters
        ----------
        timetype, resolution : str, optional
            Sources may keep different time types or resolutions in
            different directories.

        Returns
        -------
        pathlib.Path
        """
        return pathlib.Path(self.settings["datadir"]).expanduser()

    def filename(
        self,
        dtm: DatetimeLike | None = None,
        data_var: str | None = None,
        *,
        timetype: str | None = None,
        resolution: str | None = None,
    ) -> str:
        """Return the file name of one time step.

        Parameters
        ----------
        dtm : str, pandas.Timestamp, numpy.datetime64 or datetime, optional
            Any time in the time step.  Default: the first date of
            :meth:`time_range` (cached after the first download).
        data_var : str, optional
            Variable (chooses the file for sources with one variable per file).
        timetype, resolution : str, optional
            Defaults: :attr:`default_timetype`, :attr:`default_resolution`.

        Returns
        -------
        str
        """
        dv, tt, res = self._args(data_var, timetype, resolution)
        ts = self._dtm(dtm, tt)
        if not self._is_native(tt):
            return self._derived_path(ts, dv, tt, res).name
        return pathlib.PurePosixPath(self._native_relpath(ts, dv, tt, res)).name

    def local_path(
        self,
        dtm: DatetimeLike | None = None,
        data_var: str | None = None,
        *,
        timetype: str | None = None,
        resolution: str | None = None,
    ) -> pathlib.Path:
        """Return the path of the cached file of one time step.

        Parameters are as for :meth:`filename`.

        Returns
        -------
        pathlib.Path
        """
        dv, tt, res = self._args(data_var, timetype, resolution)
        ts = self._dtm(dtm, tt)
        if not self._is_native(tt):
            return self._derived_path(ts, dv, tt, res)
        return self.datadir(tt, res) / self._native_relpath(ts, dv, tt, res)

    def remote_url(
        self,
        dtm: DatetimeLike | None = None,
        data_var: str | None = None,
        *,
        timetype: str | None = None,
        resolution: str | None = None,
    ) -> str:
        """Return the server URL of one time step.

        Parameters are as for :meth:`filename`.

        Returns
        -------
        str

        Raises
        ------
        ValueError
            For a time type built by averaging (it has no remote file).
        """
        dv, tt, res = self._args(data_var, timetype, resolution)
        if not self._is_native(tt):
            raise ValueError(
                f"{tt!r} {self.name} data are built locally from finer files"
            )
        return self._remote_url(self._dtm(dtm, tt), dv, tt, res)

    # -- download ------------------------------------------------------------------

    @property
    def inventory_db(self) -> pathlib.Path:
        """The SQLite inventory of downloaded files (see :mod:`seagrid.inventory`)."""
        name = self.name + (f"_{self.variant}" if self.variant else "")
        if self._subset_download(self.default_timetype):
            name += f"_{self._box_tag()}"
        return self.datadir() / f"{name}_inventory.sqlite"

    def download(
        self,
        dtm: DatetimeLike | None = None,
        data_var: str | None = None,
        *,
        timetype: str | None = None,
        resolution: str | None = None,
        force: bool = False,
    ) -> pathlib.Path:
        """Download one time step, unless it is already cached.

        For a time type built by averaging, the finer files are downloaded
        and the mean is computed and cached.

        Parameters
        ----------
        dtm : str, pandas.Timestamp, numpy.datetime64 or datetime, optional
            Any time in the time step.  Default: the first date of
            :meth:`time_range` (cached after the first download).
        data_var : str, optional
            Variable.
        timetype, resolution : str, optional
            Defaults: :attr:`default_timetype`, :attr:`default_resolution`.
        force : bool, optional
            Download even if the file is cached.  Default False.

        Returns
        -------
        pathlib.Path
            The cached file.

        Raises
        ------
        seagrid.download.DownloadError
            If the file cannot be downloaded.

        Warns
        -----
        UserWarning
            If *dtm* is outside the configured time range.
        """
        dv, tt, res = self._args(data_var, timetype, resolution)
        ts = self._dtm(dtm, tt)
        if not self._is_native(tt):
            return self._build_derived(ts, dv, tt, res, force=force)
        dest = self.datadir(tt, res) / self._native_relpath(ts, dv, tt, res)
        check_var = self._cache_var(dv) if self.one_var_per_file else None
        force = force or self._stale(dest, ts, tt)
        if cache.cached(dest, check_var, force=force, label=self.name):
            return dest
        self._check_date(ts, tt)
        self.check_box_size(res)
        dest.parent.mkdir(parents=True, exist_ok=True)
        path = self._fetch(ts, dv, tt, res, dest)
        if path.exists():
            os.utime(path)  # the download time, for the refresh rule
        for var in self._vars_in_file(dv):
            inventory.record(self.inventory_db, ts, var or "all", path)
        return path

    def download_range(
        self,
        start: DatetimeLike,
        end: DatetimeLike,
        data_var: str | None = None,
        *,
        timetype: str | None = None,
        resolution: str | None = None,
        force: bool = False,
        errors: Errors = "raise",
    ) -> list[pathlib.Path]:
        """Download every time step in a range.

        Parameters
        ----------
        start, end : str, pandas.Timestamp, numpy.datetime64 or datetime
            Range (inclusive).
        data_var, timetype, resolution : str, optional
            As for :meth:`download`.
        force : bool, optional
            Download even cached files.
        errors : {"raise", "warn", "ignore"}, optional
            What to do when one time step fails.  Default ``"raise"``.

        Returns
        -------
        list of pathlib.Path
            The files that were downloaded or already cached.
        """
        _, tt, _ = self._args(data_var, timetype, resolution)
        paths = []
        for dtm in self.dtm_vec(tt, start, end):
            try:
                paths.append(
                    self.download(
                        dtm, data_var, timetype=tt, resolution=resolution, force=force
                    )
                )
            except (DownloadError, FileNotFoundError) as err:
                if errors == "raise":
                    raise
                if errors == "warn":
                    warnings.warn(
                        f"{self.name} {dtm.date()}: {err}", UserWarning, stacklevel=2
                    )
        return paths

    def check_remote(
        self,
        dtm: DatetimeLike | None = None,
        data_var: str | None = None,
        *,
        timetype: str | None = None,
        resolution: str | None = None,
    ) -> bool:
        """Return True if the server has the file of one time step.

        Nothing is downloaded.

        Parameters are as for :meth:`filename` (native time types only).

        Returns
        -------
        bool

        Raises
        ------
        seagrid.download.DownloadError
            If the server cannot be reached.
        """
        dv, tt, res = self._args(data_var, timetype, resolution)
        if not self._is_native(tt):
            raise ValueError(
                f"{tt!r} {self.name} data are built locally from finer files"
            )
        return self._remote_exists(self._dtm(dtm, tt), dv, tt, res)

    def downloaded(
        self,
        start: DatetimeLike | None = None,
        end: DatetimeLike | None = None,
        data_vars: list[str] | None = None,
        *,
        timetype: str | None = None,
        resolution: str | None = None,
        show: bool = True,
        force: bool = False,
    ) -> pd.Series:
        """Report which time steps are cached.

        Parameters
        ----------
        start, end : str, pandas.Timestamp, numpy.datetime64 or datetime, optional
            Range.  Default: :meth:`time_range`, ending no later than today.
        data_vars : list of str, optional
            Variables that must all be cached.  Default: the default variable
            (sources with one variable per file) or ``["all"]``.
        timetype, resolution : str, optional
            As for :meth:`download`.
        show : bool, optional
            Print a summary (see :func:`seagrid.inventory.summary`).
        force : bool, optional
            Check every file on disk, not trusting the inventory.

        Returns
        -------
        pandas.Series
            Bool, indexed by time step.
        """
        dv, tt, res = self._args(None, timetype, resolution)
        names = data_vars or [dv or "all"]
        dates = self.dtm_vec(tt, start, end)

        def path(dtm: pd.Timestamp, var: str) -> pathlib.Path:
            return self.local_path(
                dtm, None if var == "all" else var, timetype=tt, resolution=res
            )

        def complete(p: pathlib.Path, var: str) -> bool:
            return cache.is_complete(
                p,
                None
                if var == "all" or not self.one_var_per_file
                else self._cache_var(var),
            )

        db = self.inventory_db if self._is_native(tt) else None
        table = inventory.scan(dates, names, path, complete, db=db, force=force)
        title = self.name + (f" ({self.variant})" if self.variant else "")
        return inventory.report(table, title, show)

    # -- opening -------------------------------------------------------------------

    def open_dataset(
        self,
        dtm: DatetimeLike | None = None,
        data_var: str | None = None,
        *,
        timetype: str | None = None,
        resolution: str | None = None,
        force: bool = False,
        lat_bounds: tuple[float, float] | None = None,
        lon_bounds: tuple[float, float] | None = None,
        **xr_kwargs: Any,
    ) -> xr.Dataset:
        """Open one time step, downloading it first if it is not cached.

        The result follows seagrid's conventions: ``lat``/``lon`` coordinates
        with latitude ascending, SST in °C, a ``time`` coordinate, and the
        processing steps in ``attrs["seagrid_history"]``.

        Parameters
        ----------
        dtm : str, pandas.Timestamp, numpy.datetime64 or datetime, optional
            Any time in the time step.  Default: the first date of
            :meth:`time_range` (cached after the first download).
        data_var : str, optional
            Return only this variable.  Default: all variables (for sources
            with one variable per file, the default variable's file).
        timetype : str, optional
            Temporal resolution.  Default :attr:`default_timetype`.  Coarser
            time types than the native ones are computed as means.
        resolution : str, optional
            Spatial resolution.  Default :attr:`default_resolution`.
        force : bool, optional
            Download again even if cached.  Default False.
        lat_bounds, lon_bounds : (float, float), optional
            Cut out this box for this call only.  Default: :attr:`bbox`
            (the ``latmin``/``latmax``/``lonmin``/``lonmax`` settings, global
            unless configured).  When the source downloads only its box
            (``subset_download``), a call box can only make it smaller.
        **xr_kwargs
            Passed to :func:`xarray.open_dataset`.

        Returns
        -------
        xarray.Dataset

        Raises
        ------
        ValueError
            For an unknown time type or resolution.
        seagrid.download.DownloadError
            If the file cannot be downloaded.
        """
        dv, tt, res = self._args(data_var, timetype, resolution)
        ts = self._dtm(dtm, tt)
        if self._is_native(tt):
            path = self.download(ts, dv, timetype=tt, resolution=res, force=force)
            ds = self._open_file(path, **xr_kwargs)
            ds = self._postprocess(ds, dtm=ts, data_var=dv, timetype=tt, resolution=res)
            ds = self._standardize(ds, ts, tt)
        else:
            path = self._build_derived(ts, dv, tt, res, force=force)
            ds = self._open_file(path, **xr_kwargs)
        ds = self._subset(ds, lat_bounds, lon_bounds)
        if data_var is not None:
            if data_var not in ds:
                raise KeyError(
                    f"{data_var!r} is not in the {self.name} file {path.name}"
                )
            ds = ds[[data_var]]
        ds.attrs["seagrid_source"] = self.name + (
            f":{self.variant}" if self.variant else ""
        )
        return ds

    def open_dataarray(
        self,
        dtm: DatetimeLike | None = None,
        data_var: str | None = None,
        **kwargs: Any,
    ) -> xr.DataArray:
        """Open one variable of one time step.

        Parameters
        ----------
        dtm : str, pandas.Timestamp, numpy.datetime64 or datetime, optional
            Any time in the time step.  Default: the first date of
            :meth:`time_range` (cached after the first download).
        data_var : str, optional
            Variable.  Default :attr:`default_data_var`, else the first of
            :attr:`data_vars`.
        **kwargs
            Passed to :meth:`open_dataset`.

        Returns
        -------
        xarray.DataArray
        """
        dv = (
            data_var
            or self.default_data_var
            or (self.data_vars[0] if self.data_vars else None)
        )
        if dv is None:
            raise ValueError(f"{self.name} needs a data_var")
        da = self.open_dataset(dtm, dv, **kwargs)[dv]
        da.attrs.setdefault("seagrid_source", self.name)
        return da

    def open_mfdataset(
        self,
        start: DatetimeLike,
        end: DatetimeLike,
        data_var: str | None = None,
        *,
        timetype: str | None = None,
        resolution: str | None = None,
        errors: Errors = "raise",
        **kwargs: Any,
    ) -> xr.Dataset:
        """Open every time step in a range as one dataset along ``time``.

        Parameters
        ----------
        start, end : str, pandas.Timestamp, numpy.datetime64 or datetime
            Range (inclusive).
        data_var, timetype, resolution : str, optional
            As for :meth:`open_dataset`.
        errors : {"raise", "warn", "ignore"}, optional
            What to do when a time step cannot be opened.
        **kwargs
            Passed to :meth:`open_dataset`.

        Returns
        -------
        xarray.Dataset

        Raises
        ------
        FileNotFoundError
            If no time step in the range could be opened.
        """
        _, tt, _ = self._args(data_var, timetype, resolution)
        parts = []
        for dtm in self.dtm_vec(tt, start, end):
            try:
                ds = self.open_dataset(
                    dtm, data_var, timetype=tt, resolution=resolution, **kwargs
                )
            except (DownloadError, FileNotFoundError, OSError) as err:
                if errors == "raise":
                    raise
                if errors == "warn":
                    warnings.warn(
                        f"{self.name} {dtm.date()}: {err}", UserWarning, stacklevel=2
                    )
                continue
            if "time" not in ds.dims:
                ds = ds.expand_dims("time")
            parts.append(ds)
        if not parts:
            raise FileNotFoundError(f"no {self.name} data between {start} and {end}")
        return xr.concat(parts, dim="time", combine_attrs="drop_conflicts")

    # -- grid ----------------------------------------------------------------------

    def grid(self, resolution: str | None = None, *, full: bool = False) -> grids.Grid:
        """Return the horizontal grid of the source.

        The grid comes from the ``grid`` setting (a grid name, a regular
        grid or a pyresample area, optionally per resolution, see
        :func:`seagrid.grids.from_settings`), or from :meth:`_grid`.  With a
        :attr:`bbox` it is the part of that grid inside the box, the grid
        of what :meth:`open_dataset` returns.

        Parameters
        ----------
        resolution : str, optional
            Default :attr:`default_resolution`.
        full : bool, optional
            Return the whole grid, ignoring :attr:`bbox`.  Default False.

        Returns
        -------
        seagrid.grids.Grid
        """
        _, _, res = self._args(None, None, resolution)
        if res not in self._grids:
            spec = self.settings.get("grid")
            if isinstance(spec, Mapping) and res is not None and res in spec:
                spec = spec[res]
            elif isinstance(spec, Mapping) and any(r in spec for r in self.resolutions):
                spec = None
            grid = grids.from_settings(spec) if spec else self._grid(res)
            if grid.name is None or grid.name.startswith("regular_"):
                grid.name = f"{self.name}_{res}" if res else self.name
            self._grids[res] = grid
        whole = self._grids[res]
        if full or self._bbox is None:
            return whole
        key = (res, self._bbox)
        if key not in self._box_grids:
            try:
                sub = whole.subset(*self._bbox_bounds())
            except ValueError as err:
                raise ValueError(
                    f"{self.name}: the box {self._box_tag()} must hold at least "
                    f"2 x 2 cells of the grid {whole.name}"
                ) from err
            sub.name = f"{whole.name}_{self._box_tag()}"
            self._box_grids[key] = sub
        return self._box_grids[key]

    def _tag(self, *parts: str | None) -> str | None:
        """Join the non-empty *parts* and the box tag with ``_`` (None if empty)."""
        return "_".join(p for p in (*parts, self._box_tag()) if p) or None

    def _cut_to_box(self, field: xr.DataArray, resolution: str | None) -> xr.DataArray:
        """Return the part of a field of the whole grid inside :attr:`bbox`."""
        if self._bbox is None:
            return field
        j, i = self.grid(resolution, full=True).bbox_slices(*self._bbox_bounds())
        jdim, idim = self.grid(resolution, full=True).dims
        return field.isel({jdim: j, idim: i})

    def setup_grid(self, resolution: str | None = None, **kwargs: Any) -> grids.Grid:
        """Return :meth:`grid`; the 2.x name, used by :class:`seagrid.match.Match`."""
        return self.grid(resolution)

    # -- geographic fields -----------------------------------------------------------

    def _grid_field(
        self, name: str, resolution: str | None, cache: bool
    ) -> NDArray[np.float64]:
        """Return a coordinate or metric of :meth:`grid`, cached in :attr:`_cache`."""
        _, _, res = self._args(None, None, resolution)
        key = (name, self._tag(res))
        if cache and key in self._cache:
            return self._cache[key]
        grid = self.grid(res)
        if not cache:  # a new Grid object computes it again and keeps nothing
            fresh = grids.Grid(grid.lat, grid.lon, name=grid.name)
            return np.array(getattr(fresh, name))
        value = getattr(grid, name)
        if value.flags.writeable:
            value.flags.writeable = False
        self._cache[key] = value
        return value

    def lats(
        self, resolution: str | None = None, *, cache: bool = True
    ) -> NDArray[np.float64]:
        """Return the 2-D cell-centre latitudes of the source grid, in degrees.

        Parameters
        ----------
        resolution : str, optional
            Default :attr:`default_resolution`.
        cache : bool, optional
            Keep the result for later calls (see :meth:`clear_cache`).
            With False it is computed again and not kept.  Default True.

        Returns
        -------
        numpy.ndarray
            Shape ``grid().shape``; read-only when cached.

        See Also
        --------
        lons, dx, dy, area, landmask, distance_from_land
        """
        return self._grid_field("lats", resolution, cache)

    def lons(
        self, resolution: str | None = None, *, cache: bool = True
    ) -> NDArray[np.float64]:
        """Return the 2-D cell-centre longitudes of the source grid, in degrees.

        Parameters and caching as in :meth:`lats`.
        """
        return self._grid_field("lons", resolution, cache)

    def dx(
        self, resolution: str | None = None, *, cache: bool = True
    ) -> NDArray[np.float64]:
        """Return the zonal cell width in metres.

        Parameters and caching as in :meth:`lats`.
        """
        return self._grid_field("dx", resolution, cache)

    def dy(
        self, resolution: str | None = None, *, cache: bool = True
    ) -> NDArray[np.float64]:
        """Return the meridional cell height in metres.

        Parameters and caching as in :meth:`lats`.
        """
        return self._grid_field("dy", resolution, cache)

    def area(
        self, resolution: str | None = None, *, cache: bool = True
    ) -> NDArray[np.float64]:
        """Return the cell area in m².

        Parameters and caching as in :meth:`lats`.
        """
        return self._grid_field("area", resolution, cache)

    def geodir(self) -> pathlib.Path:
        """Return the directory where :meth:`landmask` and friends are stored.

        The ``geodir`` setting if the source's section has one, else
        ``<datadir>/geo`` (``geo_<variant>`` for a variant).

        Returns
        -------
        pathlib.Path
        """
        if self.settings.get("geodir"):
            return pathlib.Path(str(self.settings["geodir"])).expanduser()
        sub = f"geo_{self.variant}" if self.variant else "geo"
        return self.datadir() / sub

    def _stored_field(
        self,
        name: str,
        tag: str | None,
        build: Any,
        use_cache: bool,
        grid: grids.Grid,
    ) -> xr.DataArray:
        """Return a field from memory, from Zarr in :meth:`geodir`, or *build* it.

        A stored field is used only if it was built on the same grid (the
        ``seagrid_grid`` attribute is a hash of the grid's coordinates).
        The tag of :attr:`bbox` is added to *tag*.
        """
        tag = self._tag(tag)
        key = (name, tag)
        if use_cache and key in self._cache:
            return self._cache[key]
        path = self.geodir() / (f"{name}_{tag}.zarr" if tag else f"{name}.zarr")
        fingerprint = _grid_fingerprint(grid)
        value: xr.DataArray | None = None
        if use_cache and cache.is_complete(path, name):
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message=".*Consolidated metadata.*")
                stored = xr.open_zarr(path)[name].load()
            if stored.attrs.get("seagrid_grid") == fingerprint:
                value = stored
            else:
                log.warning("%s was built on another grid; building it again", path)
        if value is None:
            value = build()
            value.attrs["seagrid_grid"] = fingerprint
            if use_cache:
                self._write_field(value, path)
        if use_cache:
            value.values.flags.writeable = False
            self._cache[key] = value
        return value

    @staticmethod
    def _write_field(value: xr.DataArray, path: pathlib.Path) -> None:
        """Write *value* to the Zarr store *path* (atomically, via ``.partial``)."""
        import zarr

        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.partial(path)
        cache.discard(path)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*Consolidated metadata.*")
            write_zarr(value.to_dataset(name=value.name), tmp)
            zarr.consolidate_metadata(str(tmp))
        cache.finish(path)
        log.info("stored %s", path)

    def landmask(
        self, resolution: str | None = None, *, cache: bool = True
    ) -> xr.DataArray:
        """Return the land mask of the source grid.

        Land comes from the source itself where it has a land flag
        (:attr:`land_from`): the ``mask`` variable of the GHRSST L4 products
        (OSTIA, AVHRR OI, MUR), the missing cells of a model's surface field
        (SMOC, CMEMS BGC, the carbonate system), or ``kmt`` for the models
        on their own grids.  Otherwise it is GEBCO (downloaded on first use,
        about 7.5 GB), reduced to the land fraction of each cell: a cell is
        land if more than half of it is above sea level.

        Parameters
        ----------
        resolution : str, optional
            Default :attr:`default_resolution`.
        cache : bool, optional
            Keep the mask in memory and store it as Zarr in :meth:`geodir`,
            and use the stored mask next time.  With False it is built
            again and neither kept nor stored.  Default True.

        Returns
        -------
        xarray.DataArray
            Boolean on the source grid, True on land.  Read-only when
            cached (use ``.copy()`` to modify it).

        See Also
        --------
        distance_from_land, seagrid.geospatial.landmask_from_elevation,
        seagrid.geospatial.landmask_from_flags
        """
        _, _, res = self._args(None, None, resolution)
        grid = self.grid(res)
        return self._stored_field(
            "landmask", res, lambda: self._landmask(res), cache, grid
        )

    def distance_from_land(
        self, resolution: str | None = None, *, cache: bool = True
    ) -> xr.DataArray:
        """Return the great-circle distance from each cell centre to land, in km.

        Parameters
        ----------
        resolution : str, optional
            Default :attr:`default_resolution`.
        cache : bool, optional
            As in :meth:`landmask` (both the mask and the distance).

        Returns
        -------
        xarray.DataArray
            float32 km on the source grid, 0 on land; NaN everywhere (with
            a warning) if the grid has no land.

        See Also
        --------
        landmask, seagrid.geospatial.distance_to_mask
        """
        _, _, res = self._args(None, None, resolution)
        if self._bbox is not None:
            # Land just outside the box counts too: cut the whole-grid field.
            key = ("distance_from_land", self._tag(res))
            if cache and key in self._cache:
                return self._cache[key]
            whole = self._unboxed().distance_from_land(res, cache=cache)
            out = self._cut_to_box(whole, res)
            if cache:
                self._cache[key] = out
            return out
        grid = self.grid(res)

        def build() -> xr.DataArray:
            land = self.landmask(res, cache=cache)
            return _distance(land, grid.lons, grid.lats, self.name)

        return self._stored_field("distance_from_land", res, build, cache, grid)

    def clear_cache(self, *, disk: bool = False) -> None:
        """Forget the geographic fields and grids kept in memory.

        Parameters
        ----------
        disk : bool, optional
            Also delete the stored land masks and distances in
            :meth:`geodir`.  Default False.
        """
        self._cache.clear()
        self._grids.clear()
        self._box_grids.clear()
        if disk and self.geodir().exists():
            import shutil

            shutil.rmtree(self.geodir())

    def longhurst_provinces(
        self,
        resolution: str | None = None,
        *,
        version: str | None = None,
        fill: bool = True,
        cache: bool = True,
    ) -> xr.DataArray:
        """Return the Longhurst province of every cell of the source grid.

        The provinces (see :mod:`seagrid.longhurst`) are taken at each cell
        centre: from the 1/6° grid of the 2007 version, or from the polygons
        of the 1995 version.  Their coastline is coarse, so some ocean cells
        near the coast fall in no province; with *fill* they take the
        nearest one, using :meth:`landmask` to tell ocean from land.

        Parameters
        ----------
        resolution : str, optional
            Default :attr:`default_resolution`.
        version : {"2007", "1995"}, optional
            Default ``"2007"`` (57 provinces).  ``"1995"`` (54 provinces,
            other numbers) warns.
        fill : bool, optional
            Give ocean cells outside every polygon the nearest province.
            Default True.  Needs :meth:`landmask` (which may download GEBCO).
        cache : bool, optional
            Keep the result in memory and as Zarr in :meth:`geodir`, as for
            :meth:`landmask`.  Default True.

        Returns
        -------
        xarray.DataArray
            int16 province numbers (``1``–``57``, or ``1``–``54`` for 1995;
            0 on land and, without *fill*, outside every province).
            ``attrs["flag_values"]`` and ``attrs["flag_meanings"]`` give the
            province codes (spaces in codes such as ``NAST E`` become ``_``).

        See Also
        --------
        longhurst_biomes, longhurst_basins, seagrid.longhurst.province_table
        """
        from seagrid.sources.static import longhurst

        ver = longhurst.check_version(version)
        if ver == "1995":
            longhurst.warn_1995()
        _, _, res = self._args(None, None, resolution)
        if self._bbox is not None:
            # Filling looks for the nearest province, also outside the box.
            key = ("longhurst_provinces", self._tag(res, ver, str(fill)))
            if cache and key in self._cache:
                return self._cache[key]
            whole = self._unboxed().longhurst_provinces(
                res, version=ver, fill=fill, cache=cache
            )
            out = self._cut_to_box(whole, res)
            if cache:
                self._cache[key] = out
            return out
        grid = self.grid(res)
        # The version is always in the name, so a field stored before versions
        # existed (or of the other version) is never reused.
        tag = "_".join(p for p in (res, ver, None if fill else "nofill") if p)

        def build() -> xr.DataArray:
            from seagrid import geospatial

            source = registry.get_source(
                "longhurst", variant=None if ver == "2007" else ver
            )
            assert isinstance(source, longhurst.Longhurst)
            out = grid.data_array(source.regions_on(grid), name="longhurst_provinces")
            if fill:
                ocean = ~np.asarray(self._ocean_landmask(res, cache), dtype=bool)
                values = geospatial.fill_nearest(
                    out.values, grid.lons, grid.lats, ocean
                )
                values[~ocean] = 0
                out = out.copy(data=values)
            table = longhurst.province_table(ver)
            out.attrs = {
                "long_name": f"Longhurst province ({ver} version)",
                "longhurst_version": ver,
                "flag_values": table["ID"].to_numpy(dtype="int16"),
                "flag_meanings": " ".join(c.replace(" ", "_") for c in table["Code"]),
                "filled": int(fill),
            }
            return out

        return self._stored_field("longhurst_provinces", tag, build, cache, grid)

    def _longhurst_lookup(
        self,
        kind: str,
        resolution: str | None,
        version: str | None,
        fill: bool,
        cache: bool,
    ) -> xr.DataArray:
        from seagrid.sources.static import longhurst

        ver = longhurst.check_version(version)
        _, _, res = self._args(None, None, resolution)
        key = (f"longhurst_{kind}s", self._tag(res, ver, str(fill)))
        if cache and key in self._cache:
            if ver == "1995":
                longhurst.warn_1995(stacklevel=4)
            return self._cache[key]
        provinces = self.longhurst_provinces(res, version=ver, fill=fill, cache=cache)
        codes = longhurst.BIOMES if kind == "biome" else longhurst.BASINS
        out = provinces.copy(data=longhurst.lookup(provinces.values, kind, ver))
        out.name = f"longhurst_{kind}s"
        out.attrs = {
            "long_name": f"Longhurst {kind}",
            "flag_values": np.array(list(codes.values()), dtype="int16"),
            "flag_meanings": " ".join(codes),
        }
        if cache:
            out.values.flags.writeable = False
            self._cache[key] = out
        return out

    def longhurst_biomes(
        self,
        resolution: str | None = None,
        *,
        version: str | None = None,
        fill: bool = True,
        cache: bool = True,
    ) -> xr.DataArray:
        """Return the Longhurst biome of every cell (see :meth:`longhurst_provinces`).

        Returns
        -------
        xarray.DataArray
            int16: 0 land, 1 Coastal, 2 Polar, 3 Trades, 4 Westerlies
            (:data:`seagrid.longhurst.BIOMES`).
        """
        return self._longhurst_lookup("biome", resolution, version, fill, cache)

    def longhurst_basins(
        self,
        resolution: str | None = None,
        *,
        version: str | None = None,
        fill: bool = True,
        cache: bool = True,
    ) -> xr.DataArray:
        """Return the ocean basin of every cell (see :meth:`longhurst_provinces`).

        Returns
        -------
        xarray.DataArray
            int16: 0 land, 1 Arctic, 2 Atlantic, 3 Indian, 4 Pacific,
            5 Southern (:data:`seagrid.longhurst.BASINS`).
        """
        return self._longhurst_lookup("basin", resolution, version, fill, cache)

    def _ocean_landmask(self, resolution: str | None, cache: bool) -> xr.DataArray:
        """Return the surface land mask used to fill Longhurst provinces."""
        return self.landmask(resolution, cache=cache)

    def _landmask(self, resolution: str | None) -> xr.DataArray:
        """Build the land mask (see :attr:`land_from`); override for other sources."""
        from seagrid import geospatial

        grid = self.grid(resolution)
        if self.land_from == "gebco":
            log.info("%s: land mask from GEBCO", self.name)
            return geospatial.landmask_from_elevation(_gebco_elevation(), grid)
        ds = self.open_dataset(None, resolution=resolution)
        if self.land_from == "flags":
            field = ds["mask"]
        elif self.land_from == "nan":
            field = ds[self.default_data_var or self.data_vars[0]]
        else:
            raise ValueError(f"{self.name}: unknown land_from {self.land_from!r}")
        field = field.isel({d: 0 for d in field.dims if d not in grid.dims})
        field = field.transpose(*grid.dims)
        if field.shape != grid.shape:
            raise ValueError(
                f"{self.name}: {field.name} has shape {field.shape}, "
                f"the grid {grid.shape}"
            )
        values = np.asarray(field)
        if self.land_from == "flags":
            land = geospatial.landmask_from_flags(values)
        else:
            land = ~np.isfinite(values)
        out = grid.data_array(land, name="landmask")
        out.attrs = {
            "long_name": "land mask",
            "source": f"{self.name} {field.name} ({self.land_from})",
        }
        return out

    # -- analysis ------------------------------------------------------------------

    def regrid(
        self,
        target: Any,
        dtm: DatetimeLike | None = None,
        data_var: str | None = None,
        *,
        method: str = "bin",
        stat: str = "mean",
        fill: bool = False,
        **kwargs: Any,
    ) -> xr.Dataset:
        """Open one time step and resample it onto another grid.

        Parameters
        ----------
        target : seagrid.grids.Grid, pyresample geometry or grid name
            Grid of the result, e.g. ``seagrid.grids.cbiomes_halfdeg()``.
        dtm : str, pandas.Timestamp, numpy.datetime64 or datetime, optional
            Any time in the time step.  Default: the first available date.
        data_var : str, optional
            Only this variable.  Default: all variables on the grid.
        method : {"bin", "nearest"}, optional
            See :func:`seagrid.resample.regrid`.  Default ``"bin"``.
        stat : {"mean", "sum", "count", "min", "max"}, optional
            Statistic for ``method="bin"``.  Default ``"mean"``.
        fill : bool, optional
            Fill empty target cells by nearest neighbour.  Default False.
        **kwargs
            Passed to :meth:`open_dataset` (``timetype``, ``resolution``).

        Returns
        -------
        xarray.Dataset

        See Also
        --------
        seagrid.resample.regrid
        """
        from seagrid.resample import regrid

        ds = self.open_dataset(dtm, data_var, **kwargs)
        if data_var is not None:
            ds = ds[[data_var]]
        out = regrid(
            ds,
            target,
            source=self.grid(kwargs.get("resolution")),
            method=method,  # type: ignore[arg-type]
            stat=stat,  # type: ignore[arg-type]
            fill=fill,
        )
        assert isinstance(out, xr.Dataset)
        return out

    def match(
        self,
        lon: Any,
        lat: Any,
        time: Any,
        data_var: str | None = None,
        *,
        nei: int = 1,
        days_behind: int = 0,
        days_ahead: int = 0,
        max_distance: float | None = None,
        progress: bool = False,
        **kwargs: Any,
    ) -> np.ndarray:
        """Return the value of the source at each of a set of observations.

        Each time step is opened once for all observations in it.

        Parameters
        ----------
        lon, lat : array_like
            Positions in decimal degrees.
        time : array_like
            Time of each observation.
        data_var : str, optional
            Variable.  Default :attr:`default_data_var`.
        nei : int, optional
            Use the nearest finite of the *nei* nearest cells.  Default 1.
        days_behind, days_ahead : int, optional
            Also sample days before and after (one column per day).
        max_distance : float, optional
            NaN for observations farther than this (metres) from a cell centre.
        progress : bool, optional
            Show a progress bar.  Default False.
        **kwargs
            Passed to :meth:`open_dataset` (``timetype``, ``resolution``).

        Returns
        -------
        numpy.ndarray
            One value per observation (see :meth:`seagrid.match.Match.sample`).

        Examples
        --------
        >>> df["sst"] = ostia.match(df.lon, df.lat, df.index)  # doctest: +SKIP
        """
        from seagrid.match import Match

        mt = Match(self, dskw=kwargs, max_distance=max_distance, progress=progress)
        return mt.sample(
            lon,
            lat,
            time,
            data_var,
            nei=nei,
            days_behind=days_behind,
            days_ahead=days_ahead,
        )

    def climatology(self, data_var: str | None = None, **kwargs: Any) -> xr.DataArray:
        """Build (or read the cached) monthly climatology of a variable.

        Parameters
        ----------
        data_var : str, optional
            Variable.  Default :attr:`default_data_var`.
        **kwargs
            ``grid`` (default: CBIOMES 0.5°), ``start``, ``end``,
            ``timetype``, ``stat`` (``"median"`` or ``"mean"``) and the
            other keywords of :func:`seagrid.climatology.build`.

        Returns
        -------
        xarray.DataArray
            Dimensions ``(month, lat, lon)``.

        See Also
        --------
        seagrid.climatology.build
        """
        from seagrid.climatology import build

        return build(self, data_var, **kwargs)

    # -- hooks ---------------------------------------------------------------------

    def _filename(
        self,
        dtm: pd.Timestamp,
        data_var: str | None,
        timetype: str,
        resolution: str | None,
    ) -> str:
        raise NotImplementedError(f"{type(self).__name__} must implement _filename")

    def _relpath(
        self,
        dtm: pd.Timestamp,
        data_var: str | None,
        timetype: str,
        resolution: str | None,
    ) -> str:
        """Return the cached file's path relative to :meth:`datadir`.

        Default: :meth:`_filename`.  Override to add subdirectories, e.g. one
        per year.
        """
        return self._filename(dtm, data_var, timetype, resolution)

    def _native_relpath(
        self,
        dtm: pd.Timestamp,
        data_var: str | None,
        timetype: str,
        resolution: str | None,
    ) -> str:
        """Return :meth:`_relpath`, tagged with the box if only the box is fetched."""
        rel = self._relpath(dtm, data_var, timetype, resolution)
        if self._subset_download(timetype):
            rel = _with_tag(rel, str(self._box_tag()))
        return rel

    def _vars_in_file(self, data_var: str | None) -> list[str | None]:
        """Return the variables recorded in the inventory for *data_var*'s file.

        Default: *data_var* only.  Sources with several variables per file
        and ``one_var_per_file`` (e.g. ``uvel`` and ``vvel`` together)
        return all of them.
        """
        return [data_var]

    def _cache_var(self, data_var: str | None) -> str | None:
        """Return the name of *data_var* in the cached file."""
        return data_var

    def _remote_url(
        self,
        dtm: pd.Timestamp,
        data_var: str | None,
        timetype: str,
        resolution: str | None,
    ) -> str:
        raise NotImplementedError(f"{type(self).__name__} has no remote URLs")

    def _fetch(
        self,
        dtm: pd.Timestamp,
        data_var: str | None,
        timetype: str,
        resolution: str | None,
        dest: pathlib.Path,
    ) -> pathlib.Path:
        """Download one native file to *dest*.

        Default: HTTP download of :meth:`_remote_url`.
        """
        return http.fetch(
            self._remote_url(dtm, data_var, timetype, resolution),
            dest,
            timeout=float(self.settings.get("timeout", 60)),
            progress=bool(self.settings.get("progress", False)),
            force=True,
        )

    def _remote_exists(
        self,
        dtm: pd.Timestamp,
        data_var: str | None,
        timetype: str,
        resolution: str | None,
    ) -> bool:
        """Default: an HTTP HEAD request on :meth:`_remote_url`."""
        return http.remote_exists(self._remote_url(dtm, data_var, timetype, resolution))

    def _open_file(self, path: pathlib.Path, **xr_kwargs: Any) -> xr.Dataset:
        if path.suffix == ".zarr":
            xr_kwargs.setdefault("engine", "zarr")
        return xr.open_dataset(path, **xr_kwargs)

    def _postprocess(
        self,
        ds: xr.Dataset,
        *,
        dtm: pd.Timestamp,
        data_var: str | None,
        timetype: str,
        resolution: str | None,
    ) -> xr.Dataset:
        """Bring a freshly opened native file to seagrid conventions."""
        return ascending_lat(ds)

    def _grid(self, resolution: str | None) -> grids.Grid:
        """Return the grid when there is no ``grid`` setting: read it from a file."""
        start, _ = self.time_range()
        whole = self._unboxed()
        return grids.from_dataset(whole.open_dataset(start, resolution=resolution))

    def _unboxed(self) -> DataSource:
        """Return a shallow copy of this source without a box.

        It shares the grids and the memory cache (whose keys include the box
        tag), so fields of the whole grid are computed once.
        """
        import copy

        other = copy.copy(self)
        other._bbox = None
        return other

    # -- internals -----------------------------------------------------------------

    def _standardize(
        self, ds: xr.Dataset, ts: pd.Timestamp, timetype: str
    ) -> xr.Dataset:
        """Ensure a ``time`` coordinate (the start of the time step)."""
        if timetype == "static":
            return ds
        if "time" not in ds.coords and "time" not in ds.dims:
            ds = ds.assign_coords(time=timetypes.period_start(ts, timetype))
        return ds

    def _bbox_defaults(
        self,
        lat_bounds: tuple[float, float] | None,
        lon_bounds: tuple[float, float] | None,
    ) -> tuple[tuple[float, float] | None, tuple[float, float] | None]:
        box_lat, box_lon = self._bbox_bounds()
        if lat_bounds is None:
            lat_bounds = box_lat
        if lon_bounds is None:
            lon_bounds = box_lon
        if lat_bounds is not None and tuple(map(float, lat_bounds)) == (-90.0, 90.0):
            lat_bounds = None
        if lon_bounds is not None and tuple(map(float, lon_bounds)) == (-180.0, 180.0):
            lon_bounds = None
        return lat_bounds, lon_bounds

    def _subset(
        self,
        ds: xr.Dataset,
        lat_bounds: tuple[float, float] | None,
        lon_bounds: tuple[float, float] | None,
    ) -> xr.Dataset:
        lat_bounds, lon_bounds = self._bbox_defaults(lat_bounds, lon_bounds)
        if lat_bounds is None and lon_bounds is None:
            return ds
        grid = grids.from_dataset(ds)
        j, i = grid.bbox_slices(lat_bounds, lon_bounds)
        jdim, idim = grid.dims if grid.is_rectilinear else ds["lat"].dims[-2:]
        return ds.isel({jdim: j, idim: i})

    def _derived_path(
        self,
        ts: pd.Timestamp,
        data_var: str | None,
        timetype: str,
        resolution: str | None,
    ) -> pathlib.Path:
        start = timetypes.period_start(ts, timetype)
        parts = [
            self.name,
            self.variant,
            data_var or "all",
            resolution,
            timetype,
            f"{start:%Y%m%d}",
            self._box_tag(),
        ]
        name = "_".join(p for p in parts if p)
        folder = self.datadir(timetype, resolution) / "derived"
        legacy = folder / f"{name}.nc"  # written by seagrid < 2.8
        if legacy.exists() and not (folder / f"{name}.zarr").exists():
            return legacy
        return folder / f"{name}.zarr"

    def _aggregate_from(self, timetype: str) -> str:
        order = _ORDER.index(timetype)
        finer = [
            t for t in self.native_timetypes if t in _ORDER and _ORDER.index(t) < order
        ]
        if not finer:
            raise ValueError(f"{self.name} has no time type finer than {timetype!r}")
        return max(finer, key=_ORDER.index)

    def _build_derived(
        self,
        ts: pd.Timestamp,
        data_var: str | None,
        timetype: str,
        resolution: str | None,
        *,
        force: bool = False,
    ) -> pathlib.Path:
        """Compute and cache the mean of the finer native files of one period.

        The mean is accumulated one file at a time, so only one time step
        is held in memory.  Files that are missing (or fail to download or
        open) are skipped with a warning; the number used and the dates
        skipped are recorded in the history and in the ``seagrid_n_files``
        and ``seagrid_missing`` attributes.  Rebuild with ``force=True``
        once the missing files exist.

        Raises
        ------
        FileNotFoundError
            If the period reaches past the end of the source's time range
            (it is not complete yet), or if none of its files exist.
        """
        dest = self._derived_path(ts, data_var, timetype, resolution)
        force = force or self._stale(dest, ts, timetype)
        if cache.cached(dest, force=force, label=self.name):
            return dest
        base = self._aggregate_from(timetype)
        start, end = timetypes.period(ts, timetype)
        steps = timetypes.date_range(start, end + pd.Timedelta(hours=23), base)
        steps = steps[steps <= end + pd.Timedelta(hours=23)]
        last = self.time_range(base)[1]
        if steps[-1].normalize() > last:
            raise FileNotFoundError(
                f"{self.name}: the {timetype} period starting {start.date()} is not "
                f"complete; {base} files exist until {last.date()}"
            )
        missing: list[pd.Timestamp] = []
        used: list[pd.Timestamp] = []
        sums: dict[str, np.ndarray] = {}
        counts: dict[str, np.ndarray] = {}
        template: xr.Dataset | None = None
        for step in steps:
            try:
                ds = self.open_dataset(
                    step,
                    data_var,
                    timetype=base,
                    resolution=resolution,
                )
            except (DownloadError, FileNotFoundError, OSError) as err:
                log.debug("%s %s: %s", self.name, step.date(), err)
                missing.append(step)
                continue
            used.append(step)
            if "time" in ds.dims:
                ds = ds.isel(time=0, drop=True)
            ds = ds.drop_vars("time", errors="ignore")
            if template is None:
                template = ds
            for var, da in ds.data_vars.items():
                if not np.issubdtype(da.dtype, np.number):
                    continue
                values = np.asarray(da.values, dtype="float64")
                ok = np.isfinite(values)
                key = str(var)
                sums[key] = sums.get(key, 0) + np.where(ok, values, 0.0)
                counts[key] = counts.get(key, 0) + ok
        if template is None:
            raise FileNotFoundError(
                f"{self.name}: none of the {len(steps)} {base} files of the "
                f"{timetype} period starting {start.date()} could be opened"
            )
        if missing:
            dates = ", ".join(f"{d.date()}" for d in missing)
            warnings.warn(
                f"{self.name}: {timetype} mean for {start.date()} built from "
                f"{len(used)} of {len(steps)} {base} files; missing: {dates}",
                stacklevel=4,
            )
        out = template.copy()
        for var in sums:
            with np.errstate(invalid="ignore", divide="ignore"):
                mean = sums[var] / counts[var]
            out[var] = (template[var].dims, mean.astype("float32"), template[var].attrs)
        out = out.assign_coords(time=start)
        out.attrs = dict(template.attrs)
        out.attrs["seagrid_n_files"] = len(used)
        out.attrs["seagrid_missing"] = " ".join(f"{d:%Y-%m-%d}" for d in missing)
        note = f"; missing {len(missing)}" if missing else ""
        add_history(
            out,
            f"{timetype} mean of {len(used)} {base} files "
            f"({steps[0].date()} – {steps[-1].date()}{note})",
        )
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.suffix != ".zarr":  # an old .nc mean is rebuilt as Zarr
            cache.discard(dest)
            dest = dest.with_suffix(".zarr")
        write_zarr(out, cache.partial(dest))
        cache.finish(dest)
        log.info("built %s", dest)
        return dest

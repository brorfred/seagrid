"""Monthly climatologies of any data source on any grid.

:func:`build` opens every time step of a source in a date range, bins each
onto a target grid (by default the CBIOMES global 0.5° grid), and reduces
them per calendar month.  The result is cached as netCDF in the source's
data directory.  Data sources offer the same as
:meth:`seagrid.sources.DataSource.climatology`::

    from seagrid import modis

    chl = modis.climatology("chlor_a", start="2003-01-01", end="2020-12-31")

This replaces the three 2.x ``cbiomes()`` functions (GHRSST, AVHRR, GEBCO).
"""

from __future__ import annotations

import logging
import pathlib
import warnings
from typing import Any, Literal

import numpy as np
import pandas as pd
import xarray as xr
from numpy.typing import ArrayLike, NDArray

from seagrid.download import DownloadError
from seagrid.download import cache as download_cache
from seagrid.grids import Grid, as_grid, cbiomes_halfdeg
from seagrid.resample import BinResampler
from seagrid.typing import DatetimeLike

__all__ = ["CBIOMES_Global_HalfDeg", "array2da", "build", "monthly_dataarray"]

log = logging.getLogger("seagrid.climatology")

Stat = Literal["median", "mean"]
Errors = Literal["raise", "warn", "ignore"]
MONTHS = np.arange(1, 13)


def monthly_dataarray(
    arr: ArrayLike, grid: Any = None, name: str | None = None
) -> xr.DataArray:
    """Wrap a monthly field in an :class:`xarray.DataArray` with a ``month`` axis.

    Parameters
    ----------
    arr : array_like
        Shape ``(12, ny, nx)``, or ``(ny, nx)`` for a field that is the same
        in every month (it is repeated).
    grid : Grid or pyresample geometry, optional
        Grid of the field.  Default: the CBIOMES 0.5° grid.
    name : str, optional
        Name of the DataArray.

    Returns
    -------
    xarray.DataArray
        Dimensions ``(month, lat, lon)``, ``month`` = 1 ... 12.

    Examples
    --------
    >>> import numpy as np
    >>> monthly_dataarray(np.zeros((360, 720))).dims
    ('month', 'lat', 'lon')
    """
    g = cbiomes_halfdeg() if grid is None else as_grid(grid)
    data = np.asarray(arr)
    if data.ndim == 2:
        data = np.broadcast_to(data, (12, *data.shape)).copy()
    if data.shape[0] != 12:
        raise ValueError(f"expected 12 months, got shape {data.shape}")
    return g.data_array(data, name=name, dims=("month",), month=MONTHS)


def array2da(arr: ArrayLike) -> xr.DataArray:
    """Return :func:`monthly_dataarray` on the CBIOMES grid (the 2.x name)."""
    return monthly_dataarray(arr)


def _resolve_source(source: Any) -> Any:
    from seagrid.sources import DataSource, get_source

    if isinstance(source, DataSource):
        return source
    if isinstance(source, str):
        return get_source(source)
    factory = getattr(source, "source", None)
    if callable(factory):
        return getattr(factory, "default", factory)()
    raise TypeError(f"not a data source: {source!r}")


def cache_path(
    source: Any,
    data_var: str,
    grid: Grid,
    timetype: str,
    stat: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> pathlib.Path:
    """Return where :func:`build` caches a climatology.

    ``<datadir>/climatology/<source>_<data_var>_<grid>_<timetype>_<stat>_<start>-<end>.zarr``,
    with the tag of the source's bounding box (``_N30-N60_W40-E0``) before
    ``.zarr`` if it has one.  A ``.nc`` climatology written by seagrid < 2.8
    is used if it exists.
    """
    from seagrid.sources.base import bbox_tag

    box = getattr(source, "bbox", None)
    tag = f"_{bbox_tag(box)}" if box is not None else ""
    name = (
        f"{source.name}_{data_var}_{grid.name or 'grid'}_{timetype}_{stat}_"
        f"{start:%Y%m%d}-{end:%Y%m%d}{tag}"
    )
    folder = source.datadir() / "climatology"
    legacy = folder / f"{name}.nc"
    if legacy.exists() and not (folder / f"{name}.zarr").exists():
        return legacy
    return folder / f"{name}.zarr"


def build(
    source: Any,
    data_var: str | None = None,
    *,
    grid: Any = None,
    start: DatetimeLike | None = None,
    end: DatetimeLike | None = None,
    timetype: str | None = None,
    stat: Stat = "median",
    errors: Errors = "warn",
    cache: bool = True,
    force: bool = False,
    **open_kwargs: Any,
) -> xr.DataArray:
    """Build a monthly climatology of a data source on a grid.

    Every time step from *start* to *end* is opened, binned onto *grid*
    (mean of the source cells in each target cell, see
    :class:`seagrid.resample.BinResampler`), and the binned fields of each
    calendar month are reduced with *stat*, ignoring NaN.

    Parameters
    ----------
    source : DataSource, str or source module
        The data source, e.g. ``"modis"`` or ``seagrid.modis``.
    data_var : str, optional
        Variable.  Default: the source's default variable.
    grid : Grid or pyresample geometry, optional
        Target grid.  Default: the CBIOMES 0.5° grid.  If it equals the
        source grid, the fields are used as they are.
    start, end : str, pandas.Timestamp, numpy.datetime64 or datetime, optional
        Range.  Default: the source's whole time range.
    timetype : str, optional
        Time steps to use.  Default ``"monthly"`` if the source has it,
        else its default time type.
    stat : {"median", "mean"}, optional
        Reduction over the years of each month.  Default ``"median"``.
    errors : {"raise", "warn", "ignore"}, optional
        What to do with a time step that cannot be opened.  Default
        ``"warn"``.
    cache : bool, optional
        Read and write the result in the source's data directory
        (:func:`cache_path`).  Default True.
    force : bool, optional
        Rebuild even if a cached result exists.  Default False.
    **open_kwargs
        Passed to :meth:`~seagrid.sources.DataSource.open_dataarray`
        (e.g. ``resolution="9km"``).

    Returns
    -------
    xarray.DataArray
        Dimensions ``(month, lat, lon)`` with a ``n_steps`` coordinate (the
        number of time steps in each month).

    Raises
    ------
    FileNotFoundError
        If no time step could be opened.
    ValueError
        If *stat* is unknown or a time step is on a different grid.
    """
    if stat not in ("median", "mean"):
        raise ValueError(f"stat must be 'median' or 'mean', got {stat!r}")
    src = _resolve_source(source)
    dv = (
        data_var
        or src.default_data_var
        or (src.data_vars[0] if src.data_vars else None)
    )
    if dv is None:
        raise ValueError(f"{src.name} needs a data_var")
    tt = timetype or ("monthly" if "monthly" in src.timetypes else src.default_timetype)
    target = cbiomes_halfdeg() if grid is None else as_grid(grid)
    dtms = src.dtm_vec(tt, start, end)
    if len(dtms) == 0:
        raise FileNotFoundError(f"no {src.name} time steps between {start} and {end}")
    path = cache_path(src, dv, target, tt, stat, dtms[0], dtms[-1])
    if cache and path.exists() and not force:
        log.info("reading cached climatology %s", path)
        engine = "zarr" if path.suffix == ".zarr" else None
        return xr.open_dataarray(path, engine=engine)

    resampler: BinResampler | None = None
    same_grid = False
    per_month: dict[int, list[NDArray[np.float64]]] = {m: [] for m in range(1, 13)}
    sums = np.zeros((12, *target.shape))
    counts = np.zeros((12, *target.shape))
    n_steps = np.zeros(12, dtype=int)
    for dtm in dtms:
        try:
            da = src.open_dataarray(dtm, dv, timetype=tt, **open_kwargs)
        except (DownloadError, FileNotFoundError, OSError) as err:
            if errors == "raise":
                raise
            if errors == "warn":
                log.warning("%s %s: %s", src.name, dtm.date(), err)
            continue
        da = da.squeeze(drop=True)
        if da.ndim != 2:
            raise ValueError(
                f"{src.name} {dv} has dimensions {da.dims}; select a level first "
                "(e.g. depth) so each time step is 2-D"
            )
        if resampler is None and not same_grid:
            src_grid = as_grid(da)
            same_grid = src_grid == target
            if not same_grid:
                resampler = BinResampler(src_grid, target)
        values = np.asarray(da.values, dtype=float)
        if resampler is not None:
            if values.shape != resampler.source.shape:
                raise ValueError(
                    f"{src.name} {dtm.date()} has shape {values.shape}, not "
                    f"{resampler.source.shape}"
                )
            values = resampler.average(values)
        m = int(dtm.month) - 1
        n_steps[m] += 1
        if stat == "median":
            per_month[m + 1].append(values)
        else:
            ok = np.isfinite(values)
            sums[m][ok] += values[ok]
            counts[m] += ok
    if not n_steps.any():
        raise FileNotFoundError(f"no {src.name} {dv} data between {start} and {end}")

    if stat == "median":
        out = np.full((12, *target.shape), np.nan)
        for m, fields in per_month.items():
            if fields:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN cells
                    out[m - 1] = np.nanmedian(np.stack(fields), axis=0)
    else:
        with np.errstate(invalid="ignore", divide="ignore"):
            out = np.where(counts > 0, sums / counts, np.nan)

    result = monthly_dataarray(out, target, name=dv)
    result = result.assign_coords(n_steps=("month", n_steps))
    result.attrs.update(
        {
            "seagrid_source": src.name,
            "seagrid_history": (
                f"monthly {stat} of {int(n_steps.sum())} {tt} {src.name} {dv} "
                f"fields {dtms[0].date()} – {dtms[-1].date()}, binned to "
                f"{target.name or 'target grid'}"
            ),
        }
    )
    if cache:
        from seagrid.sources.base import write_zarr

        path = path.with_suffix(".zarr")  # an old .nc is rebuilt as Zarr
        path.parent.mkdir(parents=True, exist_ok=True)
        part = download_cache.partial(path)
        write_zarr(result.to_dataset(), part)
        download_cache.finish(path)
    return result


class CBIOMES_Global_HalfDeg:  # noqa: N801  (2.x name)
    """The CBIOMES global 0.5° grid, as in 2.x.

    New code uses :func:`seagrid.grids.cbiomes_halfdeg` and :func:`build`.

    Attributes
    ----------
    latvec : numpy.ndarray
        360 cell-centre latitudes, -89.75 ... 89.75.
    lonvec : numpy.ndarray
        720 cell-centre longitudes, -179.75 ... 179.75.
    grid : pyresample.geometry.GridDefinition
        Grid definition of the cells.
    """

    latvec = np.arange(-89.75, 90, 0.5)
    lonvec = np.arange(-179.75, 180, 0.5)

    def __init__(self) -> None:
        self.grid = cbiomes_halfdeg().geometry

    def coarsegrid(self, source_geo_def: Any, data: ArrayLike) -> NDArray[np.float64]:
        """Bin *data* onto the CBIOMES grid by mean (nearest-filled).

        Parameters
        ----------
        source_geo_def : Grid or pyresample geometry
            Grid of *data*.
        data : numpy.ndarray
            2-D field.

        Returns
        -------
        numpy.ndarray
            Shape ``(360, 720)``.
        """
        from seagrid.resample import coarsegrid

        return coarsegrid(source_geo_def, data, cbiomes_halfdeg())

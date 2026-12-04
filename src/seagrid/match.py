"""Match point observations (cruise stations, floats, tracks) to gridded data.

:class:`Match` finds the grid cell of every observation once, then opens each
time step of the data source once and samples all observations of that time
step.  Data sources offer the same as
:meth:`seagrid.sources.DataSource.match`::

    from seagrid import ostia

    df["sst"] = ostia.match(df.lon, df.lat, df.index, "analysed_sst")

Observations are grouped by the source's time step: with a monthly source,
all observations in June 2010 are matched to the June 2010 field.

Examples
--------
>>> import numpy as np, pandas as pd
>>> from seagrid import match, synthetic
>>> mt = match.Match(synthetic)
>>> mt.sameday([10.0], [40.0], pd.DatetimeIndex(["2011-01-01"]), "lats")
array([40.])
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr
from numpy.typing import ArrayLike, NDArray

from seagrid import timetypes
from seagrid.download import DownloadError
from seagrid.grids import Grid, as_grid

__all__ = ["Match", "ll2ij"]

log = logging.getLogger("seagrid.match")

#: Errors that mean "no data for this time step": the step is skipped.
_MISSING = (FileNotFoundError, OSError, DownloadError)


def ll2ij(
    grid: Any,
    lon: ArrayLike,
    lat: ArrayLike,
    *,
    nei: int = 1,
    max_distance: float | None = None,
) -> tuple[NDArray[np.int_], NDArray[np.int_], NDArray[np.float64]]:
    """Return the grid columns, rows and distances of positions.

    Parameters
    ----------
    grid : Grid, pyresample geometry or data source
        The grid (see :func:`seagrid.grids.as_grid`).
    lon, lat : array_like
        Positions in decimal degrees.
    nei : int, optional
        Number of nearest cells per position.  Default 1.
    max_distance : float, optional
        Cells farther away than this (metres) are not matched: their index
        is ``-1``.  Default: no limit.

    Returns
    -------
    i, j : numpy.ndarray of int
        Columns and rows, shape ``(n,)`` or ``(n, nei)`` (nearest first).
    dist : numpy.ndarray
        Distance in metres.

    See Also
    --------
    seagrid.grids.Grid.nearest
    """
    j, i, dist = as_grid(grid).nearest(lon, lat, k=nei)
    if max_distance is not None:
        far = ~(dist <= max_distance)
        i[far] = -1
        j[far] = -1
    return i, j, dist


def _as_source(data_source: Any) -> Any:
    """Return the DataSource behind a name or source module, else None."""
    from seagrid.sources import DataSource, get_source

    if isinstance(data_source, DataSource):
        return data_source
    if isinstance(data_source, str):
        return get_source(data_source)
    source = getattr(data_source, "source", None)
    if callable(source) and not hasattr(data_source, "setup_grid"):
        obj = getattr(source, "default", source)()
        if isinstance(obj, DataSource):
            return obj
    return None


class Match:
    """Match point observations to a gridded data source.

    Parameters
    ----------
    data_source : DataSource, str, module or callable
        A data source (``seagrid.get_source("ostia")``), its name
        (``"ostia"``), its module (``seagrid.ostia``), a 2.x-style module
        with ``setup_grid()`` and ``open_dataset(dtm=..., **kw)``, or a
        callable returning an :class:`xarray.Dataset`.
    lonname, latname : str, optional
        Coordinate names, for a callable data source.
    dskw : dict, optional
        Keywords for ``open_dataset`` (and 2.x ``setup_grid``), e.g.
        ``{"timetype": "monthly"}``.
    grid : Grid or pyresample geometry, optional
        The data grid.  Default: the source's grid.
    max_distance : float, optional
        Observations farther than this (metres) from the nearest cell centre
        get NaN.  Default: no limit.
    progress : bool, optional
        Show a progress bar while opening time steps.  Default False.

    Attributes
    ----------
    grid : seagrid.grids.Grid
        The data grid.
    source : DataSource or None
        The data source, when *data_source* is one.
    """

    def __init__(
        self,
        data_source: Any,
        lonname: str = "lon",
        latname: str = "lat",
        dskw: dict[str, Any] | None = None,
        *,
        grid: Any = None,
        max_distance: float | None = None,
        progress: bool = False,
    ) -> None:
        self.dskw: dict[str, Any] = dict(dskw or {})
        self.latname = latname
        self.lonname = lonname
        self.max_distance = max_distance
        self.progress = progress
        self.source = _as_source(data_source)
        self.open_dataset: Callable[..., xr.Dataset]
        if self.source is not None:
            self.open_dataset = self.source.open_dataset
            resolution = self.dskw.get("resolution")
            default = self.source.grid(resolution)
        elif hasattr(data_source, "setup_grid"):
            self.open_dataset = data_source.open_dataset
            default = data_source.setup_grid(**self.dskw)
        elif callable(data_source):
            self.open_dataset = data_source
            default = None
        else:
            raise TypeError(f"not a data source: {data_source!r}")
        if grid is None and default is None:
            ds = self.open_dataset(**self.dskw)
            grid = as_grid(ds, lat=latname, lon=lonname)
        self.grid: Grid = as_grid(default if grid is None else grid)

    # -- positions -------------------------------------------------------------------

    def ll2ij(
        self,
        lonvec: ArrayLike,
        latvec: ArrayLike,
        nei: int = 1,
        all_nei: bool = False,
        return_dist: bool = False,
        ball: bool = True,
        keep_ij: bool = False,
    ) -> tuple[NDArray[Any], ...]:
        """Return the grid columns and rows of positions.

        Parameters
        ----------
        lonvec, latvec : array_like
            Positions in decimal degrees.
        nei : int, optional
            Number of nearest cells.  Default 1.
        all_nei : bool, optional
            With ``nei > 1``: return all *nei* cells (shape ``(n, nei)``)
            instead of only the *nei*-th nearest.
        return_dist : bool, optional
            Also return the distances, in metres.
        ball : bool, optional
            Ignored; distances are always great-circle distances.  Kept for
            2.x code.
        keep_ij : bool, optional
            Store the result as ``self.ivec`` and ``self.jvec``.

        Returns
        -------
        ivec, jvec : numpy.ndarray of int
            Columns and rows; ``-1`` where unmatched.
        dist : numpy.ndarray
            Only if *return_dist*.
        """
        ivec, jvec, dist = ll2ij(
            self.grid, lonvec, latvec, nei=nei, max_distance=self.max_distance
        )
        box = getattr(self.source, "bbox", None)
        if box is not None:
            # The source returns only its box: positions outside are unmatched.
            lon = (np.ravel(np.asarray(lonvec, dtype=float)) + 180.0) % 360.0 - 180.0
            lat = np.ravel(np.asarray(latvec, dtype=float))
            outside = ~(
                (lat >= box[0]) & (lat <= box[1]) & (lon >= box[2]) & (lon <= box[3])
            )
            ivec[outside] = -1
            jvec[outside] = -1
        if nei > 1 and not all_nei:
            ivec, jvec, dist = ivec[:, -1], jvec[:, -1], dist[:, -1]
        if keep_ij:
            self.ivec, self.jvec = ivec, jvec
        if return_dist:
            return ivec, jvec, dist
        return ivec, jvec

    def ll2ij_kd(self, lonvec: ArrayLike, latvec: ArrayLike, **kwargs: Any) -> Any:
        """Return :meth:`ll2ij`; the 2.x name."""
        return self.ll2ij(lonvec, latvec, **kwargs)

    def ll2ij_ball(self, lonvec: ArrayLike, latvec: ArrayLike, **kwargs: Any) -> Any:
        """Return :meth:`ll2ij`; the 2.x name."""
        return self.ll2ij(lonvec, latvec, **kwargs)

    @staticmethod
    def nearest_nei(data_arr: NDArray[Any]) -> NDArray[Any]:
        """Return the nearest finite value of each row of a neighbour array.

        Parameters
        ----------
        data_arr : numpy.ndarray
            Values of shape ``(n_obs, n_nei)``, nearest neighbour first, or
            ``(n_obs,)`` (returned unchanged).

        Returns
        -------
        numpy.ndarray
            Shape ``(n_obs,)``; NaN where no neighbour is finite.
        """
        if data_arr.ndim != 2:
            return data_arr
        finite = np.isfinite(data_arr)
        first = np.argmax(finite, axis=1)
        out = data_arr[np.arange(data_arr.shape[0]), first].astype(float)
        out[~finite.any(axis=1)] = np.nan
        return out

    # -- time steps ------------------------------------------------------------------

    def _step_key(self, dtm: pd.Timestamp) -> pd.Timestamp:
        """Return the time step of the source that contains *dtm*."""
        if self.source is None:
            return dtm
        tt = timetypes.normalize(
            self.dskw.get("timetype") or self.source.default_timetype
        )
        if tt == "static":
            return pd.Timestamp("1970-01-01")
        return timetypes.period_start(dtm, tt)

    def _open(self, dtm: pd.Timestamp, data_var: str) -> xr.DataArray | None:
        kwargs = {**self.dskw, "data_var": data_var}
        try:
            ds = self.open_dataset(dtm=dtm, **kwargs)
        except _MISSING as err:
            log.warning("no data for %s: %s", dtm, err)
            return None
        if data_var not in ds:
            log.warning("%s missing in the %s file", data_var, dtm)
            return None
        return ds[data_var]

    def _sample(
        self, field: xr.DataArray, ivec: NDArray[np.int_], jvec: NDArray[np.int_]
    ) -> NDArray[np.float64]:
        """Return *field* at the cells, NaN where the index is -1."""
        size_one = [d for d, n in field.sizes.items() if n == 1]
        field = field.isel({d: 0 for d in size_one})
        ydim, xdim = field.dims[-2:]
        ok = (ivec >= 0) & (jvec >= 0)
        flat_i, flat_j = np.where(ok, ivec, 0).ravel(), np.where(ok, jvec, 0).ravel()
        vals = field.isel(
            {
                ydim: xr.DataArray(flat_j, dims="_obs"),
                xdim: xr.DataArray(flat_i, dims="_obs"),
            }
        )
        out = np.asarray(vals.transpose("_obs", ...).values, dtype=float)
        out = out.reshape(*ivec.shape, *out.shape[1:])
        out[~ok] = np.nan
        return out

    def _iter_steps(self, keys: NDArray[Any]) -> Any:
        steps = pd.DatetimeIndex(np.unique(keys))
        if not self.progress:
            return steps
        from tqdm import tqdm

        return tqdm(steps)

    def sample(
        self,
        lon: ArrayLike,
        lat: ArrayLike,
        time: ArrayLike,
        data_var: str | None = None,
        *,
        nei: int = 1,
        all_nei: bool = False,
        days_behind: int = 0,
        days_ahead: int = 0,
    ) -> NDArray[np.float64]:
        """Return the gridded value at each observation.

        Parameters
        ----------
        lon, lat : array_like
            Positions in decimal degrees.
        time : array_like
            Time of each observation (anything :func:`pandas.to_datetime`
            accepts).
        data_var : str, optional
            Variable.  Default: the source's default variable.
        nei : int, optional
            Number of nearest cells to consider.  Default 1.
        all_nei : bool, optional
            Return the values of all *nei* cells (shape ``(n, nei)``)
            instead of the nearest finite one.  Only without a time window.
        days_behind, days_ahead : int, optional
            Also sample this many days before and after each observation;
            the result then has one column per day (``days_behind`` first).

        Returns
        -------
        numpy.ndarray
            Shape ``(n,)``; ``(n, nei)`` with *all_nei*; ``(n, n_days)`` with
            a time window.  NaN where there is no data.  Extra dimensions of
            the field (e.g. ``depth``) are added at the end.
        """
        dv = data_var or self._default_var()
        times = pd.DatetimeIndex(pd.to_datetime(np.ravel(np.asarray(time))))
        ivec, jvec = self.ll2ij(lon, lat, nei=nei, all_nei=True)
        offsets = np.arange(-days_behind, days_ahead + 1)
        windowed = offsets.size > 1
        if windowed and all_nei:
            raise ValueError("all_nei cannot be combined with a time window")
        dtmarr = np.stack(
            [(times + pd.Timedelta(days=int(d))).values for d in offsets], axis=1
        )
        uniq, inverse = np.unique(dtmarr, return_inverse=True)
        step_of = np.array(
            [self._step_key(pd.Timestamp(t)).asm8 for t in uniq], dtype="M8[ns]"
        )
        keys = step_of[inverse].reshape(dtmarr.shape)
        result: NDArray[np.float64] | None = None
        missing = 0
        for step in self._iter_steps(keys):
            field = self._open(step, dv)
            if field is None:
                missing += 1
                continue
            rows, cols = np.nonzero(keys == step.asm8)
            vals = self._sample(field, ivec[rows], jvec[rows])
            if nei > 1 and not all_nei:
                vals = self._nearest_finite(vals)
            if result is None:
                shape = (len(times), offsets.size, *vals.shape[1:])
                result = np.full(shape, np.nan)
            result[rows, cols] = vals
        if missing:
            log.warning("%d time steps had no data", missing)
        if result is None:
            result = np.full((len(times), offsets.size), np.nan)
            if all_nei and nei > 1:
                result = np.full((len(times), 1, nei), np.nan)
        return result if windowed else result[:, 0]

    @staticmethod
    def _nearest_finite(vals: NDArray[np.float64]) -> NDArray[np.float64]:
        if vals.ndim == 2:
            return Match.nearest_nei(vals)
        moved = np.moveaxis(vals, 1, -1)
        out = np.full(moved.shape[:-1], np.nan)
        for idx in np.ndindex(*moved.shape[1:-1]):
            sel = (slice(None), *idx)
            out[sel] = Match.nearest_nei(moved[sel])
        return out

    def _default_var(self) -> str:
        if self.source is not None:
            dv = self.source.default_data_var or (
                self.source.data_vars[0] if self.source.data_vars else None
            )
            if dv:
                return str(dv)
        if self.dskw.get("data_var"):
            return str(self.dskw["data_var"])
        raise ValueError("data_var is required")

    # -- 2.x names -------------------------------------------------------------------

    def sameday(
        self,
        lonvec: ArrayLike,
        latvec: ArrayLike,
        dtmvec: ArrayLike,
        data_var: str,
        nei: int = 1,
        all_nei: bool = False,
        keep_ij: bool = False,
    ) -> NDArray[np.float64]:
        """Return the value of *data_var* at each observation's time step.

        As :meth:`sample` with no time window.  With ``nei > 1`` and
        ``all_nei=False`` the nearest finite neighbour is returned.
        """
        if keep_ij:
            self.ll2ij(lonvec, latvec, keep_ij=True)
        return self.sample(
            lonvec, latvec, dtmvec, data_var, nei=nei, all_nei=all_nei and nei > 1
        )

    def sameday_df(
        self,
        df: pd.DataFrame,
        data_var: str,
        nei: int = 1,
        all_nei: bool = False,
        keep_ij: bool = False,
    ) -> None:
        """Add a column *data_var* to *df* (``lon``, ``lat``, DatetimeIndex)."""
        df[data_var] = self.sameday(
            np.asarray(df["lon"]),
            np.asarray(df["lat"]),
            df.index,
            data_var,
            nei=nei,
            all_nei=all_nei,
            keep_ij=keep_ij,
        )

    @staticmethod
    def dtm_array(
        dtmvec: pd.DatetimeIndex, days_ahead: int = 0, days_behind: int = 0
    ) -> NDArray[np.datetime64]:
        """Return the dates from *days_behind* before to *days_ahead* after each date.

        Returns
        -------
        numpy.ndarray
            Shape ``(n, days_behind + 1 + days_ahead)``.
        """
        offsets = np.arange(-days_behind, days_ahead + 1).astype("timedelta64[D]")
        return np.asarray(pd.DatetimeIndex(dtmvec).values)[:, None] + offsets

    def multiday(
        self,
        lonvec: ArrayLike,
        latvec: ArrayLike,
        dtmvec: ArrayLike,
        data_var: str,
        days_ahead: int = 0,
        days_behind: int = 0,
        nei: int = 9,
        all_nei: bool = True,
    ) -> NDArray[np.float64]:
        """Return values over a window of days, nearest finite of *nei* cells.

        As :meth:`sample` with ``days_behind``/``days_ahead``; *all_nei* is
        ignored (kept for 2.x code).

        Returns
        -------
        numpy.ndarray
            Shape ``(n, days_behind + 1 + days_ahead)``.
        """
        out = self.sample(
            lonvec,
            latvec,
            dtmvec,
            data_var,
            nei=nei,
            days_behind=days_behind,
            days_ahead=days_ahead,
        )
        return out if out.ndim > 1 else out[:, None]

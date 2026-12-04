"""Daily ocean-model output on the model's own grid (GLORYS, ECCO2, Scripps GoG).

:class:`ModelSource` is the base of the sources tracmass reads velocities
from.  It adds to :class:`~seagrid.sources.DataSource`:

- ``open_dataset(dtm)`` without *data_var* opens the velocities (and with
  ``tracers=True`` temperature and salinity) together, downloading the
  missing files of the day in parallel (:meth:`ModelSource.fetch_day`);
- :meth:`~ModelSource.grid_definition`: the model's cell metrics (``dxv``,
  ``dyu``, ``dxdy``, ``dzt``, ``kmt``), built once and cached as Zarr;
- :meth:`~ModelSource.landmask` and :meth:`~ModelSource.distance_to_land`
  on the model's T-cells;
- :meth:`~ModelSource.mask_fill` for the fill values some servers leave in
  land cells.

Model data keep the model's layout, which differs from seagrid's
conventions for gridded products: dimensions are ``z``/``y``/``x`` (and the
staggered dimensions of the model where velocities sit on cell faces), and
each variable keeps the coordinates of its own grid points.  Each source's
docstring describes its layout.

Settings
--------
``variables``
    Table ``{key: [file_key, name_in_file]}``: the seagrid name of each
    variable, the part of the remote file name or URL that selects it, and
    its name in the file.
``velocity_vars``, ``tracer_vars``
    Variables :meth:`ModelSource.open_dataset` opens without *data_var*
    (tracers with ``tracers=True``).
``grid_definition``
    File name of the cached grid definition (Zarr) in :meth:`datadir`.
``timestep``
    Time step of the model output, a :class:`pandas.Timedelta` string;
    stored as ``attrs["timestep"]``.
``retries``, ``retry_wait``
    Default attempts per day in :meth:`ModelSource.download_range`, and the
    seconds between them.
"""

from __future__ import annotations

import logging
import pathlib
import time
import warnings
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any, ClassVar

import numpy as np
import pandas as pd
import requests
import xarray as xr
import zarr

from seagrid import geospatial, grids, inventory
from seagrid.download import cache, http, opendap
from seagrid.download.errors import DownloadError
from seagrid.sources.base import DataSource, _distance
from seagrid.typing import DatetimeLike

__all__ = ["FILL_THRESHOLD", "ModelSource", "OpendapModelSource"]

log = logging.getLogger("seagrid.sources.model")

#: Values at or above this magnitude are fill values (the netCDF default fill
#: value 9.96921e36 that some OPeNDAP servers leave undecoded in land cells).
FILL_THRESHOLD = 1e30


class ModelSource(DataSource, register=False):
    """Daily ocean-model output on the model grid, one variable per file.

    See the module docstring for the settings.  Subclasses implement
    :meth:`_build_grid_definition` and the usual naming and fetch hooks.
    """

    family = "model"
    one_var_per_file = True
    default_data_var = "uvel"
    #: Always the whole model grid: tracmass indexes it with global i/j, and
    #: cuts out regions itself.  The latmin/... settings are ignored.
    supports_bbox = False
    #: True if land cells hold fill values that :meth:`mask_fill` replaces.
    has_fill_values: ClassVar[bool] = False

    # -- variables -----------------------------------------------------------------

    @property
    def variables(self) -> dict[str, tuple[str, str]]:
        """``{key: (file_key, name_in_file)}`` from the ``variables`` setting."""
        table = self.settings.get("variables") or {}
        return {str(k): (str(v[0]), str(v[1])) for k, v in table.items()}

    @property
    def velocity_vars(self) -> tuple[str, ...]:
        """Variables :meth:`open_dataset` opens by default."""
        return tuple(self.settings.get("velocity_vars", ("uvel", "vvel")))

    @property
    def tracer_vars(self) -> tuple[str, ...]:
        """Variables added by ``open_dataset(tracers=True)``."""
        return tuple(self.settings.get("tracer_vars", ()))

    @property
    def timestep(self) -> pd.Timedelta:
        """Time step of the model output."""
        return pd.Timedelta(self.settings.get("timestep", "1D"))

    def _var(self, data_var: str | None) -> str:
        key = data_var or self.default_data_var
        if key not in self.variables:
            raise ValueError(
                f"{self.name} has no variable {key!r}; "
                f"choose from {sorted(self.variables)}"
            )
        return str(key)

    def _cache_var(self, data_var: str | None) -> str | None:
        return self.variables[self._var(data_var)][1]

    def _relpath(
        self,
        dtm: pd.Timestamp,
        data_var: str | None,
        timetype: str,
        resolution: str | None,
    ) -> str:
        return f"{dtm.year}/{self._filename(dtm, data_var, timetype, resolution)}"

    # -- opening -------------------------------------------------------------------

    def open_dataset(
        self,
        dtm: DatetimeLike | None = None,
        data_var: str | None = None,
        *,
        tracers: bool = False,
        mask: bool = True,
        force: bool = False,
        dask: bool = True,
        **kwargs: Any,
    ) -> xr.Dataset:
        """Open one day, downloading the files first if they are not cached.

        Parameters
        ----------
        dtm : str, pandas.Timestamp, numpy.datetime64 or datetime, optional
            Day.  Default: the first available date.
        data_var : str, optional
            One variable.  Default: :attr:`velocity_vars` together.
        tracers : bool, optional
            Without *data_var*, add :attr:`tracer_vars`.  Default False.
        mask : bool, optional
            Replace fill values in land cells (:meth:`mask_fill`).  Default
            True.  False leaves them, for callers that cut out a region
            first and mask only that (masking a whole Zarr chunk to keep a
            small part of it is several times slower).
        force : bool, optional
            Download again even if cached.  Default False.
        dask : bool, optional
            Open lazily with the files' own chunks.  Default True.
        **kwargs
            Passed to :meth:`seagrid.sources.DataSource.open_dataset`.

        Returns
        -------
        xarray.Dataset
            The variables on the model grid, with ``attrs["timestep"]``.
        """
        if dask:
            kwargs.setdefault("chunks", {})
        if data_var is not None:
            ds = super().open_dataset(dtm, self._var(data_var), force=force, **kwargs)
            if mask:
                ds[data_var] = self.mask_fill(ds[data_var])
            return ds
        names = self.velocity_vars + (self.tracer_vars if tracers else ())
        ts = self._dtm(dtm, self.default_timetype)
        self.fetch_day(ts, names, force=force)
        parts = [
            self.open_dataset(ts, var, mask=mask, dask=dask, **kwargs) for var in names
        ]
        return self._merge(parts)

    def _merge(self, parts: list[xr.Dataset]) -> xr.Dataset:
        """Combine the single-variable datasets of one day."""
        out = parts[0].copy()
        for part in parts[1:]:
            for var in part.data_vars:
                out[var] = part[var]
        return out

    def mask_fill(self, da: xr.DataArray) -> xr.DataArray:
        """Replace fill values (land) in one variable, lazily.

        Velocities (:attr:`velocity_vars` and ``wvel``) become 0 (no flow
        through land), other variables NaN.

        Parameters
        ----------
        da : xarray.DataArray
            A variable from :meth:`open_dataset`, named by its key.

        Returns
        -------
        xarray.DataArray
            Same shape and dask chunks.
        """
        if not self.has_fill_values:
            return da
        velocity = da.name in self.velocity_vars or da.name == "wvel"
        return da.where(abs(da) < FILL_THRESHOLD, 0 if velocity else np.nan)

    def _postprocess(
        self,
        ds: xr.Dataset,
        *,
        dtm: pd.Timestamp,
        data_var: str | None,
        timetype: str,
        resolution: str | None,
    ) -> xr.Dataset:
        ds.attrs["timestep"] = self.timestep
        return ds

    def _standardize(
        self, ds: xr.Dataset, ts: pd.Timestamp, timetype: str
    ) -> xr.Dataset:
        return ds.assign_coords(time=ts)

    # -- downloading ---------------------------------------------------------------

    def fetch_day(
        self, dtm: DatetimeLike, data_vars: Sequence[str], *, force: bool = False
    ) -> list[str]:
        """Download the missing files of several variables of one day.

        Parameters
        ----------
        dtm : str, pandas.Timestamp, numpy.datetime64 or datetime
            Day.
        data_vars : sequence of str
            Variables.
        force : bool, optional
            Download even cached files.  Default False.

        Returns
        -------
        list of str
            The variables that were downloaded.
        """
        ts = self._dtm(dtm, self.default_timetype)
        missing = [v for v in data_vars if force or not self._is_cached(ts, v)]
        for var in missing:
            self.download(ts, var, force=force)
        return missing

    def _is_cached(self, ts: pd.Timestamp, data_var: str) -> bool:
        path = self.local_path(ts, data_var)
        return cache.is_complete(path, self._cache_var(data_var))

    def download_range(  # type: ignore[override]
        self,
        start: DatetimeLike,
        end: DatetimeLike | None = None,
        data_var: str | None = None,
        *,
        data_vars: Iterable[str] | None = None,
        force: bool = False,
        retries: int | None = None,
        retry_wait: float | None = None,
        errors: str = "warn",
        **kwargs: Any,
    ) -> list[pd.Timestamp]:
        """Download every day from *start* to *end*, skipping cached days.

        A day that fails is tried again *retries* times, *retry_wait*
        seconds apart, and then skipped, so a long download survives a
        flaky server and can simply be started again.

        Parameters
        ----------
        start : str, pandas.Timestamp, numpy.datetime64 or datetime
            First day.
        end : str, pandas.Timestamp, numpy.datetime64 or datetime, optional
            Last day (inclusive).  Default: *start* only.
        data_var : str, optional
            One variable (the same as ``data_vars=[data_var]``).
        data_vars : iterable of str, optional
            Variables.  Default :attr:`velocity_vars`.
        force : bool, optional
            Download even cached days.  Default False.
        retries : int, optional
            Extra attempts per day.  Default: the ``retries`` setting (3).
        retry_wait : float, optional
            Seconds between attempts.  Default: the ``retry_wait`` setting
            (60).
        errors : {"warn", "raise", "ignore"}, optional
            What to do with a day that still fails.  Default ``"warn"``.
        **kwargs
            Ignored (accepted for compatibility with
            :meth:`seagrid.sources.DataSource.download_range`).

        Returns
        -------
        list of pandas.Timestamp
            Days that failed after all attempts.
        """
        names = tuple(data_vars or ((data_var,) if data_var else self.velocity_vars))
        for var in names:
            self._var(var)
        retries = int(self.settings.get("retries", 3) if retries is None else retries)
        wait = float(
            self.settings.get("retry_wait", 60) if retry_wait is None else retry_wait
        )
        days = pd.date_range(
            pd.Timestamp(start).normalize(),
            pd.Timestamp(end if end is not None else start).normalize(),
            freq="D",
        )
        have = self.downloaded(days[0], days[-1], list(names), show=False)
        todo = [d for d in days if force or not bool(have.get(d, False))]
        log.info("%s: %d of %d day(s) to fetch", self.name, len(todo), len(days))
        failed = []
        for n, day in enumerate(todo, 1):
            for attempt in range(retries + 1):
                try:
                    log.info("%s [%d/%d] %s", self.name, n, len(todo), day.date())
                    self.fetch_day(day, names, force=force)
                    break
                except PermissionError:
                    raise
                except (DownloadError, OSError) as err:
                    log.warning(
                        "%s %s failed (attempt %d/%d): %s",
                        self.name,
                        day.date(),
                        attempt + 1,
                        retries + 1,
                        err,
                    )
                    if attempt < retries:
                        time.sleep(wait)
            else:
                failed.append(day)
        if failed:
            msg = f"{self.name}: {len(failed)} day(s) failed: " + ", ".join(
                str(d.date()) for d in failed
            )
            if errors == "raise":
                raise DownloadError(msg)
            if errors == "warn":
                warnings.warn(msg, UserWarning, stacklevel=2)
        return failed

    def downloaded(
        self,
        start: DatetimeLike | None = None,
        end: DatetimeLike | None = None,
        data_vars: list[str] | None = None,
        **kwargs: Any,
    ) -> pd.Series:
        """Report which days are cached.

        As :meth:`seagrid.sources.DataSource.downloaded`, with *data_vars*
        defaulting to :attr:`velocity_vars`.
        """
        names = list(data_vars or self.velocity_vars)
        return super().downloaded(start, end, names, **kwargs)

    # -- grid ----------------------------------------------------------------------

    @property
    def grid_definition_path(self) -> pathlib.Path:
        """The cached grid definition (Zarr)."""
        name = self.settings.get("grid_definition") or f"{self.name}_grid_def.zarr"
        return self.datadir() / str(name)

    def grid_definition(self, dask: bool = True, force: bool = False) -> xr.Dataset:
        """Return the model's cell metrics, built once and cached as Zarr.

        Parameters
        ----------
        dask : bool, optional
            Open the cache lazily with its own chunks.  Default True.
        force : bool, optional
            Build again and overwrite the cache.  Default False.

        Returns
        -------
        xarray.Dataset
            ``dxv`` (zonal width of the north face, m), ``dyu`` (meridional
            height of the east face, m), ``dxdy`` (area, m²), ``dzt``
            (thickness, m, 0 below the sea floor) and ``kmt`` (number of
            ocean levels, 0 on land), with ``lon``/``lat`` coordinates.
        """
        path = self.grid_definition_path
        if force or not cache.is_complete(path):
            ds = self._build_grid_definition()
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache.partial(path)
            cache.discard(path)
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message=".*Consolidated metadata.*")
                ds.to_zarr(tmp, mode="w")
                zarr.consolidate_metadata(str(tmp))
            cache.finish(path)
            log.info("built %s", path)
        return xr.open_dataset(path, engine="zarr", chunks={} if dask else None)

    def _build_grid_definition(self) -> xr.Dataset:
        raise NotImplementedError(
            f"{type(self).__name__} must implement _build_grid_definition"
        )

    def _grid(self, resolution: str | None) -> grids.Grid:
        return grids.from_dataset(self.grid_definition(dask=False), name=self.name)

    def landmask(  # type: ignore[override]
        self, k: int = 1, *, cache: bool = True
    ) -> xr.DataArray:
        """Return the land mask on the model's T-cells.

        Parameters
        ----------
        k : int, optional
            1-based model level.  Default 1 (surface): land is ``kmt == 0``.
            Deeper, the sea floor counts as land too (``kmt < k``).
        cache : bool, optional
            Keep the mask in memory and as Zarr in :meth:`geodir`.  Default
            True.

        Returns
        -------
        xarray.DataArray
            Boolean ``(y, x)``, True on land, with ``lon``/``lat``.

        See Also
        --------
        seagrid.geospatial.landmask_from_kmt
        """
        return self._stored_field(
            "landmask",
            f"k{k}",
            lambda: geospatial.landmask_from_kmt(self.grid_definition(), k),
            cache,
            self.grid(),
        )

    def distance_from_land(  # type: ignore[override]
        self, k: int = 1, *, cache: bool = True
    ) -> xr.DataArray:
        """Return the distance (km) from each T-cell centre to the nearest land cell.

        Parameters
        ----------
        k : int, optional
            1-based model level whose land mask is used (see
            :meth:`landmask`).  Default 1.
        cache : bool, optional
            Keep the mask and the distance in memory and as Zarr in
            :meth:`geodir`.  Default True.

        Returns
        -------
        xarray.DataArray
            float32 ``(y, x)`` great-circle distance in km, 0 on land; NaN
            everywhere (with a warning) if the grid has no land.

        Notes
        -----
        Distances run between cell centres.  On a regional grid land
        outside the domain is unknown, so distances near open boundaries
        can be too large.
        """

        def build() -> xr.DataArray:
            mask = self.landmask(k, cache=cache)
            lon, lat = xr.broadcast(mask["lon"], mask["lat"])
            lons = np.asarray(lon.transpose("y", "x"), dtype="float64")
            lats = np.asarray(lat.transpose("y", "x"), dtype="float64")
            out = _distance(mask, lons, lats, self.name)
            out.attrs["level"] = int(k)
            return out

        return self._stored_field(
            "distance_from_land", f"k{k}", build, cache, self.grid()
        )

    def _ocean_landmask(self, resolution: str | None, cache: bool) -> xr.DataArray:
        return self.landmask(1, cache=cache)

    def distance_to_land(self, k: int = 1, *, cache: bool = True) -> xr.DataArray:
        """Return :meth:`distance_from_land` (the tracmass name)."""
        return self.distance_from_land(k, cache=cache).rename("distance_to_land")


class OpendapModelSource(ModelSource, register=False):
    """Model output read over OPeNDAP, one day and variable per Zarr store.

    Subclasses implement :meth:`_open_day`, which opens the remote dataset
    lazily and returns one day of one variable.  Settings: ``chunks`` (dask
    chunks of the remote read), ``opendap_timeout`` ([connect, read]
    seconds per request) and ``compute_retries`` (attempts after a connection that
    drops in the middle of a transfer, default 0).
    """

    def _session(self) -> requests.Session:
        return http.new_session(retries=2, backoff=1.0)

    def _open_remote(self, url: str) -> xr.Dataset:
        timeout = self.settings.get("opendap_timeout", (10, 60))
        return opendap.open_remote(
            url,
            session=self._session(),
            chunks=dict(self.settings.get("chunks") or {}),
            timeout=tuple(timeout) if isinstance(timeout, list | tuple) else timeout,
        )

    def _open_day(self, ts: pd.Timestamp, data_var: str) -> xr.Dataset:
        raise NotImplementedError(f"{type(self).__name__} must implement _open_day")

    @staticmethod
    def _nearest_day(times: Any, ts: pd.Timestamp, name: str) -> int:
        """Return the index of day *ts* in *times*, or raise FileNotFoundError."""
        days = pd.to_datetime(np.asarray(times)).normalize()
        iloc = int(np.argmin(np.abs(days - ts.normalize())))
        if days[iloc] != ts.normalize():
            raise FileNotFoundError(
                f"{name}: {ts.date()} is not on the server "
                f"({days[0].date()} – {days[-1].date()})"
            )
        return iloc

    def _prepare(
        self, ts: pd.Timestamp, data_var: str, dest: pathlib.Path
    ) -> opendap.PendingWrite:
        day = self._open_day(ts, data_var)
        dest.parent.mkdir(parents=True, exist_ok=True)
        job = opendap.cache_dataset(day, dest, force=True, compute=False)
        assert isinstance(job, opendap.PendingWrite)
        return job

    def _fetch(
        self,
        dtm: pd.Timestamp,
        data_var: str | None,
        timetype: str,
        resolution: str | None,
        dest: pathlib.Path,
    ) -> pathlib.Path:
        var = self._var(data_var)
        self._write([var], dtm, [dest])
        return dest

    def _write(
        self, data_vars: list[str], ts: pd.Timestamp, dests: list[pathlib.Path]
    ) -> None:
        """Open the remote datasets in parallel and write them in one computation."""
        retries = int(self.settings.get("compute_retries", 0))
        for attempt in range(retries + 1):
            try:
                with ThreadPoolExecutor(max_workers=len(data_vars)) as pool:
                    futures = [
                        pool.submit(self._prepare, ts, var, dest)
                        for var, dest in zip(data_vars, dests, strict=True)
                    ]
                    jobs = [f.result() for f in futures]
                opendap.compute_all(jobs, scheduler="threads", num_workers=8)
                return
            except (requests.RequestException, DownloadError) as err:
                if attempt == retries:
                    raise
                wait = 10 * (attempt + 1)
                log.warning(
                    "%s %s: transfer failed (%s); retrying in %d s (%d/%d)",
                    self.name,
                    ts.date(),
                    err,
                    wait,
                    attempt + 1,
                    retries,
                )
                time.sleep(wait)

    def fetch_day(
        self, dtm: DatetimeLike, data_vars: Sequence[str], *, force: bool = False
    ) -> list[str]:
        """Download the missing files of several variables of one day, in parallel.

        The OPeNDAP connections are opened concurrently and all writes run
        in one dask computation.  Parameters and return value as for
        :meth:`ModelSource.fetch_day`.
        """
        ts = self._dtm(dtm, self.default_timetype)
        missing = [v for v in data_vars if force or not self._is_cached(ts, v)]
        if not missing:
            return []
        self._check_date(ts, self.default_timetype)
        log.info("%s: fetching %s for %s", self.name, ", ".join(missing), ts.date())
        dests = [self.local_path(ts, v) for v in missing]
        self._write(missing, ts, dests)
        for var, path in zip(missing, dests, strict=True):
            inventory.record(self.inventory_db, ts, var, path)
        return missing

    def _remote_exists(
        self,
        dtm: pd.Timestamp,
        data_var: str | None,
        timetype: str,
        resolution: str | None,
    ) -> bool:
        url = self._remote_url(dtm, data_var, timetype, resolution)
        return http.remote_exists(url.replace("dap2://", "https://") + ".dds")

    def _open_file(self, path: pathlib.Path, **xr_kwargs: Any) -> xr.Dataset:
        xr_kwargs.setdefault("engine", "zarr")
        xr_kwargs.setdefault("consolidated", True)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*Consolidated metadata.*")
            return xr.open_dataset(path, **xr_kwargs)

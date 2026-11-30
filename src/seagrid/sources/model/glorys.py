"""GLORYS12 daily reanalysis from the Mercator Ocean THREDDS server (OPeNDAP).

Each day and variable is read over OPeNDAP and cached as one Zarr store,
``<datadir>/<year>/GLORYS12V1_<date>_grid<X>.zarr``.  The server needs a
Mercator Ocean account, read from ``~/.netrc`` (see :meth:`Glorys.check_auth`).

Layout (NEMO ORCA12 C-grid, 1/12°): one variable opens with its own
dimensions (``deptht`` or ``depthw``, ``y``, ``x``) and coordinates
``lat_<g>``/``lon_<g>``, where ``<g>`` is the first letter of the variable
(``lat_u`` for ``uvel``).  Opened together (``open_dataset(dtm)``), the depth
dimensions become ``z``.  The velocity stores have ``x = 4322``: two halo
columns in the west and one in the east relative to the T-cells of the mesh
files (``x = 4320``).

Examples
--------
>>> from seagrid import glorys
>>> ds = glorys.open_dataset("2010-06-01")  # doctest: +SKIP
>>> temp = glorys.open_dataarray("2010-06-01", "temp")  # doctest: +SKIP
>>> grid = glorys.grid_definition()  # doctest: +SKIP
"""

from __future__ import annotations

import logging
import netrc
import os
import pathlib
import shutil
import threading
import urllib.parse
import warnings
from typing import Any, ClassVar

import numpy as np
import pandas as pd
import requests
import xarray as xr
import zarr

from seagrid.download import http
from seagrid.download.errors import DownloadError
from seagrid.sources.model.ocean_model import FILL_THRESHOLD, OpendapModelSource

__all__ = ["AuthError", "Glorys", "calc_e3t"]

log = logging.getLogger("seagrid.sources.model.glorys")


class AuthError(PermissionError):
    """Login to the Mercator THREDDS server failed (see :meth:`Glorys.check_auth`)."""


def _netrc_path() -> pathlib.Path:
    """Return the netrc file requests reads: ``$NETRC``, else ``~/.netrc``."""
    return pathlib.Path(os.environ.get("NETRC", "~/.netrc")).expanduser()


def _netrc_problem(machine: str) -> tuple[str | None, str | None]:
    """Return why *machine* has no usable netrc entry, and the entry's login."""
    path = _netrc_path()
    if not path.is_file():
        return f"{path} does not exist", None
    try:
        auth = netrc.netrc(path).authenticators(machine)
    except (netrc.NetrcParseError, OSError) as err:
        # requests ignores an unreadable netrc silently and sends no login.
        return f"{path} could not be read ({err})", None
    if auth is None:
        return f"{path} has no entry for machine {machine}", None
    return None, auth[0]


def calc_e3t(zgr: xr.Dataset) -> xr.DataArray:
    """Return the T-cell thickness of a NEMO grid with partial bottom cells.

    Parameters
    ----------
    zgr : xarray.Dataset
        A NEMO ``mesh_zgr`` file with ``e3t_0`` (thickness of full cells),
        ``e3t_ps`` (thickness of the bottom cell) and ``mbathy`` (1-based
        level of the bottom cell, 0 on land).

    Returns
    -------
    xarray.DataArray
        ``(z, y, x)`` thickness in metres, 0 below the sea floor.
    """
    e3t_0 = zgr.e3t_0.isel(t=0).values
    e3t_ps = zgr.e3t_ps.isel(t=0).values
    mbathy = zgr.mbathy.isel(t=0).values
    nz = len(zgr.nav_lev)
    ny, nx = e3t_ps.shape
    k_index = np.arange(1, nz + 1)[:, None, None]
    e3t = np.empty((nz, ny, nx))
    e3t[:] = e3t_0[:, None, None]
    bottom = k_index == mbathy[None, :, :]
    e3t[bottom] = np.broadcast_to(e3t_ps[None, :, :], (nz, ny, nx))[bottom]
    e3t[k_index > mbathy[None, :, :]] = 0.0
    return xr.DataArray(
        e3t,
        dims=["z", "y", "x"],
        coords={"nav_lev": zgr.nav_lev},
        attrs={"units": "m", "long_name": "T-cell thickness"},
    )


class Glorys(OpendapModelSource):
    """GLORYS12 daily reanalysis (Mercator Ocean THREDDS, OPeNDAP, login).

    Settings (``[glorys]``): ``host`` (``dap2://tds.mercator-ocean.fr``),
    ``product`` (``glorys12v1``), ``variables``, ``mesh_hgr`` and
    ``mesh_zgr`` (NEMO mesh files in :meth:`datadir`, needed by
    :meth:`grid_definition`), ``chunks`` (dask chunks of the remote read and
    the cached stores), ``opendap_timeout`` ([connect, read] seconds per request),
    ``account_email``, ``userguide_url``.
    """

    name = "glorys"
    title = "GLORYS12 daily ocean reanalysis (Mercator Ocean, OPeNDAP)"
    has_fill_values = True

    _auth_ok: ClassVar[set[str]] = set()
    _auth_lock: ClassVar[threading.Lock] = threading.Lock()

    @property
    def product(self) -> str:
        """Product name on the server, e.g. ``"glorys12v1"``."""
        return str(self.settings.get("product", "glorys12v1"))

    @property
    def machine(self) -> str:
        """Host name of the THREDDS server (the ``~/.netrc`` machine)."""
        return urllib.parse.urlparse(str(self.settings["host"])).netloc

    # -- naming --------------------------------------------------------------------

    def _filename(
        self,
        dtm: pd.Timestamp,
        data_var: str | None,
        timetype: str,
        resolution: str | None,
    ) -> str:
        key = self.variables[self._var(data_var)][0]
        return f"{self.product.upper()}_{dtm.date()}_grid{key}.zarr"

    def _remote_url(
        self,
        dtm: pd.Timestamp,
        data_var: str | None,
        timetype: str,
        resolution: str | None,
    ) -> str:
        key = self.variables[self._var(data_var)][0]
        return f"{self.settings['host']}/thredds/dodsC/{self.product}-daily-grid{key}"

    def _https_url(self, data_var: str | None) -> str:
        key = self.variables[self._var(data_var)][0]
        return f"https://{self.machine}/thredds/dodsC/{self.product}-daily-grid{key}"

    # -- login ---------------------------------------------------------------------

    def check_auth(self, raise_error: bool = True, timeout: float = 20) -> bool:
        """Check that the THREDDS server accepts the login in ``~/.netrc``.

        Requests the description (``.dds``) of the ``uvel`` dataset without
        following redirects: the server answers 200 when the login works
        and redirects to its login page when it is missing or wrong.
        Nothing is downloaded.

        Parameters
        ----------
        raise_error : bool, optional
            Raise :class:`AuthError` if the login fails.  Default True;
            False logs the explanation and returns False.
        timeout : float, optional
            Seconds to wait for the server.  Default 20.

        Returns
        -------
        bool
            True if the login works.

        Raises
        ------
        AuthError
            The login is missing or rejected.  The message says what is
            wrong with the netrc file, how to fix it and how to request an
            account.
        seagrid.download.DownloadError
            If the server cannot be reached (not a login problem).
        """
        url = self._https_url("uvel") + ".dds"
        try:
            # requests sends the netrc login when no auth is given.
            resp = requests.get(url, allow_redirects=False, timeout=timeout)
        except requests.RequestException as err:
            raise DownloadError(f"could not reach {self.machine}: {err}") from err
        location = resp.headers.get("Location", "")
        if resp.status_code == 200:
            type(self)._auth_ok.add(self.machine + self.product)
            return True
        if resp.status_code in (401, 403) or (resp.is_redirect and "/auth" in location):
            problem, login = _netrc_problem(self.machine)
            if problem is None:
                problem = (
                    f"the server rejected the login for user {login!r} (wrong "
                    f"password, or no access to {self.product})"
                )
            msg = self._auth_message(problem)
            if raise_error:
                raise AuthError(msg)
            log.error(msg)
            return False
        raise DownloadError(
            f"unexpected answer from {url}: HTTP {resp.status_code} {location}".strip()
        )

    def _auth_message(self, problem: str) -> str:
        path = _netrc_path()
        return (
            f"Could not log in to the Mercator THREDDS server ({self.machine}): "
            f"{problem}.\n\n"
            f"Downloading GLORYS data needs a Mercator Ocean account.  The login "
            f"is read from {path} (set $NETRC to use another file).  Add the "
            f"line\n\n    machine {self.machine} login <username> password "
            f"<password>\n\nand make the file private:\n\n    chmod 600 {path}\n\n"
            f"No account?  Request one from the Mercator service desk at "
            f"{self.settings.get('account_email')}; accounts give access to "
            f"specific datasets, so name the product ({self.product}).  See "
            f"{self.settings.get('userguide_url')}"
        )

    def _require_auth(self) -> None:
        """Run :meth:`check_auth` once per process and product."""
        with type(self)._auth_lock:
            if self.machine + self.product not in type(self)._auth_ok:
                self.check_auth()

    # -- downloading ---------------------------------------------------------------

    def _open_day(self, ts: pd.Timestamp, data_var: str) -> xr.Dataset:
        self._require_auth()
        ds = self._open_remote(str(self._remote_url(ts, data_var, "daily", None)))
        iloc = self._nearest_day(ds["time_counter"].values, ts, self.name)
        name = self.variables[data_var][1]
        return ds[name].astype("float32").isel(time_counter=iloc).to_dataset()

    def _remote_exists(
        self,
        dtm: pd.Timestamp,
        data_var: str | None,
        timetype: str,
        resolution: str | None,
    ) -> bool:
        return http.remote_exists(self._https_url(data_var) + ".dds")

    # -- opening -------------------------------------------------------------------

    def _postprocess(
        self,
        ds: xr.Dataset,
        *,
        dtm: pd.Timestamp,
        data_var: str | None,
        timetype: str,
        resolution: str | None,
    ) -> xr.Dataset:
        key = self._var(data_var)
        name = self.variables[key][1]
        ds = ds.rename(
            {name: key, "nav_lat": f"lat_{key[0]}", "nav_lon": f"lon_{key[0]}"}
        )
        ds = ds.drop_vars("time_counter", errors="ignore")
        return super()._postprocess(
            ds, dtm=dtm, data_var=key, timetype=timetype, resolution=resolution
        )

    def _merge(self, parts: list[xr.Dataset]) -> xr.Dataset:
        out = super()._merge(parts)
        depth = {d: "z" for d in ("deptht", "depthw") if d in out.dims}
        return out.rename_dims(depth)

    # -- grid ----------------------------------------------------------------------

    def grid_definition(self, dask: bool = True, force: bool = False) -> xr.Dataset:
        """Return the ORCA12 cell metrics from the NEMO mesh files, cached as Zarr.

        As :meth:`.ModelSource.grid_definition`.  Fill values in land cells of
        older caches become 0 (land is ``kmt == 0`` and ``dzt == 0``).
        """
        ds = super().grid_definition(dask=dask, force=force)
        return ds.map(lambda da: da.where(abs(da) < FILL_THRESHOLD, 0), keep_attrs=True)

    def _build_grid_definition(self) -> xr.Dataset:
        base = self.datadir()
        hgr_path = base / str(self.settings.get("mesh_hgr", "ext-PSY4V3R1_mesh_hgr.nc"))
        zgr_path = base / str(self.settings.get("mesh_zgr", "ext-PSY4V3R1_mesh_zgr.nc"))
        for path in (hgr_path, zgr_path):
            if not path.is_file():
                raise FileNotFoundError(
                    f"{self.name}: the NEMO mesh file {path} is missing.  The mesh "
                    f"files come with the product from Mercator Ocean."
                )
        hgr = xr.open_dataset(hgr_path, chunks={})
        zgr = xr.open_dataset(zgr_path, chunks={})
        ds = xr.Dataset()
        ds["dxv"] = hgr["e1v"]
        ds["dyu"] = hgr["e2u"]
        ds["dxdy"] = ds["dxv"] * ds["dyu"]
        ds["lon"] = hgr["nav_lon"]
        ds["lat"] = hgr["nav_lat"]
        ds["kmt"] = zgr["mbathy"]
        ds = ds.set_coords(["lon", "lat"])
        ds["dzt"] = calc_e3t(zgr)
        return ds

    # -- maintenance ---------------------------------------------------------------

    def rechunk_wvel(
        self,
        start: Any,
        end: Any = None,
        depth_chunk: int = 10,
        path: str | os.PathLike[str] | None = None,
    ) -> list[pathlib.Path]:
        """Rewrite cached ``wvel`` stores with *depth_chunk* levels per chunk.

        ``wvel`` stores downloaded by tracmass before 2026-10-08 hold each
        1000 × 1000 tile as one 50-level chunk, so reading a few levels
        decompresses all 50.  Each store is written next to the original,
        checked to hold identical values, and only then swapped in.  Stores
        that already have *depth_chunk* levels per chunk are skipped.

        Do not run it on days a tracking run reads at the same time: a run
        that opened a store before the swap fails to read it.

        Parameters
        ----------
        start : str or datetime-like
            First day.
        end : str or datetime-like, optional
            Last day (inclusive).  Default: *start* only.
        depth_chunk : int, optional
            Levels per chunk.  Default 10, as ``uvel``/``vvel``.
        path : str or os.PathLike, optional
            Rechunk this one store instead (for testing on a copy).

        Returns
        -------
        list of pathlib.Path
            The stores that were rewritten.

        Raises
        ------
        RuntimeError
            If a rewritten store differs from its original (which is then
            left untouched).
        """
        if path is not None:
            paths = [pathlib.Path(path)]
        else:
            days = pd.date_range(start, end if end is not None else start, freq="D")
            paths = [self.local_path(d, "wvel") for d in days]
        var = self.variables["wvel"][1]
        done = []
        for store in paths:
            if not store.exists():
                log.info("%s: missing, skipped", store.name)
                continue
            src = zarr.open_group(str(store), mode="r")
            arr = src[var]
            assert isinstance(arr, zarr.Array)
            if arr.chunks[0] == depth_chunk:
                continue
            log.info("rechunking %s", store.name)
            tmp = store.with_name(store.name + ".tmp")
            if tmp.exists():
                shutil.rmtree(tmp)
            try:
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore")
                    ds = xr.open_dataset(
                        store, chunks={}, consolidated=True, engine="zarr"
                    )
                    da = ds[var]
                    chunks = (depth_chunk, *tuple(arr.chunks[1:]))
                    ds = ds.chunk(dict(zip(da.dims, chunks, strict=True)))
                    for v in ds.variables:
                        ds[v].encoding.pop("chunks", None)
                        ds[v].encoding.pop("preferred_chunks", None)
                    ds.to_zarr(
                        str(tmp),
                        mode="w",
                        consolidated=True,
                        encoding={var: {"chunks": chunks}},
                        zarr_format=src.metadata.zarr_format,
                    )
                    new = xr.open_dataset(
                        tmp, chunks={}, consolidated=True, engine="zarr"
                    )[var]
                    same = bool(
                        ((new == da) | (new.isnull() & da.isnull())).all().compute()
                    )
            except BaseException:
                shutil.rmtree(tmp, ignore_errors=True)
                raise
            if not same:
                shutil.rmtree(tmp)
                raise RuntimeError(f"{tmp} differs from {store}; kept the original")
            # Swap by renames, so the store is missing only between two renames.
            old = store.with_name(store.name + ".old")
            if old.exists():
                shutil.rmtree(old)
            store.rename(old)
            tmp.rename(store)
            shutil.rmtree(old)
            done.append(store)
        return done

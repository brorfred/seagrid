"""Open remote datasets over OPeNDAP and cache them locally.

:func:`open_remote` opens a THREDDS/Hyrax OPeNDAP URL lazily with xarray,
either through pydap (with a retrying :class:`requests.Session`, needed for
``dap2://``/``dap4://`` URLs and authenticated servers) or through the
netCDF4 library.  :func:`cache` writes a (subset of a) dataset to a local
netCDF file or Zarr store via a ``.partial`` name, and :func:`retrieve` does
both.  Writes can be deferred (``compute=False``) so that several downloads
run in parallel under one dask computation (:func:`compute_all`).
"""

from __future__ import annotations

import dataclasses
import pathlib
import warnings
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import requests
import xarray as xr

from seagrid.download import cache, http
from seagrid.download.errors import DownloadError
from seagrid.typing import PathLike

__all__ = ["PendingWrite", "cache_dataset", "compute_all", "open_remote", "retrieve"]

#: Engines accepted by :func:`open_remote`.
ENGINES = ("pydap", "netcdf4")


def open_remote(
    url: str,
    *,
    engine: str = "pydap",
    session: requests.Session | None = None,
    chunks: Mapping[str, int] | str | None = None,
    timeout: float | tuple[float, float] | None = None,
    **xr_kwargs: Any,
) -> xr.Dataset:
    """Open a remote OPeNDAP dataset lazily.

    Parameters
    ----------
    url : str
        OPeNDAP URL.  For ``engine="pydap"`` a ``dap2://`` or ``dap4://``
        scheme selects the protocol.
    engine : {"pydap", "netcdf4"}, optional
        Access library.  Default ``"pydap"``.
    session : requests.Session, optional
        Session for pydap, e.g. an authenticated one.  Default: a new
        retrying session (:func:`seagrid.download.http.new_session`).
    chunks : mapping or str, optional
        Dask chunks, passed to :func:`xarray.open_dataset`.
    timeout : float or (float, float), optional
        pydap only: seconds to wait for the server, or (connect, read)
        timeouts, for every request including each chunk read later.
    **xr_kwargs
        Passed to :func:`xarray.open_dataset`.

    Returns
    -------
    xarray.Dataset
        Lazily loaded dataset.

    Raises
    ------
    ValueError
        For an unknown *engine*.
    DownloadError
        If the dataset cannot be opened.
    """
    if engine not in ENGINES:
        raise ValueError(f"engine must be one of {ENGINES}, not {engine!r}")
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*Consolidated metadata.*")
            if engine == "pydap":
                from xarray.backends import PydapDataStore

                kw: dict[str, Any] = {} if timeout is None else {"timeout": timeout}
                store = PydapDataStore.open(
                    url, session=session or http.new_session(), **kw
                )
                return xr.open_dataset(store, chunks=chunks, **xr_kwargs)
            return xr.open_dataset(url, engine="netcdf4", chunks=chunks, **xr_kwargs)
    except (
        OSError,
        RuntimeError,
        ValueError,
        KeyError,
        requests.RequestException,
    ) as err:
        raise DownloadError(f"could not open OPeNDAP dataset {url}: {err}") from err
    except Exception as err:  # pydap/webob raise their own HTTP error types
        if type(err).__module__.split(".")[0] in ("pydap", "webob"):
            raise DownloadError(f"could not open OPeNDAP dataset {url}: {err}") from err
        raise


@dataclasses.dataclass
class PendingWrite:
    """A deferred write of a dataset to a local cache file.

    Attributes
    ----------
    delayed : dask.delayed.Delayed
        The pending write to the ``.partial`` path.
    dest : pathlib.Path
        Final path, which the file is moved to by :meth:`compute`.
    """

    delayed: Any
    dest: pathlib.Path

    def compute(self, **compute_kw: Any) -> pathlib.Path:
        """Run the write and move the result into place.

        Parameters
        ----------
        **compute_kw
            Passed to :meth:`dask.delayed.Delayed.compute`.

        Returns
        -------
        pathlib.Path
            :attr:`dest`.
        """
        try:
            self.delayed.compute(**compute_kw)
        except BaseException:
            cache.discard(self.dest)
            raise
        return cache.finish(self.dest)


def compute_all(
    writes: Iterable[PendingWrite | None], **compute_kw: Any
) -> list[pathlib.Path]:
    """Run several :class:`PendingWrite` jobs in one dask computation.

    Parameters
    ----------
    writes : iterable of PendingWrite or None
        Jobs; None entries (already cached) are skipped.
    **compute_kw
        Passed to :func:`dask.compute`, e.g. ``scheduler="threads"``.

    Returns
    -------
    list of pathlib.Path
        The written files.
    """
    import dask

    jobs = [w for w in writes if w is not None]
    try:
        dask.compute(*(w.delayed for w in jobs), **compute_kw)
    except BaseException:
        for w in jobs:
            cache.discard(w.dest)
        raise
    return [cache.finish(w.dest) for w in jobs]


def cache_dataset(
    ds: xr.Dataset,
    dest: PathLike,
    *,
    force: bool = False,
    compute: bool = True,
    encoding: Mapping[str, Any] | None = None,
) -> pathlib.Path | PendingWrite | None:
    """Write a dataset to a local netCDF file or Zarr store.

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset to write, typically lazily opened from a remote server.
    dest : str or os.PathLike
        Output path.  A ``.zarr`` suffix writes a Zarr store, anything else
        netCDF.
    force : bool, optional
        Write even if *dest* is complete.  Default False.
    compute : bool, optional
        Write now (default), or return a :class:`PendingWrite`.
    encoding : mapping, optional
        Passed to :meth:`xarray.Dataset.to_zarr` / ``to_netcdf``.

    Returns
    -------
    pathlib.Path, PendingWrite or None
        *dest* when written now, a :class:`PendingWrite` when deferred, or
        None (deferred) / *dest* (immediate) when it was already cached.

    Raises
    ------
    DownloadError
        If reading the remote data fails during the write.
    """
    dest = pathlib.Path(dest).expanduser()
    if cache.cached(dest, force=force, label="opendap.cache"):
        return dest if compute else None
    dest.parent.mkdir(parents=True, exist_ok=True)
    cache.discard(dest)
    tmp = cache.partial(dest)
    enc = dict(encoding) if encoding is not None else None
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*Consolidated metadata.*")
            if dest.suffix == ".zarr":
                job = ds.to_zarr(  # type: ignore[call-overload]
                    tmp, mode="w", compute=compute, encoding=enc, consolidated=True
                )
            else:
                job = ds.to_netcdf(tmp, compute=compute, encoding=enc)
    except (OSError, RuntimeError, requests.RequestException) as err:
        cache.discard(dest)
        raise DownloadError(f"could not write {dest}: {err}") from err
    if not compute:
        return PendingWrite(job, dest)
    return cache.finish(dest)


def retrieve(
    url: str,
    dest: PathLike,
    *,
    variables: Sequence[str] | None = None,
    isel: Mapping[str, Any] | None = None,
    sel: Mapping[str, Any] | None = None,
    engine: str = "pydap",
    session: requests.Session | None = None,
    chunks: Mapping[str, int] | str | None = None,
    force: bool = False,
    compute: bool = True,
) -> pathlib.Path | PendingWrite | None:
    """Open a remote dataset, subset it and cache it locally.

    Parameters
    ----------
    url : str
        OPeNDAP URL.
    dest : str or os.PathLike
        Local netCDF file or ``.zarr`` store.
    variables : sequence of str, optional
        Variables to keep.  Default: all.
    isel, sel : mapping, optional
        Index / label selections, applied in that order.
    engine : {"pydap", "netcdf4"}, optional
        See :func:`open_remote`.
    session : requests.Session, optional
        See :func:`open_remote`.
    chunks : mapping or str, optional
        Dask chunks for reading.  Default ``{}`` (the server's chunks).
    force : bool, optional
        Download even if *dest* is complete.
    compute : bool, optional
        Write now, or return a :class:`PendingWrite`.

    Returns
    -------
    pathlib.Path, PendingWrite or None
        See :func:`cache_dataset`.
    """
    dest = pathlib.Path(dest).expanduser()
    if cache.cached(dest, force=force, label="opendap.retrieve"):
        return dest if compute else None
    ds = open_remote(
        url, engine=engine, session=session, chunks={} if chunks is None else chunks
    )
    if variables is not None:
        ds = ds[list(variables)]
    if isel:
        ds = ds.isel(dict(isel))
    if sel:
        ds = ds.sel(dict(sel))
    return cache_dataset(ds, dest, force=True, compute=compute)

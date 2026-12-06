"""Copernicus Marine Data Store access through :mod:`copernicusmarine`.

Two ways to get data:

- :func:`get_files` downloads original files whose names match a filter
  (``copernicusmarine.get``), e.g. one OSTIA file per day.
- :func:`subset` downloads a spatial/temporal/variable subset of a dataset
  to one netCDF file or Zarr store (``copernicusmarine.subset``).
- :func:`read_box` reads a region from one original file over HTTP, for
  datasets that have no subset service (only the file's chunks that
  overlap the region are transferred).

Credentials come from the ``username``/``password`` arguments, then a source's
settings (from a ``.secrets.toml``), and finally the login that
``copernicusmarine login`` stores or the ``COPERNICUSMARINE_SERVICE_USERNAME``
and ``COPERNICUSMARINE_SERVICE_PASSWORD`` environment variables.
"""

from __future__ import annotations

import logging
import pathlib
from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd
import xarray as xr

from seagrid.download import cache
from seagrid.download.optional import missing

try:
    import copernicusmarine
except ImportError as err:  # a clean install, see seagrid.download.optional
    raise missing("copernicusmarine") from err
from seagrid.download.errors import AuthenticationError, DownloadError
from seagrid.typing import DatetimeLike, PathLike

log = logging.getLogger(__name__)

__all__ = [
    "NoSubsetService",
    "covers",
    "credentials",
    "exists",
    "get",
    "get_files",
    "read_box",
    "subset",
]


def credentials(
    settings: Mapping[str, Any] | None = None,
    username: str | None = None,
    password: str | None = None,
) -> tuple[str | None, str | None]:
    """Return the Copernicus Marine credentials to use.

    Parameters
    ----------
    settings : mapping, optional
        A source's settings; its ``username``/``password`` keys are used
        when the arguments are not given.
    username, password : str, optional
        Explicit credentials.

    Returns
    -------
    username, password : str or None
        None lets :mod:`copernicusmarine` use its own stored login.
    """
    settings = settings or {}
    return (
        username if username is not None else settings.get("username", None),
        password if password is not None else settings.get("password", None),
    )


class NoSubsetService(DownloadError):
    """The dataset has no subset service; read its original files instead."""


def _wrap(err: Exception, what: str) -> DownloadError:
    if isinstance(err, copernicusmarine.NoServiceAvailable):
        return NoSubsetService(
            f"Copernicus Marine has no subset service for {what}: {err}"
        )
    detail = str(err) or type(err).__name__
    if "authentication" in type(err).__name__.lower() or "credential" in detail.lower():
        return AuthenticationError(
            f"Copernicus Marine {what} failed: {detail}.  Check username/password "
            "in the source's section of .secrets.toml, or run `copernicusmarine "
            "login`."
        )
    return DownloadError(f"Copernicus Marine {what} failed: {detail}")


def get_files(
    dataset_id: str,
    dest_dir: PathLike,
    *,
    filter: str | None = None,
    regex: str | None = None,
    dataset_version: str | None = None,
    username: str | None = None,
    password: str | None = None,
    force: bool = False,
    progress: bool = False,
) -> list[pathlib.Path]:
    """Download the original files of a dataset that match a filter.

    Parameters
    ----------
    dataset_id : str
        Copernicus Marine dataset ID.
    dest_dir : str or os.PathLike
        Directory to save the files in (flat, without the server's
        sub-directories).  Created if missing.
    filter : str, optional
        Glob pattern on the file names, e.g. ``"*20100101*"``.
    regex : str, optional
        Regular expression on the file names.
    dataset_version : str, optional
        Dataset version.  Default: the latest.
    username, password : str, optional
        Credentials; see :func:`credentials`.
    force : bool, optional
        Download again files that already exist.  Default False.
    progress : bool, optional
        Show the copernicusmarine progress bar.  Default False.

    Returns
    -------
    list of pathlib.Path
        The local files, including ones that were already present.

    Raises
    ------
    DownloadError
        If no file matches, or the request fails.
    """
    dest = pathlib.Path(dest_dir).expanduser()
    dest.mkdir(parents=True, exist_ok=True)
    common: dict[str, Any] = {
        "dataset_id": dataset_id,
        "dataset_version": dataset_version,
        "filter": filter,
        "regex": regex,
        "username": username,
        "password": password,
    }
    # copernicusmarine cannot skip existing files together with
    # no_directories, and without overwrite it saves a second copy as
    # "name (1).nc".  So list the matches first, return if they are all
    # cached, and otherwise download with overwrite.
    try:
        listing = copernicusmarine.get(
            **common, dry_run=True, disable_progress_bar=True
        )
    except Exception as err:  # copernicusmarine raises many exception types
        raise _wrap(err, f"query of {dataset_id}") from err
    files = [dest / pathlib.Path(str(f.filename)).name for f in listing.files]
    if not files:
        raise DownloadError(
            f"no file in {dataset_id} matches filter={filter!r} regex={regex!r}"
        )
    if not force and all(f.is_file() for f in files):
        return files
    try:
        copernicusmarine.get(
            **common,
            output_directory=dest,
            no_directories=True,
            overwrite=True,
            disable_progress_bar=not progress,
        )
    except Exception as err:
        raise _wrap(err, f"download from {dataset_id}") from err
    missing = [f.name for f in files if not f.is_file()]
    if missing:
        raise DownloadError(
            f"{dataset_id}: download did not write {', '.join(missing)}"
        )
    return files


def exists(
    dataset_id: str,
    *,
    filter: str | None = None,
    regex: str | None = None,
    dataset_version: str | None = None,
    username: str | None = None,
    password: str | None = None,
) -> bool:
    """Return True if a dataset has files matching a filter (no download).

    Parameters
    ----------
    dataset_id : str
        Copernicus Marine dataset ID.
    filter, regex : str, optional
        File-name pattern, as in :func:`get_files`.
    dataset_version : str, optional
        Dataset version.
    username, password : str, optional
        Credentials.

    Returns
    -------
    bool

    Raises
    ------
    DownloadError
        If the catalogue cannot be queried.
    """
    try:
        resp = copernicusmarine.get(
            dataset_id=dataset_id,
            dataset_version=dataset_version,
            filter=filter,
            regex=regex,
            username=username,
            password=password,
            dry_run=True,
            disable_progress_bar=True,
        )
    except Exception as err:
        raise _wrap(err, f"query of {dataset_id}") from err
    return len(resp.files) > 0


def covers(
    dataset_id: str,
    dtm: DatetimeLike,
    *,
    variable: str | None = None,
    point: tuple[float, float] = (0.0, 0.0),
    dataset_version: str | None = None,
    username: str | None = None,
    password: str | None = None,
) -> bool:
    """Return True if a subset of *dtm* can be downloaded (no download).

    Asks the subset service (``copernicusmarine subset --dry-run``) for one
    small cell at *point*.  This is what :func:`subset` downloads from; the
    original files listed by :func:`exists` may cover other dates (in
    near-real-time datasets the newest dataset version often holds only the
    last weeks, and old original files can outlive it).

    Parameters
    ----------
    dataset_id : str
        Copernicus Marine dataset ID.
    dtm : str, pandas.Timestamp, numpy.datetime64 or datetime
        Time step (for monthly datasets the first day of the month).
    variable : str, optional
        A variable of the dataset.  Default: all.
    point : (float, float), optional
        ``(lat, lon)`` of the cell asked for.  Default ``(0, 0)``.
    dataset_version : str, optional
        Dataset version.  Default: the newest.
    username, password : str, optional
        Credentials.

    Returns
    -------
    bool
        False if *dtm* is outside the dataset's time axis.

    Raises
    ------
    DownloadError
        If the dataset has no subset service, does not exist, or the
        catalogue cannot be queried.
    """
    day = pd.Timestamp(dtm).isoformat()
    lat, lon = point
    try:
        copernicusmarine.subset(
            dataset_id=dataset_id,
            dataset_version=dataset_version,
            variables=[variable] if variable else None,
            start_datetime=day,
            end_datetime=day,
            minimum_latitude=lat,
            maximum_latitude=lat + 0.5,
            minimum_longitude=lon,
            maximum_longitude=lon + 0.5,
            username=username,
            password=password,
            dry_run=True,
            disable_progress_bar=True,
        )
    except copernicusmarine.CoordinatesOutOfDatasetBounds:
        return False
    except Exception as err:
        raise _wrap(err, f"subset query of {dataset_id}") from err
    return True


def _open_remote(url: str) -> xr.Dataset:
    """Open a netCDF file over HTTP, reading only the chunks used later.

    With h5netcdf, h5py and fsspec installed the file is read through
    fsspec's block cache (fast); otherwise through netCDF4's byte-range mode
    (about ten times slower).
    """
    try:
        import fsspec
        import h5netcdf  # noqa: F401
        import h5py  # noqa: F401
    except ImportError:
        log.info("h5py/h5netcdf/fsspec not installed: reading %s with netCDF4", url)
        return xr.open_dataset(url + "#mode=bytes", engine="netcdf4")
    handle = fsspec.filesystem("http").open(
        url, "rb", block_size=2**18, cache_type="blockcache"
    )
    return xr.open_dataset(handle, engine="h5netcdf")


def _cut(
    ds: xr.Dataset,
    lat_bounds: tuple[float, float] | None,
    lon_bounds: tuple[float, float] | None,
) -> xr.Dataset:
    """Select the cells whose centres are within the bounds (any lat order)."""
    for names, bounds in (
        (("lat", "latitude"), lat_bounds),
        (("lon", "longitude"), lon_bounds),
    ):
        if bounds is None:
            continue
        name = next((n for n in names if n in ds.coords), None)
        if name is None:
            raise DownloadError(f"no {names[0]} coordinate in the file")
        lo, hi = min(bounds), max(bounds)
        values = ds[name].values
        rising = values.size < 2 or values[1] > values[0]
        ds = ds.sel({name: slice(lo, hi) if rising else slice(hi, lo)})
    return ds


def read_box(
    dataset_id: str,
    dest: PathLike,
    *,
    filter: str,
    variables: Sequence[str] | None = None,
    lat_bounds: tuple[float, float] | None = None,
    lon_bounds: tuple[float, float] | None = None,
    dataset_version: str | None = None,
    username: str | None = None,
    password: str | None = None,
    force: bool = False,
) -> pathlib.Path:
    """Read a region of one original file over HTTP and store it as Zarr.

    For datasets without a subset service (``copernicusmarine subset``
    answers "no service available"): the original file matching *filter*
    is opened over HTTPS and only its chunks that overlap the region are
    read.  For the 4.9 GB daily GlobColour OLCI 300 m files, a 10° box takes
    about 4 MB and a few seconds.

    Parameters
    ----------
    dataset_id : str
        Copernicus Marine dataset ID.
    dest : str or os.PathLike
        Output Zarr store.
    filter : str
        File-name pattern that matches exactly one original file.
    variables : sequence of str, optional
        Variables to keep.  Default: all.
    lat_bounds, lon_bounds : (float, float), optional
        Region; cells whose centres are inside are kept.  Default: the whole
        file (every chunk is read).
    dataset_version : str, optional
        Dataset version.
    username, password : str, optional
        Credentials (for listing the files; the file itself is public).
    force : bool, optional
        Read even if *dest* is complete.

    Returns
    -------
    pathlib.Path
        *dest*.

    Raises
    ------
    FileNotFoundError
        If no file matches *filter*.
    DownloadError
        If several files match, or the file cannot be read.
    """
    from seagrid.sources.base import write_zarr

    dest = pathlib.Path(dest).expanduser()
    if cache.cached(dest, force=force, label="copernicus.read_box"):
        return dest
    try:
        resp = copernicusmarine.get(
            dataset_id=dataset_id,
            dataset_version=dataset_version,
            filter=filter,
            username=username,
            password=password,
            dry_run=True,
            disable_progress_bar=True,
        )
    except Exception as err:
        raise _wrap(err, f"file listing of {dataset_id}") from err
    files = list(resp.files)
    if not files:
        raise FileNotFoundError(f"{dataset_id}: no file matches {filter!r}")
    if len(files) > 1:
        names = ", ".join(f.s3_url.rsplit("/", 1)[-1] for f in files)
        raise DownloadError(f"{dataset_id}: {filter!r} matches several files: {names}")
    url = files[0].https_url
    try:
        ds = _open_remote(url)
        if variables:
            ds = ds[list(variables)]
        ds = _cut(ds, lat_bounds, lon_bounds).load()
    except (OSError, ValueError, KeyError) as err:
        raise DownloadError(f"reading {url} failed: {err}") from err
    dest.parent.mkdir(parents=True, exist_ok=True)
    cache.discard(dest)
    write_zarr(ds, cache.partial(dest))
    return cache.finish(dest)


def subset(
    dataset_id: str,
    dest: PathLike,
    *,
    variables: Sequence[str] | None = None,
    start: DatetimeLike | None = None,
    end: DatetimeLike | None = None,
    lat_bounds: tuple[float, float] | None = None,
    lon_bounds: tuple[float, float] | None = None,
    depth_bounds: tuple[float, float] | None = None,
    dataset_version: str | None = None,
    coordinates_selection_method: str = "inside",
    username: str | None = None,
    password: str | None = None,
    force: bool = False,
    progress: bool = False,
) -> pathlib.Path:
    """Download a subset of a dataset to one netCDF file or Zarr store.

    The output is written to ``<dest>.partial`` and moved to *dest* when
    complete.

    Parameters
    ----------
    dataset_id : str
        Copernicus Marine dataset ID.
    dest : str or os.PathLike
        Output file.  A ``.zarr`` suffix writes a Zarr store, anything else
        netCDF.
    variables : sequence of str, optional
        Variables to include.  Default: all.
    start, end : str, pandas.Timestamp, numpy.datetime64 or datetime, optional
        Time range.  Default *end*: *start*.
    lat_bounds, lon_bounds, depth_bounds : (float, float), optional
        Spatial ranges.  Default: the whole dataset.
    dataset_version : str, optional
        Dataset version.
    coordinates_selection_method : str, optional
        See :func:`copernicusmarine.subset`.  Default ``"inside"``.
    username, password : str, optional
        Credentials.
    force : bool, optional
        Download even if *dest* is complete.  Default False.
    progress : bool, optional
        Show the copernicusmarine progress bar.

    Returns
    -------
    pathlib.Path
        *dest*.

    Raises
    ------
    DownloadError
        If the request fails or writes nothing.
    """
    dest = pathlib.Path(dest).expanduser()
    if cache.cached(dest, force=force, label="copernicus.subset"):
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.partial(dest)
    cache.discard(dest)
    kw: dict[str, Any] = {}
    if start is not None:
        kw["start_datetime"] = pd.Timestamp(start).isoformat()
        kw["end_datetime"] = pd.Timestamp(end if end is not None else start).isoformat()
    for name, bounds in (
        ("latitude", lat_bounds),
        ("longitude", lon_bounds),
        ("depth", depth_bounds),
    ):
        if bounds is not None:
            kw[f"minimum_{name}"], kw[f"maximum_{name}"] = (float(b) for b in bounds)
    try:
        copernicusmarine.subset(
            dataset_id=dataset_id,
            dataset_version=dataset_version,
            variables=list(variables) if variables is not None else None,
            coordinates_selection_method=coordinates_selection_method,
            output_directory=tmp.parent,
            output_filename=tmp.name,
            file_format="zarr" if dest.suffix == ".zarr" else "netcdf",
            username=username,
            password=password,
            overwrite=True,
            disable_progress_bar=not progress,
            **kw,
        )
    except Exception as err:
        cache.discard(dest)
        raise _wrap(err, f"subset of {dataset_id}") from err
    # The toolbox appends ".zarr" to a Zarr output name without it
    # ("x.zarr.partial" -> "x.zarr.partial.zarr").
    appended = tmp.with_name(tmp.name + ".zarr")
    if not tmp.exists() and appended.exists():
        appended.rename(tmp)
    if not tmp.exists():
        raise DownloadError(f"Copernicus Marine subset of {dataset_id} wrote nothing")
    return cache.finish(dest)


def get(
    dtm: DatetimeLike, settings: Mapping[str, Any], **kw: Any
) -> list[pathlib.Path]:
    """Download the file of one date, as configured in a source's settings.

    This is the 2.x interface used by the OSTIA, SMOC and CMEMS sources.

    Parameters
    ----------
    dtm : str or datetime-like
        Date of the file.
    settings : mapping
        Source settings with ``dataset_id``, ``datadir`` and ``file_filter``
        (a :meth:`~pandas.Timestamp.strftime` format), and optionally
        ``username``/``password``.
    **kw
        Overrides for any of these keys.

    Returns
    -------
    list of pathlib.Path
        The downloaded files.

    Raises
    ------
    DownloadError
        If no file was found on the server.
    """
    opts = {key: kw.get(key, settings[key]) for key in ("dataset_id", "datadir")}
    opts["file_filter"] = kw.get("file_filter", settings.get("file_filter", "%Y%m%d"))
    user, pwd = credentials(settings, kw.get("username"), kw.get("password"))
    stamp = pd.Timestamp(dtm).strftime(opts["file_filter"])
    return get_files(
        opts["dataset_id"],
        opts["datadir"],
        filter=f"*{stamp}*",
        username=user,
        password=pwd,
    )

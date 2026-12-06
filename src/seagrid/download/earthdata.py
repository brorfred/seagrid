"""NASA Earthdata access: login, CMR granule search and authenticated downloads.

Authentication is handled by :mod:`earthaccess`, which reads ``~/.netrc``
(``machine urs.earthdata.nasa.gov login USER password PASS``) or the
environment variables ``EARTHDATA_USERNAME`` and ``EARTHDATA_PASSWORD``.
Downloads go through :func:`seagrid.download.http.fetch` with an
authenticated session.

The functions :func:`download`, :func:`retrieve_file`,
:func:`download_granule`, :func:`get_granules_list` and :func:`filename` are
the 2.x interface used by the ocean-colour sources.
"""

from __future__ import annotations

import os
import pathlib
from collections.abc import Sequence
from typing import Any

import pandas as pd
import requests

from seagrid import timetypes
from seagrid.download import http, obpg
from seagrid.download.optional import missing

try:
    import earthaccess
except ImportError as err:  # a clean install, see seagrid.download.optional
    raise missing("earthaccess") from err
from seagrid.download.errors import AuthenticationError
from seagrid.typing import DatetimeLike, PathLike

__all__ = [
    "download",
    "download_granule",
    "exists",
    "fetch",
    "filename",
    "get_granules_list",
    "login",
    "retrieve_file",
    "search",
    "session",
]


def login(**kwargs: Any) -> Any:
    """Authenticate with NASA Earthdata.

    Tries ``~/.netrc`` first, then environment variables, then an
    interactive prompt.  Calling this is optional: the download functions
    log in when needed.

    Parameters
    ----------
    **kwargs
        Passed to :func:`earthaccess.login`.

    Returns
    -------
    earthaccess.Auth
    """
    return earthaccess.login(**kwargs)


def session() -> requests.Session:
    """Return an HTTPS session authenticated with NASA Earthdata.

    Returns
    -------
    requests.Session

    Raises
    ------
    AuthenticationError
        If no Earthdata credentials are available.
    """
    auth = earthaccess.login()
    if auth is not None and getattr(auth, "authenticated", True) is False:
        raise AuthenticationError(
            "NASA Earthdata login failed: add urs.earthdata.nasa.gov to ~/.netrc "
            "or set EARTHDATA_USERNAME and EARTHDATA_PASSWORD"
        )
    return earthaccess.get_requests_https_session()


def fetch(url: str, dest: PathLike, **kwargs: Any) -> pathlib.Path:
    """Download *url* with an Earthdata-authenticated session.

    Parameters
    ----------
    url : str
        URL of the file.
    dest : str or os.PathLike
        Target file or directory (see :func:`seagrid.download.http.fetch`).
    **kwargs
        Passed to :func:`seagrid.download.http.fetch`.

    Returns
    -------
    pathlib.Path
        The downloaded file.
    """
    dest_path = pathlib.Path(dest)
    if not kwargs.get("force") and dest_path.is_file():
        return dest_path
    return http.fetch(url, dest_path, session=session(), **kwargs)


def search(
    short_name: str,
    start: DatetimeLike,
    end: DatetimeLike | None = None,
    *,
    bbox: tuple[float, float, float, float] | None = None,
    **params: Any,
) -> list[Any]:
    """Search NASA CMR for granules of a collection.

    Parameters
    ----------
    short_name : str
        CMR collection short name, e.g. ``"MODISA_L3m_CHL"``.
    start, end : str, pandas.Timestamp, numpy.datetime64 or datetime
        Temporal range (inclusive).  Default *end*: *start*.
    bbox : (west, south, east, north), optional
        Spatial filter in degrees.
    **params
        Passed to :func:`earthaccess.search_data` (e.g. ``count``).

    Returns
    -------
    list of earthaccess.DataGranule
    """
    earthaccess.login()
    t1 = pd.Timestamp(start).strftime("%Y-%m-%dT%H:%M:%S")
    t2 = pd.Timestamp(end if end is not None else start).strftime("%Y-%m-%dT23:59:59")
    kw: dict[str, Any] = {"short_name": short_name, "temporal": (t1, t2), **params}
    if bbox is not None:
        kw["bounding_box"] = tuple(bbox)
    return list(earthaccess.search_data(**kw))


def exists(
    short_name: str, name: str, start: DatetimeLike, end: DatetimeLike | None = None
) -> bool:
    """Return True if a granule called *name* is listed in CMR.

    Parameters
    ----------
    short_name : str
        CMR collection short name.
    name : str
        File name of the granule.
    start, end : str, pandas.Timestamp, numpy.datetime64 or datetime
        Temporal range to search.

    Returns
    -------
    bool

    Notes
    -----
    The search is by granule name: collections such as the OB.DAAC ``RRS``
    products list hundreds of granules in a month (every band, resolution
    and period), so a search by time alone can miss the file.
    """
    granules = search(short_name, start, end, granule_name=f"*{name}*", count=20)
    return any(name in link for g in granules for link in g.data_links())


# -- 2.x interface ------------------------------------------------------------


def filename(
    dtm: DatetimeLike = "2001-01-01",
    timetype: str = "DAY",
    data_var: str = "chlor_a",
    res: str = "4km",
    sensor: str = "MODIS",
) -> str:
    """Return a standard OB.DAAC L3 mapped file name.

    See :func:`seagrid.download.obpg.filename`.

    Parameters
    ----------
    dtm : str or datetime-like
        Date in the period.
    timetype : str
        ``"DAY"``, ``"8D"``, ``"mo"``, ... (any :mod:`seagrid.timetypes`
        alias).
    data_var : str
        Variable name.
    res : str
        Spatial resolution, e.g. ``"4km"``.
    sensor : str
        Sensor name, e.g. ``"MODIS"``.

    Returns
    -------
    str
    """
    return obpg.filename(dtm, data_var, timetype, sensor=sensor, resolution=res)


def _temporal_range(dtm: DatetimeLike, timetype: str) -> tuple[str, str]:
    """Return the ``(start, end)`` ISO dates of the period containing *dtm*."""
    start, end = timetypes.period(dtm, timetype)
    return start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")


def download(
    dtm: DatetimeLike = "2010-01-01",
    timetype: str = "mo",
    data_var: str = "par",
    res: str = "4km",
    download_timeout: float = 30,
    datadir: PathLike = "./",
    sensor: str = "MODIS",
    verbose: bool = False,
) -> None:
    """Find an OB.DAAC L3 mapped file in CMR and download it to *datadir*.

    Skips the download if the file already exists.

    Parameters
    ----------
    dtm : str or datetime-like
        Date of the file.
    timetype : str
        ``"mo"``, ``"DAY"``, ``"8D"``, ... (any :mod:`seagrid.timetypes` alias).
    data_var : str
        Variable name, e.g. ``"par"``, ``"chlor_a"``.
    res : str
        Spatial resolution, e.g. ``"4km"``.
    download_timeout : float
        Unused; kept for compatibility.
    datadir : str or os.PathLike
        Local directory for the downloaded file.
    sensor : str
        Sensor name.  Default ``"MODIS"``.
    verbose : bool
        Print status information.

    Raises
    ------
    ValueError
        If *data_var* or *sensor* has no known CMR collection.
    FileNotFoundError
        If no matching granule is found.
    """
    try:
        short_name = obpg.cmr_short_name(data_var, sensor)
    except ValueError as err:
        raise ValueError(
            f"No CMR short name known for data_var={data_var!r}, sensor={sensor!r}"
        ) from err
    earthaccess.login()
    fname = obpg.filename(dtm, data_var, timetype, sensor=sensor, resolution=res)
    local_path = pathlib.Path(datadir) / fname
    if local_path.exists():
        return
    t1, t2 = _temporal_range(dtm, timetype)
    if verbose:
        print(f"Searching {short_name} for {fname} ({t1} – {t2})")
    results = earthaccess.search_data(
        short_name=short_name, temporal=(t1, t2), count=50
    )
    matches = [r for r in results if any(fname in link for link in r.data_links())]
    if not matches:
        raise FileNotFoundError(f"No Earthdata granule found: {fname}")
    earthaccess.download(matches, local_path=str(datadir))


def retrieve_file(
    filename: str,
    datadir: PathLike = "./",
    download_timeout: float = 30,
    verbose: bool = False,
) -> pathlib.Path:
    """Download a file by name from the OB.DAAC ``getfile`` service.

    Parameters
    ----------
    filename : str
        Name of the remote file.
    datadir : str or os.PathLike
        Local directory for the downloaded file.
    download_timeout : float
        Seconds to wait for the server.
    verbose : bool
        Print the URL.

    Returns
    -------
    pathlib.Path
        The downloaded file.

    Raises
    ------
    DownloadError
        On a failed download.
    """
    url = obpg.url(filename)
    if verbose:
        print(url)
    return http.fetch(
        url,
        pathlib.Path(datadir) / filename,
        session=session(),
        timeout=download_timeout,
        force=True,
    )


def download_granule(
    file_url: str,
    datadir: PathLike = "./",
    download_timeout: float = 30,
    replace: bool = False,
    verbose: bool = False,
) -> pathlib.Path:
    """Download a granule from a direct URL.

    Parameters
    ----------
    file_url : str
        URL of the granule.
    datadir : str or os.PathLike
        Local directory for the downloaded file.
    download_timeout : float
        Seconds to wait for the server.
    replace : bool
        Download even if the local file exists.
    verbose : bool
        Print the file name.

    Returns
    -------
    pathlib.Path
        The local file.

    Raises
    ------
    DownloadError
        On a failed download.
    """
    earthaccess.login()
    local_path = pathlib.Path(datadir) / os.path.basename(file_url)
    if verbose:
        print(local_path.name)
    if not replace and local_path.exists():
        return local_path
    return http.fetch(
        file_url, local_path, session=session(), timeout=download_timeout, force=True
    )


def get_granules_list(
    short_name: str = "MODISA_L2_SST",
    dtm1: DatetimeLike = "2020-01-01",
    dtm2: DatetimeLike = "2020-12-31",
    lat1: float = -10,
    lat2: float = 10,
    lon1: float = -10,
    lon2: float = 10,
    fileurl: bool = True,
    **params_kw: Any,
) -> Sequence[str]:
    """Search NASA Earthdata for granules in a time range and bounding box.

    Parameters
    ----------
    short_name : str
        CMR collection short name.
    dtm1, dtm2 : str or datetime-like
        Start and end dates.
    lat1, lat2 : float
        Southern and northern latitude of the bounding box.
    lon1, lon2 : float
        Western and eastern longitude of the bounding box.
    fileurl : bool
        Return download URLs when True, file names when False.
    **params_kw
        Passed to :func:`earthaccess.search_data`.

    Returns
    -------
    list of str
    """
    earthaccess.login()
    results = earthaccess.search_data(
        short_name=short_name,
        temporal=(dtm1, dtm2),
        bounding_box=(lon1, lat1, lon2, lat2),
        **params_kw,
    )
    links = [link for r in results for link in r.data_links()]
    return links if fileurl else [os.path.basename(link) for link in links]

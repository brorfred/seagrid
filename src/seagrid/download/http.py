"""The one HTTP(S) downloader used by every seagrid data source.

:func:`fetch` streams a URL to a local file.  It retries transient server
errors, writes to ``<file>.partial`` and renames on success (so an
interrupted download never looks complete), optionally verifies a checksum,
and raises :class:`~seagrid.download.DownloadError` with the cause attached.
Authenticated services pass their own :class:`requests.Session` (see
:func:`seagrid.download.earthdata.session`).

Examples
--------
>>> from seagrid.download import http
>>> http.fetch("https://example.org/data/file.nc", "/tmp/data/")  # doctest: +SKIP
PosixPath('/tmp/data/file.nc')
"""

from __future__ import annotations

import bz2
import functools
import gzip
import hashlib
import logging
import os
import pathlib
import re
import shutil
import subprocess
import zipfile
from collections.abc import Mapping
from typing import Any
from urllib.parse import unquote, urljoin, urlparse

import requests
from requests.adapters import HTTPAdapter
from tqdm.auto import tqdm
from urllib3.util.retry import Retry

from seagrid.download import cache
from seagrid.download.errors import AuthenticationError, DownloadError
from seagrid.typing import PathLike

__all__ = [
    "default_session",
    "extract_zip",
    "fetch",
    "file_checksum",
    "list_links",
    "new_session",
    "remote_exists",
    "uncompress",
]

log = logging.getLogger(__name__)

#: Bytes read per chunk while streaming.
CHUNK_SIZE = 1 << 20
#: HTTP status codes that are retried.
RETRY_STATUS = (429, 500, 502, 503, 504)


def new_session(
    retries: int = 5, backoff: float = 0.5, pool: int = 16
) -> requests.Session:
    """Return a new :class:`requests.Session` that retries transient errors.

    Parameters
    ----------
    retries : int, optional
        Retries per request for connection errors and the status codes in
        :data:`RETRY_STATUS`.  Default 5.
    backoff : float, optional
        Exponential backoff factor in seconds.  Default 0.5.
    pool : int, optional
        Connection pool size per host.  Default 16.

    Returns
    -------
    requests.Session
    """
    retry = Retry(
        total=retries,
        backoff_factor=backoff,
        status_forcelist=RETRY_STATUS,
        allowed_methods=frozenset({"GET", "HEAD"}),
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=pool, pool_maxsize=pool)
    sess = requests.Session()
    sess.mount("https://", adapter)
    sess.mount("http://", adapter)
    sess.headers["User-Agent"] = "seagrid"
    return sess


@functools.cache
def default_session() -> requests.Session:
    """Return the shared unauthenticated session (created on first use)."""
    return new_session()


def _header(resp: Any, name: str) -> str | None:
    """Return a response header as a string, or None."""
    headers = getattr(resp, "headers", None)
    value = headers.get(name) if isinstance(headers, Mapping) else None
    return value if isinstance(value, str) else None


def _is_login_page(resp: Any) -> bool:
    """Return True if *resp* is an HTML login page, not the requested file."""
    ctype = _header(resp, "Content-Type")
    if not ctype or not ctype.startswith("text/html"):
        return False
    url = getattr(resp, "url", "")
    if isinstance(url, str) and "urs.earthdata.nasa.gov" in url:
        return True
    try:
        text = resp.text[:5000]
    except (AttributeError, TypeError, requests.RequestException):
        return False
    return isinstance(text, str) and bool(
        re.search(r"<title>[^<]*(login|sign in)", text, re.I)
    )


def _name_from_response(url: str, resp: Any) -> str:
    """Return the file name from Content-Disposition, else from the URL path."""
    disp = _header(resp, "Content-Disposition")
    if disp:
        match = re.search(r"filename\*?=(?:UTF-8'')?\"?([^\";]+)\"?", disp)
        if match:
            return pathlib.Path(unquote(match.group(1))).name
    name = pathlib.Path(unquote(urlparse(url).path)).name
    if not name:
        raise DownloadError(f"cannot tell a file name from {url}; pass a file path")
    return name


def file_checksum(path: PathLike, algorithm: str = "sha1") -> str:
    """Return the hex digest of a file.

    Parameters
    ----------
    path : str or os.PathLike
        File to hash.
    algorithm : str, optional
        Any :func:`hashlib.new` algorithm.  Default ``"sha1"`` (used by
        NASA OB.DAAC).

    Returns
    -------
    str
    """
    hasher = hashlib.new(algorithm)
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(CHUNK_SIZE), b""):
            hasher.update(block)
    return hasher.hexdigest()


def fetch(
    url: str,
    dest: PathLike,
    *,
    session: requests.Session | None = None,
    timeout: float = 30.0,
    force: bool = False,
    checksum: str | None = None,
    progress: bool = False,
    description: str | None = None,
    verify: bool = True,
    **request_kw: Any,
) -> pathlib.Path:
    """Download *url* to a local file.

    Parameters
    ----------
    url : str
        URL to download.
    dest : str or os.PathLike
        Target file, or an existing directory to save into under the
        server's file name (from ``Content-Disposition`` or the URL path).
        Missing parent directories are created.
    session : requests.Session, optional
        Session to use, e.g. an authenticated one.  Default
        :func:`default_session`.
    timeout : float, optional
        Seconds to wait for the server to respond.  Default 30.
    force : bool, optional
        Download even if the target file exists.  Default False.
    checksum : str, optional
        Expected digest as ``"<algorithm>:<hex>"`` (e.g. ``"sha1:ab12..."``),
        or a bare SHA-1 hex digest.  The file is discarded on mismatch.
    progress : bool, optional
        Show a progress bar.  Default False.
    description : str, optional
        Label of the progress bar.  Default: the file name.
    verify : bool, optional
        Verify the server's TLS certificate.  Default True.
    **request_kw
        Passed to :meth:`requests.Session.get` (e.g. ``params``, ``headers``).

    Returns
    -------
    pathlib.Path
        The downloaded (or already present) file.

    Raises
    ------
    AuthenticationError
        If the server answers with a login page or HTTP 401/403.
    DownloadError
        On connection errors, other HTTP errors, an interrupted transfer or
        a checksum mismatch.  Nothing is left at the target path.
    """
    dest = pathlib.Path(dest).expanduser()
    target: pathlib.Path | None = None if dest.is_dir() else dest
    if target is None:
        guess = pathlib.Path(unquote(urlparse(url).path)).name
        if guess and (dest / guess).exists() and not force:
            return dest / guess
    elif target.exists() and not force:
        log.debug("cached: %s", target)
        return target

    sess = session or default_session()
    if not verify:
        import urllib3

        urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
    log.info("downloading %s", url)
    try:
        resp = sess.get(url, stream=True, timeout=timeout, verify=verify, **request_kw)
    except requests.RequestException as err:
        raise DownloadError(f"could not connect to {url}: {err}") from err

    tmp: pathlib.Path | None = None
    try:
        status = getattr(resp, "status_code", 200)
        if isinstance(status, int) and status in (401, 403):
            raise AuthenticationError(f"{url}: HTTP {status} (check your credentials)")
        try:
            resp.raise_for_status()
        except requests.HTTPError as err:
            raise DownloadError(f"{url}: HTTP {status}") from err
        if _is_login_page(resp):
            raise AuthenticationError(
                f"{url} answered with a login page; check your credentials"
            )
        if target is None:
            target = dest / _name_from_response(url, resp)
            if target.exists() and not force:
                return target
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.partial(target)
        length = _header(resp, "Content-Length")
        total = int(length) if length and length.isdigit() else None
        # requests decodes gzip/deflate transfer encoding, so the bytes written
        # differ from Content-Length; only check the length of plain bodies.
        encoded = (_header(resp, "Content-Encoding") or "identity") != "identity"
        with (
            open(tmp, "wb") as fh,
            tqdm(
                total=total,
                unit="B",
                unit_scale=True,
                desc=description or target.name,
                disable=not progress,
                leave=False,
            ) as bar,
        ):
            for chunk in resp.iter_content(chunk_size=CHUNK_SIZE):
                if chunk:
                    fh.write(chunk)
                    bar.update(len(chunk))
        if total is not None and not encoded and tmp.stat().st_size != total:
            raise DownloadError(
                f"{url}: got {tmp.stat().st_size} of {total} bytes (interrupted)"
            )
        if checksum:
            algorithm, _, expected = checksum.rpartition(":")
            got = file_checksum(tmp, algorithm or "sha1")
            if got.lower() != expected.lower():
                raise DownloadError(f"{url}: checksum mismatch ({got} != {expected})")
        cache.finish(target)
    except requests.RequestException as err:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
        raise DownloadError(f"download of {url} failed: {err}") from err
    except BaseException:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
        raise
    finally:
        close = getattr(resp, "close", None)
        if callable(close):
            close()
    log.info("downloaded %s", target)
    return target


def remote_exists(
    url: str, *, session: requests.Session | None = None, timeout: float = 30.0
) -> bool:
    """Return True if *url* exists on the server.

    Sends a ``HEAD`` request, falling back to a streamed ``GET`` (closed
    without reading the body) for servers that do not support ``HEAD``.
    A login page counts as not existing.

    Parameters
    ----------
    url : str
        URL to check.
    session : requests.Session, optional
        Session to use.  Default :func:`default_session`.
    timeout : float, optional
        Seconds to wait for the server.  Default 30.

    Returns
    -------
    bool

    Raises
    ------
    DownloadError
        If the server cannot be reached, or answers with a server error
        (5xx), which says nothing about the file.
    """
    sess = session or default_session()
    try:
        resp = sess.head(url, allow_redirects=True, timeout=timeout)
        if resp.status_code in (403, 405, 501):
            resp = sess.get(url, stream=True, timeout=timeout)
            resp.close()
    except requests.RequestException as err:
        raise DownloadError(f"could not connect to {url}: {err}") from err
    if resp.status_code >= 500:
        # A server error says nothing about whether the file exists.
        raise DownloadError(f"{url}: HTTP {resp.status_code} (server error)")
    if resp.status_code >= 400:
        return False
    ctype = _header(resp, "Content-Type") or ""
    looks_like_page = ctype.startswith("text/html") and not url.rstrip("/").endswith(
        (".html", ".htm", "/")
    )
    return not looks_like_page


def list_links(
    url: str,
    pattern: str | None = None,
    *,
    session: requests.Session | None = None,
    timeout: float = 30.0,
) -> list[str]:
    """Return the links of an HTML directory listing.

    Parameters
    ----------
    url : str
        URL of the listing page.
    pattern : str, optional
        Regular expression the link's file name must match (``re.search``).
    session : requests.Session, optional
        Session to use.  Default :func:`default_session`.
    timeout : float, optional
        Seconds to wait for the server.

    Returns
    -------
    list of str
        Absolute URLs, in page order, without duplicates.

    Raises
    ------
    DownloadError
        If the page cannot be fetched.
    """
    from bs4 import BeautifulSoup

    sess = session or default_session()
    try:
        resp = sess.get(url, timeout=timeout)
        resp.raise_for_status()
    except requests.RequestException as err:
        raise DownloadError(f"could not list {url}: {err}") from err
    soup = BeautifulSoup(resp.content, "html.parser")
    links: list[str] = []
    for a in soup.find_all("a", href=True):
        href = urljoin(url, str(a["href"]))
        name = pathlib.Path(urlparse(href).path).name
        if pattern is not None and not re.search(pattern, name):
            continue
        if href not in links:
            links.append(href)
    return links


def uncompress(path: PathLike, *, keep: bool = False) -> pathlib.Path:
    """Decompress a ``.gz``, ``.bz2`` or ``.Z`` file next to itself.

    Parameters
    ----------
    path : str or os.PathLike
        Compressed file.
    keep : bool, optional
        Keep the compressed file.  Default False.

    Returns
    -------
    pathlib.Path
        The decompressed file (*path* without its suffix).  A file with any
        other suffix is returned unchanged.

    Raises
    ------
    DownloadError
        If decompression fails (the partial output is removed).
    """
    path = pathlib.Path(path)
    suffix = path.suffix.lower()
    if suffix not in (".gz", ".bz2", ".z"):
        return path
    out = path.with_suffix("")
    tmp = cache.partial(out)
    try:
        if suffix == ".z":
            gunzip = shutil.which("gunzip")
            if gunzip is None:
                raise DownloadError("decompressing .Z files needs the gunzip program")
            with open(tmp, "wb") as fh:
                subprocess.run([gunzip, "-c", str(path)], stdout=fh, check=True)
        else:
            opener = gzip.open if suffix == ".gz" else bz2.open
            with opener(path, "rb") as src, open(tmp, "wb") as dst:
                shutil.copyfileobj(src, dst, CHUNK_SIZE)
    except (OSError, EOFError, subprocess.CalledProcessError) as err:
        tmp.unlink(missing_ok=True)
        raise DownloadError(f"could not decompress {path}: {err}") from err
    cache.finish(out)
    if not keep:
        path.unlink()
    return out


def extract_zip(
    path: PathLike, dest_dir: PathLike | None = None, *, keep: bool = False
) -> list[pathlib.Path]:
    """Extract a ZIP archive.

    Members with absolute paths or ``..`` components are refused.

    Parameters
    ----------
    path : str or os.PathLike
        The archive.
    dest_dir : str or os.PathLike, optional
        Directory to extract into.  Default: the archive's directory.
    keep : bool, optional
        Keep the archive.  Default False.

    Returns
    -------
    list of pathlib.Path
        The extracted files.

    Raises
    ------
    DownloadError
        If the archive is corrupt or holds an unsafe member path.
    """
    path = pathlib.Path(path)
    dest = pathlib.Path(dest_dir) if dest_dir is not None else path.parent
    dest.mkdir(parents=True, exist_ok=True)
    root = dest.resolve()
    try:
        with zipfile.ZipFile(path) as zf:
            for member in zf.namelist():
                target = (dest / member).resolve()
                if os.path.isabs(member) or not target.is_relative_to(root):
                    raise DownloadError(f"unsafe path {member!r} in {path}")
            zf.extractall(dest)
            names = [dest / m for m in zf.namelist() if not m.endswith("/")]
    except zipfile.BadZipFile as err:
        raise DownloadError(f"{path} is not a valid ZIP archive: {err}") from err
    if not keep:
        path.unlink()
    return names

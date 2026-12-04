"""EUMETSAT Data Store: search collections and download product entries.

Used for swath (Level-2) products that have no gridded seagrid source, for
example the Sentinel-3 OLCI full-resolution water products
(``EO:EUM:DAT:0556``).  Single files (entries) of a product can be
downloaded without the whole product archive.

Needs the ``eumdac`` package and an EUMETSAT API key (consumer key and
secret, from https://api.eumetsat.int/api-key/), found in this order:

1. the ``EUMETSAT_CONSUMER_KEY`` and ``EUMETSAT_CONSUMER_SECRET``
   environment variables;
2. the file written by ``eumdac set-credentials``
   (``~/.eumdac/credentials``, ``key,secret``).

Examples
--------
>>> from seagrid.download import eumetsat
>>> products = eumetsat.search(
...     "EO:EUM:DAT:0556", "2016-05-10", "2016-05-11",
...     geometry="POLYGON((-8.6 43.2, -8.2 43.2, -8.2 43.6, -8.6 43.6, -8.6 43.2))",
... )  # doctest: +SKIP
>>> eumetsat.fetch_entries(
...     products[0], ["chl_oc4me.nc", "geo_coordinates.nc"], "/tmp/olci"
... )  # doctest: +SKIP
"""

from __future__ import annotations

import functools
import logging
import os
import pathlib
import shutil
from collections.abc import Sequence
from typing import Any

import pandas as pd

from seagrid.download import cache
from seagrid.download.errors import AuthenticationError, DownloadError
from seagrid.typing import DatetimeLike

__all__ = ["credentials", "datastore", "fetch_entries", "search"]

log = logging.getLogger("seagrid.download.eumetsat")

#: Environment variables with the API key.
ENV_KEY = "EUMETSAT_CONSUMER_KEY"
ENV_SECRET = "EUMETSAT_CONSUMER_SECRET"


def _credentials_file() -> pathlib.Path:
    return pathlib.Path("~/.eumdac/credentials").expanduser()


def credentials() -> tuple[str, str]:
    """Return the EUMETSAT consumer key and secret.

    Returns
    -------
    (str, str)
        Consumer key and consumer secret.

    Raises
    ------
    AuthenticationError
        If neither the environment variables nor the eumdac credentials
        file are set up.
    """
    key, secret = os.environ.get(ENV_KEY), os.environ.get(ENV_SECRET)
    if key and secret:
        return key, secret
    file = _credentials_file()
    if file.is_file():
        parts = file.read_text().strip().split(",")
        if len(parts) == 2 and all(parts):
            return parts[0], parts[1]
    raise AuthenticationError(
        f"no EUMETSAT API key: set {ENV_KEY} and {ENV_SECRET}, "
        "or run `eumdac set-credentials KEY SECRET`"
    )


def _eumdac() -> Any:
    try:
        import eumdac
    except ImportError as err:  # a clean install
        from seagrid.download.optional import missing

        raise missing("eumdac") from err
    return eumdac


@functools.cache
def datastore() -> Any:
    """Return an authenticated :class:`eumdac.DataStore` (one per process).

    Returns
    -------
    eumdac.DataStore

    Raises
    ------
    AuthenticationError
        If no API key is found.
    ImportError
        If eumdac is not installed.
    """
    eumdac = _eumdac()
    return eumdac.DataStore(eumdac.AccessToken(credentials()))


def search(
    collection: str,
    start: DatetimeLike,
    end: DatetimeLike,
    *,
    geometry: str | None = None,
    **filters: Any,
) -> list[Any]:
    """Return the products of a collection in a time range.

    Parameters
    ----------
    collection : str
        Collection ID, e.g. ``"EO:EUM:DAT:0556"``.
    start, end : str, pandas.Timestamp, numpy.datetime64 or datetime
        Sensing time range.
    geometry : str, optional
        WKT polygon the products must intersect.
    **filters
        Passed to :meth:`eumdac.Collection.search` (e.g. ``timeliness``).

    Returns
    -------
    list of eumdac.Product
        ``str(product)`` is the product name.

    Raises
    ------
    DownloadError
        If the search fails.
    """
    kw = dict(filters)
    if geometry is not None:
        kw["geo"] = geometry
    try:
        coll = datastore().get_collection(collection)
        return list(
            coll.search(
                dtstart=pd.Timestamp(start).to_pydatetime(),
                dtend=pd.Timestamp(end).to_pydatetime(),
                **kw,
            )
        )
    except AuthenticationError:
        raise
    except Exception as err:
        raise DownloadError(f"EUMETSAT search of {collection} failed: {err}") from err


def fetch_entries(
    product: Any,
    entries: Sequence[str],
    dest_dir: str | os.PathLike[str],
    *,
    force: bool = False,
) -> list[pathlib.Path]:
    """Download single files (entries) of a product.

    Parameters
    ----------
    product : eumdac.Product
        A product from :func:`search`.
    entries : sequence of str
        File names inside the product, e.g. ``"chl_oc4me.nc"``.
    dest_dir : str or os.PathLike
        Directory for the files; they keep their names.
    force : bool, optional
        Download even if a file is already there.  Default False.

    Returns
    -------
    list of pathlib.Path
        The files, in the order of *entries*.

    Raises
    ------
    DownloadError
        If a download fails (the partial file is removed).
    """
    dest_dir = pathlib.Path(dest_dir).expanduser()
    dest_dir.mkdir(parents=True, exist_ok=True)
    out = []
    for entry in entries:
        dest = dest_dir / pathlib.PurePosixPath(entry).name
        out.append(dest)
        if cache.cached(dest, force=force, label="eumetsat"):
            continue
        tmp = cache.partial(dest)
        try:
            with (
                product.open(entry=f"{product}/{entry}") as src,
                open(tmp, "wb") as dst,
            ):
                shutil.copyfileobj(src, dst)
        except Exception as err:
            cache.discard(dest)
            raise DownloadError(f"EUMETSAT entry {entry} of {product}: {err}") from err
        cache.finish(dest)
        log.info("downloaded %s", dest)
    return out

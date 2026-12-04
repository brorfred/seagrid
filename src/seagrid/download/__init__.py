"""The download layer shared by every seagrid data source.

Modules
-------
http
    The one streamed HTTP(S) downloader (:func:`~seagrid.download.http.fetch`),
    remote existence checks, directory listings, decompression.
earthdata
    NASA Earthdata login, CMR search and authenticated downloads.
copernicus
    Copernicus Marine file downloads and subsets.
eumetsat
    EUMETSAT Data Store search and product-entry downloads.
opendap
    Remote OPeNDAP datasets and local caching to netCDF/Zarr.
obpg
    NASA OB.DAAC L3 file naming rules.
cache
    ``.partial`` writes and completeness checks of cached files.
optional
    The download packages a clean install may leave out.
credentials
    Which providers need an account, and whether its credentials are set up.

The service modules are imported on first use, so importing
:mod:`seagrid.download` does not load :mod:`earthaccess` or
:mod:`copernicusmarine`.

Exceptions
----------
DownloadError
    Any failed download.
AuthenticationError
    Missing or refused credentials (a :class:`DownloadError`).
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from seagrid.download.errors import AuthenticationError, DownloadError

if TYPE_CHECKING:
    from seagrid.download import (  # noqa: F401
        cache,
        copernicus,
        credentials,
        earthdata,
        eumetsat,
        http,
        obpg,
        opendap,
        optional,
        pydap,
    )

__all__ = ["AuthenticationError", "DownloadError"]

_SUBMODULES = frozenset(
    {
        "cache",
        "copernicus",
        "credentials",
        "earthdata",
        "eumetsat",
        "http",
        "obpg",
        "opendap",
        "optional",
        "pydap",
        "obpg_filedata",
        "http_server",
        "errors",
    }
)


def __getattr__(name: str) -> Any:
    if name in _SUBMODULES:
        return importlib.import_module(f"seagrid.download.{name}")
    raise AttributeError(f"module 'seagrid.download' has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted([*__all__, *_SUBMODULES])

"""Exceptions raised by the seagrid download layer."""

from __future__ import annotations

# The public names are seagrid.download.DownloadError / AuthenticationError;
# an empty __all__ keeps the API docs from listing them twice.
__all__: list[str] = []


class DownloadError(Exception):
    """A file could not be downloaded or a remote dataset could not be opened.

    Raised for connection failures, HTTP errors, empty search results,
    checksum mismatches and interrupted transfers.  The underlying exception,
    if any, is attached as ``__cause__``.
    """


class AuthenticationError(DownloadError):
    """The server refused the credentials, or asked for a login.

    Check ``~/.netrc`` (NASA Earthdata), ``copernicusmarine login`` or the
    ``username``/``password`` keys in ``.secrets.toml``.
    """


# Documented and imported as seagrid.download.DownloadError etc.
DownloadError.__module__ = "seagrid.download"
AuthenticationError.__module__ = "seagrid.download"

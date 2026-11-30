"""Legacy HTTP download helper, kept for the 2.x series.

Use :func:`seagrid.download.http.fetch` instead.
"""

from __future__ import annotations

from typing import Any

from seagrid.download import http

__all__ = ["retrieve"]


def retrieve(
    url: str,
    local_filename: str,
    payload: dict[str, Any] | None = None,
    get_kws: dict[str, Any] | None = None,
    download_timeout: int = 30,
    progress_bar: bool = True,
    progress_description: str | None = None,
) -> None:
    """Download *url* to *local_filename*, replacing any existing file.

    Parameters
    ----------
    url : str
        Full URL of the file.
    local_filename : str
        Destination path.
    payload : dict, optional
        Request body, passed as ``data`` to :meth:`requests.Session.get`.
    get_kws : dict, optional
        Extra keyword arguments for the request (e.g. ``{"verify": False}``).
    download_timeout : int, optional
        Seconds to wait for the server.
    progress_bar : bool, optional
        Show a progress bar.
    progress_description : str, optional
        Label of the progress bar.

    Raises
    ------
    seagrid.download.DownloadError
        If the download fails.
    """
    kw = dict(get_kws or {})
    verify = kw.pop("verify", True)
    kw.pop("stream", None)
    kw.pop("timeout", None)
    if payload is not None:
        kw["data"] = payload
    http.fetch(
        url,
        local_filename,
        force=True,
        timeout=download_timeout,
        progress=progress_bar,
        description=progress_description,
        verify=verify,
        **kw,
    )

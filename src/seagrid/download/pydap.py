"""Legacy OPeNDAP-to-netCDF helper, kept for the 2.x series.

Use :func:`seagrid.download.opendap.retrieve` instead.
"""

from __future__ import annotations

import pathlib

from seagrid.download import opendap
from seagrid.typing import PathLike

__all__ = ["retrieve"]


def retrieve(
    url: str, datadir: PathLike, filename: str, force: bool = False
) -> pathlib.Path:
    """Download a remote OPeNDAP dataset to a local netCDF file as float32.

    Parameters
    ----------
    url : str
        OPeNDAP URL.
    datadir : str or os.PathLike
        Local directory.
    filename : str
        Local file name.
    force : bool, optional
        Download even if the file is cached.

    Returns
    -------
    pathlib.Path
        The local file.

    Raises
    ------
    seagrid.download.DownloadError
        If the dataset cannot be opened or written.
    """
    dest = pathlib.Path(datadir) / filename
    if not force and dest.is_file():
        return dest
    ds = opendap.open_remote(url, chunks={}).astype("float32")
    result = opendap.cache_dataset(ds, dest, force=True)
    assert isinstance(result, pathlib.Path)
    return result

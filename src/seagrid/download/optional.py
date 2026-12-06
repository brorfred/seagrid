"""Download packages that a "clean" install of seagrid leaves out.

A normal install includes everything.  When one of these packages stops
installing or breaks, leave it out with uv's dependency exclusion (see
:doc:`/getting_started/installation`).  seagrid still imports, and only
the sources that need the package fail, with an :class:`ImportError` that
names it.

Examples
--------
>>> from seagrid.download import optional
>>> sorted(optional.PACKAGES)
['copernicusmarine', 'earthaccess', 'eumdac', 'h5py', 'pyhdf']
>>> isinstance(optional.status(), dict)
True
"""

from __future__ import annotations

import importlib.util

__all__ = ["PACKAGES", "missing", "status"]

#: Package name -> the sources that need it.
PACKAGES: dict[str, str] = {
    "copernicusmarine": (
        "the Copernicus Marine sources "
        "(cmems_globgc, duacs, globcolour, glorys_carb, glorys_phy, ostia, smoc)"
    ),
    "earthaccess": (
        "the NASA Earthdata sources (avhrr, modis_a, mur25, olci, seawifs, viirs)"
    ),
    "eumdac": "the EUMETSAT Data Store back end (seagrid.download.eumetsat)",
    "pyhdf": "seagrid.sources.pp.cafe.read_hdf4 (HDF4 files with pyhdf)",
    "h5py": (
        "fast region reads of Copernicus original files "
        "(seagrid.download.copernicus.read_box; without it netCDF4 is used, "
        "about ten times slower)"
    ),
}


def missing(package: str) -> ImportError:
    """Return the error raised when an optional download package is not installed.

    Parameters
    ----------
    package : str
        One of :data:`PACKAGES`.

    Returns
    -------
    ImportError
        With a message naming the package, the sources that need it and
        how to install it.

    Examples
    --------
    >>> print(missing("pyhdf"))  # doctest: +ELLIPSIS
    pyhdf is not installed; it is needed by seagrid.sources.pp.cafe.read_hdf4 ...
    """
    return ImportError(
        f"{package} is not installed; it is needed by {PACKAGES[package]}. "
        f"Install it with `uv add {package}` (or `uv pip install {package}`), "
        "or remove it from exclude-dependencies if seagrid was installed clean."
    )


def status() -> dict[str, bool]:
    """Return which optional download packages are installed.

    Returns
    -------
    dict of str to bool
        Package name -> True if it can be imported.
    """
    return {pkg: importlib.util.find_spec(pkg) is not None for pkg in PACKAGES}

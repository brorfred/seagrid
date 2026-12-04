"""GLORYS12 daily reanalysis (Mercator Ocean THREDDS), as a module.

Every member of :class:`seagrid.sources.model.glorys.Glorys` is available
as a module attribute::

    from seagrid import glorys

    glorys.check_auth()                                  # login in ~/.netrc
    ds = glorys.open_dataset("2010-06-01")               # uvel, vvel, wvel
    ds = glorys.open_dataset("2010-06-01", tracers=True) # + temp, salt
    grid = glorys.grid_definition()                      # dxv, dyu, dzt, kmt
    glorys.download_range("2010-01-01", "2010-12-31")
    glorys.downloaded("2010-01-01", "2010-12-31")

plus the 2.x functions :func:`retrieve` and :func:`basedir`.  See
:mod:`seagrid.sources.module`.
"""

from __future__ import annotations

import pathlib

from seagrid.sources.model.glorys import AuthError, calc_e3t  # noqa: F401
from seagrid.sources.module import bind
from seagrid.typing import DatetimeLike

__all__ = ["basedir", "retrieve", "source"]

__getattr__, __dir__, source = bind(
    "glorys", extra=("AuthError", "basedir", "calc_e3t", "retrieve")
)


def basedir() -> pathlib.Path:
    """Return the data directory of the product (the 2.x name of ``datadir()``)."""
    return source.default().datadir()


def retrieve(
    dtm: DatetimeLike = "2020-01-01", data_var: str = "uvel", force: bool = False
) -> pathlib.Path:
    """Download one day of one variable (the 2.x name of ``download``).

    Parameters
    ----------
    dtm : str, pandas.Timestamp, numpy.datetime64 or datetime, optional
        Day.
    data_var : str, optional
        Variable.  Default ``"uvel"``.
    force : bool, optional
        Download again even if cached.

    Returns
    -------
    pathlib.Path
        The cached Zarr store.
    """
    return source.default().download(dtm, data_var, force=force)

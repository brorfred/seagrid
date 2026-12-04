"""OSTIA sea-surface temperature, as a module.

Every member of :class:`seagrid.sources.sst.ostia.OSTIA` is available as a
module attribute::

    from seagrid import ostia

    ds = ostia.open_dataset("2010-06-01")                    # sst in °C
    monthly = ostia.open_dataset("2010-06-01", timetype="monthly")
    nrt = ostia.source(variant="nrt")                        # near real time

See :mod:`seagrid.sources.module`.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import xarray as xr

from seagrid.sources.module import bind
from seagrid.typing import DatetimeLike

__all__ = ["open_dataset", "source"]

__getattr__, __dir__, source = bind("ostia", extra=("open_dataset",))

#: First day of the near-real-time variant used by ``open_dataset(nrt=True)``.
_NRT_START = pd.Timestamp("2007-01-01")


def open_dataset(
    dtm: DatetimeLike | None = None,
    data_var: str | None = None,
    *,
    nrt: bool = False,
    **kwargs: Any,
) -> xr.Dataset:
    """Open one time step, downloading it first if it is not cached.

    As :meth:`seagrid.sources.DataSource.open_dataset`, plus *nrt*.

    Parameters
    ----------
    dtm : str, pandas.Timestamp, numpy.datetime64 or datetime, optional
        Any time in the time step.  Default: the first available date.
    data_var : str, optional
        Return only this variable.  Default: all variables.
    nrt : bool, optional
        Use the near-real-time variant for dates from 2007 on.  Default False.
    **kwargs
        ``timetype``, ``resolution``, ``force``, ``lat_bounds``,
        ``lon_bounds`` and keywords for :func:`xarray.open_dataset`.

    Returns
    -------
    xarray.Dataset
    """
    use_nrt = nrt and (dtm is None or pd.Timestamp(dtm) >= _NRT_START)
    src = source.default()
    if use_nrt:
        box = src.bbox
        src = source("nrt")
        src.bbox = box
    return src.open_dataset(dtm, data_var, **kwargs)

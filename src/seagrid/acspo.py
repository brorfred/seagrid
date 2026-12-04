"""ACSPO VIIRS/AVHRR super-collated SST, as a module.

Every member of :class:`seagrid.sources.sst.acspo.ACSPO` is available as a
module attribute::

    from seagrid import acspo

    ds = acspo.open_dataset("2020-01-01")             # sst in °C
    nrt = acspo.source(variant="nrt")

See :mod:`seagrid.sources.module`.
"""

from __future__ import annotations

import pandas as pd

from seagrid.sources.families import date_fields
from seagrid.sources.module import bind
from seagrid.typing import DatetimeLike

__all__ = ["remotedir", "source"]

__getattr__, __dir__, source = bind("acspo", extra=("remotedir",))


def remotedir(dtm: DatetimeLike) -> str:
    """Return the server directory of one day.

    Parameters
    ----------
    dtm : str, pandas.Timestamp, numpy.datetime64 or datetime

    Returns
    -------
    str
    """
    template = str(source.default().settings["remotedir"])
    return template.format(**date_fields(pd.Timestamp(dtm)))

"""Type aliases used in seagrid's public signatures.

Attributes
----------
DatetimeLike
    Anything :class:`pandas.Timestamp` accepts as a single time: a string
    such as ``"2010-06-01"``, :class:`pandas.Timestamp`,
    :class:`numpy.datetime64`, :class:`datetime.datetime` or
    :class:`datetime.date`.
PathLike
    A filesystem path, as a string or :class:`os.PathLike`.
"""

from __future__ import annotations

import datetime
import os
from typing import TypeAlias

import numpy as np
import pandas as pd

__all__ = ["DatetimeLike", "PathLike"]

DatetimeLike: TypeAlias = (
    str | pd.Timestamp | np.datetime64 | datetime.datetime | datetime.date
)
PathLike: TypeAlias = str | os.PathLike[str]

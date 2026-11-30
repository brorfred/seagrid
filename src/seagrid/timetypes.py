"""Canonical time types (temporal resolutions) and the periods they cover.

Data sources have used many spellings for the same temporal resolution
(``"day"``, ``"DAY"``, ``"daily"``, ``"mo"``, ``"MO"``, ``"8D"``, ...).  Every
public seagrid function accepts any of the aliases in :data:`ALIASES` and
turns them into one of the canonical names in :data:`TIMETYPES` with
:func:`normalize`.  Code inside seagrid only ever compares canonical names.

=================  ===========================================================
Canonical name     Period of one time step
=================  ===========================================================
``"hourly"``       one hour, starting on the hour
``"daily"``        one calendar day
``"8day"``         an OBPG 8-day composite: day-of-year 1–8, 9–16, ..., with
                   the last period of each year ending on 31 December
``"monthly"``      one calendar month
``"climatology"``  one calendar month of a multi-year climatology; only the
                   month of a date matters
``"static"``       no time dimension (bathymetry, regions)
=================  ===========================================================

Examples
--------
>>> from seagrid import timetypes
>>> timetypes.normalize("MO")
'monthly'
>>> timetypes.period("2010-02-11", "8day")
(Timestamp('2010-02-10 00:00:00'), Timestamp('2010-02-17 00:00:00'))
"""

from __future__ import annotations

from typing import Final

import numpy as np
import pandas as pd

from seagrid.typing import DatetimeLike

__all__ = [
    "ALIASES",
    "TIMETYPES",
    "date_range",
    "freq",
    "normalize",
    "period",
    "period_start",
]

#: The canonical time types, from finest to coarsest.
TIMETYPES: Final[tuple[str, ...]] = (
    "hourly",
    "daily",
    "8day",
    "monthly",
    "climatology",
    "static",
)

#: Accepted spellings (compared case-insensitively) for each canonical name.
ALIASES: Final[dict[str, str]] = {
    **dict.fromkeys(["hourly", "hour", "h", "1h", "pt1h", "hr"], "hourly"),
    **dict.fromkeys(["daily", "day", "d", "1d", "p1d"], "daily"),
    **dict.fromkeys(["8day", "8days", "8d", "8-day", "eightday", "p8d"], "8day"),
    **dict.fromkeys(
        ["monthly", "month", "mon", "mo", "m", "1m", "ms", "p1m"], "monthly"
    ),
    **dict.fromkeys(
        ["climatology", "clim", "mc", "monthly_climatology"], "climatology"
    ),
    **dict.fromkeys(["static", "none", "fixed", "constant"], "static"),
}

# pandas frequency of consecutive time steps (8day has no fixed frequency).
_FREQ: Final[dict[str, str]] = {
    "hourly": "h",
    "daily": "D",
    "monthly": "MS",
    "climatology": "MS",
}


def normalize(timetype: str) -> str:
    """Return the canonical name of a time type.

    Parameters
    ----------
    timetype : str
        A canonical name or any alias in :data:`ALIASES`, in any case.

    Returns
    -------
    str
        One of :data:`TIMETYPES`.

    Raises
    ------
    ValueError
        If *timetype* is not a known name or alias.

    Examples
    --------
    >>> normalize("DAY"), normalize("8D"), normalize("mo")
    ('daily', '8day', 'monthly')
    """
    try:
        return ALIASES[str(timetype).strip().lower()]
    except KeyError:
        raise ValueError(
            f"Unknown timetype {timetype!r}; use one of {', '.join(TIMETYPES)}"
        ) from None


def freq(timetype: str) -> str:
    """Return the pandas frequency string of a time type.

    Parameters
    ----------
    timetype : str
        Time type name or alias.

    Returns
    -------
    str
        A :ref:`pandas offset alias <pandas:timeseries.offset_aliases>`:
        ``"h"``, ``"D"`` or ``"MS"``.

    Raises
    ------
    ValueError
        For ``"8day"``, whose periods are not evenly spaced (use
        :func:`date_range`), and for ``"static"``.
    """
    name = normalize(timetype)
    if name not in _FREQ:
        raise ValueError(f"timetype {name!r} has no fixed pandas frequency")
    return _FREQ[name]


def _8day_starts(year: int) -> pd.DatetimeIndex:
    """Return the start dates of the OBPG 8-day periods of *year*."""
    return (
        pd.Timestamp(year=year, month=1, day=1)
        + pd.to_timedelta(np.arange(0, 366, 8), unit="D")[:46]
    )


def period_start(dtm: DatetimeLike, timetype: str) -> pd.Timestamp:
    """Return the start of the period of *timetype* that contains *dtm*.

    Parameters
    ----------
    dtm : str, pandas.Timestamp, numpy.datetime64 or datetime
        Any time inside the period.
    timetype : str
        Time type name or alias.  Not ``"static"``.

    Returns
    -------
    pandas.Timestamp
        The first instant of the period.

    See Also
    --------
    period : start and last day (or hour) of the period.
    """
    return period(dtm, timetype)[0]


def period(dtm: DatetimeLike, timetype: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Return the first and last time step of the period containing *dtm*.

    Parameters
    ----------
    dtm : str, pandas.Timestamp, numpy.datetime64 or datetime
        Any time inside the period.
    timetype : str
        Time type name or alias.  Not ``"static"``.

    Returns
    -------
    start, end : pandas.Timestamp
        For ``"hourly"`` both are the hour containing *dtm*.  For the other
        time types *start* is the first day and *end* the last day of the
        period (both at midnight), so a daily period has ``start == end``.

    Raises
    ------
    ValueError
        If *timetype* is ``"static"`` or unknown.

    Examples
    --------
    >>> period("2010-02-11 13:20", "monthly")
    (Timestamp('2010-02-01 00:00:00'), Timestamp('2010-02-28 00:00:00'))
    >>> period("2010-12-30", "8day")
    (Timestamp('2010-12-27 00:00:00'), Timestamp('2010-12-31 00:00:00'))
    """
    name = normalize(timetype)
    ts = pd.Timestamp(dtm)
    if name == "hourly":
        hour = ts.floor("h")
        return hour, hour
    day = ts.normalize()
    if name == "daily":
        return day, day
    if name in ("monthly", "climatology"):
        start = day.replace(day=1)
        return start, start + pd.offsets.MonthEnd(0)
    if name == "8day":
        starts = _8day_starts(day.year)
        start = starts[starts <= day][-1]
        end = min(
            start + pd.Timedelta(days=7), pd.Timestamp(year=day.year, month=12, day=31)
        )
        return start, end
    raise ValueError(f"timetype {name!r} has no time periods")


def date_range(
    start: DatetimeLike, end: DatetimeLike, timetype: str
) -> pd.DatetimeIndex:
    """Return the start of every period of *timetype* that overlaps a range.

    Parameters
    ----------
    start, end : str, pandas.Timestamp, numpy.datetime64 or datetime
        First and last time of the range (inclusive).
    timetype : str
        Time type name or alias.  Not ``"static"``.

    Returns
    -------
    pandas.DatetimeIndex
        Period start times, ascending.  The first element is the start of
        the period containing *start*, so it may be before *start*.

    Examples
    --------
    >>> [str(d.date()) for d in date_range("2010-01-20", "2010-03-05", "monthly")]
    ['2010-01-01', '2010-02-01', '2010-03-01']
    """
    name = normalize(timetype)
    first = period_start(start, name)
    last = pd.Timestamp(end)
    if name == "8day":
        starts = pd.DatetimeIndex(
            np.concatenate(
                [_8day_starts(y).values for y in range(first.year, last.year + 1)]
            )
        )
        return starts[(starts >= first) & (starts <= last)]
    return pd.date_range(first, last, freq=freq(name))

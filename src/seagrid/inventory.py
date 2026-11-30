"""Which dates of a data source are downloaded, as a collapsed summary.

seagrid caches one file (or Zarr store) per time step and variable.
:func:`scan` checks which days have every needed variable on disk, and
:func:`summary` prints the result compactly: a year that is fully
downloaded or fully missing is one line, a partly downloaded year is
listed by month, and a partly downloaded month by day.  Runs of years or
months with the same status are merged (``2008-2012  missing``).  Data
sources wrap this as ``downloaded()``.

Checking every file is slow on a large cache, so each source also keeps a
SQLite inventory of its downloads in its data directory (e.g.
``glorys_inventory.sqlite``).  :func:`record` adds a file when a download
finishes, :func:`scan` trusts the files it lists and checks only the rest on
disk (adding the ones it finds), and ``scan(..., force=True)`` checks every
file again and drops the rows of files that are gone.  :func:`records`
returns the inventory as a DataFrame.

Ported from ``tracmass.seagrid.inventory`` (tracmass_jax), which will import
it from here.
"""

from __future__ import annotations

import contextlib
import os
import pathlib
import sqlite3
import warnings
from collections.abc import Callable, Iterable
from typing import Any

import pandas as pd

_MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()

_SCHEMA = """
CREATE TABLE IF NOT EXISTS files (
    path TEXT NOT NULL,
    data_var TEXT NOT NULL,
    date TEXT NOT NULL,
    recorded TEXT NOT NULL,
    PRIMARY KEY (path, data_var)
)
"""


@contextlib.contextmanager
def _connect(db: pathlib.Path):
    """Open *db* (created if missing) as one transaction, committed on exit."""
    con = sqlite3.connect(db, timeout=30)
    try:
        with con:
            con.execute(_SCHEMA)
            yield con
    finally:
        con.close()


def _key(db: pathlib.Path, path: pathlib.Path) -> str:
    """*path* relative to the directory of *db* (absolute if outside it)."""
    path = pathlib.Path(path)
    try:
        return str(path.relative_to(pathlib.Path(db).parent))
    except ValueError:
        return str(path)


def _now() -> str:
    return pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")


def record(db: pathlib.Path, dtm, data_var: str, path: pathlib.Path) -> None:
    """Add a completed download to the inventory *db*.

    Parameters
    ----------
    db : pathlib.Path
        The SQLite inventory, created if missing.
    dtm : str or datetime-like
        Day of the file.
    data_var : str
        Variable key, e.g. ``"uvel"``.
    path : pathlib.Path
        The downloaded file or Zarr store.

    Warns
    -----
    UserWarning
        If *db* cannot be written.  The download itself is not affected.
    """
    row = (_key(db, path), data_var, str(pd.Timestamp(dtm).date()), _now())
    try:
        with _connect(db) as con:
            con.execute("INSERT OR REPLACE INTO files VALUES (?, ?, ?, ?)", row)
    except sqlite3.Error as exc:
        warnings.warn(f"could not record {path} in {db}: {exc}", stacklevel=2)


def records(db: pathlib.Path) -> pd.DataFrame:
    """Return the inventory *db* as a DataFrame.

    Returns
    -------
    pd.DataFrame
        Columns ``path`` (relative to the directory of *db*), ``data_var``,
        ``date`` and ``recorded`` (UTC), sorted by date and variable.  Empty
        if *db* does not exist.
    """
    cols = ["path", "data_var", "date", "recorded"]
    if not pathlib.Path(db).exists():
        return pd.DataFrame(columns=cols)
    with _connect(db) as con:
        df = pd.read_sql_query(
            "SELECT path, data_var, date, recorded FROM files ORDER BY date, data_var",
            con,
        )
    df["date"] = pd.to_datetime(df["date"])
    df["recorded"] = pd.to_datetime(df["recorded"])
    return df


def _known(db: pathlib.Path) -> set[tuple[str, str]]:
    """``(path, data_var)`` of every file listed in *db*."""
    if not pathlib.Path(db).exists():
        return set()
    try:
        with _connect(db) as con:
            return set(con.execute("SELECT path, data_var FROM files"))
    except sqlite3.Error as exc:
        warnings.warn(f"could not read {db}, checking every file: {exc}", stacklevel=3)
        return set()


def _update(db: pathlib.Path, found: list, lost: list) -> None:
    """Add the rows in *found* (kept if already listed), drop those in *lost*."""
    if not found and not lost:
        return
    try:
        with _connect(db) as con:
            con.executemany("INSERT OR IGNORE INTO files VALUES (?, ?, ?, ?)", found)
            con.executemany("DELETE FROM files WHERE path = ? AND data_var = ?", lost)
    except sqlite3.Error as exc:
        warnings.warn(f"could not update {db}: {exc}", stacklevel=3)


def date_range(dtm1, dtm2, year_dirs: Iterable[pathlib.Path]) -> pd.DatetimeIndex:
    """Daily dates from *dtm1* to *dtm2*, defaulting to the years on disk.

    Without *dtm1* the range starts on 1 January of the first year directory
    (a non-empty directory named by a 4-digit year) in *year_dirs*; without
    *dtm2* it ends on 31 December of the last one, but not after today.
    """

    def has_files(p: pathlib.Path) -> bool:
        try:
            with os.scandir(p) as entries:
                return any(True for _ in entries)
        except (FileNotFoundError, NotADirectoryError):
            return False

    years = sorted(
        int(p.name)
        for p in year_dirs
        if p.name.isdigit() and len(p.name) == 4 and has_files(p)
    )
    today = pd.Timestamp.today().normalize()
    if dtm1 is None:
        if not years:
            return pd.DatetimeIndex([])
        dtm1 = pd.Timestamp(years[0], 1, 1)
    if dtm2 is None:
        last = pd.Timestamp(years[-1], 12, 31) if years else pd.Timestamp(dtm1)
        dtm2 = min(last, max(today, pd.Timestamp(dtm1)))
    return pd.date_range(pd.Timestamp(dtm1).normalize(), pd.Timestamp(dtm2).normalize())


def scan(
    dates: pd.DatetimeIndex,
    data_vars: Iterable[str],
    path: Callable[[pd.Timestamp, str], pathlib.Path],
    complete: Callable[[pathlib.Path, str], bool],
    db: pathlib.Path | None = None,
    force: bool = False,
) -> pd.DataFrame:
    """Check every (day, variable) file.

    Each year directory is listed once, so only files that exist are
    opened by *complete*.  With an inventory *db*, files it lists count as
    downloaded without looking at the disk, and files found on disk are
    added to it.

    Parameters
    ----------
    dates : pd.DatetimeIndex
        Days to check.
    data_vars : iterable of str
        Variable keys, e.g. ``("uvel", "vvel", "wvel")``.
    path : callable
        ``path(dtm, data_var) -> Path`` of the cached file.
    complete : callable
        ``complete(path, data_var) -> bool`` for a file that exists (e.g.
        a Zarr store that holds data chunks).
    db : pathlib.Path or None, optional
        SQLite inventory (see :func:`record`).  Default None: check every
        file and keep no inventory.
    force : bool, optional
        Check every file on disk even if *db* lists it, and drop the rows
        of the checked files that are missing or incomplete.  Default False.

    Returns
    -------
    pd.DataFrame
        Bool, one row per day, one column per variable.

    Notes
    -----
    Without *force*, a file deleted by hand stays listed in *db* and still
    counts as downloaded.
    """
    data_vars = list(data_vars)
    known = _known(db) if db is not None and not force else set()
    found: list[tuple] = []
    lost: list[tuple] = []
    listings: dict[pathlib.Path, set[str]] = {}

    def exists(p: pathlib.Path) -> bool:
        names = listings.get(p.parent)
        if names is None:
            try:
                names = set(os.listdir(p.parent))
            except FileNotFoundError:
                names = set()
            listings[p.parent] = names
        return p.name in names

    out = {}
    for var in data_vars:
        flags = []
        for dtm in dates:
            p = path(dtm, var)
            if db is None:
                flags.append(exists(p) and complete(p, var))
                continue
            key = _key(db, p)
            if (key, var) in known:
                flags.append(True)
            elif exists(p) and complete(p, var):
                found.append((key, var, str(dtm.date()), _now()))
                flags.append(True)
            else:
                lost.append((key, var))
                flags.append(False)
        out[var] = flags
    if db is not None:
        _update(db, found, lost if force else [])
    return pd.DataFrame(out, index=dates)


def _runs(values: list) -> list[tuple[int, int, Any]]:
    """``(first, last, value)`` index runs of equal consecutive values."""
    runs: list = []
    for i, v in enumerate(values):
        if runs and runs[-1][2] == v:
            runs[-1][1] = i
        else:
            runs.append([i, i, v])
    return [tuple(r) for r in runs]


def _day_ranges(days: list[int]) -> str:
    """``[1, 2, 3, 7, 9, 10]`` -> ``"1-3, 7, 9-10"``."""
    parts = []
    for first, last, _ in _runs([d - i for i, d in enumerate(days)]):
        a, b = days[first], days[last]
        parts.append(str(a) if a == b else f"{a}-{b}")
    return ", ".join(parts)


def _status(flags: pd.Series) -> str:
    return "downloaded" if flags.all() else "missing" if not flags.any() else "partial"


def summary(available: pd.Series, title: str = "") -> str:
    """Collapsed text summary of a daily bool series.

    Parameters
    ----------
    available : pd.Series
        Bool, indexed by consecutive days.
    title : str, optional
        First part of the header line.

    Returns
    -------
    str
        One line per run of fully downloaded / missing years, then per
        month inside partly downloaded years, then the downloaded and
        missing days of partly downloaded months.

    Examples
    --------
    >>> print(summary(avail, "GLORYS12V1"))  # doctest: +SKIP
    GLORYS12V1, 2006-01-01 to 2008-12-31: 457 of 1096 days downloaded
    2006         downloaded
    2007         partial (92 of 365 days)
      Jan-May    missing
      Jun-Aug    downloaded
      Sep        partial (5 of 30 days)
        downloaded  1-5
        missing     6-30
      Oct-Dec    missing
    2008         missing
    """
    if available.empty:
        return f"{title}: no dates to check" if title else "no dates to check"
    available = available.astype(bool)
    idx = available.index
    head = (
        f"{title + ', ' if title else ''}{idx[0].date()} to {idx[-1].date()}: "
        f"{int(available.sum()):,} of {len(available):,} days downloaded"
    )
    lines = [head]
    by_year = available.groupby(pd.DatetimeIndex(idx).year)
    years = sorted(set(pd.DatetimeIndex(idx).year.tolist()))
    status = [_status(by_year.get_group(y)) for y in years]
    # A partial year never merges with its neighbours.
    keys = [
        (s, y) if s == "partial" else (s,) for s, y in zip(status, years, strict=True)
    ]
    for first, last, key in _runs(keys):
        label = str(years[first]) if first == last else f"{years[first]}-{years[last]}"
        if key[0] != "partial":
            lines.append(f"{label:<12} {key[0]}")
            continue
        flags = by_year.get_group(years[first])
        lines.append(f"{label:<12} partial ({int(flags.sum())} of {len(flags)} days)")
        by_month = flags.groupby(pd.DatetimeIndex(flags.index).month)
        months = sorted(set(pd.DatetimeIndex(flags.index).month.tolist()))
        mstat = [_status(by_month.get_group(m)) for m in months]
        mkeys = [
            (s, m) if s == "partial" else (s,)
            for s, m in zip(mstat, months, strict=True)
        ]
        for mf, ml, mkey in _runs(mkeys):
            a, b = _MONTHS[months[mf] - 1], _MONTHS[months[ml] - 1]
            mlabel = a if mf == ml else f"{a}-{b}"
            if mkey[0] != "partial":
                lines.append(f"  {mlabel:<10} {mkey[0]}")
                continue
            mflags = by_month.get_group(months[mf])
            lines.append(
                f"  {mlabel:<10} partial ({int(mflags.sum())} of {len(mflags)} days)"
            )
            days = pd.DatetimeIndex(mflags.index).day
            got = mflags.to_numpy(dtype=bool)
            lines.append(f"    downloaded  {_day_ranges([int(d) for d in days[got]])}")
            lines.append(f"    missing     {_day_ranges([int(d) for d in days[~got]])}")
    return "\n".join(lines)


def report(table: pd.DataFrame, title: str, show: bool = True) -> pd.Series:
    """Combine per-variable flags into days, print the summary, return days.

    A day counts as downloaded when every variable is.  Days that have only
    some of the variables are counted as missing and mentioned in a note.
    """
    days = table.all(axis=1) if len(table.columns) else pd.Series(False, table.index)
    if show:
        text = summary(days, f"{title} ({', '.join(table.columns)})")
        some = int((table.any(axis=1) & ~days).sum())
        if some:
            text += (
                f"\n({some} day{'s' if some != 1 else ''} with only some of the "
                f"variables counted as missing)"
            )
        print(text)
    return days

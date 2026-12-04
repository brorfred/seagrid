"""MODIS-Aqua ocean colour, as a module.

Every member of :class:`seagrid.sources.ocean_colour.modis.MODIS` is
available as a module attribute::

    from seagrid import modis

    ds = modis.open_dataset("2023-06-01", "par", timetype="monthly")
    grid = modis.grid("9km")

See :mod:`seagrid.sources.module`.
"""

from __future__ import annotations

import pathlib

from seagrid.sources.module import bind
from seagrid.typing import DatetimeLike

__all__ = ["earthdata_download", "pydap", "source"]

__getattr__, __dir__, source = bind("modis_a", extra=("earthdata_download", "pydap"))


def pydap(
    dtm: DatetimeLike,
    data_var: str | None = None,
    timetype: str | None = None,
    resolution: str | None = None,
    force: bool = False,
) -> pathlib.Path:
    """Download one file; the 2.x name of ``download``."""
    return source.default().download(
        dtm, data_var, timetype=timetype, resolution=resolution, force=force
    )


def earthdata_download(
    dtm: DatetimeLike,
    data_var: str | None = None,
    timetype: str | None = None,
    resolution: str | None = None,
    force: bool = False,
) -> pathlib.Path:
    """Download one file; the 2.x name of ``download``."""
    return pydap(dtm, data_var, timetype, resolution, force)

"""NOAA daily OI SST (AVHRR), as a module.

Every member of :class:`seagrid.sources.sst.ghrsst.AVHRR` is available as a
module attribute::

    from seagrid import avhrr

    ds = avhrr.open_dataset("2020-06-01")              # sst in °C
    old = avhrr.source(variant="v2.0")              # 1981-2020

See :mod:`seagrid.sources.module`.
"""

from __future__ import annotations

from seagrid.sources.module import bind

__all__ = ["source"]

__getattr__, __dir__, source = bind("avhrr")

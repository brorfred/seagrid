"""ECCO2 cube92 daily ocean state estimate (APDRC), as a module.

Every member of :class:`seagrid.sources.model.ecco2.ECCO2` is available as a
module attribute::

    from seagrid import ecco2

    ds = ecco2.open_dataset("2010-06-01")               # uvel, vvel
    w = ecco2.open_dataarray("2010-06-01", "wvel")
    grid = ecco2.grid_definition()

See :mod:`seagrid.sources.module`.
"""

from __future__ import annotations

from seagrid.sources.module import bind

__all__ = ["source"]

__getattr__, __dir__, source = bind("ecco2")

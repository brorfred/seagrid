"""VIIRS ocean colour, as a module.

Every member of :class:`seagrid.sources.ocean_colour.viirs.VIIRS` is
available as a module attribute::

    from seagrid import viirs

    ds = viirs.open_dataset("2023-06-01", "par", timetype="monthly")
    noaa20 = viirs.source(variant="noaa20")

See :mod:`seagrid.sources.module`.
"""

from __future__ import annotations

from seagrid.sources.module import bind

__all__ = ["source"]

__getattr__, __dir__, source = bind("viirs")

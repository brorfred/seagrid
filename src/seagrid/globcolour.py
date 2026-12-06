"""Copernicus-GlobColour ocean colour, as a module.

Every member of :class:`seagrid.sources.ocean_colour.globcolour.GlobColour`
is available as a module attribute::

    from seagrid import globcolour

    pp = globcolour.open_dataarray("2010-06-01", "pp")          # monthly
    rrs = globcolour.open_dataset("2010-06-01", "Rrs_443", timetype="daily")
    gapfree = globcolour.source(variant="gapfree")

See :mod:`seagrid.sources.module`.
"""

from __future__ import annotations

from seagrid.sources.module import bind

__all__ = ["source"]

__getattr__, __dir__, source = bind("globcolour")

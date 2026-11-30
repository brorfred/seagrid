"""Copernicus global ocean biogeochemistry reanalysis, as a module.

Every member of :class:`seagrid.sources.model.cmems_globgc.CMEMSGlobGC` is
available as a module attribute::

    from seagrid import cmems_globgc

    ds = cmems_globgc.open_dataset("2010-06-01", "no3", timetype="monthly")

See :mod:`seagrid.sources.module`.
"""

from __future__ import annotations

from seagrid.sources.module import bind

__all__ = ["source"]

__getattr__, __dir__, source = bind("cmems_globgc")

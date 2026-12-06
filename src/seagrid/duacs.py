"""DUACS sea level and geostrophic currents, as a module.

Every member of :class:`seagrid.sources.sealevel.duacs.DUACS` is available as
a module attribute::

    from seagrid import duacs

    ds = duacs.open_dataset("2010-06-01")             # adt, sla, ugos, vgos, ...
    nrt = duacs.source(variant="nrt")                 # near real time

See :mod:`seagrid.sources.module`.
"""

from __future__ import annotations

from seagrid.sources.module import bind

__all__ = ["source"]

__getattr__, __dir__, source = bind("duacs")

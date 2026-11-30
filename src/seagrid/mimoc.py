"""MIMOC mixed-layer climatology, as a module.

Every member of :class:`seagrid.sources.model.mimoc.MIMOC`
is available as a module attribute::

    from seagrid import mimoc

    march = mimoc.open_dataset("2000-03-01")    # month of dtm only

See :mod:`seagrid.sources.module`.
"""

from __future__ import annotations

from seagrid.sources.module import bind

__all__ = ["source"]

__getattr__, __dir__, source = bind("mimoc")

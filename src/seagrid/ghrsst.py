"""JPL MUR25 SST (GHRSST L4), as a module.

Every member of :class:`seagrid.sources.sst.ghrsst.MUR25` is available as a
module attribute::

    from seagrid import ghrsst

    ds = ghrsst.open_dataset("2020-06-01")              # sst in °C

See :mod:`seagrid.sources.module`.
"""

from __future__ import annotations

from seagrid.sources.module import bind

__all__ = ["source"]

__getattr__, __dir__, source = bind("mur25")

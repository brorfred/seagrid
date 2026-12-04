"""GLORYS12 physical reanalysis on the regular 1/12° grid, as a module.

Every member of :class:`seagrid.sources.model.glorys_phy.GlorysPhy`
is available as a module attribute::

    from seagrid.gcm import glorys_phy

    ds = glorys_phy.open_dataset("2010-07-01")

See :mod:`seagrid.sources.module`.
"""

from __future__ import annotations

from seagrid.sources.module import bind

__all__ = ["source"]

__getattr__, __dir__, source = bind("glorys_phy")

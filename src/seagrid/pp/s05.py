"""iFADO / S05 daily primary production (local files), as a module.

Every member of :class:`seagrid.sources.local.IFADO`
is available as a module attribute::

    from seagrid.pp import s05

    pp = s05.open_dataarray("2009-02-26", "PP")

See :mod:`seagrid.sources.module`.
"""

from __future__ import annotations

from seagrid.sources.module import bind

__all__ = ["source"]

__getattr__, __dir__, source = bind("ifado")

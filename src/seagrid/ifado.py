"""iFADO daily primary production (local files), as a module.

Every member of :class:`seagrid.sources.local.IFADO`
is available as a module attribute::

    from seagrid import ifado

    ds = ifado.open_dataset("2010-01-01")

See :mod:`seagrid.sources.module`.
"""

from __future__ import annotations

from seagrid.sources.module import bind

__all__ = ["source"]

__getattr__, __dir__, source = bind("ifado")

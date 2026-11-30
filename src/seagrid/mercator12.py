"""Mercator PSY4 1/12° model fields (local files), as a module.

Every member of :class:`seagrid.sources.local.Mercator12`
is available as a module attribute::

    from seagrid import mercator12

    temp = mercator12.open_dataset("2015-09-01", "temp")

See :mod:`seagrid.sources.module`.
"""

from __future__ import annotations

from seagrid.sources.module import bind

__all__ = ["source"]

__getattr__, __dir__, source = bind("mercator12")

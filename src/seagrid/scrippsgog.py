"""Scripps Gulf of Guinea MITgcm daily output, as a module.

Every member of :class:`seagrid.sources.model.scrippsgog.ScrippsGoG` is available as a
module attribute::

    from seagrid import scrippsgog

    ds = scrippsgog.open_dataset("2024-06-01")          # the velocity file
    days = scrippsgog.available_dates()                 # from the server
    grid = scrippsgog.grid_definition()

See :mod:`seagrid.sources.module`.
"""

from __future__ import annotations

from seagrid.sources.module import bind

__all__ = ["source"]

__getattr__, __dir__, source = bind("scrippsgog")

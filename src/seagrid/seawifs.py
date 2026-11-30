"""SeaWiFS ocean colour, as a module.

Every member of :class:`seagrid.sources.ocean_colour.seawifs.SeaWiFS` is
available as a module attribute::

    from seagrid import seawifs

    ds = seawifs.open_dataset("2001-06-01", "par", timetype="monthly")

See :mod:`seagrid.sources.module`.
"""

from __future__ import annotations

from seagrid.sources.module import bind

__all__ = ["source"]

__getattr__, __dir__, source = bind("seawifs")

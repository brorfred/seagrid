"""Sentinel-3 OLCI ocean colour, as a module.

Every member of :class:`seagrid.sources.ocean_colour.olci.OLCI` is
available as a module attribute::

    from seagrid import olci

    ds = olci.open_dataset("2023-06-01", "chlor_a", timetype="monthly")
    s3b = olci.source(variant="s3b")

See :mod:`seagrid.sources.module`.
"""

from __future__ import annotations

from seagrid.sources.module import bind

__all__ = ["source"]

__getattr__, __dir__, source = bind("olci")

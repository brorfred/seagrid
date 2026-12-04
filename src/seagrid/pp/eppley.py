"""Eppley-VGPM net primary production, as a module.

Every member of :class:`seagrid.sources.pp.ocean_productivity.Eppley`
is available as a module attribute::

    from seagrid.pp import eppley

    ds = eppley.open_dataset("2010-01-01")

See :mod:`seagrid.sources.module`.
"""

from __future__ import annotations

from seagrid.sources.module import bind

__all__ = ["source"]

__getattr__, __dir__, source = bind("eppley")

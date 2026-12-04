"""Kulk et al. (2020) primary production (local files), as a module.

Every member of :class:`seagrid.sources.pp.psm.PSM`
is available as a module attribute::

    from seagrid.pp import psm

    ds = psm.open_dataset("2010-01-01")

See :mod:`seagrid.sources.module`.
"""

from __future__ import annotations

from seagrid.sources.module import bind

__all__ = ["source"]

__getattr__, __dir__, source = bind("psm")

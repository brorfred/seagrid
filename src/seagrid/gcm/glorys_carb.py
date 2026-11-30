"""Copernicus global ocean carbonate system, as a module.

Every member of :class:`seagrid.sources.model.glorys_carb.GlorysCarb` is
available as a module attribute::

    from seagrid.gcm import glorys_carb

    ph = glorys_carb.open_dataarray("2024-01-01", "ph")

See :mod:`seagrid.sources.module`.
"""

from __future__ import annotations

from seagrid.sources.module import bind

__all__ = ["source"]

__getattr__, __dir__, source = bind("glorys_carb")

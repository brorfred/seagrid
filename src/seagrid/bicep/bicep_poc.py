"""BICEP particulate organic carbon, as a module.

Every member of :class:`seagrid.sources.ocean_colour.carbon.BICEPPOC`
is available as a module attribute::

    from seagrid.bicep import bicep_poc

    ds = bicep_poc.open_dataset("2010-01-01")

See :mod:`seagrid.sources.module`.
"""

from __future__ import annotations

from seagrid.sources.module import bind

__all__ = ["source"]

__getattr__, __dir__, source = bind("bicep_poc")

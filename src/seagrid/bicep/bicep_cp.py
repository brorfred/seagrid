"""BICEP phytoplankton carbon, as a module.

Every member of :class:`seagrid.sources.ocean_colour.carbon.BICEPCarbon`
is available as a module attribute::

    from seagrid.bicep import bicep_cp

    ds = bicep_cp.open_dataset("2010-01-01")

See :mod:`seagrid.sources.module`.
"""

from __future__ import annotations

from seagrid.sources.module import bind

__all__ = ["source"]

__getattr__, __dir__, source = bind("bicep_cp")

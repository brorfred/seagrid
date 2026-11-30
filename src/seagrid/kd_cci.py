"""OC-CCI v4.2 Kd(490), local copy, as a module.

Every member of :class:`seagrid.sources.local.KdCCI`
is available as a module attribute::

    from seagrid import kd_cci

    ds = kd_cci.open_dataset("2010-01-01")

See :mod:`seagrid.sources.module`.
"""

from __future__ import annotations

from seagrid.sources.module import bind

__all__ = ["source"]

__getattr__, __dir__, source = bind("kd_cci")

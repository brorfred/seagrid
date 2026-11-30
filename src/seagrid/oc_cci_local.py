"""ESA OC-CCI all-products files on a local disk, as a module.

Every member of :class:`seagrid.sources.local.OCCCILocal` is available as a
module attribute::

    from seagrid import oc_cci_local

    ds = oc_cci_local.open_dataset("2010-01-01", timetype="monthly")
    series = oc_cci_local.open_mfdataset("2010-01-01", "2010-12-31", timetype="monthly")

See :mod:`seagrid.sources.module`.
"""

from __future__ import annotations

from seagrid.oc_cci import dominating_waterclass
from seagrid.sources.module import bind

__all__ = ["dominating_waterclass", "source"]

__getattr__, __dir__, source = bind("oc_cci_local", extra=("dominating_waterclass",))

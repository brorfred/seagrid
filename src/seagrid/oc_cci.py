"""ESA Ocean Colour CCI, as a module.

Every member of :class:`seagrid.sources.ocean_colour.oc_cci.OCCCI` is
available as a module attribute::

    from seagrid import oc_cci

    ds = oc_cci.open_dataset("2010-01-01", "chlor_a", timetype="monthly")
    v5 = oc_cci.source(version="5.0")

See :mod:`seagrid.sources.module`.
"""

from __future__ import annotations

import os

import numpy as np
import xarray as xr

from seagrid.sources.module import bind
from seagrid.typing import DatetimeLike

__all__ = ["dominating_waterclass", "source", "thredds_url"]

__getattr__, __dir__, source = bind(
    "oc_cci", extra=("dominating_waterclass", "thredds_url")
)


def thredds_url(
    dtm: DatetimeLike,
    data_var: str | None = None,
    *,
    timetype: str | None = None,
    resolution: str | None = None,
) -> str:
    """Return the OPeNDAP URL of one time step; the 2.x name of ``remote_url``."""
    return source.default().remote_url(
        dtm, data_var, timetype=timetype, resolution=resolution
    )


def dominating_waterclass() -> xr.DataArray:
    """Return the index of the dominating OWT water class on the CBIOMES grid.

    Reads the ``CBIOMES_CCI_water_class<N>.nc`` arrays from ``array_dir``.

    Returns
    -------
    xarray.DataArray
    """
    from seagrid import array2da, array_dir

    arrlist = []
    for cl in range(1, 15):
        fn = os.path.join(array_dir, f"CBIOMES_CCI_water_class{cl}.nc")
        arrlist.append(xr.open_dataarray(fn).data)
    return array2da(np.argmax(np.array(arrlist), axis=0))

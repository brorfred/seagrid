"""Sentinel-3 OLCI L3 mapped ocean colour (NASA OB.DAAC)."""

from __future__ import annotations

from seagrid.sources.families import OBPGSource

__all__ = ["OLCI"]


class OLCI(OBPGSource):
    """Sentinel-3 OLCI L3 mapped ocean colour (NASA OB.DAAC).

    Settings section ``[olci]``.  Needs a NASA Earthdata login.  Sentinel-3A by
    default; ``variant="s3b"`` for Sentinel-3B.

    Examples
    --------
    >>> import seagrid
    >>> src = seagrid.get_source("olci")
    >>> src.filename("2023-06-01", "chlor_a", timetype="monthly")
    'S3A_OLCI_ERRNT.20230601_20230630.L3m.MO.CHL.chlor_a.4km.nc'
    """

    name = "olci"
    title = "Sentinel-3 OLCI L3 mapped ocean colour (NASA OB.DAAC)"
    sensor = "OLCI"

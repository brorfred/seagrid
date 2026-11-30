"""SeaWiFS L3 mapped ocean colour, 9 km (NASA OB.DAAC)."""

from __future__ import annotations

from seagrid.sources.families import OBPGSource

__all__ = ["SeaWiFS"]


class SeaWiFS(OBPGSource):
    """SeaWiFS L3 mapped ocean colour, 9 km (NASA OB.DAAC).

    Settings section ``[seawifs]``.  Needs a NASA Earthdata login.

    Examples
    --------
    >>> import seagrid
    >>> src = seagrid.get_source("seawifs")
    >>> src.filename("2001-06-01", "par", timetype="monthly")
    'SEASTAR_SEAWIFS_GAC.20010601_20010630.L3m.MO.PAR.par.9km.nc'
    """

    name = "seawifs"
    title = "SeaWiFS L3 mapped ocean colour, 9 km (NASA OB.DAAC)"
    sensor = "SeaWiFS"
    default_resolution = "9km"

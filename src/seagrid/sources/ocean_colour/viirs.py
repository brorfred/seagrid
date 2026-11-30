"""VIIRS L3 mapped ocean colour (NASA OB.DAAC)."""

from __future__ import annotations

from seagrid.sources.families import OBPGSource

__all__ = ["VIIRS"]


class VIIRS(OBPGSource):
    """VIIRS L3 mapped ocean colour (NASA OB.DAAC).

    Settings section ``[viirs]``.  Needs a NASA Earthdata login.  Suomi-NPP by
    default; ``variant="noaa20"`` for NOAA-20.

    Examples
    --------
    >>> import seagrid
    >>> src = seagrid.get_source("viirs")
    >>> src.filename("2023-06-01", "par", timetype="monthly")
    'SNPP_VIIRS.20230601_20230630.L3m.MO.PAR.par.4km.nc'
    """

    name = "viirs"
    title = "VIIRS L3 mapped ocean colour (NASA OB.DAAC)"
    sensor = "VIIRS"

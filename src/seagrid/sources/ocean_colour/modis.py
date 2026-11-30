"""MODIS-Aqua Level-3 mapped ocean colour from NASA OB.DAAC."""

from __future__ import annotations

from seagrid.sources.families import OBPGSource

__all__ = ["MODIS"]


class MODIS(OBPGSource):
    """MODIS-Aqua L3 mapped products (chlorophyll, PAR, Kd490, SST, ...).

    Settings section ``[modis_a]``.  Needs a NASA Earthdata login.

    Examples
    --------
    >>> import seagrid
    >>> modis = seagrid.get_source("modis")
    >>> modis.filename("2023-06-01", "par", timetype="monthly")
    'AQUA_MODIS.20230601_20230630.L3m.MO.PAR.par.4km.nc'
    """

    name = "modis_a"
    aliases = ("modis", "modis_aqua")
    title = "MODIS-Aqua L3 mapped ocean colour (NASA OB.DAAC)"
    sensor = "MODIS"

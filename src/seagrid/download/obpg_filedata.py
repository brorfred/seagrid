"""Legacy OB.DAAC file-name helpers, kept for the 2.x series.

Use :mod:`seagrid.download.obpg` instead.  :func:`generate_filename` now
delegates to :func:`seagrid.download.obpg.filename`, which fixes the 8-day
period format and the ``kd_490``, ``sst``, ``poc``, ``flh``, ``bbp``, ``adg``
and ``zeu`` product names of the current OB.DAAC naming scheme.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from seagrid.download import obpg
from seagrid.typing import DatetimeLike

__all__ = ["file_prefix", "generate_filename", "latlon_vecs", "remote_host"]

#: File-name prefix of each sensor (see :data:`seagrid.download.obpg.SENSOR_PREFIX`).
file_prefix: dict[str, str] = dict(obpg.SENSOR_PREFIX)


def remote_host() -> str:
    """Return the OB.DAAC server URL."""
    return "https://oceandata.sci.gsfc.nasa.gov"


def latlon_vecs(res: str = "4km") -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return latitude (descending) and longitude vectors of an OB.DAAC L3 grid.

    Parameters
    ----------
    res : {"1deg", "18km", "9km", "4km", "2km", "1km"}, optional
        Resolution.

    Returns
    -------
    latvec, lonvec : numpy.ndarray
        Cell centres; latitude runs north to south, as in the files.
    """
    from seagrid.grids import nasa_l3

    grid = nasa_l3(res)
    return np.array(grid.lat[::-1]), np.array(grid.lon)


def generate_filename(
    data_var: str = "chlor_a",
    timetype: str = "DAY",
    dtm: DatetimeLike = "2010-05-05",
    sensor: str = "MODIS",
    res: str = "4km",
) -> str:
    """Return a current-format OB.DAAC L3 mapped file name.

    Parameters
    ----------
    data_var : str, optional
        Variable name, e.g. ``"chlor_a"``.
    timetype : str, optional
        ``"DAY"``, ``"8D"``, ``"mo"`` (any :mod:`seagrid.timetypes` alias).
    dtm : str or datetime-like, optional
        Date in the period.
    sensor : str, optional
        Sensor name, e.g. ``"MODIS"`` or ``"SeaWiFS"``.
    res : str, optional
        Resolution, e.g. ``"4km"``.

    Returns
    -------
    str

    See Also
    --------
    seagrid.download.obpg.filename
    """
    return obpg.filename(dtm, data_var, timetype, sensor=sensor, resolution=res)

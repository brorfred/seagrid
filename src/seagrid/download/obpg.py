"""File naming rules of NASA OB.DAAC Level-3 mapped products.

The Ocean Biology Distributed Active Archive Center names its L3 mapped files
as::

    <MISSION_SENSOR>.<period>.L3m.<code>.<suite>.<product>.<resolution>[.NRT].nc
    AQUA_MODIS.20100101_20100131.L3m.MO.CHL.chlor_a.4km.nc

This module turns ``(dtm, data_var, timetype, sensor, resolution)`` into
file names, download URLs and NASA CMR collection short names.  It has no
network code.

Attributes
----------
SENSOR_PREFIX : dict
    File-name prefix of each sensor.
CMR_PREFIX : dict
    Prefix of the CMR collection short names of each sensor.
PRODUCTS : dict
    ``data_var -> (suite, product)``.  Remote-sensing reflectances
    ``Rrs_<nm>`` (any band) are in the ``RRS`` suite and not listed.
TIMETYPE_CODE : dict
    Canonical time type -> OB.DAAC period code.
GETFILE_URL : str
    Base URL for downloading a file by name.
"""

from __future__ import annotations

import re

import pandas as pd

from seagrid import timetypes
from seagrid.typing import DatetimeLike

__all__ = [
    "CMR_PREFIX",
    "GETFILE_URL",
    "PRODUCTS",
    "SENSOR_PREFIX",
    "TIMETYPE_CODE",
    "cmr_short_name",
    "filename",
    "period_string",
    "product",
    "url",
]

SENSOR_PREFIX: dict[str, str] = {
    "MODIS": "AQUA_MODIS",
    "MODISA": "AQUA_MODIS",
    "MODIST": "TERRA_MODIS",
    "SeaWiFS": "SEASTAR_SEAWIFS_GAC",
    "VIIRS": "SNPP_VIIRS",
    "NOAA20": "JPSS1_VIIRS",
    "NOAA21": "JPSS2_VIIRS",
    "OLCI": "S3A_OLCI_ERRNT",
    "OLCIB": "S3B_OLCI_ERRNT",
}

CMR_PREFIX: dict[str, str] = {
    "MODIS": "MODISA_L3m",
    "MODISA": "MODISA_L3m",
    "MODIST": "MODIST_L3m",
    "SeaWiFS": "SEAWIFS_L3m",
    "VIIRS": "VIIRSN_L3m",
    "NOAA20": "VIIRSJ1_L3m",
    "NOAA21": "VIIRSJ2_L3m",
    "OLCI": "OLCIS3A_L3m_ERR",
    "OLCIB": "OLCIS3B_L3m_ERR",
}

PRODUCTS: dict[str, tuple[str, str]] = {
    "chlor_a": ("CHL", "chlor_a"),
    "par": ("PAR", "par"),
    "ipar": ("FLH", "ipar"),
    "flh": ("FLH", "nflh"),
    "nflh": ("FLH", "nflh"),
    "kd_490": ("KD", "Kd_490"),
    "poc": ("POC", "poc"),
    "pic": ("PIC", "pic"),
    "sst": ("SST", "sst"),
    "zeu": ("ZLEE", "Zeu_lee"),
    "bbp_443": ("IOP", "bbp_443"),
    "adg_443": ("IOP", "adg_443"),
    "aph_443": ("IOP", "aph_443"),
}

TIMETYPE_CODE: dict[str, str] = {
    "daily": "DAY",
    "8day": "8D",
    "monthly": "MO",
    "climatology": "MC",
}

GETFILE_URL = "https://oceandata.sci.gsfc.nasa.gov/getfile/"


def _sensor(sensor: str) -> str:
    for key in SENSOR_PREFIX:
        if key.lower() == sensor.lower():
            return key
    raise ValueError(
        f"Unknown OB.DAAC sensor {sensor!r}; use one of {', '.join(SENSOR_PREFIX)}"
    )


def product(data_var: str) -> tuple[str, str]:
    """Return the ``(suite, product)`` names of a variable.

    The product name is also the variable's name in the file.

    Parameters
    ----------
    data_var : str
        seagrid variable name, e.g. ``"chlor_a"``, ``"kd_490"`` or a
        remote-sensing reflectance ``"Rrs_443"`` (the bands differ by
        sensor; see the ``data_vars`` setting of each source).

    Returns
    -------
    suite, product : str
        E.g. ``("KD", "Kd_490")``.

    Raises
    ------
    ValueError
        If *data_var* is neither in :data:`PRODUCTS` nor ``Rrs_<nm>``.

    Examples
    --------
    >>> product("kd_490")
    ('KD', 'Kd_490')
    >>> product("Rrs_443")
    ('RRS', 'Rrs_443')
    """
    band = re.fullmatch(r"rrs_(\d{3})", data_var.lower())
    if band:
        return "RRS", f"Rrs_{band.group(1)}"
    try:
        return PRODUCTS[data_var.lower()]
    except KeyError:
        raise ValueError(
            f"Unknown OB.DAAC variable {data_var!r}; use Rrs_<nm> or one of "
            f"{', '.join(PRODUCTS)}"
        ) from None


def period_string(
    dtm: DatetimeLike,
    timetype: str = "daily",
    clim_years: tuple[int, int] | None = None,
) -> str:
    """Return the period part of a file name.

    Parameters
    ----------
    dtm : str, pandas.Timestamp, numpy.datetime64 or datetime
        Any date in the period.
    timetype : str, optional
        ``"daily"``, ``"8day"``, ``"monthly"`` or ``"climatology"`` (or an
        alias).  Default ``"daily"``.
    clim_years : (int, int), optional
        First and last year of a climatology.  Required for
        ``"climatology"``.

    Returns
    -------
    str
        ``YYYYMMDD`` for daily files, ``YYYYMMDD_YYYYMMDD`` otherwise.

    Raises
    ------
    ValueError
        For ``"hourly"``/``"static"``, or a climatology without
        *clim_years*.

    Examples
    --------
    >>> period_string("2010-02-11", "8day")
    '20100210_20100217'
    >>> period_string("2010-07-15", "climatology", clim_years=(2002, 2021))
    '20020701_20210731'
    """
    name = timetypes.normalize(timetype)
    if name not in TIMETYPE_CODE:
        raise ValueError(f"OB.DAAC has no {name!r} L3 mapped products")
    start, end = timetypes.period(dtm, name)
    if name == "daily":
        return f"{start:%Y%m%d}"
    if name == "climatology":
        if clim_years is None:
            raise ValueError("a climatology file name needs clim_years=(first, last)")
        first = start.replace(year=clim_years[0])
        last = start.replace(year=clim_years[1]) + pd.offsets.MonthEnd(0)
        return f"{first:%Y%m%d}_{last:%Y%m%d}"
    return f"{start:%Y%m%d}_{end:%Y%m%d}"


def filename(
    dtm: DatetimeLike,
    data_var: str = "chlor_a",
    timetype: str = "daily",
    sensor: str = "MODIS",
    resolution: str = "4km",
    *,
    clim_years: tuple[int, int] | None = None,
    nrt: bool = False,
) -> str:
    """Return the OB.DAAC file name of an L3 mapped product.

    Parameters
    ----------
    dtm : str, pandas.Timestamp, numpy.datetime64 or datetime
        Any date in the period.
    data_var : str, optional
        Variable, a key of :data:`PRODUCTS`.  Default ``"chlor_a"``.
    timetype : str, optional
        ``"daily"``, ``"8day"``, ``"monthly"`` or ``"climatology"`` (or an
        alias such as ``"DAY"`` or ``"mo"``).  Default ``"daily"``.
    sensor : str, optional
        A key of :data:`SENSOR_PREFIX`.  Default ``"MODIS"`` (Aqua).
    resolution : str, optional
        ``"4km"``, ``"9km"``, ...  Default ``"4km"``.
    clim_years : (int, int), optional
        First and last year of a climatology.
    nrt : bool, optional
        Near-real-time file (``.NRT.nc``).  Default False.

    Returns
    -------
    str

    Examples
    --------
    >>> filename("2010-01-15", "par", "mo")
    'AQUA_MODIS.20100101_20100131.L3m.MO.PAR.par.4km.nc'
    >>> filename("2023-03-15", "kd_490", "DAY", sensor="VIIRS", resolution="9km")
    'SNPP_VIIRS.20230315.L3m.DAY.KD.Kd_490.9km.nc'
    """
    name = timetypes.normalize(timetype)
    suite, prod = product(data_var)
    period = period_string(dtm, name, clim_years)
    prefix = SENSOR_PREFIX[_sensor(sensor)]
    tail = ".NRT.nc" if nrt else ".nc"
    return (
        f"{prefix}.{period}.L3m.{TIMETYPE_CODE[name]}.{suite}.{prod}.{resolution}{tail}"
    )


def url(name: str) -> str:
    """Return the download URL of an OB.DAAC file.

    Parameters
    ----------
    name : str
        File name, as from :func:`filename`.

    Returns
    -------
    str

    Examples
    --------
    >>> url("AQUA_MODIS.20100101.L3m.DAY.PAR.par.4km.nc")
    'https://oceandata.sci.gsfc.nasa.gov/getfile/AQUA_MODIS.20100101.L3m.DAY.PAR.par.4km.nc'
    """
    return GETFILE_URL + name


def cmr_short_name(data_var: str, sensor: str = "MODIS") -> str:
    """Return the NASA CMR collection short name of an L3 mapped product.

    Parameters
    ----------
    data_var : str
        Variable, a key of :data:`PRODUCTS`.
    sensor : str, optional
        A key of :data:`CMR_PREFIX`.  Default ``"MODIS"``.

    Returns
    -------
    str
        E.g. ``"MODISA_L3m_CHL"``.

    Raises
    ------
    ValueError
        If the sensor or variable has no known CMR collection.

    Examples
    --------
    >>> cmr_short_name("par")
    'MODISA_L3m_PAR'
    >>> cmr_short_name("Rrs_412", "OLCI")
    'OLCIS3A_L3m_ERR_RRS'
    """
    key = _sensor(sensor)
    if key not in CMR_PREFIX:
        raise ValueError(f"No CMR collection known for sensor {sensor!r}")
    return f"{CMR_PREFIX[key]}_{product(data_var)[0]}"

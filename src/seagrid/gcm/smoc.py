"""Copernicus SMOC hourly surface currents, as a module.

Every member of :class:`seagrid.sources.model.smoc.SMOC` is available as a
module attribute, plus the grid metrics and C-grid helpers used by
tracmass::

    from seagrid import smoc

    ds = smoc.open_dataset("2023-01-01 06:00")             # one hour
    day = smoc.open_dataset("2023-01-01", timetype="daily")
    cgrid = smoc.open_dataset("2023-01-01 06:00", c_grid=True)
    metrics = smoc.grid_definition()                       # dxv, dyu, dxdy

See :mod:`seagrid.sources.module`.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import xarray as xr
import zarr

from seagrid.sources.model.smoc import a_to_c_grid
from seagrid.sources.module import bind
from seagrid.typing import DatetimeLike

__all__ = ["LAT1D", "LON1D", "a_to_c_grid", "grid_definition", "open_dataset", "source"]

__getattr__, __dir__, source = bind(
    "smoc", extra=("LAT1D", "LON1D", "a_to_c_grid", "grid_definition")
)

#: Cell-centre longitudes: exact multiples of 1/12°, -180 ... 180 - 1/12.
LON1D = -180 + np.arange(4320) / 12
#: Cell-centre latitudes: exact multiples of 1/12°, -80 ... 90.
LAT1D = -80 + np.arange(2041) / 12

#: Earth radius used for the metrics, in metres.
_RADIUS = 6_371_000.0


def open_dataset(
    dtm: DatetimeLike | None = None,
    data_var: str | None = None,
    *,
    c_grid: bool = False,
    **kwargs: Any,
) -> xr.Dataset:
    """Open one hour (or day) of SMOC, downloading the file if needed.

    As :meth:`seagrid.sources.DataSource.open_dataset`, plus *c_grid*.

    Parameters
    ----------
    dtm : str, pandas.Timestamp, numpy.datetime64 or datetime, optional
        Date and hour.  Default: the first available date.
    data_var : str, optional
        Return only this variable.
    c_grid : bool, optional
        Interpolate ``uvel``/``vvel`` to an Arakawa C grid
        (:func:`a_to_c_grid`).  Default False.
    **kwargs
        ``timetype`` (``"hourly"``, the default, or ``"daily"``) and the
        other keywords of :meth:`~seagrid.sources.DataSource.open_dataset`.

    Returns
    -------
    xarray.Dataset
    """
    ds = source.default().open_dataset(dtm, data_var, **kwargs)
    return a_to_c_grid(ds) if c_grid else ds


def grid_definition(dask: bool = True, force: bool = False) -> xr.Dataset:
    """Return the SMOC cell metrics, computed once and cached as Zarr.

    Parameters
    ----------
    dask : bool, optional
        Open the cached store with dask.  Default True.
    force : bool, optional
        Recompute and overwrite the cache.  Default False.

    Returns
    -------
    xarray.Dataset
        ``dxv`` (zonal cell width, m), ``dyu`` (meridional cell height, m)
        and ``dxdy`` (cell area, m²) on ``y``/``x``, with 2-D ``lon`` and
        ``lat`` coordinates.  The cache is ``trm_smoc_grid_def.zarr`` in the
        SMOC data directory.
    """
    gridfile = source.default().datadir() / "trm_smoc_grid_def.zarr"
    if force or not gridfile.is_dir():
        gridfile.parent.mkdir(parents=True, exist_ok=True)
        dlon = np.deg2rad(360.0 / 4320)
        dlat = np.deg2rad(170.0 / 2040)
        lon2d, lat2d = np.meshgrid(LON1D, LAT1D)
        dyu = np.full((2041, 4320), _RADIUS * dlat, dtype="float32")
        dxv = (_RADIUS * np.cos(np.deg2rad(LAT1D)) * dlon).astype("float32")[
            :, None
        ] * np.ones((1, 4320), dtype="float32")
        ds = xr.Dataset(
            {
                "dxv": (
                    ("y", "x"),
                    dxv,
                    {"units": "m", "long_name": "Zonal cell width"},
                ),
                "dyu": (
                    ("y", "x"),
                    dyu,
                    {"units": "m", "long_name": "Meridional cell height"},
                ),
                "dxdy": (
                    ("y", "x"),
                    dxv * dyu,
                    {"units": "m2", "long_name": "Cell area"},
                ),
            },
            coords={
                "lon": (("y", "x"), lon2d.astype("float32")),
                "lat": (("y", "x"), lat2d.astype("float32")),
            },
        )
        ds.to_zarr(gridfile, mode="w")
        zarr.consolidate_metadata(gridfile)
    return xr.open_dataset(gridfile, engine="zarr", chunks={} if dask else None)

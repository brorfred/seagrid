"""Copernicus SMOC hourly surface currents."""

from __future__ import annotations

import pandas as pd
import xarray as xr

from seagrid import grids
from seagrid.sources.base import add_history, rename_vars, snap_to_grid
from seagrid.sources.families import CopernicusSource

__all__ = ["SMOC", "a_to_c_grid"]

#: Grid spacing of SMOC in degrees.
DLAT = 1 / 12


def a_to_c_grid(ds: xr.Dataset) -> xr.Dataset:
    """Interpolate ``uvel``/``vvel`` from an Arakawa A grid to a C grid.

    On the A grid all velocity components share the T-cell centres.  On the
    C grid (the NEMO convention used by GLORYS) ``U(i, j)`` sits on the east
    face of T-cell ``(i, j)`` and ``V(i, j)`` on its north face.  Both are a
    two-point average with the eastern or northern neighbour.  Longitude is
    periodic, so ``uvel`` wraps exactly at the dateline; for ``vvel`` the
    northernmost row wraps to the southernmost, which is unphysical, so mask
    or discard the last latitude row if needed.

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset with ``uvel`` and ``vvel`` on ``lat``/``lon``.

    Returns
    -------
    xarray.Dataset
        Copy of *ds* with ``uvel`` and ``vvel`` on the C grid.  The
        dimensions are unchanged; the half-cell stagger is implicit in the
        index convention.
    """
    u_c = 0.5 * (ds["uvel"] + ds["uvel"].roll(lon=-1, roll_coords=False))
    v_c = 0.5 * (ds["vvel"] + ds["vvel"].roll(lat=-1, roll_coords=False))
    out = ds.assign(uvel=u_c, vvel=v_c)
    out.attrs = dict(ds.attrs)
    return add_history(out, "uvel/vvel interpolated from Arakawa A to C grid")


class SMOC(CopernicusSource):
    """SMOC: hourly surface currents (circulation + tides + Stokes drift).

    Hourly zonal and meridional velocities for general circulation
    (``uo``/``vo``), tides (``utide``/``vtide``), Stokes drift
    (``vsdx``/``vsdy``) and their sum (``utotal``/``vtotal``,
    returned as ``uvel``/``vvel``), on a regular 1/12° grid from 80°S to
    90°N.  One file per day holds 24 hours; ``timetype="hourly"`` returns
    the hour of *dtm*, ``timetype="daily"`` the daily mean.

    Settings section ``[smoc]``.  Copernicus Marine login.  DOI
    10.48670/moi-00016.

    Examples
    --------
    >>> import seagrid
    >>> smoc = seagrid.get_source("smoc")
    >>> smoc.filename("2023-01-01 06:00")
    'SMOC_20230101_R20230101.nc'
    >>> smoc.grid().shape
    (2041, 4320)
    """

    name = "smoc"
    title = "Copernicus SMOC hourly surface currents"
    family = "model"
    default_timetype = "hourly"
    default_data_var = None
    land_from = "nan"

    def _grid(self, resolution: str | None) -> grids.Grid:
        # Cell centres on exact multiples of 1/12°: lon -180 ... 180 - 1/12,
        # lat -80 ... 90.
        return grids.regular_latlon(
            DLAT,
            lat_range=(-80 - DLAT / 2, 90 + DLAT / 2),
            lon_range=(-180 - DLAT / 2, 180 - DLAT / 2),
            name="smoc",
        )

    def _postprocess(
        self,
        ds: xr.Dataset,
        *,
        dtm: pd.Timestamp,
        data_var: str | None,
        timetype: str,
        resolution: str | None,
    ) -> xr.Dataset:
        ds = rename_vars(ds, {"utotal": "uvel", "vtotal": "vvel"})
        ds = super()._postprocess(
            ds, dtm=dtm, data_var=data_var, timetype=timetype, resolution=resolution
        )
        if "time" in ds.dims:
            if timetype == "hourly":
                ds = ds.isel(time=dtm.hour)
            else:
                attrs = dict(ds.attrs)
                ds = ds.mean("time", keep_attrs=True).assign_coords(
                    time=dtm.normalize()
                )
                ds.attrs = attrs
                add_history(ds, "daily mean of 24 hourly fields")
        return snap_to_grid(ds, self.grid(resolution, full=True))

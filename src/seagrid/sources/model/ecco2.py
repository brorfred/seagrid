"""ECCO2 cube92 daily ocean state estimate from the APDRC server (OPeNDAP).

The APDRC GrADS Data Server offers each variable as one OPeNDAP dataset
covering the whole daily record.  A day is selected from it and cached as a
Zarr store, ``<datadir>/<year>/CUBE92_<date>_<var>.zarr``, with the
longitudes rolled from 0.125–359.875 to -179.875–179.875.

Layout: a regular 0.25° grid.  Variables open on ``(z, y, x)`` with 1-D
coordinates ``z`` (depth, m), ``y`` (latitude) and ``x`` (longitude).  There
are no mesh files: :meth:`ECCO2.grid_definition` computes the cell sizes
from the coordinates and the number of ocean levels from the land pattern of
one ``uvel`` field (land and below-sea-floor cells are exactly 0).

Examples
--------
>>> from seagrid import ecco2
>>> ds = ecco2.open_dataset("2010-06-01")  # doctest: +SKIP
>>> grid = ecco2.grid_definition()  # doctest: +SKIP
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr

from seagrid.grids.metrics import EARTH_RADIUS
from seagrid.sources.model.ocean_model import OpendapModelSource

__all__ = ["ECCO2", "calc_grid_spacing", "calc_kmt_dzt", "cell_edges"]


def cell_edges(centers: np.ndarray) -> np.ndarray:
    """Return the cell edges around a 1-D array of cell centres.

    Parameters
    ----------
    centers : numpy.ndarray
        Cell centres, ``(n,)``.

    Returns
    -------
    numpy.ndarray
        Edges, ``(n + 1,)``: midpoints, extended by half a cell at each end.

    Examples
    --------
    >>> cell_edges(np.array([0.5, 1.5, 3.0]))
    array([0.  , 1.  , 2.25, 3.75])
    """
    centers = np.asarray(centers, dtype="float64")
    edges = np.empty(centers.size + 1)
    edges[1:-1] = 0.5 * (centers[:-1] + centers[1:])
    edges[0] = centers[0] - (edges[1] - centers[0])
    edges[-1] = centers[-1] + (centers[-1] - edges[-2])
    return edges


def calc_grid_spacing(
    lat: np.ndarray, lon: np.ndarray, radius: float = EARTH_RADIUS
) -> tuple[np.ndarray, np.ndarray]:
    """Return the face widths of the T-cells of a regular lat/lon grid.

    Parameters
    ----------
    lat, lon : numpy.ndarray
        1-D cell-centre latitudes ``(ny,)`` and longitudes ``(nx,)``, degrees.
    radius : float, optional
        Earth radius in metres.

    Returns
    -------
    dxv : numpy.ndarray
        Zonal width (the face meridional fluxes cross), m, ``(ny, nx)``.
    dyu : numpy.ndarray
        Meridional height (the face zonal fluxes cross), m, ``(ny, nx)``.
    """
    dlat = np.deg2rad(np.diff(cell_edges(lat)))
    dlon = np.deg2rad(np.diff(cell_edges(lon)))
    ny, nx = lat.size, lon.size
    dyu = np.broadcast_to(radius * dlat[:, None], (ny, nx))
    dxv = radius * np.cos(np.deg2rad(lat))[:, None] * dlon[None, :]
    return dxv, np.ascontiguousarray(dyu)


def calc_kmt_dzt(uvel0: np.ndarray, lev: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the number of ocean levels and the layer thickness from one field.

    The APDRC server declares ``-1e23`` as fill value but serves exactly 0
    in land and below-sea-floor cells, so the ocean levels of each column
    are the levels with a non-zero velocity.

    Parameters
    ----------
    uvel0 : numpy.ndarray
        Zonal velocity of one day, ``(nz, ny, nx)``.
    lev : numpy.ndarray
        Depth of the level centres, m, ``(nz,)``.

    Returns
    -------
    kmt : numpy.ndarray
        Number of ocean levels, int32, ``(ny, nx)``.
    dzt : numpy.ndarray
        Layer thickness, 0 below the sea floor, ``(nz, ny, nx)``.

    Examples
    --------
    >>> u = np.array([[[1.0, 0.0]], [[2.0, 0.0]], [[0.0, 0.0]]])
    >>> kmt, dzt = calc_kmt_dzt(u, np.array([5.0, 15.0, 30.0]))
    >>> kmt.tolist(), dzt[:, 0, 0].tolist()
    ([[2, 0]], [10.0, 12.5, 0.0])
    """
    kmt = (uvel0 != 0.0).sum(axis=0).astype("int32")
    edges = cell_edges(lev)
    edges[0] = 0.0  # the surface
    dz = np.diff(edges)
    nz, ny, nx = uvel0.shape
    dzt = np.broadcast_to(dz[:, None, None], (nz, ny, nx)).copy()
    dzt[np.arange(1, nz + 1)[:, None, None] > kmt[None, :, :]] = 0.0
    return kmt, dzt


def center_on_prime_meridian(ds: xr.Dataset) -> xr.Dataset:
    """Roll longitudes 0–360 to -180–180, so the Prime Meridian is in the middle."""
    n_roll = int((ds.lon.values > 180).argmax())
    ds = ds.roll(lon=-n_roll, roll_coords=True)
    return ds.assign_coords(lon=((ds.lon + 180) % 360) - 180)


class ECCO2(OpendapModelSource):
    """ECCO2 cube92 daily ocean state estimate (APDRC, OPeNDAP).

    Settings (``[ecco2]``): ``host``, ``product`` (path of the dataset
    directory), ``variables``, ``chunks``, ``opendap_timeout``,
    ``compute_retries``, ``grid_reference_date`` (the day whose ``uvel``
    gives ``kmt``).
    """

    name = "ecco2"
    title = "ECCO2 cube92 daily ocean state estimate (APDRC, OPeNDAP)"

    def _filename(
        self,
        dtm: pd.Timestamp,
        data_var: str | None,
        timetype: str,
        resolution: str | None,
    ) -> str:
        return f"CUBE92_{dtm.date()}_{self._var(data_var)}.zarr"

    def _remote_url(
        self,
        dtm: pd.Timestamp,
        data_var: str | None,
        timetype: str,
        resolution: str | None,
    ) -> str:
        name = self.variables[self._var(data_var)][1]
        return f"{self.settings['host']}/{self.settings['product']}/{name}"

    def _open_day(self, ts: pd.Timestamp, data_var: str) -> xr.Dataset:
        ds = self._open_remote(self._remote_url(ts, data_var, "daily", None))
        iloc = self._nearest_day(ds["time"].values, ts, self.name)
        name = self.variables[data_var][1]
        day = ds[[name]].astype("float32").isel(time=iloc)
        return center_on_prime_meridian(day)

    def _postprocess(
        self,
        ds: xr.Dataset,
        *,
        dtm: pd.Timestamp,
        data_var: str | None,
        timetype: str,
        resolution: str | None,
    ) -> xr.Dataset:
        key = self._var(data_var)
        name = self.variables[key][1]
        ds = ds.rename({name: key, "lev": "z", "lat": "y", "lon": "x"})
        return super()._postprocess(
            ds, dtm=dtm, data_var=key, timetype=timetype, resolution=resolution
        )

    def _build_grid_definition(self) -> xr.Dataset:
        ref_day = self.settings.get("grid_reference_date", "2020-01-01")
        ref = self.open_dataset(ref_day, "uvel", dask=False)
        lat, lon, lev = ref["y"].values, ref["x"].values, ref["z"].values
        kmt, dzt = calc_kmt_dzt(ref["uvel"].values, lev)
        dxv, dyu = calc_grid_spacing(lat, lon)
        return xr.Dataset(
            {
                "dxdy": (("y", "x"), dxv * dyu),
                "dxv": (("y", "x"), dxv),
                "dyu": (("y", "x"), dyu),
                "dzt": (("z", "y", "x"), dzt),
                "kmt": (("y", "x"), kmt),
            },
            coords={"lon": ("x", lon), "lat": ("y", lat), "z": ("z", lev)},
        )

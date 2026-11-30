"""Scripps Gulf of Guinea (GoG) regional MITgcm daily output (HTTPS files).

The run (``GG_i001``) is served as netCDF files, one per day and variable
group, e.g. ``daily/GG_i001_2024-01-02_1day_UVEL_VVEL_top200m.nc``, and
cached unchanged in ``<datadir>/daily/<year>/``.

Layout: an MITgcm C-grid on a regular 1/64° mesh (1376 × 385 T-cells,
11°W–10.5°E, 1–7°N).  The velocity files cover the 320 T-cell rows 2–7°N
and keep MITgcm's staggered dimensions (``uvel`` on ``(z, YC, XG)``, the
west face of each T-cell; ``vvel`` on ``(z, YG, XC)``, the south face plus
the northernmost north face) and their face metrics (``dyG``, ``dxG``,
``drF``) and open fractions (``hFacW``, ``hFacS``).  ``open_dataset(dtm)``
returns the whole velocity file.

There is no ``hFacC`` in the files.  :meth:`ScrippsGoG.grid_definition`
rebuilds it from the binary ``Depth`` grid file and the layer thicknesses
with MITgcm's partial-cell rule (:func:`calc_hfac`), and checks it against
the files' ``hFacW``/``hFacS``.

Examples
--------
>>> from seagrid import scrippsgog
>>> ds = scrippsgog.open_dataset("2024-06-01")  # doctest: +SKIP
>>> grid = scrippsgog.grid_definition()  # doctest: +SKIP
"""

from __future__ import annotations

import pathlib
import re
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr

from seagrid.download import http
from seagrid.sources.base import DataSource
from seagrid.sources.model.ocean_model import ModelSource
from seagrid.typing import DatetimeLike

__all__ = [
    "ScrippsGoG",
    "calc_hfac",
    "calc_kmt_dzt",
    "check_hfac",
    "read_meta_shape",
]

#: Binary MITgcm grid files (big-endian float32) under ``<product>/grid/``.
GRID_FILES = ("XC", "YC", "Depth", "RC")


def read_meta_shape(path: str | pathlib.Path) -> tuple[int, ...]:
    """Return the array shape ``(..., ny, nx)`` declared in an MITgcm ``.meta`` file."""
    text = pathlib.Path(path).read_text()
    match = re.search(r"dimList = \[([^\]]*)\]", text)
    if match is None:
        raise ValueError(f"{path} has no dimList")
    dims = [int(v) for v in match[1].split(",") if v.strip()]
    sizes = dims[0::3]  # each dim is (size, first, last), fastest first
    return tuple(reversed(sizes))


def calc_hfac(
    depth: np.ndarray, drf: np.ndarray, hfac_min: float = 0.2, hfac_min_dr: float = 0.0
) -> np.ndarray:
    """Rebuild MITgcm's T-cell open fraction ``hFacC`` from the bathymetry.

    Parameters
    ----------
    depth : numpy.ndarray
        Ocean depth (positive, m), ``(ny, nx)``; 0 on land.
    drf : numpy.ndarray
        Layer thicknesses (m), ``(nz,)``, surface first.
    hfac_min, hfac_min_dr : float, optional
        MITgcm ``hFacMin`` and ``hFacMinDr``.

    Returns
    -------
    numpy.ndarray
        ``hFacC``, float32 ``(nz, ny, nx)``, in [0, 1].

    Notes
    -----
    As MITgcm ``ini_masks_etc``: the fraction of each layer above the sea
    floor is rounded to 0 below half the minimum size, and up to the
    minimum size below it.

    Examples
    --------
    >>> calc_hfac(np.array([[25.0]]), np.array([10.0, 10.0, 10.0]))[:, 0, 0]
    array([1. , 1. , 0.5], dtype=float32)
    """
    drf = np.asarray(drf, dtype="float64")
    z_top = np.concatenate([[0.0], np.cumsum(drf)[:-1]])
    hfac = np.clip((depth[None] - z_top[:, None, None]) / drf[:, None, None], 0, 1)
    hfac_mn = np.maximum(hfac_min, np.minimum(hfac_min_dr / drf, 1.0))[:, None, None]
    hfac = np.where(hfac < hfac_mn, np.where(hfac < 0.5 * hfac_mn, 0.0, hfac_mn), hfac)
    return hfac.astype("float32")


def calc_kmt_dzt(hfac: np.ndarray, drf: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the number of open layers and the cell thickness from ``hFacC``.

    Parameters
    ----------
    hfac : numpy.ndarray
        Open fraction, ``(nz, ny, nx)``.
    drf : numpy.ndarray
        Layer thicknesses (m), ``(nz,)``.

    Returns
    -------
    kmt : numpy.ndarray
        Number of open layers, int32 ``(ny, nx)``; 0 on land.
    dzt : numpy.ndarray
        ``drf * hfac`` (partial bottom cells), float32 ``(nz, ny, nx)``.
    """
    kmt = (hfac > 0).sum(axis=0).astype("int32")
    dzt = (np.asarray(drf)[:, None, None] * hfac).astype("float32")
    return kmt, dzt


def check_hfac(hfac_ext: np.ndarray, ref: xr.Dataset, atol: float = 1e-4) -> None:
    """Raise if a rebuilt ``hFacC`` disagrees with a file's ``hFacW``/``hFacS``.

    MITgcm sets a face's open fraction to the smaller of its two T-cells'.

    Parameters
    ----------
    hfac_ext : numpy.ndarray
        ``hFacC`` on the velocity rows plus one row on each side.
    ref : xarray.Dataset
        A velocity file with ``hFacW`` and ``hFacS``.
    atol : float, optional
        Tolerance.

    Raises
    ------
    ValueError
        If they disagree by more than *atol*.
    """
    hfac = hfac_ext[:, 1:-1]
    hfac_w = np.minimum(hfac[:, :, :-1], hfac[:, :, 1:])
    err_w = np.abs(hfac_w - ref["hFacW"].values[:, :, 1:]).max()
    hfac_s = np.minimum(hfac_ext[:, :-1], hfac_ext[:, 1:])
    err_s = np.abs(hfac_s - ref["hFacS"].values).max()
    if max(err_w, err_s) > atol:
        raise ValueError(
            f"rebuilt hFacC does not match the velocity file (|dhFacW| = "
            f"{err_w:.3g}, |dhFacS| = {err_s:.3g}); check the hfac_min setting"
        )


class ScrippsGoG(ModelSource):
    """Scripps Gulf of Guinea regional MITgcm daily output (HTTPS).

    Settings (``[scrippsgog]``): ``host``, ``product`` (``PRELIM``), ``run``
    (``i001``), ``variables`` (``{key: [file group, name in file]}``),
    ``hfac_min`` (MITgcm's partial-cell minimum fraction of the run) and
    ``delr_file`` (the layer-thickness file in ``grid/``).
    """

    name = "scrippsgog"
    title = "Scripps Gulf of Guinea MITgcm daily output (HTTPS)"

    def _filename(
        self,
        dtm: pd.Timestamp,
        data_var: str | None,
        timetype: str,
        resolution: str | None,
    ) -> str:
        group = self.variables[self._var(data_var)][0]
        return f"GG_{self.settings['run']}_{dtm.date()}_1day_{group}.nc"

    def _relpath(
        self,
        dtm: pd.Timestamp,
        data_var: str | None,
        timetype: str,
        resolution: str | None,
    ) -> str:
        return f"daily/{super()._relpath(dtm, data_var, timetype, resolution)}"

    def _vars_in_file(self, data_var: str | None) -> list[str | None]:
        group = self.variables[self._var(data_var)][0]
        return [k for k, (grp, _) in self.variables.items() if grp == group]

    def _base_url(self) -> str:
        return f"{self.settings['host']}/{self.settings['product']}"

    def _remote_url(
        self,
        dtm: pd.Timestamp,
        data_var: str | None,
        timetype: str,
        resolution: str | None,
    ) -> str:
        name = self._filename(dtm, data_var, timetype, resolution)
        return f"{self._base_url()}/daily/{name}"

    def available_dates(self, data_var: str = "uvel") -> pd.DatetimeIndex:
        """Return the dates the server has files for (from its directory listing).

        Parameters
        ----------
        data_var : str, optional
            Variable.  Default ``"uvel"``.

        Returns
        -------
        pandas.DatetimeIndex
        """
        group = re.escape(self.variables[self._var(data_var)][0])
        run = re.escape(str(self.settings["run"]))
        pattern = rf"^GG_{run}_(\d{{4}}-\d{{2}}-\d{{2}})_1day_{group}\.nc$"
        links = http.list_links(f"{self._base_url()}/daily/", pattern)
        dates = {re.search(pattern, link.rsplit("/", 1)[-1])[1] for link in links}  # type: ignore[index]
        return pd.DatetimeIndex(sorted(dates))

    # -- opening -------------------------------------------------------------------

    def open_dataset(
        self,
        dtm: DatetimeLike | None = None,
        data_var: str | None = None,
        *,
        tracers: bool = False,
        **kwargs: Any,
    ) -> xr.Dataset:
        """Open one day, downloading the file first if it is not cached.

        Without *data_var* (and *tracers*), the whole velocity file: ``uvel``,
        ``vvel`` and the face metrics.  Other parameters as for
        :meth:`.ModelSource.open_dataset`.
        """
        if data_var is not None or tracers:
            return super().open_dataset(dtm, data_var, tracers=tracers, **kwargs)
        kwargs.pop("mask", None)
        if kwargs.pop("dask", True):
            kwargs.setdefault("chunks", {})
        return DataSource.open_dataset(self, dtm, None, **kwargs)

    def _open_file(self, path: pathlib.Path, **xr_kwargs: Any) -> xr.Dataset:
        return xr.open_dataset(path, **xr_kwargs)

    def _postprocess(
        self,
        ds: xr.Dataset,
        *,
        dtm: pd.Timestamp,
        data_var: str | None,
        timetype: str,
        resolution: str | None,
    ) -> xr.Dataset:
        group = self.variables[self._var(data_var)][0]
        renames = {
            name: key for key, (grp, name) in self.variables.items() if grp == group
        }
        ds = ds.rename({**renames, "Z": "z"}).isel(time=0)
        return super()._postprocess(
            ds, dtm=dtm, data_var=data_var, timetype=timetype, resolution=resolution
        )

    def _standardize(
        self, ds: xr.Dataset, ts: pd.Timestamp, timetype: str
    ) -> xr.Dataset:
        return ds  # the file's own time coordinate

    # -- grid ----------------------------------------------------------------------

    @property
    def griddir(self) -> pathlib.Path:
        """Local directory of the binary MITgcm grid files."""
        return self.datadir() / "grid"

    def retrieve_grid(self, force: bool = False) -> pathlib.Path:
        """Download the binary MITgcm grid files (``XC``, ``YC``, ``Depth``, ...).

        Parameters
        ----------
        force : bool, optional
            Download again even if cached.  Default False.

        Returns
        -------
        pathlib.Path
            :attr:`griddir`.
        """
        names = [f"{n}.{ext}" for n in GRID_FILES for ext in ("data", "meta")]
        names.append(str(self.settings.get("delr_file", "delR_v2.bin")))
        for name in names:
            dest = self.griddir / name
            if force or not dest.exists():
                http.fetch(f"{self._base_url()}/grid/{name}", dest, force=True)
        return self.griddir

    def read_grid_field(self, name: str) -> np.ndarray:
        """Read one binary MITgcm grid field (``XC``, ``YC``, ``Depth``, ``RC``).

        Parameters
        ----------
        name : str
            Field name; ``<name>.data`` and ``<name>.meta`` must be in
            :attr:`griddir` (see :meth:`retrieve_grid`).

        Returns
        -------
        numpy.ndarray
            float32, ``(385, 1376)`` for 2-D fields.
        """
        shape = read_meta_shape(self.griddir / f"{name}.meta")
        data = np.fromfile(self.griddir / f"{name}.data", dtype=">f4")
        return data.reshape([s for s in shape if s > 1] or [1]).astype("float32")

    def _build_grid_definition(self) -> xr.Dataset:
        self.retrieve_grid()
        ref_day = self.settings.get("grid_reference_date") or self.time_range()[0]
        ref = self.open_dataset(ref_day, dask=False)
        xc, yc = self.read_grid_field("XC"), self.read_grid_field("YC")
        depth = self.read_grid_field("Depth")
        # The velocity files hold a row subset of the binary grid; find it.
        j0 = int(np.argmin(np.abs(yc[:, 0] - ref["YC"].values[0])))
        rows = slice(j0, j0 + ref.sizes["YC"])
        if not np.allclose(yc[rows, 0], ref["YC"].values, atol=1e-4):
            raise ValueError("the velocity file rows do not match the grid's YC")
        drf = ref["drF"].values.astype("float64")
        # hFacS needs the T-cells on both sides of every YG face.
        if j0 == 0 or rows.stop >= yc.shape[0]:
            raise ValueError("the velocity rows touch the edge of the binary grid")
        ext = slice(j0 - 1, rows.stop + 1)
        hfac_ext = calc_hfac(depth[ext], drf, float(self.settings.get("hfac_min", 0.2)))
        check_hfac(hfac_ext, ref)
        hfac = hfac_ext[:, 1:-1]
        kmt, dzt = calc_kmt_dzt(hfac, drf)
        dyg = ref["dyG"].values  # (y, x) west faces
        dxg = ref["dxG"].values  # (y + 1, x) south faces + the last north face
        dxv = dxg[1:]  # north face of each T-cell
        dyu = np.concatenate([dyg[:, 1:], dyg[:, -1:]], axis=1)  # east face
        dxdy = 0.5 * (dxg[:-1] + dxg[1:]) * dyg
        return xr.Dataset(
            {
                "kmt": (("y", "x"), kmt),
                "dzt": (("z", "y", "x"), dzt),
                "hfac": (("z", "y", "x"), hfac),
                "dxdy": (("y", "x"), dxdy.astype("float32")),
                "dxv": (("y", "x"), dxv.astype("float32")),
                "dyu": (("y", "x"), dyu.astype("float32")),
                "lons": (("y", "x"), xc[rows]),
                "lats": (("y", "x"), yc[rows]),
            },
            coords={
                "lon": ("x", ref["XC"].values),
                "lat": ("y", ref["YC"].values),
                "z": ("z", -ref["z"].values),
            },
        )

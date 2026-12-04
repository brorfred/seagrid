"""ESA Ocean Colour CCI, read over OPeNDAP from the PML THREDDS server."""

from __future__ import annotations

import pathlib
import warnings
from typing import Any

import pandas as pd
import xarray as xr

from seagrid import grids
from seagrid.download import cache, opendap
from seagrid.sources.families import OpendapSource

__all__ = ["OCCCI"]


class OCCCI(OpendapSource):
    """ESA OC-CCI merged L3S products.

    One local Zarr store per date (and file type), to which variables are
    added as they are requested.  ``chlor_a`` and the other OCx variables
    come from the ``CHLOR_A`` files; ``Rrs_*`` variables from the ``RRS``
    files.

    Settings section ``[oc_cci]``: ``thredds_host``, ``thredds_path``,
    ``version``.

    Examples
    --------
    >>> import seagrid
    >>> cci = seagrid.get_source("oc_cci")
    >>> cci.filename("2010-01-15", "chlor_a", timetype="monthly")
    'ESACCI-OC-L3S-CHLOR_A-MERGED-1M_MONTHLY_4km_GEO_PML_OCx-201001-fv6.0.nc.zarr'
    """

    name = "oc_cci"
    aliases = ("occci",)
    title = "ESA Ocean Colour CCI (Plymouth Marine Laboratory)"
    family = "ocean_colour"
    default_data_var = "chlor_a"
    default_resolution = "4km"
    one_var_per_file = True

    @staticmethod
    def _product(data_var: str | None) -> tuple[str, str, str]:
        """Return ``(directory, file kind, algorithm)`` for a variable."""
        if data_var and "rrs" in data_var.lower():
            return "rrs", "RRS", "RRS"
        return "chlor_a", "CHLOR_A", "OCx"

    def _remote_name(
        self,
        dtm: pd.Timestamp,
        data_var: str | None,
        timetype: str,
        resolution: str | None,
    ) -> str:
        version = str(self.settings.get("version", "6.0"))
        res = resolution or "4km"
        _, kind, algo = self._product(data_var)
        if timetype == "monthly":
            period, date = "1M_MONTHLY", f"{dtm:%Y%m}"
        else:
            period, date = "1D_DAILY", f"{dtm:%Y%m%d}"
        fversion = f"{version}_1km" if res == "1km" else version
        return (
            f"ESACCI-OC-L3S-{kind}-MERGED-{period}_{res}"
            f"_GEO_PML_{algo}-{date}-fv{fversion}.nc"
        )

    def _filename(
        self,
        dtm: pd.Timestamp,
        data_var: str | None,
        timetype: str,
        resolution: str | None,
    ) -> str:
        return self._remote_name(dtm, data_var, timetype, resolution) + ".zarr"

    def _remote_url(
        self,
        dtm: pd.Timestamp,
        data_var: str | None,
        timetype: str,
        resolution: str | None,
    ) -> str:
        directory, _, _ = self._product(data_var)
        path = str(self.settings["thredds_path"]).format(
            version=self.settings.get("version", "6.0"),
            timetype="monthly" if timetype == "monthly" else "daily",
            data_var=directory,
            year=dtm.year,
        )
        host = str(self.settings["thredds_host"]).rstrip("/")
        name = self._remote_name(dtm, data_var, timetype, resolution)
        return f"{host}/{path.strip('/')}/{name}"

    def _fetch(
        self,
        dtm: pd.Timestamp,
        data_var: str | None,
        timetype: str,
        resolution: str | None,
        dest: pathlib.Path,
    ) -> pathlib.Path:
        url = self._remote_url(dtm, data_var, timetype, resolution)
        if not dest.exists():
            return super()._fetch(dtm, data_var, timetype, resolution, dest)
        # Add the variable to the existing store of this date.
        remote = opendap.open_remote(
            url, engine=str(self.settings.get("opendap_engine", "netcdf4"))
        )
        bounds = self._fetch_bounds(timetype, resolution)
        if bounds is not None:
            remote = remote.isel(opendap.bbox_isel(remote, *bounds))
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*Consolidated metadata.*")
            remote[[data_var]].to_zarr(dest, mode="a")
        if not cache.is_complete(dest, data_var):
            raise OSError(f"could not add {data_var} to {dest}")
        return pathlib.Path(dest)

    def _grid(self, resolution: str | None) -> grids.Grid:
        return grids.nasa_l3(resolution or "4km")

    def _open_file(self, path: pathlib.Path, **xr_kwargs: Any) -> xr.Dataset:
        xr_kwargs.setdefault("engine", "zarr")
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
        ds = super()._postprocess(
            ds, dtm=dtm, data_var=data_var, timetype=timetype, resolution=resolution
        )
        if "time" in ds.dims and ds.sizes["time"] == 1:
            ds = ds.isel(time=0)
        return (
            ds.assign_coords(time=pd.Timestamp(dtm).normalize())
            if "time" not in ds.coords
            else ds
        )

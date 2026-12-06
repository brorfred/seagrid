"""Intermediate source classes for each kind of data provider.

==========================  ===================================================
Class                       Used for
==========================  ===================================================
:class:`OBPGSource`         NASA OB.DAAC L3 mapped ocean colour (MODIS, VIIRS,
                            SeaWiFS, OLCI), downloaded with Earthdata login
:class:`CopernicusSource`   Copernicus Marine original files (OSTIA, SMOC, ...)
:class:`OpendapSource`      THREDDS/Hyrax OPeNDAP datasets cached locally
:class:`HTTPSource`         Plain HTTP(S) servers with URL templates
:class:`EarthdataSource`    NASA Earthdata archives (PO.DAAC) with URL templates
:class:`LocalSource`        Files on a local or mounted disk (no download)
==========================  ===================================================
"""

from __future__ import annotations

import logging
import pathlib
from collections.abc import Mapping
from typing import Any, ClassVar

import numpy as np
import pandas as pd
import xarray as xr

from seagrid import download, grids, timetypes
from seagrid.download import http, obpg, opendap
from seagrid.download.errors import DownloadError
from seagrid.sources.base import DataSource, rename_vars
from seagrid.typing import DatetimeLike

log = logging.getLogger(__name__)

__all__ = [
    "CopernicusSource",
    "EarthdataSource",
    "HTTPSource",
    "OBPGSource",
    "LocalSource",
    "OpendapSource",
    "date_fields",
    "template_fields",
]


def template_fields(
    dtm: pd.Timestamp, *, data_var: str | None = None, timetype: str | None = None
) -> dict[str, Any]:
    """Return the fields of URL, directory and file-name templates.

    Parameters
    ----------
    dtm : pandas.Timestamp
    data_var, timetype : str, optional

    Returns
    -------
    dict
        The :func:`date_fields` plus ``data_var`` and ``timetype`` (empty
        strings when not given).

    Examples
    --------
    >>> f = template_fields(pd.Timestamp("2020-02-01"), timetype="monthly")
    >>> "{timetype}/{year}{month:02}".format(**f)
    'monthly/202002'
    """
    return {**date_fields(dtm), "data_var": data_var or "", "timetype": timetype or ""}


def date_fields(dtm: pd.Timestamp) -> dict[str, Any]:
    """Return the fields available to URL and file-name templates.

    Parameters
    ----------
    dtm : pandas.Timestamp
        The time step.

    Returns
    -------
    dict
        ``dtm`` (the timestamp, usable as ``{dtm:%Y%m%d}``), ``year``,
        ``month``, ``day``, ``hour``, ``day_of_year`` (ints) and ``yyyymmdd``.

    Examples
    --------
    >>> "{year}/{day_of_year:03}".format(**date_fields(pd.Timestamp("2020-02-01")))
    '2020/032'
    """
    return {
        "dtm": dtm,
        "year": dtm.year,
        "month": dtm.month,
        "day": dtm.day,
        "hour": dtm.hour,
        "day_of_year": dtm.day_of_year,
        "yyyymmdd": f"{dtm:%Y%m%d}",
    }


class OBPGSource(DataSource, register=False):
    """NASA OB.DAAC Level-3 mapped products, one variable per file.

    Files are named by :func:`seagrid.download.obpg.filename` and downloaded
    from the OB.DAAC ``getfile`` service with an Earthdata login.  Each
    resolution is kept in its own sub-directory of ``datadir``.

    Settings: ``sensor``, ``resolutions``, ``timetypes``, ``data_vars``,
    ``clim_years`` (for climatologies), ``nrt``.
    """

    family = "ocean_colour"
    one_var_per_file = True
    default_data_var = "chlor_a"
    default_resolution = "4km"
    sensor: ClassVar[str] = "MODIS"

    @property
    def _sensor(self) -> str:
        return str(self.settings.get("sensor", self.sensor))

    def datadir(
        self, timetype: str | None = None, resolution: str | None = None
    ) -> pathlib.Path:
        """Return ``datadir/<resolution>`` (the 2.x layout), not created."""
        base = super().datadir()
        return base / resolution if resolution else base

    def _filename(
        self,
        dtm: pd.Timestamp,
        data_var: str | None,
        timetype: str,
        resolution: str | None,
    ) -> str:
        clim = self.settings.get("clim_years")
        return obpg.filename(
            dtm,
            data_var or self.default_data_var or "chlor_a",
            timetype,
            sensor=self._sensor,
            resolution=resolution or "4km",
            clim_years=tuple(clim) if clim else None,
            nrt=bool(self.settings.get("nrt", False)),
        )

    def _remote_url(
        self,
        dtm: pd.Timestamp,
        data_var: str | None,
        timetype: str,
        resolution: str | None,
    ) -> str:
        return obpg.url(self._filename(dtm, data_var, timetype, resolution))

    def _cache_var(self, data_var: str | None) -> str | None:
        """Return the name in the OB.DAAC file (``Kd_490`` for ``kd_490``)."""
        if data_var is None:
            return None
        try:
            return obpg.product(data_var)[1]
        except ValueError:
            return data_var

    def _postprocess(
        self,
        ds: xr.Dataset,
        *,
        dtm: pd.Timestamp,
        data_var: str | None,
        timetype: str,
        resolution: str | None,
    ) -> xr.Dataset:
        """Rename the file's variable to the seagrid name (``Kd_490`` -> ``kd_490``)."""
        dv = data_var or self.default_data_var
        name = self._cache_var(dv)
        if dv and name and name != dv and name in ds and dv not in ds:
            ds = rename_vars(ds, {name: dv})
        return super()._postprocess(
            ds, dtm=dtm, data_var=data_var, timetype=timetype, resolution=resolution
        )

    def _fetch(
        self,
        dtm: pd.Timestamp,
        data_var: str | None,
        timetype: str,
        resolution: str | None,
        dest: pathlib.Path,
    ) -> pathlib.Path:
        return download.earthdata.fetch(
            self._remote_url(dtm, data_var, timetype, resolution),
            dest,
            timeout=float(self.settings.get("timeout", 60)),
            progress=bool(self.settings.get("progress", False)),
        )

    def _remote_exists(
        self,
        dtm: pd.Timestamp,
        data_var: str | None,
        timetype: str,
        resolution: str | None,
    ) -> bool:
        name = self._filename(dtm, data_var, timetype, resolution)
        try:
            short_name = obpg.cmr_short_name(data_var or "chlor_a", self._sensor)
        except ValueError:
            return http.remote_exists(
                obpg.url(name), session=download.earthdata.session()
            )
        start, end = timetypes.period(dtm, timetype)
        return download.earthdata.exists(short_name, name, start, end)

    def _grid(self, resolution: str | None) -> grids.Grid:
        return grids.nasa_l3(resolution or "4km")


#: Copernicus datasets found to have no subset service in this session.
_NO_SUBSET_SERVICE: set[str] = set()


class CopernicusSource(DataSource, register=False):
    """Copernicus Marine products, as original files or as subsets.

    Settings:

    ``dataset_id``, ``dataset_version`` (optional)
        The dataset.
    ``filestamp``
        Local file-name template with ``{dtm}``.
    ``filestamp_format``
        :meth:`~pandas.Timestamp.strftime` format for ``{dtm}``, default
        ``%Y%m%d``.
    ``file_filter``
        strftime format of the server-side file filter, default
        ``filestamp_format``.  With ``method = "subset"`` it is used only for
        datasets without a subset service (see below).  It may contain
        wildcards, e.g.
        ``"SMOC_%Y%m%d_R*"`` for files whose names include a run date; the
        matching server file is then stored under the ``filestamp`` name.
    ``method``
        ``"files"`` (the default: download original files) or ``"subset"``
        (write one Zarr store per time step with
        :func:`seagrid.download.copernicus.subset`, using ``data_vars`` and
        ``depth_bounds``).  Some datasets have no subset service; for them
        ``"subset"`` reads the region from the original file matching
        ``file_filter`` over HTTP instead
        (:func:`seagrid.download.copernicus.read_box`), and
        :meth:`check_remote` lists the original files.
    ``username``, ``password``
        Optional, in ``.secrets.toml``; default the ``copernicusmarine
        login`` credentials.

    Any of ``dataset_id``, ``dataset_version``, ``filestamp_format`` and
    ``file_filter`` may be a table keyed by time type, for products with a
    separate dataset per time type::

        dataset_id = { daily = "..._P1D-m", monthly = "..._P1M-m" }

    Products whose variables are spread over several datasets (GlobColour)
    set ``one_var_per_file``, ``method = "subset"`` and ``variables``,
    which maps each seagrid name to ``[dataset group, name in the dataset]``;
    ``dataset_id`` (and ``dataset_version``) are then tables keyed by group,
    each a dataset ID or a table keyed by time type::

        variables = { chlor_a = ["plankton", "CHL"] }
        dataset_id = { plankton = { daily = "..._P1D", monthly = "..._P1M" } }

    ``filestamp`` may use ``{data_var}`` as well as ``{dtm}``.
    """

    def _per_timetype(self, key: str, timetype: str, default: Any = None) -> Any:
        """Return a setting that may be a table keyed by time type."""
        value = self.settings.get(key, default)
        if isinstance(value, Mapping):
            return value.get(timetype, default)
        return value

    def _variable(self, data_var: str | None) -> tuple[str, str] | None:
        """Return ``(dataset group, name in the dataset)`` from ``variables``.

        None if the source has no ``variables`` setting (one dataset).
        """
        table = self.settings.get("variables")
        if not table:
            return None
        dv = data_var or self.default_data_var
        if dv not in table or dv not in self.data_vars:
            raise ValueError(
                f"{self._label()} has no variable {dv!r}; "
                f"variables: {', '.join(self.data_vars)}"
            )
        group, name = table[dv]
        return str(group), str(name)

    def _dataset(
        self, timetype: str, data_var: str | None = None
    ) -> tuple[str, str | None]:
        """Return ``(dataset_id, dataset_version)`` for a time type (and variable)."""
        var = self._variable(data_var)

        def pick(key: str) -> Any:
            value = self.settings.get(key)
            if var is not None and isinstance(value, Mapping):
                value = value.get(var[0])
            if isinstance(value, Mapping):
                value = value.get(timetype)
            return value

        dataset_id = pick("dataset_id")
        if not dataset_id:
            if var is None:
                raise ValueError(f"{self.name} has no dataset_id for {timetype!r} data")
            ids = self.settings.get("dataset_id") or {}
            group = ids.get(var[0]) if isinstance(ids, Mapping) else None
            have = ", ".join(group) if isinstance(group, Mapping) else "none"
            raise ValueError(
                f"{self._label()} has no {timetype!r} "
                f"{data_var or self.default_data_var}; time types: {have}"
            )
        version = pick("dataset_version")
        return str(dataset_id), str(version) if version else None

    def _cache_var(self, data_var: str | None) -> str | None:
        """Return the name of *data_var* in the downloaded file."""
        var = self._variable(data_var) if data_var else None
        return var[1] if var else data_var

    def _subset_vars(self, data_var: str | None) -> list[str] | None:
        """Return the variables a subset request asks for."""
        if self.settings.get("variables") and self.one_var_per_file:
            return [str(self._cache_var(data_var or self.default_data_var))]
        return list(self.data_vars) or None

    def _stamp_format(self, timetype: str = "daily") -> str:
        return str(self._per_timetype("filestamp_format", timetype, "%Y%m%d"))

    def _filter_format(self, timetype: str) -> str:
        default = self._stamp_format(timetype)
        return str(self._per_timetype("file_filter", timetype, default))

    def _filter(self, dtm: pd.Timestamp, timetype: str = "daily") -> str:
        return f"*{dtm.strftime(self._filter_format(timetype))}*"

    def _credentials(self) -> tuple[str | None, str | None]:
        return download.copernicus.credentials(self.settings)

    def _filename(
        self,
        dtm: pd.Timestamp,
        data_var: str | None,
        timetype: str,
        resolution: str | None,
    ) -> str:
        return str(self.settings["filestamp"]).format(
            dtm=dtm.strftime(self._stamp_format(timetype)), data_var=data_var or ""
        )

    def _remote_url(
        self,
        dtm: pd.Timestamp,
        data_var: str | None,
        timetype: str,
        resolution: str | None,
    ) -> str:
        dataset_id, _ = self._dataset(timetype, data_var)
        if self.settings.get("method", "files") == "subset":
            return f"copernicusmarine://{dataset_id}?time={dtm.isoformat()}"
        return f"copernicusmarine://{dataset_id}/{self._filter(dtm, timetype)}"

    def _fetch(
        self,
        dtm: pd.Timestamp,
        data_var: str | None,
        timetype: str,
        resolution: str | None,
        dest: pathlib.Path,
    ) -> pathlib.Path:
        dataset_id, version = self._dataset(timetype, data_var)
        user, pwd = self._credentials()
        progress = bool(self.settings.get("progress", False))
        if self.settings.get("method", "files") == "subset":
            lat_bounds = lon_bounds = None
            if self._subset_download(timetype):
                lat_bounds, lon_bounds = self._download_bounds(resolution)
            if dataset_id not in _NO_SUBSET_SERVICE:
                depth = self.settings.get("depth_bounds")
                try:
                    return download.copernicus.subset(
                        dataset_id,
                        dest,
                        variables=self._subset_vars(data_var),
                        start=dtm,
                        lat_bounds=lat_bounds,
                        lon_bounds=lon_bounds,
                        depth_bounds=tuple(depth) if depth else None,
                        dataset_version=version,
                        coordinates_selection_method=str(
                            self.settings.get("coordinates_selection_method", "inside")
                        ),
                        username=user,
                        password=pwd,
                        force=True,
                        progress=progress,
                    )
                except download.copernicus.NoSubsetService:
                    self._note_no_subset(dataset_id)
            return download.copernicus.read_box(
                dataset_id,
                dest,
                filter=self._filter(dtm, timetype),
                variables=self._subset_vars(data_var),
                lat_bounds=lat_bounds,
                lon_bounds=lon_bounds,
                dataset_version=version,
                username=user,
                password=pwd,
                force=True,
            )
        files = download.copernicus.get_files(
            dataset_id,
            dest.parent,
            filter=self._filter(dtm, timetype),
            dataset_version=version,
            username=user,
            password=pwd,
            progress=progress,
        )
        if not dest.exists():
            wildcard = "*" in self._filter_format(timetype)
            if files and wildcard:
                # The server name differs from the local one (e.g. a run
                # date); keep the newest run and store it under dest.
                newest, *older = sorted(files, key=lambda p: p.name, reverse=True)
                newest.rename(dest)
                for path in older:
                    path.unlink(missing_ok=True)
            else:
                got = ", ".join(p.name for p in files)
                raise DownloadError(
                    f"{self.name}: expected {dest.name} but the server sent {got}; "
                    "check filestamp and file_filter in the settings"
                )
        return dest

    def _note_no_subset(self, dataset_id: str) -> None:
        """Remember (for this session) that *dataset_id* has no subset service."""
        _NO_SUBSET_SERVICE.add(dataset_id)
        log.info(
            "%s: %s has no subset service; reading regions from its original files",
            self.name,
            dataset_id,
        )

    def _can_subset_download(self, timetype: str) -> bool:
        """Only ``method = "subset"`` can ask the server for a region."""
        return self.settings.get("method", "files") == "subset"

    def _remote_exists(
        self,
        dtm: pd.Timestamp,
        data_var: str | None,
        timetype: str,
        resolution: str | None,
    ) -> bool:
        dataset_id, version = self._dataset(timetype, data_var)
        user, pwd = self._credentials()
        if (
            self.settings.get("method", "files") == "subset"
            and dataset_id not in _NO_SUBSET_SERVICE
        ):
            # What subset() downloads from; the original files may differ.
            names = self._subset_vars(data_var)
            full = self.grid(resolution, full=True)
            lat = float(np.nanmedian(np.asarray(full.lat)))
            lon = float(np.nanmedian(np.asarray(full.lon)))
            try:
                return download.copernicus.covers(
                    dataset_id,
                    dtm,
                    variable=names[0] if names else None,
                    point=(lat, lon),
                    dataset_version=version,
                    username=user,
                    password=pwd,
                )
            except download.copernicus.NoSubsetService:
                self._note_no_subset(dataset_id)
        return download.copernicus.exists(
            dataset_id,
            filter=self._filter(dtm, timetype),
            dataset_version=version,
            username=user,
            password=pwd,
        )


class OpendapSource(DataSource, register=False):
    """Datasets read over OPeNDAP and cached locally as netCDF or Zarr.

    Subclasses implement :meth:`_remote_url`.  Settings: ``opendap_engine``
    (``"netcdf4"``, the default, or ``"pydap"``).  With ``subset_download``
    only the cells inside :attr:`~DataSource.bbox` are fetched.
    """

    def _can_subset_download(self, timetype: str) -> bool:
        return True

    def _fetch_bounds(
        self, timetype: str, resolution: str | None
    ) -> tuple[tuple[float, float], tuple[float, float]] | None:
        """Return ``(lat_bounds, lon_bounds)`` to fetch, or None for everything."""
        if not self._subset_download(timetype):
            return None
        return self._download_bounds(resolution)

    def _fetch(
        self,
        dtm: pd.Timestamp,
        data_var: str | None,
        timetype: str,
        resolution: str | None,
        dest: pathlib.Path,
    ) -> pathlib.Path:
        bounds = self._fetch_bounds(timetype, resolution)
        result = opendap.retrieve(
            self._remote_url(dtm, data_var, timetype, resolution),
            dest,
            variables=[data_var] if data_var else None,
            engine=str(self.settings.get("opendap_engine", "netcdf4")),
            force=True,
            lat_bounds=bounds[0] if bounds else None,
            lon_bounds=bounds[1] if bounds else None,
        )
        assert isinstance(result, pathlib.Path)
        return result

    def _remote_exists(
        self,
        dtm: pd.Timestamp,
        data_var: str | None,
        timetype: str,
        resolution: str | None,
    ) -> bool:
        return http.remote_exists(
            self._remote_url(dtm, data_var, timetype, resolution) + ".dds"
        )


class HTTPSource(DataSource, register=False):
    """Files on a plain HTTP(S) server, located by URL templates.

    Settings: ``host``, ``remotedir`` and ``filename``, formatted with
    :func:`template_fields` (e.g. ``"/sst/{year}/{day_of_year:03}"``).

    If ``archive`` is set, the server has a ZIP archive of that name (also
    a template) in ``remotedir``; it is downloaded, extracted into the data
    directory and removed, and ``filename`` names the extracted member to
    open (e.g. one month of a climatology).
    """

    def _fields(
        self, dtm: pd.Timestamp, data_var: str | None, timetype: str
    ) -> dict[str, Any]:
        return template_fields(dtm, data_var=data_var, timetype=timetype)

    def _filename(
        self,
        dtm: pd.Timestamp,
        data_var: str | None,
        timetype: str,
        resolution: str | None,
    ) -> str:
        return str(self.settings["filename"]).format(
            **self._fields(dtm, data_var, timetype)
        )

    def _remote_name(
        self,
        dtm: pd.Timestamp,
        data_var: str | None,
        timetype: str,
        resolution: str | None,
    ) -> str:
        archive = self.settings.get("archive")
        if archive:
            return str(archive).format(**self._fields(dtm, data_var, timetype))
        return self._filename(dtm, data_var, timetype, resolution)

    def _remote_url(
        self,
        dtm: pd.Timestamp,
        data_var: str | None,
        timetype: str,
        resolution: str | None,
    ) -> str:
        fields = self._fields(dtm, data_var, timetype)
        host = str(self.settings["host"]).rstrip("/")
        remotedir = str(self.settings.get("remotedir", "")).format(**fields).strip("/")
        name = self._remote_name(dtm, data_var, timetype, resolution)
        return "/".join(p for p in (host, remotedir, name) if p)

    def _fetch(
        self,
        dtm: pd.Timestamp,
        data_var: str | None,
        timetype: str,
        resolution: str | None,
        dest: pathlib.Path,
    ) -> pathlib.Path:
        if not self.settings.get("archive"):
            return super()._fetch(dtm, data_var, timetype, resolution, dest)
        url = self._remote_url(dtm, data_var, timetype, resolution)
        zip_path = dest.parent / self._remote_name(dtm, data_var, timetype, resolution)
        http.fetch(
            url,
            zip_path,
            timeout=float(self.settings.get("timeout", 60)),
            progress=bool(self.settings.get("progress", False)),
            force=True,
        )
        extracted = http.extract_zip(zip_path, dest.parent)
        if not dest.exists():
            # Archives often keep their files in a sub-directory.
            match = [p for p in extracted if p.name == dest.name]
            if not match:
                names = ", ".join(sorted(p.name for p in extracted)[:5])
                raise DownloadError(
                    f"{self.name}: {zip_path.name} has no {dest.name} "
                    f"(it has {names}, ...); check filename in the settings"
                )
            for path in extracted:
                target = dest.parent / path.name
                if path != target:
                    path.replace(target)
        return dest


class LocalSource(DataSource, register=False):
    """Files on a local or mounted disk, located by templates; no download.

    Settings: ``datadir`` and ``filename``, formatted with
    :func:`template_fields` (``{year}``, ``{month:02}``, ``{timetype}``,
    ``{data_var}``, ...).  ``filename`` may contain ``*`` and ``?``
    wildcards; exactly one file must match.  :meth:`check_remote` reports
    whether the file exists, and a missing file raises
    :class:`FileNotFoundError` naming the path.
    """

    def _fields(
        self, dtm: pd.Timestamp, data_var: str | None, timetype: str
    ) -> dict[str, Any]:
        return template_fields(dtm, data_var=data_var, timetype=timetype)

    def _dir(
        self, dtm: pd.Timestamp, data_var: str | None, timetype: str
    ) -> pathlib.Path:
        return pathlib.Path(
            str(self.settings["datadir"]).format(
                **self._fields(dtm, data_var, timetype)
            )
        ).expanduser()

    def _pattern(self, dtm: pd.Timestamp, data_var: str | None, timetype: str) -> str:
        return str(self.settings["filename"]).format(
            **self._fields(dtm, data_var, timetype)
        )

    def _filename(
        self,
        dtm: pd.Timestamp,
        data_var: str | None,
        timetype: str,
        resolution: str | None,
    ) -> str:
        pattern = self._pattern(dtm, data_var, timetype)
        if not any(c in pattern for c in "*?["):
            return pattern
        found = sorted(self._dir(dtm, data_var, timetype).glob(pattern))
        if len(found) == 1:
            return found[0].name
        return pattern

    def local_path(
        self,
        dtm: DatetimeLike | None = None,
        data_var: str | None = None,
        *,
        timetype: str | None = None,
        resolution: str | None = None,
    ) -> pathlib.Path:
        """Return the path of the file of one time step (templated ``datadir``)."""
        dv, tt, res = self._args(data_var, timetype, resolution)
        ts = self._dtm(dtm, tt)
        if not self._is_native(tt):
            return self._derived_path(ts, dv, tt, res)
        return self._dir(ts, dv, tt) / self._filename(ts, dv, tt, res)

    def datadir(
        self, timetype: str | None = None, resolution: str | None = None
    ) -> pathlib.Path:
        """Return the fixed part of ``datadir`` (before the first template field)."""
        template = str(self.settings["datadir"]).split("{")[0]
        return pathlib.Path(template).expanduser()

    def geodir(self) -> pathlib.Path:
        """Return ``<basedatadir>/geo/<source>``: the data disk may be read-only."""
        if self.settings.get("geodir"):
            return pathlib.Path(str(self.settings["geodir"])).expanduser()
        base = pathlib.Path(str(self.settings["basedatadir"])).expanduser()
        sub = f"{self.name}_{self.variant}" if self.variant else self.name
        return base / "geo" / sub

    def _remote_url(
        self,
        dtm: pd.Timestamp,
        data_var: str | None,
        timetype: str,
        resolution: str | None,
    ) -> str:
        path = self._dir(dtm, data_var, timetype) / self._filename(
            dtm, data_var, timetype, resolution
        )
        return path.as_uri()

    def download(
        self,
        dtm: DatetimeLike | None = None,
        data_var: str | None = None,
        *,
        timetype: str | None = None,
        resolution: str | None = None,
        force: bool = False,
    ) -> pathlib.Path:
        """Return the local file; local sources have nothing to download.

        Raises
        ------
        FileNotFoundError
            If the file is not there.
        """
        dv, tt, res = self._args(data_var, timetype, resolution)
        if not self._is_native(tt):
            return super().download(dtm, dv, timetype=tt, resolution=res, force=force)
        path = self.local_path(dtm, dv, timetype=tt, resolution=res)
        if not path.is_file() and not path.is_dir():
            raise FileNotFoundError(
                f"{self.name} reads local files only and {path} does not exist; "
                f"set datadir in the [{self.name}] settings"
            )
        return path

    def _remote_exists(
        self,
        dtm: pd.Timestamp,
        data_var: str | None,
        timetype: str,
        resolution: str | None,
    ) -> bool:
        path = self._dir(dtm, data_var, timetype) / self._filename(
            dtm, data_var, timetype, resolution
        )
        return path.exists()


class EarthdataSource(HTTPSource, register=False):
    """Files in a NASA Earthdata archive (PO.DAAC, ...), located by templates.

    As :class:`HTTPSource`, but downloads with an Earthdata login
    (``~/.netrc`` or ``EARTHDATA_USERNAME``/``EARTHDATA_PASSWORD``) and checks
    availability in CMR.  Extra setting: ``short_name``, the CMR collection
    (e.g. ``"MUR25-JPL-L4-GLOB-v04.2"``).
    """

    def _fetch(
        self,
        dtm: pd.Timestamp,
        data_var: str | None,
        timetype: str,
        resolution: str | None,
        dest: pathlib.Path,
    ) -> pathlib.Path:
        return download.earthdata.fetch(
            self._remote_url(dtm, data_var, timetype, resolution),
            dest,
            timeout=float(self.settings.get("timeout", 60)),
            progress=bool(self.settings.get("progress", False)),
            force=True,
        )

    def _remote_exists(
        self,
        dtm: pd.Timestamp,
        data_var: str | None,
        timetype: str,
        resolution: str | None,
    ) -> bool:
        name = self._filename(dtm, data_var, timetype, resolution)
        start, end = timetypes.period(dtm, timetype)
        return download.earthdata.exists(
            str(self.settings["short_name"]), name, start, end
        )

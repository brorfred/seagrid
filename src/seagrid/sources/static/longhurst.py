"""Longhurst biogeographical provinces on any grid, in two versions.

``"2007"`` (the default): the 57 provinces of Longhurst (2007) on a 1/6°
grid (``Longhurst_Regions_2007.nc``).  ``"1995"``: the 54 "initial static
boundaries" (Longhurst 1995; 1998) as polygons, the Marine Regions v4
(2010) shapefile.  Using it warns, because its provinces and numbers differ.
"""

from __future__ import annotations

import json
import logging
import pathlib
import tempfile
import warnings
import zipfile
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr

from seagrid.download import http
from seagrid.download.errors import DownloadError
from seagrid.sources.base import add_history
from seagrid.sources.families import HTTPSource

__all__ = [
    "BASINS",
    "BIOMES",
    "PROVINCES",
    "PROVINCES_2007",
    "VERSIONS",
    "Longhurst",
    "check_version",
    "lookup",
    "province_table",
]

log = logging.getLogger(__name__)

#: Basin codes of ``basins`` (0: no province, i.e. land).
BASINS = {
    "Land": 0,
    "Arctic": 1,
    "Atlantic": 2,
    "Indian": 3,
    "Pacific": 4,
    "Southern": 5,
}
#: Biome codes of ``biomes`` (0: no province, i.e. land).
BIOMES = {"Land": 0, "Coastal": 1, "Polar": 2, "Trades": 3, "Westerlies": 4}

#: Province versions; 2007 is the default.
VERSIONS = ("2007", "1995")
DEFAULT_VERSION = "2007"

#: The 54 provinces of the 1995 version (the Marine Regions v4 (2010)
#: shapefile): ``(code, name, biome, basin)``.  Province numbers are the
#: positions in this table, from 1, in Longhurst's order.  Names and biomes
#: are those of the shapefile; basins are those of the 2007 table, whose
#: codes BPRL, NAST E, NAST W and HUMB are BPLR, NASE, NASW and CHIL here.
PROVINCES: tuple[tuple[str, str, str, str], ...] = (
    ("BPLR", "Boreal Polar Province (POLR)", "Polar", "Arctic"),
    ("ARCT", "Atlantic Arctic Province", "Polar", "Atlantic"),
    ("SARC", "Atlantic Subarctic Province", "Polar", "Atlantic"),
    ("NADR", "N. Atlantic Drift Province (WWDR)", "Westerlies", "Atlantic"),
    ("GFST", "Gulf Stream Province", "Westerlies", "Atlantic"),
    (
        "NASW",
        "N. Atlantic Subtropical Gyral Province (West) (STGW)",
        "Westerlies",
        "Atlantic",
    ),
    ("NATR", "N. Atlantic Tropical Gyral Province (TRPG)", "Trades", "Atlantic"),
    ("WTRA", "Western Tropical Atlantic Province", "Trades", "Atlantic"),
    ("ETRA", "Eastern Tropical Atlantic Province", "Trades", "Atlantic"),
    ("SATL", "South Atlantic Gyral Province (SATG)", "Trades", "Atlantic"),
    ("NECS", "NE Atlantic Shelves Province", "Coastal", "Atlantic"),
    ("CNRY", "Canary Coastal Province (EACB)", "Coastal", "Atlantic"),
    ("GUIN", "Guinea Current Coastal Province", "Coastal", "Atlantic"),
    ("GUIA", "Guianas Coastal Province", "Coastal", "Atlantic"),
    ("NWCS", "NW Atlantic Shelves Province", "Coastal", "Atlantic"),
    ("MEDI", "Mediterranean Sea, Black Sea Province", "Westerlies", "Atlantic"),
    ("CARB", "Caribbean Province", "Trades", "Atlantic"),
    (
        "NASE",
        "N. Atlantic Subtropical Gyral Province (East) (STGE)",
        "Westerlies",
        "Atlantic",
    ),
    ("BRAZ", "Brazil Current Coastal Province", "Coastal", "Atlantic"),
    ("FKLD", "SW Atlantic Shelves Province", "Coastal", "Atlantic"),
    ("BENG", "Benguela Current Coastal Province", "Coastal", "Atlantic"),
    ("MONS", "Indian Monsoon Gyres Province", "Trades", "Indian"),
    ("ISSG", "Indian S. Subtropical Gyre Province", "Trades", "Indian"),
    ("EAFR", "E. Africa Coastal Province", "Coastal", "Indian"),
    ("REDS", "Red Sea, Persian Gulf Province", "Coastal", "Indian"),
    ("ARAB", "NW Arabian Upwelling Province", "Coastal", "Indian"),
    ("INDE", "E. India Coastal Province", "Coastal", "Indian"),
    ("INDW", "W. India Coastal Province", "Coastal", "Indian"),
    ("AUSW", "Australia-Indonesia Coastal Province", "Coastal", "Indian"),
    ("BERS", "N. Pacific Epicontinental Province", "Polar", "Pacific"),
    ("PSAE", "Pacific Subarctic Gyres Province (East)", "Westerlies", "Pacific"),
    ("PSAW", "Pacific Subarctic Gyres Province (West)", "Westerlies", "Pacific"),
    ("KURO", "Kuroshio Current Province", "Westerlies", "Pacific"),
    ("NPPF", "N. Pacific Polar Front Province", "Westerlies", "Pacific"),
    ("NPSW", "N. Pacific Subtropical Gyre Province (West)", "Westerlies", "Pacific"),
    ("TASM", "Tasman Sea Province", "Westerlies", "Pacific"),
    ("SPSG", "S. Pacific Subtropical Gyre Province", "Westerlies", "Pacific"),
    ("NPTG", "N. Pacific Tropical Gyre Province", "Trades", "Pacific"),
    ("PNEC", "N. Pacific Equatorial Countercurrent Province", "Trades", "Pacific"),
    ("PEQD", "Pacific Equatorial Divergence Province", "Trades", "Pacific"),
    ("WARM", "W. Pacific Warm Pool Province", "Trades", "Pacific"),
    ("ARCH", "Archipelagic Deep Basins Province", "Trades", "Pacific"),
    ("ALSK", "Alaska Downwelling Coastal Province", "Coastal", "Pacific"),
    ("CCAL", "California Upwelling Coastal Province", "Coastal", "Pacific"),
    ("CAMR", "Central American Coastal Province", "Coastal", "Pacific"),
    ("CHIL", "Chile-Peru Current Coastal Province", "Coastal", "Pacific"),
    ("CHIN", "China Sea Coastal Province", "Coastal", "Pacific"),
    ("SUND", "Sunda-Arafura Shelves Province", "Coastal", "Pacific"),
    ("AUSE", "East Australian Coastal Province", "Coastal", "Pacific"),
    ("NEWZ", "New Zealand Coastal Province", "Coastal", "Pacific"),
    ("SSTC", "S. Subtropical Convergence Province", "Westerlies", "Southern"),
    ("SANT", "Subantarctic Province", "Westerlies", "Southern"),
    ("ANTA", "Antarctic Province", "Polar", "Southern"),
    ("APLR", "Austral Polar Province", "Polar", "Southern"),
)

#: The 57 provinces of the 2007 version, ``(code, name, biome, basin)``, in
#: the order of their numbers (from 1), as in the 2.x province table.  In
#: ``Longhurst_Regions_2007.nc`` they are the codes 1-22, 30-37, 50-72 and
#: 80-83 in this order; 0 and 99 are land.
PROVINCES_2007: tuple[tuple[str, str, str, str], ...] = (
    ("BPRL", "Boreal Polar Province", "Polar", "Arctic"),
    ("ARCT", "Atlantic Arctic Province", "Polar", "Atlantic"),
    ("SARC", "Atlantic Subarctic Province", "Polar", "Atlantic"),
    ("NADR", "N. Atlantic Drift Province", "Westerlies", "Atlantic"),
    ("GFST", "Gulf Stream Province", "Westerlies", "Atlantic"),
    (
        "NAST W",
        "N. Atlantic Subtropical Gyre Province (West)",
        "Westerlies",
        "Atlantic",
    ),
    ("NATR", "N. Atlantic Tropical Gyre Province", "Trades", "Atlantic"),
    ("WTRA", "Western Tropical Atlantic Province", "Trades", "Atlantic"),
    ("ETRA", "Eastern Tropical Atlantic Province", "Trades", "Atlantic"),
    ("SATL", "South Atlantic Gyre Province", "Trades", "Atlantic"),
    ("NECS", "NE Atlantic Shelves Province", "Coastal", "Atlantic"),
    ("CNRY", "Canary Coastal Province", "Coastal", "Atlantic"),
    ("GUIN", "Guinea Current Coastal Province", "Coastal", "Atlantic"),
    ("GUIA", "Guianas Coastal Province", "Coastal", "Atlantic"),
    ("NWCS", "NW Atlantic Shelves Province", "Coastal", "Atlantic"),
    ("MEDI", "Mediterranean Sea", "Westerlies", "Atlantic"),
    ("CARB", "Caribbean Province", "Trades", "Atlantic"),
    (
        "NAST E",
        "N. Atlantic Subtropical Gyre Province (East)",
        "Westerlies",
        "Atlantic",
    ),
    ("CHSB", "Chesapeake Bay Province", "Coastal", "Atlantic"),
    ("BRAZ", "Brazil Current Coastal Province", "Coastal", "Atlantic"),
    ("FKLD", "SW Atlantic Shelves Province", "Coastal", "Atlantic"),
    ("BENG", "Benguela Current Coastal Province", "Coastal", "Atlantic"),
    ("MONS", "Indian Monsoon Gyres Province", "Trades", "Indian"),
    ("ISSG", "Indian S. Subtropical Gyre Province", "Trades", "Indian"),
    ("EAFR", "E. Africa Coastal Province", "Coastal", "Indian"),
    ("REDS", "Red Sea, Persian Gulf Province", "Coastal", "Indian"),
    ("ARAB", "NW Arabian Upwelling Province", "Coastal", "Indian"),
    ("INDE", "E. India Coastal Province", "Coastal", "Indian"),
    ("INDW", "W. India Coastal Province", "Coastal", "Indian"),
    ("AUSW", "Australia-Indonesia Coastal Province", "Coastal", "Indian"),
    ("BERS", "N. Pacific Epicontinental Province", "Polar", "Pacific"),
    ("PSAE", "Pacific Subarctic Gyres Province (East)", "Westerlies", "Pacific"),
    ("PSAW", "Pacific Subarctic Gyres Province (West)", "Westerlies", "Pacific"),
    ("KURO", "Kuroshio Current Province", "Westerlies", "Pacific"),
    ("NPPF", "N. Pacific Polar Front Province", "Westerlies", "Pacific"),
    ("NPSE", "N. Pacific Subtropical Gyre Province (East)", "Westerlies", "Pacific"),
    ("NPSW", "N. Pacific Subtropical Gyre Province (West)", "Westerlies", "Pacific"),
    ("OCAL", "Offshore California Current Province", "Westerlies", "Pacific"),
    ("TASM", "Tasman Sea Province", "Westerlies", "Pacific"),
    ("SPSG", "South Pacific Gyre Province", "Trades", "Pacific"),
    ("NPTG", "N. Pacific Tropical Gyre Province", "Trades", "Pacific"),
    ("PNEC", "N. Pacific Equatorial Countercurrent Province", "Trades", "Pacific"),
    ("PEQD", "Pacific Equatorial Divergence Province", "Trades", "Pacific"),
    ("WARM", "W. Pacific Warm Pool Province", "Trades", "Pacific"),
    ("ARCH", "Archipelagic Deep Basins Province", "Trades", "Pacific"),
    ("ALSK", "Alaska Downwelling Coastal Province", "Coastal", "Pacific"),
    ("CCAL", "California Upwelling Coastal Province", "Coastal", "Pacific"),
    ("CAMR", "Central American Coastal Province", "Coastal", "Pacific"),
    ("HUMB", "Chile-Peru Current Coastal Province", "Coastal", "Pacific"),
    ("CHIN", "China Sea Coastal Province", "Coastal", "Pacific"),
    ("SUND", "Sunda-Arafura Shelves Province", "Coastal", "Pacific"),
    ("AUSE", "East Australian Coastal Province", "Coastal", "Pacific"),
    ("NEWZ", "New Zealand Coastal Province", "Coastal", "Pacific"),
    ("SSTC", "S. Subtropical Convergence Province", "Westerlies", "Southern"),
    ("SANT", "Subantarctic Province", "Westerlies", "Southern"),
    ("ANTA", "Antarctic Province", "Polar", "Southern"),
    ("APLR", "Austral Polar Province", "Polar", "Southern"),
)

#: Codes of the 2007 provinces in ``Longhurst_Regions_2007.nc``, in table order.
RAW_CODES_2007 = np.r_[1:23, 30:38, 50:73, 80:84]

_CODES_1995 = {code: n for n, (code, *_) in enumerate(PROVINCES, 1)}


def check_version(version: str | None) -> str:
    """Return *version* as ``"2007"`` or ``"1995"``; None is the default, 2007.

    Raises
    ------
    ValueError
        For any other version.

    Examples
    --------
    >>> check_version(None), check_version(1995)
    ('2007', '1995')
    """
    version = DEFAULT_VERSION if version is None else str(version)
    if version not in VERSIONS:
        raise ValueError(
            f"Longhurst version must be one of {VERSIONS}, not {version!r}"
        )
    return version


def warn_1995(stacklevel: int = 3) -> None:
    """Warn that the 1995 provinces are used."""
    warnings.warn(
        "Longhurst 1995 provinces: the 54 initial static boundaries (Marine "
        "Regions v4 shapefile).  Their provinces and numbers differ from the "
        "2007 version (57 provinces, the default).",
        UserWarning,
        stacklevel=stacklevel,
    )


def province_table(version: str | None = None) -> pd.DataFrame:
    """Return the provinces with their numbers, biomes and basins.

    Parameters
    ----------
    version : {"2007", "1995"}, optional
        Default ``"2007"``.

    Returns
    -------
    pandas.DataFrame
        Columns ``ID`` (province number, as in ``regions``), ``Code``,
        ``Province``, ``Biome``, ``Basin``, ``biome_id`` and ``basin_id``
        (the codes in :data:`BIOMES` and :data:`BASINS`).

    Examples
    --------
    >>> table = province_table()
    >>> len(table), table.loc[table.Code == "NADR", "ID"].item()
    (57, 4)
    >>> len(province_table("1995"))
    54
    """
    rows = PROVINCES_2007 if check_version(version) == "2007" else PROVINCES
    df = pd.DataFrame(rows, columns=["Code", "Province", "Biome", "Basin"])
    df.insert(0, "ID", np.arange(1, len(df) + 1))
    df["biome_id"] = df["Biome"].map(BIOMES)
    df["basin_id"] = df["Basin"].map(BASINS)
    return df


def lookup(provinces: np.ndarray, kind: str, version: str | None = None) -> np.ndarray:
    """Map province numbers to biome or basin codes (0 stays 0).

    Parameters
    ----------
    provinces : numpy.ndarray
        Province numbers (0 for none).
    kind : {"biome", "basin"}
    version : {"2007", "1995"}, optional
        Version of the province numbers.  Default ``"2007"``.

    Returns
    -------
    numpy.ndarray
        int16, the shape of *provinces*.
    """
    table = province_table(version)
    lut = np.zeros(len(table) + 1, dtype="int16")
    lut[table["ID"].to_numpy()] = table[f"{kind}_id"].to_numpy()
    return lut[np.asarray(provinces, dtype="int64")]


def regions_2007(raw: np.ndarray) -> np.ndarray:
    """Return 2007 province numbers from the codes of ``Longhurst_Regions_2007.nc``.

    Examples
    --------
    >>> regions_2007(np.array([0, 1, 22, 30, 50, 83, 99])).tolist()
    [0, 1, 22, 23, 31, 57, 0]
    """
    lut = np.zeros(int(RAW_CODES_2007.max()) + 1, dtype="int16")
    lut[RAW_CODES_2007] = np.arange(1, RAW_CODES_2007.size + 1)
    raw = np.asarray(raw, dtype="int64")
    ok = (raw >= 0) & (raw < lut.size)
    return np.where(ok, lut[np.clip(raw, 0, lut.size - 1)], 0).astype("int16")


def _read_geojson(path: pathlib.Path) -> list[Any]:
    """Return the 1995 province polygons in the order of :data:`PROVINCES`."""
    from shapely.geometry import shape
    from shapely.validation import make_valid

    features = json.loads(path.read_text())["features"]
    found: dict[str, Any] = {}
    for feat in features:
        props = {k.lower(): v for k, v in feat["properties"].items()}
        found[str(props["provcode"]).strip()] = make_valid(shape(feat["geometry"]))
    missing = sorted(set(_CODES_1995) - set(found))
    if missing:
        raise ValueError(f"{path} lacks the provinces {', '.join(missing)}")
    return [found[code] for code, *_ in PROVINCES]


def shapefile_to_geojson(zip_path: pathlib.Path, dest: pathlib.Path) -> pathlib.Path:
    """Convert the zipped Longhurst shapefile (the SAERI copy) to GeoJSON.

    Parameters
    ----------
    zip_path : pathlib.Path
        ZIP with the ``.shp``, ``.shx`` and ``.dbf`` of the provinces.
    dest : pathlib.Path
        GeoJSON file to write, with ``ProvCode`` and ``ProvDescr``.

    Returns
    -------
    pathlib.Path
        *dest*.
    """
    import shapefile  # pyshp

    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(zip_path) as zf:
        zf.extractall(tmp)
        shp = next(pathlib.Path(tmp).rglob("*.shp"))
        with shapefile.Reader(str(shp.with_suffix(""))) as reader:
            features = [
                {
                    "type": "Feature",
                    "properties": rec.record.as_dict(),
                    "geometry": rec.shape.__geo_interface__,
                }
                for rec in reader.shapeRecords()
            ]
    dest.write_text(json.dumps({"type": "FeatureCollection", "features": features}))
    return dest


class Longhurst(HTTPSource):
    """Longhurst biogeographical provinces, with biomes and basins.

    Two versions, chosen as variants:

    - ``get_source("longhurst")``: the 2007 version, 57 provinces on a 1/6°
      grid, from ``Longhurst_Regions_2007.nc`` in ``datadir``.  Its last
      known server (``url``) is gone and no other is known, so the file
      must be copied there by hand.
    - ``get_source("longhurst", variant="1995")``: the 54 initial static
      boundaries as polygons, downloaded once as GeoJSON from the Marine
      Regions WFS (``url``) or, if that fails, as the same shapefile from
      SAERI (``mirror``).  Using it warns.

    :meth:`open_dataset` returns ``regions`` (province number, see
    :func:`province_table`; 0 on land), ``biomes`` and ``basins`` (see
    :data:`BIOMES`, :data:`BASINS`) on the 1/6° grid, and
    :meth:`regions_on` puts the provinces on any grid.  Every source has
    ``longhurst_provinces()``, ``longhurst_biomes()`` and
    ``longhurst_basins()`` on its own grid.  Static.

    Settings section ``[longhurst]``: ``version``, ``url``, ``mirror``,
    ``filename``, ``grid``, and ``[longhurst.variants.1995]``.

    Examples
    --------
    >>> import seagrid
    >>> seagrid.get_source("longhurst").filename()
    'Longhurst_Regions_2007.nc'
    >>> seagrid.get_source("longhurst", variant="1995").filename()
    'longhurst_v4_2010.geojson'
    """

    name = "longhurst"
    title = "Longhurst biogeographical provinces"
    family = "static"
    default_timetype = "static"
    default_data_var = "regions"

    @property
    def version(self) -> str:
        """``"2007"`` or ``"1995"``, from the ``version`` setting."""
        return check_version(self.settings.get("version"))

    def table(self) -> pd.DataFrame:
        """Return :func:`province_table` of this version."""
        return province_table(self.version)

    def read_definitions(self) -> pd.DataFrame:
        """Return the province table (the 2.x name of :meth:`table`)."""
        return self.table()

    # -- download --------------------------------------------------------------------

    def _remote_url(
        self,
        dtm: pd.Timestamp,
        data_var: str | None,
        timetype: str,
        resolution: str | None,
    ) -> str:
        return str(self.settings.get("url") or "")

    def _fetch(
        self,
        dtm: pd.Timestamp,
        data_var: str | None,
        timetype: str,
        resolution: str | None,
        dest: pathlib.Path,
    ) -> pathlib.Path:
        url = self.settings.get("url")
        timeout = float(self.settings.get("timeout", 120))
        try:
            if not url:
                raise DownloadError("no url is set")
            return http.fetch(str(url), dest, timeout=timeout)
        except DownloadError as err:
            mirror = self.settings.get("mirror")
            if not mirror:
                raise FileNotFoundError(
                    f"Longhurst {self.version} could not be downloaded ({err}).  "
                    f"Copy {dest.name} to {dest.parent}, set [longhurst] url, or "
                    'use version="1995" (the 54 polygons of Marine Regions).'
                ) from err
            log.warning("longhurst: %s; using the mirror %s", err, mirror)
        zip_path = dest.with_suffix(".zip")
        http.fetch(str(mirror), zip_path, timeout=timeout)
        try:
            return shapefile_to_geojson(zip_path, dest)
        finally:
            zip_path.unlink(missing_ok=True)

    def _remote_exists(
        self,
        dtm: pd.Timestamp,
        data_var: str | None,
        timetype: str,
        resolution: str | None,
    ) -> bool:
        url = self.settings.get("url")
        if not url:
            return False
        if self.version == "2007":
            return http.remote_exists(str(url))
        # A WFS GetFeature answers HEAD with the whole query; ask for one
        # feature instead.
        session = http.default_session()
        try:
            resp = session.get(
                f"{url}&count=1", timeout=float(self.settings.get("timeout", 60))
            )
        except OSError:
            return False
        return resp.ok and '"features"' in resp.text

    # -- provinces -------------------------------------------------------------------

    def polygons(self) -> list[Any]:
        """Return the 54 polygons of the 1995 version, in :data:`PROVINCES` order.

        Downloads the GeoJSON on first use.

        Returns
        -------
        list of shapely geometries

        Raises
        ------
        ValueError
            For the 2007 version, which is a grid.
        """
        if self.version != "1995":
            raise ValueError(
                "the 2007 Longhurst provinces are a grid; polygons() needs "
                'get_source("longhurst", variant="1995")'
            )
        if "_polygons" not in self.__dict__:
            path = self.download(None)
            self.__dict__["_polygons"] = _read_geojson(path)
        return self.__dict__["_polygons"]

    def _grid_regions(self) -> xr.DataArray:
        """Return the 2007 province numbers on their own 1/6° grid (lat ascending)."""
        if "_regions" not in self.__dict__:
            path = self.download(None)
            with xr.open_dataset(path) as raw:
                regs = raw["regs"].load()
            regs = regs.sortby("lat").sortby("lon")
            self.__dict__["_regions"] = regs.copy(data=regions_2007(regs.values))
        return self.__dict__["_regions"]

    def regions_on(self, grid: Any) -> np.ndarray:
        """Return the province number of every cell of *grid* (0 outside them).

        1995: the polygon that contains the cell centre.  2007: the 1/6°
        cell nearest to the cell centre.  No warning, no filling of coastal
        cells (see ``DataSource.longhurst_provinces``).

        Parameters
        ----------
        grid : Grid or anything :func:`seagrid.grids.as_grid` accepts

        Returns
        -------
        numpy.ndarray
            int16 on *grid*.
        """
        from seagrid import geospatial

        if self.version == "1995":
            return np.asarray(geospatial.rasterize(self.polygons(), grid))
        regs = self._grid_regions()
        return geospatial.sample_nearest(
            regs.values, regs["lat"].values, regs["lon"].values, grid
        ).astype("int16")

    def _open_file(self, path: pathlib.Path, **xr_kwargs: Any) -> xr.Dataset:
        if self.version == "1995":
            warn_1995(stacklevel=4)
        grid = self.grid(full=True)
        regions = self.regions_on(grid)
        version = self.version
        ds = xr.Dataset(coords=grid.coords, attrs={"longhurst_version": version})
        ds["regions"] = (grid.dims, regions, {"long_name": "Longhurst province"})
        ds["biomes"] = (
            grid.dims,
            lookup(regions, "biome", version),
            {"long_name": "biome"},
        )
        ds["basins"] = (
            grid.dims,
            lookup(regions, "basin", version),
            {"long_name": "basin"},
        )
        return ds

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
        how = "polygons rasterised" if self.version == "1995" else "grid read"
        return add_history(ds, f"Longhurst {self.version} provinces ({how})")

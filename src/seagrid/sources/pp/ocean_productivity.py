"""Net primary production from the Oregon State Ocean Productivity site.

Monthly depth-integrated NPP (mg C m-2 d-1) on the 1/6° NASA grid from four
models (VGPM, Eppley-VGPM, CbPM and CAFE), each from MODIS-Aqua (the
default) or SeaWiFS (variant ``"seawifs"``), release R2022.  The files are
gzipped HDF4 and are kept as downloaded; :func:`read_hdf_gz` reads them
without pyhdf.
"""

from __future__ import annotations

import gzip
import pathlib
import struct
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr

from seagrid.sources.base import add_history
from seagrid.sources.families import HTTPSource

__all__ = ["CAFE", "CbPM", "Eppley", "OceanProductivity", "VGPM", "read_hdf_gz"]

#: Magic number at the start of an HDF4 file.
HDF4_MAGIC = b"\x0e\x03\x13\x01"
#: HDF4 tag of a scientific data set's data.
TAG_SD = 702
#: Fill value of the Ocean Productivity files.
FILL = -9999.0


def _sds_blocks(data: bytes) -> list[tuple[int, int]]:
    """Return ``(offset, length)`` of every scientific data block of an HDF4 file."""
    if data[:4] != HDF4_MAGIC:
        raise ValueError("not an HDF4 file")
    blocks = []
    offset = 4
    while offset:
        ndd, offset_next = struct.unpack(">HI", data[offset : offset + 6])
        for k in range(ndd):
            start = offset + 6 + 12 * k
            tag, _, off, length = struct.unpack(">HHII", data[start : start + 12])
            if tag == TAG_SD:
                blocks.append((off, length))
        offset = offset_next
    return blocks


def read_hdf_gz(path: str | pathlib.Path, data_var: str = "npp") -> xr.Dataset:
    """Read a gzipped Ocean Productivity HDF4 file without pyhdf.

    The files hold one uncompressed big-endian float32 scientific data set,
    north up, twice as many columns as rows, with fill value -9999.  The
    HDF4 data descriptor blocks are parsed directly.

    Parameters
    ----------
    path : str or pathlib.Path
        A ``.hdf.gz`` (or uncompressed ``.hdf``) file.
    data_var : str, optional
        Name of the returned variable.  Default ``"npp"``.

    Returns
    -------
    xarray.Dataset
        *data_var* on ``y``/``x`` in file order (north up), NaN where
        missing.

    Raises
    ------
    ValueError
        If the file is not HDF4 or does not hold exactly one float32 data set
        of that shape (read such files with
        :func:`seagrid.sources.pp.cafe.read_hdf4`, which uses pyhdf).

    Examples
    --------
    >>> import gzip, struct, tempfile, pathlib
    >>> raw = np.arange(8, dtype=">f4").tobytes()
    >>> dd = struct.pack(">HI", 1, 0) + struct.pack(">HHII", 702, 2, 22, len(raw))
    >>> path = pathlib.Path(tempfile.mkdtemp()) / "x.hdf.gz"
    >>> _ = path.write_bytes(gzip.compress(HDF4_MAGIC + dd + raw))
    >>> read_hdf_gz(path)["npp"].shape
    (2, 4)
    """
    path = pathlib.Path(path)
    raw = path.read_bytes()
    if path.suffix == ".gz":
        raw = gzip.decompress(raw)
    blocks = _sds_blocks(raw)
    if len(blocks) != 1:
        raise ValueError(f"{path.name}: expected one data set, found {len(blocks)}")
    offset, length = blocks[0]
    ny = int(round(np.sqrt(length / 8)))
    if ny * 2 * ny * 4 != length:
        raise ValueError(f"{path.name}: {length} bytes is not a 1:2 float32 grid")
    data = np.frombuffer(raw[offset : offset + length], ">f4").reshape(ny, 2 * ny)
    data = data.astype("float64")
    data[data <= FILL] = np.nan
    return xr.Dataset({data_var: (("y", "x"), data)})


class OceanProductivity(HTTPSource, register=False):
    """A monthly NPP product of the Oregon State Ocean Productivity site.

    Settings: ``host``, ``remotedir`` and ``filename`` (the server's
    ``<prefix>.<year><day of year>.hdf.gz``).  The ``seawifs`` variant has
    its own ``remotedir``, time range and ``datadir``.  Files are stored as
    downloaded and opened with :func:`read_hdf_gz`; :meth:`open_dataset`
    returns ``npp`` (mg C m-2 d-1) with latitude ascending.
    """

    family = "pp"
    default_timetype = "monthly"
    default_data_var = "npp"

    def _open_file(self, path: pathlib.Path, **xr_kwargs: Any) -> xr.Dataset:
        if path.suffix == ".nc":  # converted by seagrid < 2.6
            return super()._open_file(path, **xr_kwargs)
        return read_hdf_gz(path, self.default_data_var or "npp")

    def _postprocess(
        self,
        ds: xr.Dataset,
        *,
        dtm: pd.Timestamp,
        data_var: str | None,
        timetype: str,
        resolution: str | None,
    ) -> xr.Dataset:
        if "y" in ds.dims:
            grid = self.grid(resolution, full=True)
            ds = ds.isel(y=slice(None, None, -1)).rename({"y": "lat", "x": "lon"})
            ds = ds.assign_coords(lat=grid.lat, lon=grid.lon)
            add_history(ds, "read from HDF4; flipped to latitude ascending")
        ds["npp"].attrs.update(
            units="mg C m-2 d-1", long_name=f"net primary production, {self.title}"
        )
        return super()._postprocess(
            ds, dtm=dtm, data_var=data_var, timetype=timetype, resolution=resolution
        )


class VGPM(OceanProductivity):
    """Standard VGPM net primary production, monthly, 1/6°.

    Behrenfeld and Falkowski (1997), doi:10.4319/lo.1997.42.1.0001.
    Settings section ``[vgpm]``; variant ``"seawifs"`` for SeaWiFS.

    Examples
    --------
    >>> import seagrid
    >>> seagrid.get_source("vgpm").filename("2010-02-15")
    'vgpm.2010032.hdf.gz'
    """

    name = "vgpm"
    title = "Standard VGPM net primary production, R2022 (Oregon State)"


class Eppley(OceanProductivity):
    """Eppley-VGPM net primary production, monthly, 1/6°.

    The VGPM with the temperature dependence of Eppley (1972).  Settings
    section ``[eppley]``; variant ``"seawifs"`` for SeaWiFS.

    Examples
    --------
    >>> import seagrid
    >>> seagrid.get_source("eppley").filename("2010-02-15")
    'eppley.2010032.hdf.gz'
    """

    name = "eppley"
    aliases = ("eppley_vgpm",)
    title = "Eppley-VGPM net primary production, R2022 (Oregon State)"


class CbPM(OceanProductivity):
    """Carbon-based productivity model (CbPM), monthly, 1/6°.

    Westberry et al. (2008), doi:10.1029/2007GB003078.  Settings section
    ``[cbpm]``; variant ``"seawifs"`` for SeaWiFS.

    Examples
    --------
    >>> import seagrid
    >>> seagrid.get_source("cbpm").filename("2010-02-15")
    'cbpm.2010032.hdf.gz'
    """

    name = "cbpm"
    title = "CbPM net primary production, R2022 (Oregon State)"


class CAFE(OceanProductivity):
    """CAFE net primary production, monthly, 1/6°.

    Silsbe et al. (2016), doi:10.1002/2016GB005521.  Settings section
    ``[cafe]``; variant ``"seawifs"`` for SeaWiFS.

    Examples
    --------
    >>> import seagrid
    >>> seagrid.get_source("cafe").filename("2020-02-15")
    'cafe.2020032.hdf.gz'
    """

    name = "cafe"
    title = "CAFE net primary production, R2022 (Oregon State)"

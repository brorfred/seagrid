"""HDF4 reader of the Oregon State Ocean Productivity files (pyhdf).

The CAFE source is :class:`seagrid.sources.pp.ocean_productivity.CAFE`; it is
imported here so that ``from seagrid.sources.pp.cafe import CAFE`` keeps working.
"""

from __future__ import annotations

import pathlib

import numpy as np
import xarray as xr

from seagrid.sources.pp.ocean_productivity import CAFE

__all__ = ["CAFE", "read_hdf4"]


def read_hdf4(path: pathlib.Path) -> xr.Dataset:
    """Read an Ocean Productivity HDF4 file, applying scale, offset and fill.

    Parameters
    ----------
    path : pathlib.Path

    Returns
    -------
    xarray.Dataset
        Variables on ``y``/``x`` in file order (north up).
    """
    try:
        from pyhdf.SD import SD, SDC
    except ImportError as err:  # a clean install
        from seagrid.download.optional import missing

        raise missing("pyhdf") from err

    hdf = SD(str(path), SDC.READ)
    try:
        data_vars = {}
        for name in hdf.datasets():
            sds = hdf.select(name)
            attrs = dict(sds.attributes())
            data = np.asarray(sds[:], dtype="float64")
            scale = attrs.pop("scale_factor", 1.0)
            offset = attrs.pop("add_offset", 0.0)
            fill = attrs.pop("Hole Value", None)
            if fill is not None:
                data = np.where(data == fill, np.nan, data)
            data_vars[name] = xr.Variable(
                ("y", "x"), data * scale + offset, attrs=attrs
            )
        return xr.Dataset(data_vars, attrs=dict(hdf.attributes()))
    finally:
        hdf.end()

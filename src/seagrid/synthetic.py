"""Synthetic 2.x-style data source, for tests and examples.

A cosine-of-latitude SST field on a 2° global grid, with the 2.x module
interface (``setup_grid``, ``open_dataset``), so that code written for 2.x
modules (such as :class:`seagrid.match.Match`) can be tested without data.
"""

import numpy as np
import pandas as pd
import pyresample as pr
import xarray as xr

__seagrid_data_source__ = True
dtm_min = "1998-01-01"
dtm_max = "2020-12-31"
dtm_freq = "1D"
dtm_vec = pd.date_range(dtm_min, dtm_max, freq="MS")

data_vars = [
    "lats",
    "lons",
    "sst",
]


def vprint(text):
    """Print text to stdout.

    Parameters
    ----------
    text : str
        Text to print.
    """
    print(text)


def setup_grid():
    """Create a pyresample grid for the synthetic data source.

    Returns
    -------
    pyresample.geometry.GridDefinition
        Grid with ``ivec``, ``jvec``, ``iarr``, and ``jarr`` attributes.
    """
    ds = open_dataset()
    grid = pr.geometry.GridDefinition(lons=ds.lons.data, lats=ds.lats.data)
    grid.ivec = np.arange(grid.shape[1])
    grid.jvec = np.arange(grid.shape[0])
    grid.iarr, grid.jarr = np.meshgrid(grid.ivec, grid.jvec)
    return grid


def open_dataset(dtm="2010-01-01", data_var="sst"):
    """Generate a synthetic xarray Dataset.

    Creates a 2-degree global grid with an SST field that varies as
    ``20 * cos(latitude)``.

    Parameters
    ----------
    dtm : str or datetime-like, optional
        Date for the dataset (unused, kept for interface compatibility).
    data_var : str, optional
        Data variable name (unused, kept for interface compatibility).

    Returns
    -------
    xarray.Dataset
        Dataset with ``sst``, ``lons``, and ``lats`` variables on a
        (lat, lon) grid.
    """
    lat = np.arange(-90, 90, 2)
    lon = np.arange(-180, 180, 2)
    lons, lats = np.meshgrid(lon, lat)
    sst = np.cos(np.deg2rad(lat)) * 20
    sst = sst[:, None] + lon * 0
    return xr.Dataset(
        {
            "sst": (("lat", "lon"), sst),
            "lons": (("lat", "lon"), lons),
            "lats": (("lat", "lon"), lats),
        },
        coords={"lat": lat, "lon": lon},
    )

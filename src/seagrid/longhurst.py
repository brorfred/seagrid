"""Longhurst biogeographical provinces (2007, or the 1995 polygons), as a module.

Every member of :class:`seagrid.sources.static.longhurst.Longhurst` is
available as a module attribute::

    from seagrid import longhurst, modis

    ds = longhurst.open_dataset()           # 2007: regions, biomes, basins on 1/6°
    table = longhurst.province_table()      # ID, Code, Province, Biome, Basin
    regions = longhurst.resample(modis.grid("9km"))
    old = longhurst.source(variant="1995")  # the 54 polygons (warns)

On any source's own grid, use its methods instead (cached)::

    modis.longhurst_provinces(), modis.longhurst_biomes(), modis.longhurst_basins()
    modis.longhurst_provinces(version="1995")

See :mod:`seagrid.sources.module`.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from seagrid.sources.module import bind
from seagrid.sources.static.longhurst import (  # noqa: F401
    BASINS,
    BIOMES,
    PROVINCES,
    PROVINCES_2007,
    VERSIONS,
    lookup,
    province_table,
)

__all__ = ["province_table", "resample", "source"]

__getattr__, __dir__, source = bind(
    "longhurst",
    extra=(
        "BASINS",
        "BIOMES",
        "PROVINCES",
        "PROVINCES_2007",
        "VERSIONS",
        "lookup",
        "province_table",
        "resample",
    ),
)


def resample(
    grid: Any, data_var: str = "regions", version: str | None = None
) -> np.ndarray:
    """Return a Longhurst field on any grid.

    Parameters
    ----------
    grid : seagrid.grids.Grid or anything :func:`seagrid.grids.as_grid` accepts
        Target grid.
    data_var : {"regions", "biomes", "basins"}, optional
        Field.  Default ``"regions"``.
    version : {"2007", "1995"}, optional
        Default ``"2007"``; ``"1995"`` warns.

    Returns
    -------
    numpy.ndarray
        int16 on *grid*; 0 outside every province (no filling of coastal
        cells; a source's ``longhurst_provinces()`` fills them).
    """
    from seagrid.sources.registry import get_source
    from seagrid.sources.static.longhurst import Longhurst, check_version, warn_1995

    ver = check_version(version)
    if data_var not in ("regions", "biomes", "basins"):
        raise ValueError(f"data_var must be regions, biomes or basins: {data_var!r}")
    if ver == "1995":
        warn_1995()
    src = get_source("longhurst", variant=None if ver == "2007" else ver)
    assert isinstance(src, Longhurst)
    regions = src.regions_on(grid)
    if data_var == "regions":
        return regions
    return lookup(regions, data_var[:-1], ver)

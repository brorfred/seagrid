"""Horizontal grid definitions for every seagrid data source.

:class:`Grid` is the single grid type in seagrid.  It holds the cell-centre
coordinates, computes cell metrics, and gives pyresample geometries for
resampling.  Grids are built with the factories in this package rather than
by hand.

Examples
--------
>>> from seagrid import grids
>>> g = grids.nasa_l3("9km")
>>> g.shape, g.is_regular
((2160, 4320), True)
>>> g.subset(lat_bounds=(30, 60), lon_bounds=(-40, 0)).shape
(360, 480)
"""

from seagrid.grids import metrics
from seagrid.grids.factories import (
    NAMED_GRIDS,
    NASA_L3_COLUMNS,
    as_grid,
    cbiomes_halfdeg,
    from_area_def,
    from_dataset,
    from_settings,
    nasa_l3,
    regular_latlon,
)
from seagrid.grids.grid import Grid

__all__ = [
    "NAMED_GRIDS",
    "NASA_L3_COLUMNS",
    "Grid",
    "as_grid",
    "cbiomes_halfdeg",
    "from_area_def",
    "from_dataset",
    "from_settings",
    "metrics",
    "nasa_l3",
    "regular_latlon",
]

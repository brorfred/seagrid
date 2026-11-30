"""Contract test: setup_grid() must return a Match-compatible grid.

seagrid.match.Match consumes any data source's setup_grid() and expects
a pyresample GridDefinition carrying .lons/.lats plus the .ivec/.jvec/
.iarr/.jarr index attributes it bolts on for KD-tree/BallTree lookups.
Several data sources have drifted from this shape in the past (e.g. an
AreaDefinition with no .iarr, or a bare GridDefinition missing the index
attributes) without being caught until Match broke at runtime.

Only data sources whose setup_grid() needs no network/disk access are
included here, to keep this fast and deterministic. mimoc and bicep are
known to be missing the index attributes and are intentionally left out
until that's fixed.
"""

import importlib

import pyresample as pr
import pytest

from seagrid.grids import Grid

NETWORK_FREE_SOURCES = [
    "synthetic",
    "seawifs",
    "viirs",
    "olci",
    "modis",
    "ostia",
    "acspo",
    "oc_cci",
]


@pytest.mark.parametrize("module_name", NETWORK_FREE_SOURCES)
def test_setup_grid_is_match_compatible(module_name):
    module = importlib.import_module(f"seagrid.{module_name}")
    grid = module.setup_grid()

    if isinstance(grid, Grid):
        # seagrid.grids.Grid is what Match consumes now.  Building its full
        # pyresample geometry takes seconds at 4 km (tested in test_grids).
        for attr in ("lons", "lats", "ivec", "jvec", "iarr", "jarr", "geometry"):
            assert hasattr(type(grid), attr)
        assert grid.ivec.shape == (grid.shape[1],)
        assert grid.jvec.shape == (grid.shape[0],)
        return
    assert isinstance(grid, pr.geometry.GridDefinition)
    for attr in ("lons", "lats", "ivec", "jvec", "iarr", "jarr"):
        assert hasattr(grid, attr), f"{module_name}.setup_grid() missing .{attr}"

    assert grid.iarr.shape == grid.jarr.shape == grid.shape
    assert grid.ivec.shape == (grid.shape[1],)
    assert grid.jvec.shape == (grid.shape[0],)

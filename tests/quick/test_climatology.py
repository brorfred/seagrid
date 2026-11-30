"""Tests for seagrid.climatology.CBIOMES_Global_HalfDeg."""

import numpy as np
import pyresample as pr

from seagrid import climatology


def test_latvec_lonvec_shape_and_bounds():
    cl = climatology.CBIOMES_Global_HalfDeg()
    assert cl.latvec.shape == (360,)
    assert cl.lonvec.shape == (720,)
    assert cl.latvec.min() == -89.75
    assert cl.latvec.max() == 89.75
    assert cl.lonvec.min() == -179.75
    assert cl.lonvec.max() == 179.75


def test_grid_is_griddefinition_with_matching_shape():
    cl = climatology.CBIOMES_Global_HalfDeg()
    assert isinstance(cl.grid, pr.geometry.GridDefinition)
    assert cl.grid.shape == (360, 720)


def test_coarsegrid_recovers_data_on_identical_grid():
    cl = climatology.CBIOMES_Global_HalfDeg()
    lons, lats = np.meshgrid(cl.lonvec, cl.latvec)
    source = pr.geometry.GridDefinition(lons=lons, lats=lats)
    data = np.arange(360 * 720, dtype=float).reshape(360, 720)
    result = cl.coarsegrid(source, data)
    np.testing.assert_allclose(result, data)

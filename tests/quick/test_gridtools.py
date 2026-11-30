"""Tests for seagrid.utils.gridtools and seagrid.gridtools."""

import numpy as np
import pyresample as pr
import pytest
import xarray as xr

from seagrid import gridtools
from seagrid.utils.gridtools import dx_approx, dy_approx, haversine_area

# A small regular grid near the equator, spacing chosen so 1 degree of
# longitude/latitude is close to 111 km, making the expected magnitude
# easy to reason about.
LATVEC = np.arange(-2.0, 3.0, 1.0)
LONVEC = np.arange(-2.0, 3.0, 1.0)
LONS, LATS = np.meshgrid(LONVEC, LATVEC)
KM_PER_DEGREE = 111_000.0


def test_dx_approx_from_lats_lons():
    dx = dx_approx(lats=LATS, lons=LONS)
    assert dx.shape == LATS.shape
    # near the equator, 1 degree of longitude is close to 111 km
    np.testing.assert_allclose(dx[2, 2], KM_PER_DEGREE, rtol=0.05)


def test_dy_approx_from_lats_lons():
    dy = dy_approx(lats=LATS, lons=LONS)
    assert dy.shape == LATS.shape
    np.testing.assert_allclose(dy[2, 2], KM_PER_DEGREE, rtol=0.05)


def test_dx_approx_from_grid_kwarg():
    grid = pr.geometry.GridDefinition(lons=LONS, lats=LATS)
    dx_from_grid = dx_approx(grid=grid)
    dx_from_arrays = dx_approx(lats=LATS, lons=LONS)
    np.testing.assert_allclose(dx_from_grid, dx_from_arrays)


def test_dx_approx_requires_lats_and_lons():
    with pytest.raises(TypeError):
        dx_approx()


def test_haversine_area_from_1d_coords():
    ds = xr.Dataset(coords={"lat": LATVEC, "lon": LONVEC})
    area = haversine_area(ds)
    assert area.shape == LATS.shape
    # haversine_area returns km^2, unlike dx_approx/dy_approx (metres)
    km_per_degree = KM_PER_DEGREE / 1000.0
    np.testing.assert_allclose(area[2, 2], km_per_degree**2, rtol=0.05)


def test_gridtools_area_matches_dx_times_dy():
    area = gridtools.area(lats=LATS, lons=LONS)
    expected = dx_approx(lats=LATS, lons=LONS) * dy_approx(lats=LATS, lons=LONS)
    np.testing.assert_allclose(area, expected)


def test_setup_grid_from_latlon_vecs():
    grid = gridtools.setup_grid_from_latlon_vecs(LATVEC, LONVEC)
    assert isinstance(grid, pr.geometry.GridDefinition)
    assert grid.shape == LATS.shape
    for attr in ("ivec", "jvec", "iarr", "jarr"):
        assert hasattr(grid, attr)

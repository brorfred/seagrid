"""seagrid.geospatial and the GEBCO 2.x helpers that wrap it."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from seagrid import geospatial, grids
from seagrid.grids.metrics import EARTH_RADIUS

GRID = grids.regular_latlon(10.0)


def test_landmask_from_elevation_and_dataarray():
    elev = GRID.data_array(np.where(GRID.lons > 100, 500.0, -4000.0), name="elevation")
    mask = geospatial.landmask(elev)
    assert isinstance(mask, xr.DataArray) and mask.name == "landmask"
    assert mask.dtype == bool and int(mask.sum()) == 8 * 18
    np.testing.assert_array_equal(geospatial.landmask(elev.values), mask.values)


def test_landmask_remove_islands_keeps_largest():
    elev = -np.ones((20, 20))
    elev[2:10, 2:10] = 1  # continent
    elev[15, 15] = 1  # island
    elev[18, 2] = 1  # island
    mask = geospatial.landmask(elev, remove_islands=True, keep=1)
    assert mask.sum() == 64 and not mask[15, 15]
    assert geospatial.landmask(elev, remove_islands=True, keep=5).sum() == 66


def test_distance_from_land_on_sphere_and_antimeridian():
    land = GRID.data_array(GRID.lons > 150, name="land")
    dist = geospatial.distance_from_land(land)
    assert dist.attrs["units"] == "km"
    assert float(dist.sel(lat=5, lon=165)) == 0.0
    one_cell = np.radians(10.0) * EARTH_RADIUS / 1000 * np.cos(np.radians(5))
    # nearest land cell centre is on the same row, 10° away (not across 180°
    # in 2.x, which used a lon/lat KD-tree)
    np.testing.assert_allclose(float(dist.sel(lat=5, lon=-175)), one_cell, rtol=1e-3)
    metres = geospatial.distance_from_land(land.values, GRID, units="m")
    np.testing.assert_allclose(metres / 1000, dist.values)


def test_distance_from_land_errors():
    with pytest.raises(ValueError, match="no land"):
        geospatial.distance_from_land(np.zeros(GRID.shape, bool), GRID)
    with pytest.raises(ValueError, match="grid="):
        geospatial.distance_from_land(np.ones(GRID.shape, bool))
    with pytest.raises(ValueError, match="units"):
        geospatial.distance_from_land(np.ones(GRID.shape, bool), GRID, units="nm")


def test_distance_from_land_ds_2x():
    ds = GRID.data_array(GRID.lons > 150).to_dataset(name="landmask")
    assert geospatial.distance_from_land_ds(ds, roll=10).shape == GRID.shape


def test_cell_area_sums_to_sphere():
    area = geospatial.cell_area(grids.cbiomes_halfdeg())
    np.testing.assert_allclose(float(area.sum()), 4 * np.pi * EARTH_RADIUS**2)
    km2 = geospatial.cell_area(GRID, units="km2")
    np.testing.assert_allclose(km2.values * 1e6, GRID.area)


def test_area_weighted_mask_density_follows_area():
    mask = geospatial.area_weighted_mask(grids.cbiomes_halfdeg())
    frac = mask.mean("lon")
    assert float(frac.sel(lat=0.25)) > 0.99
    assert float(frac.sel(lat=89.75)) < 0.02
    again = geospatial.area_weighted_mask(grids.cbiomes_halfdeg())
    assert (again == mask).all()


def test_global_land_mask_needs_optional_package(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def no_globe(name, *args, **kwargs):
        if name.startswith("global_land_mask"):
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_globe)
    with pytest.raises(ImportError, match="global-land-mask"):
        geospatial.global_land_mask()


# -- seagrid.gebco 2.x helpers -----------------------------------------------------


def test_gebco_helpers_without_data():
    from seagrid import gebco

    np.testing.assert_allclose(gebco.haversine(0, 0, 1, 0), 111.195, rtol=1e-4)
    area = gebco.cell_area()
    assert area.dims == ("month", "lat", "lon") and area.shape == (12, 360, 720)
    np.testing.assert_allclose(float(area[0].sum()), 4 * np.pi * 6371.0**2)
    assert gebco.areamask().dtype == bool
    elev = GRID.data_array(np.where(GRID.lons > 150, 10.0, -10.0))
    dist = gebco.distance_balltree(elev)
    assert dist[GRID.lons > 150].max() == 0 and dist.max() > 0
    np.testing.assert_allclose(gebco.distance_balltree(elev, units="rad"), dist / 6371)

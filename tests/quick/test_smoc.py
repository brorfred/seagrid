"""Tests for seagrid.gcm.smoc.grid_definition and a_to_c_grid."""

import numpy as np
import pytest
import xarray as xr

from seagrid.gcm import smoc

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_ds(ny=10, nx=20, u_val=None, v_val=None):
    """Return a small synthetic dataset with uvel and vvel."""
    lat = np.linspace(-80, 80, ny)
    lon = np.linspace(-180, 180, nx, endpoint=False)
    u = np.ones((ny, nx)) if u_val is None else u_val
    v = np.ones((ny, nx)) if v_val is None else v_val
    return xr.Dataset(
        {
            "uvel": (["lat", "lon"], u.astype(float)),
            "vvel": (["lat", "lon"], v.astype(float)),
        },
        coords={"lat": lat, "lon": lon},
    )


# ---------------------------------------------------------------------------
# grid_definition
# ---------------------------------------------------------------------------


class TestGridDefinition:
    @pytest.fixture(scope="class")
    def gd(self, tmp_path_factory):
        # Build the grid cache in a temporary directory, not the user's datadir.
        tmp = tmp_path_factory.mktemp("smoc")
        with pytest.MonkeyPatch.context() as mp:
            mp.setenv("SEAGRID_BASEDATADIR", str(tmp))
            yield smoc.grid_definition(dask=False)

    def test_returns_dataset(self, gd):
        assert isinstance(gd, xr.Dataset)

    def test_data_vars(self, gd):
        for var in ("dxv", "dyu", "dxdy"):
            assert var in gd.data_vars, f"missing variable: {var}"

    def test_coords(self, gd):
        for coord in ("lon", "lat"):
            assert coord in gd.coords, f"missing coordinate: {coord}"

    def test_cell_centres_match_smoc_files(self, gd):
        """SMOC files put cell centres on exact multiples of 1/12°."""
        lat1d = gd["lat"].values[:, 0]
        lon1d = gd["lon"].values[0]
        np.testing.assert_allclose(lat1d[[0, -1]], [-80.0, 90.0], atol=1e-4)
        np.testing.assert_allclose(lon1d[[0, -1]], [-180.0, 180 - 1 / 12], atol=1e-4)
        np.testing.assert_allclose(smoc.LAT1D, lat1d, atol=1e-4)

    def test_pyresample_grid_matches_cell_centres(self):
        grid = smoc.grid()
        np.testing.assert_allclose(grid.lon, smoc.LON1D, atol=1e-6)
        np.testing.assert_allclose(grid.lat, smoc.LAT1D, atol=1e-6)
        lons, lats = grid.area_def.get_lonlats()
        np.testing.assert_allclose(lons[0], smoc.LON1D, atol=1e-6)
        np.testing.assert_allclose(lats[::-1, 0], smoc.LAT1D, atol=1e-6)

    def test_shape(self, gd):
        assert gd["dxv"].shape == (2041, 4320)
        assert gd["dyu"].shape == (2041, 4320)
        assert gd["dxdy"].shape == (2041, 4320)

    def test_dyu_constant(self, gd):
        """Meridional cell height is uniform on a regular grid."""
        dyu = gd["dyu"].values
        assert np.allclose(dyu, dyu[0, 0], rtol=1e-5)

    def test_dxv_decreases_poleward(self, gd):
        """Zonal cell width narrows toward the poles (cos-latitude scaling)."""
        dxv = gd["dxv"].values
        lat1d = gd["lat"].values[:, 0]
        eq_idx = int(np.argmin(np.abs(lat1d)))
        # equator > southern boundary
        assert dxv[eq_idx, 0] > dxv[0, 0]
        # equator > northern boundary
        assert dxv[eq_idx, 0] > dxv[-1, 0]

    def test_dxv_symmetric_about_equator(self, gd):
        """dxv at +lat and −lat should be equal (cos is symmetric)."""
        dxv = gd["dxv"].values
        lat1d = gd["lat"].values[:, 0]
        # Find rows closest to ±30°
        idx_n = int(np.argmin(np.abs(lat1d - 30)))
        idx_s = int(np.argmin(np.abs(lat1d + 30)))
        np.testing.assert_allclose(dxv[idx_n, 0], dxv[idx_s, 0], rtol=1e-4)

    def test_physical_scale(self, gd):
        """Cell widths near the equator should be ~9260 m (1/12° arc)."""
        expected = 6_371_000.0 * (1 / 12) * np.pi / 180
        lat1d = gd["lat"].values[:, 0]
        eq_idx = int(np.argmin(np.abs(lat1d)))
        assert abs(gd["dxv"].values[eq_idx, 0] - expected) / expected < 0.01
        assert abs(gd["dyu"].values[0, 0] - expected) / expected < 0.01

    def test_dxdy_equals_dxv_times_dyu(self, gd):
        np.testing.assert_allclose(
            gd["dxdy"].values,
            gd["dxv"].values * gd["dyu"].values,
            rtol=1e-5,
        )

    def test_caching(self, basedatadir):
        """Calling grid_definition twice returns the same values."""
        ds1 = smoc.grid_definition(dask=False)
        assert (basedatadir / "CMEMS" / "SMOC" / "trm_smoc_grid_def.zarr").is_dir()
        ds2 = smoc.grid_definition(dask=False)
        np.testing.assert_array_equal(ds1["dxv"].values, ds2["dxv"].values)


# ---------------------------------------------------------------------------
# a_to_c_grid
# ---------------------------------------------------------------------------


class TestAtoCGrid:
    def test_returns_dataset(self):
        ds_c = smoc.a_to_c_grid(_make_ds())
        assert isinstance(ds_c, xr.Dataset)

    def test_preserves_shape(self):
        ds = _make_ds(ny=15, nx=24)
        ds_c = smoc.a_to_c_grid(ds)
        assert ds_c["uvel"].shape == ds["uvel"].shape
        assert ds_c["vvel"].shape == ds["vvel"].shape

    def test_uniform_field_unchanged(self):
        """Averaging a constant field yields the same constant."""
        ds = _make_ds(u_val=np.full((10, 20), 3.0), v_val=np.full((10, 20), -1.5))
        ds_c = smoc.a_to_c_grid(ds)
        np.testing.assert_allclose(ds_c["uvel"].values, 3.0)
        np.testing.assert_allclose(ds_c["vvel"].values, -1.5)

    def test_u_stagger_zonal(self):
        """u_C[j, i] = (u_A[j, i] + u_A[j, i+1]) / 2 for a linear x-pattern."""
        nx = 8
        u_a = np.tile(np.arange(nx, dtype=float), (5, 1))  # u[j, i] = i
        ds = _make_ds(ny=5, nx=nx, u_val=u_a, v_val=np.zeros((5, nx)))
        ds_c = smoc.a_to_c_grid(ds)
        u_c = ds_c["uvel"].values
        # Interior: u_C[j, i] = i + 0.5
        np.testing.assert_allclose(u_c[:, :-1], u_a[:, :-1] + 0.5)
        # Last column wraps: (7 + 0) / 2 = 3.5
        np.testing.assert_allclose(u_c[:, -1], (nx - 1) / 2.0)

    def test_v_stagger_meridional(self):
        """v_C[j, i] = (v_A[j, i] + v_A[j+1, i]) / 2 for a linear y-pattern."""
        ny = 6
        v_a = np.tile(np.arange(ny, dtype=float)[:, None], (1, 10))  # v[j, i] = j
        ds = _make_ds(ny=ny, nx=10, u_val=np.zeros((ny, 10)), v_val=v_a)
        ds_c = smoc.a_to_c_grid(ds)
        v_c = ds_c["vvel"].values
        # Interior rows: v_C[j, i] = j + 0.5
        np.testing.assert_allclose(v_c[:-1, :], v_a[:-1, :] + 0.5)

    def test_does_not_mutate_input(self):
        """a_to_c_grid must not modify the input dataset."""
        u_orig = np.random.default_rng(0).random((10, 20))
        v_orig = np.random.default_rng(1).random((10, 20))
        ds = _make_ds(u_val=u_orig.copy(), v_val=v_orig.copy())
        _ = smoc.a_to_c_grid(ds)
        np.testing.assert_array_equal(ds["uvel"].values, u_orig)
        np.testing.assert_array_equal(ds["vvel"].values, v_orig)

    def test_other_variables_passed_through(self):
        """Variables other than uvel/vvel should be preserved unchanged."""
        ds = _make_ds()
        ds["sst"] = xr.DataArray(np.full((10, 20), 15.0), dims=["lat", "lon"])
        ds_c = smoc.a_to_c_grid(ds)
        assert "sst" in ds_c
        np.testing.assert_array_equal(ds_c["sst"].values, ds["sst"].values)

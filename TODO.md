# TODO

Open work on seagrid, newest first within each section.  Decisions and
their reasons are in `docs/dev/refactor_2_5.md`; move an item there when
it is decided, and delete it here when it is done.

## Regions (bounding boxes)

- **Boxes across the dateline** (`lonmin > lonmax`, e.g. 170 to -170).
  Today `check_bbox` raises `ValueError`.  Needs two column slices joined
  (`Grid.bbox_slices`, `DataSource._subset`, `_cut_to_box`,
  `opendap.bbox_isel`), a grid whose longitudes run past 180 or a rolled
  grid, two Copernicus requests (or one in 0–360 where the dataset allows
  it), and a tag such as `E170-W170`.  (Left out of the first version,
  2026-12-04.)
- **Subset downloads from more servers.**  Only Copernicus
  `method = "subset"` and OPeNDAP sources fetch the box alone.  Candidates:
  NASA OB.DAAC (it has OPeNDAP for the L3 files), Earthdata/PO.DAAC
  (Harmony subsetting, or OPeNDAP in the cloud), and Copernicus sources
  that use original files (`ostia`, `smoc`, `cmems_globgc`, `glorys_carb`)
  could switch to `method = "subset"` when a box is set.
- **Whole-grid land for boxed sources.**  `distance_from_land()` and the
  filled Longhurst provinces of a boxed source are cut from the whole grid.
  For sources with `land_from = "flags"` or `"nan"` this opens one whole
  time step, even with `subset_download`.  A box padded by a margin
  (e.g. 500 km) would avoid the global file.
- **Smaller downloads in the full tests.**  Sources whose server can send
  a region are now tested with a small box (`TEST_BOX`).  The Copernicus
  sources with original files (`smoc`, `cmems_globgc`, `glorys_carb`)
  could switch to `method = "subset"` in the tests, so they too run
  without `SEAGRID_TEST_LARGE`.

## Sources and servers

- **GlobColour, more of it** (2026-12-06): the `<VAR>_uncertainty` and
  `flags` variables; the region products (Atlantic, Arctic, Mediterranean,
  Baltic, Black Sea).  The NRT variants cover a fixed
  rolling window (`-20D`): if Copernicus keeps longer NRT archives in the
  newest dataset versions, widen it.
- **DUACS:** the monthly reprocessed dataset (`..._P1M-m`, `sla` only) is
  not used; monthly means are built from daily files.
- **ecco2:** `apdrc.soest.hawaii.edu/dods` returns 404 since 2026-11-21
  (`KNOWN_UNAVAILABLE`).  Find where ECCO2 cube92 is served now, or retire
  the remote source and keep reading local copies.
- **Longhurst 2007 grid:** no server offers `Longhurst_Regions_2007.nc`
  any more (rsg.pml.ac.uk 404 since 2026-11); it has to be copied into the
  data directory by hand.  Find a mirror or publish it (license allowing).
- **Swath data:** an optional `SatpySource` wrapping satpy readers for L1/L2
  swaths (refactor plan 2.2); satpy stays out of the dependencies.

## tracmass

- Move tracmass from the path dependency on seagrid to `seagrid>=2.5` from
  PyPI once its `seagrid_upstream` branch is merged.

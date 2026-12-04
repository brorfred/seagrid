# seagrid 2.5 refactoring plan

Branch `2_5` was created from `uv` at `73fb109` on 2026-11-20.

## 0. Urgent: credentials in git

`src/seagrid/settings.toml` is tracked and holds plaintext Copernicus
Marine usernames and passwords in six sections (`ostia`, `smoc`,
`ostia-nrt`, `globcolour`, `cmems-globgc`, `cmems-globgc-monthly`). They
have been in the history since `5607834` ("Rename to seagrid").

- Rotate both Copernicus passwords.
- Move credentials to `~/.config/seagrid/.secrets.toml` or the keyring
  (keyring was dropped as a dependency in phase 7: nothing used it). `copernicusmarine login` also stores
  credentials itself.
- Rewriting the history (`git filter-repo`) is only worth it if the repo is
  or will be public. Rotating the passwords is required either way.
- 2026-11-30: the public GitHub repository got a fresh history (one root
  commit; later commits are replayed onto it, see CLAUDE.md *Releasing*),
  so the old history is not published.

## 1. Inventory: what each interface can do

✔ = has it, ✘ = broken (code exists but cannot work), – = missing.

| Source | settings | filename | download | open_dataset | open_dataarray | monthly from daily | setup_grid | grid metrics | dtm_vec | notes |
|---|---|---|---|---|---|---|---|---|---|---|
| modis | ✔ modis_a | ✔ | pydap + earthdata | ✔ | – | – | nasa_l3 | – | ✔ (module const) | flips lat |
| viirs | ✘ uses `modis_a` | ✔ | earthdata `getfile` | ✔ | – | – | nasa_l3 | – | ✔ | |
| seawifs | ✔ | ✔ | earthdata | ✔ | – | – | nasa 9km | – | – | `print` noise |
| olci | – hard-coded paths | ✔ | ✘ | ✔ | – | – | own copy of nasa grid | – | – | `from . import earthdata` fails |
| nasa | – | ✘ (`fieldname` kw) | ✘ | ✘ | – | – | – | – | – | dead |
| oc_cci | ✔ | ✔ | THREDDS→Zarr | ✔ | – | – | nasa_l3 | – | ✔ | unreachable code after `return`; `dominating_waterclass` undefined names |
| oc_cci_local | partial | ✔ | – (local only) | ✔ | – | – | ✔ | – | – | `open_mfdataset` exists only here |
| kd_cci | – | ✔ | – | ✔ | – | – | – | – | – | |
| ostia | ✔ (+ nrt via `setenv`) | ✔ | copernicus get | ✔ K→°C | – | ✔ (appends every day twice) | from data | – | ✔ | NRT switch changes global settings |
| acspo | ✔ (+ nrt section unused) | ✔ | own HTTP loop | ✔ | ✔ | – | from data | – | ✔ | bbox slicing only here |
| avhrr | – hard-coded `/local2` | ✔ | own HTTP loop | ✔ | – | ✔ | – | – | ✔ | `opendap` undefined names, `cbiomes()` |
| ghrsst | – hard-coded | ✔ | OPeNDAP→nc | ✔ | – | – | – | – | ✔ | PO.DAAC OPeNDAP host retired; `cbiomes()` |
| cmems_globgc | ✔ (+ monthly via `setenv`) | ✔ | copernicus get | ✔ `sel` | – | ✔ (unused) | from data | – | ✔ | |
| gcm.smoc | ✔ | ✔ | copernicus get | ✔ hour select | – | ✘ undefined names | AreaDefinition | ✔ dx/dy/area Zarr | ✔ | A→C grid only here |
| gcm.glorys | dict in module | ✔ | OPeNDAP→Zarr, threaded | ✔ u/v/w merge | ✔ | – | – | ✔ dx/dy/dz/kmt | – | `/data/raid` hard-coded |
| gcm.glorys_carb | – hard-coded | ✔ | copernicus subset | ✔ | ✘ bad kwarg | – | – | – | – | |
| mercator12 | – `/data/seagrid` | glob | – | ✔ | – | – | ✔ | – | ✔ | test fails (no data) |
| mimoc | – | ✔ | ? | ✔ | – | – | ✔ (no index attrs) | – | – | |
| gebco | – `~/.seagrid` (not expanded) | ✔ | zip HTTP | ✔ | – | – | AreaDefinition | cell_area | – | distance from land, areamask, `cbiomes()` |
| gebco_climatology | – | | | | | | | | | near-duplicate of gebco |
| longhurst | ✔ | ✔ | ✘ copied from gebco (`HOST` undefined) | ✔ regions/basins/biomes | – | – | ✔ | – | – | `resample()` only here |
| tiho_psd, bicep_cp/poc | partial | ✔ | own HTTP loop | ✔ | partial | – | ✔/– | – | – | |
| pp.cafe / s05 / psm | partial | ✔ | cafe: ✔ | ✔ | s05 | – | ✔ | – | – | `read_pp` duplicates `match.ll2ij` |
| synthetic | – | – | – | ✔ | – | – | ✔ | – | – | good model for test fixtures |
| ifado | – `/data/lazarev2` | – | – | ✔ | – | ✔ (hard-coded Jan 2010) | ✔ | – | – | test fails (no data) |

Shared, cross-source functionality that currently exists in one place only:

- monthly mean from daily files (ostia, cmems_globgc, avhrr, ifado: four copies)
- `open_mfdataset` over a date range (oc_cci_local)
- bounding-box subsetting (acspo, oc_cci_local; `settings` bbox is otherwise ignored)
- Arakawa A→C interpolation and grid metrics (smoc, glorys)
- CBIOMES half-degree climatology building (ghrsst, avhrr, gebco: three copies)
- nearest-neighbour resampling to another grid (longhurst)
- point matching (`match.Match`, and again in `pp/read_pp.py`)
- downloaded-file inventory (only in tracmass_jax's copy, see below)

### Inconsistencies to remove

- Argument names: `res` vs `resolution`; `data_var` vs `fieldname`.
- Time-type strings: `"day"`, `"DAY"`, `"daily"`, `"mo"`, `"MO"`, `"monthly"`,
  `"hourly"`, `"8D"`, and the test `"m" in timetype`, which also treats
  `"climatology"` and `"MC"` as monthly.
- `datadir` is a function, a lambda, a `str` constant or a `Path` constant,
  depending on the module. Many modules `mkdir` at import time, including
  `seagrid/__init__.py` creating `./data_arrays` in whatever directory you
  import from.
- `settings.setenv(...)` inside `ostia` and `cmems_globgc` changes the *global*
  Dynaconf environment as a side effect of opening a file.
- Errors are swallowed with bare `except:` and re-raised as
  `FileNotFoundError` with no cause attached.
- `__version__ = "0.1.0"` vs `pyproject` `2.0.1`. `requires-python >=3.9`, but
  the code uses 3.10+ syntax. `distutils` is imported in
  `obpg_filedata.py` (removed from the stdlib in 3.12).
- Leftovers: `poetry.lock` and `MANIFEST` (tracked, stale), `*.toml~`,
  `smoc.py~`, `gridtools.py` vs `utils/gridtools.py` vs `utils/grids.py`,
  and `coarsegrid` defined twice (`__init__` and `resample`).

### Second copy in tracmass_jax

`~/code/tracmass/tracmass_jax/src/tracmass/seagrid/` (about 2,700 lines) is a
fork that has moved ahead of this package: `glorys.py` (838 lines, with auth,
inventory and coast handling), `ecco2.py`, `scrippsgog.py`, `inventory.py`
(SQLite download inventory), `zarr_cache.py` and `coast.py`. The proposal is
to make seagrid the upstream again. Port `inventory`, `zarr_cache`, and the
GLORYS, ECCO2 and Scripps GoG readers here, and have tracmass depend on
seagrid. See open decision 1.

### Download code paths today (nine)

1. `download/http_server.retrieve`: requests stream + tqdm + 301 follow
2. `download/obdaac.httpdl`: NASA script with conditional GET, uncompress, checksum (`retrieveURL` uses an undefined global `args`)
3. `download/earthdata.download`: CMR search + `earthaccess.download`
4. `download/earthdata.retrieve_file` / `download_granule`: two near-identical session streams
5. `download/copernicus.get`: copernicusmarine `get` by filename filter
6. `gcm/glorys_carb.retrieve`: copernicusmarine `subset`
7. `download/pydap.retrieve` and `gcm/glorys._prepare_write_job`: two PydapDataStore variants
8. `oc_cci`, `ghrsst`: `xr.open_dataset(url)` → local file
9. hand-written `requests.get` loops in acspo, avhrr, gebco, longhurst, tiho_psd, bicep (six copies)

## 2. Strategy

### 2.1 Data sources: a base class plus registry

A `DataSource` base class implements the whole public interface once (see
CLAUDE.md, *Data-source interface*). Each source is a small subclass that
sets which transport to use and overrides hooks such as `_filename`,
`_remote_url` and `_postprocess`. All per-source facts (hosts, templates,
dataset IDs, date ranges per time type, variables) move to the settings
template. Generic features come free to every source: monthly from daily,
`open_mfdataset`, bbox subsetting, climatology, inventory, regridding to
another grid, and `check_remote`.

Families share intermediate classes:

- `OBPGSource` (MODIS, VIIRS, SeaWiFS, OLCI): filename rules, Earthdata
  transport, NASA L3 grid. The four modules collapse to about 10 lines each.
- `CopernicusSource` (OSTIA, SMOC, CMEMS BGC, GLORYS-carb, globcolour): `get`
  or `subset`, with product variants (NRT/REP, daily/monthly) as sub-tables
  selected by argument instead of `setenv`.
- `OpendapSource` (OC-CCI, GLORYS-Mercator, GHRSST): remote open plus a
  local netCDF/Zarr cache.
- `HTTPSource` (ACSPO, AVHRR, GEBCO, Longhurst, PSD, BICEP, CAFE): URL
  template plus the one HTTP downloader.
- `LocalSource` (oc_cci_local, ifado, mercator12, kd_cci): files already on
  disk, with the directory taken from settings.

A registry (`seagrid.get_source("ostia")`, `seagrid.list_sources()`) and
the top-level shortcuts `seagrid.open_dataset("ostia", "2010-01-01")` let the
CLI, the matching code and the full test suite iterate over every source
generically. Source modules (`from seagrid import ostia;
ostia.open_dataset(...)`) are a permanent first-class interface that delegates
to the default source object (decision 2).

### 2.2 Grids, built on pytroll/pyresample

seagrid already uses pyresample (part of the pytroll ecosystem) throughout,
so grids are built on it instead of beside it:

- **The `Grid` type wraps a pyresample geometry.** A regular grid (plate
  carrée or projected) holds an `AreaDefinition`, which is exact and cheap and
  carries a CRS. A curvilinear model grid holds a `GridDefinition`. seagrid
  adds only what pyresample lacks: cell metrics (`dx`, `dy`, `area`, and for
  models `dz`, `kmt`, `mask`), 1-D or 2-D xarray `lat`/`lon` coordinates, cell
  bounds, `subset(bbox)`, caching to Zarr, and the index arrays `Match` uses
  (`ivec`, `jvec`, `iarr`, `jarr`). `Grid.area_def` gives the pyresample
  object directly.
- **Grid definitions in settings use pyresample's area format** (projection,
  shape, area extent, units), so they load with
  `pyresample.create_area_def` / `pyresample.area_config.load_area`. A source
  section then says, for example, `grid = { projection = "EPSG:4326", shape =
  [4320, 8640], area_extent = [-180, -90, 180, 90] }`, and the named standard
  grids (NASA L3 at each resolution, CBIOMES half-degree, SMOC 1/12°) are
  defined the same way in the template.
- **Factories:** `regular_latlon`, `nasa_l3(resolution)`, `cbiomes_halfdeg`,
  `from_dataset(ds)`, `from_settings(section)`, and model grids from mesh files
  (GLORYS) or analytical rules (SMOC).
- **Resampling uses pyresample's resamplers.** `BucketResampler`
  (`get_average`, `get_count`, `get_sum`) does what the hand-written
  `coarsegrid` binning does. It replaces `coarsegrid` once a regression test
  shows the same output, and `coarsegrid` is kept as a wrapper.
  Nearest-neighbour and bilinear resampling also come from pyresample.

This replaces `setup_nasa_grid`, `setup_latlon_grid`,
`setup_grid_from_latlon_vecs`, `setup_plate_carree_grid`, the OLCI copy, the
`CBIOMES_Global_HalfDeg` class, `Match._setup_grid`, and the per-module
`grid_definition`s. They stay as deprecated aliases for 2.x.

**satpy:** not a dependency for now. Its readers and `Scene` model target L1
and L2 swath imagery from meteorological sensors, while seagrid works with
L3/L4 gridded products and model output by date. If swath matching is needed
later, an optional `SatpySource` can wrap satpy readers and use
`SwathDefinition` with the same resampling code. pyorbital and trollimage are
not needed.

### 2.3 Download layer

| Module | Replaces | Responsibility |
|---|---|---|
| `download/http.py` | 1, 2, 4, 9 | `fetch(url, dest, *, session=None, timeout, retries, checksum=None, force=False, progress=True)`: streamed, writes `dest.part` then renames atomically, retry/backoff through `HTTPAdapter`, conditional GET, optional uncompress, `DownloadError` with the cause attached |
| `download/earthdata.py` | 3, 4 | `session()` (earthaccess login once, cached), `search(short_name, dtm range, bbox)`, `fetch_granule(...)` → `http.fetch` with that session |
| `download/copernicus.py` | 5, 6 | `get(dataset_id, filter, dest)` and `subset(dataset_id, variables, time, bbox, depth, dest)`, credentials from settings or secrets |
| `download/opendap.py` | 7, 8 | `open_remote(url, engine="pydap"\|"netcdf4", session)` and `cache(ds, dest, format="zarr"\|"netcdf", chunks)` |
| `download/obpg.py` | obpg_filedata | filename rules only (OBPG naming), with no network code except the climatology date-stamp listing |

Every transport records each finished file in the `inventory`, so
`downloaded()` and `download_range` skip files cheaply.

### 2.4 Configuration

Copy `tracmass.config`: the search path (`/etc/seagrid`, `~/.config/seagrid`,
`./seagrid.toml`, `./sg_*.toml`, the `$SEAGRID_SETTINGS_FILE_FOR_DYNACONF`
variable), `.secrets.toml` at each level, a preloaded
`settings_template.toml`, `init()`, `check_settings()` with `KNOWN_KEYS`,
and `change_env()`. Each source reads its own section through
`settings.from_env(name)` once and never calls `setenv`. Per-time-type
ranges look like this:

```toml
[ostia]
doi = "10.48670/moi-00168"
datadir = "@format {this.basedatadir}/GHRSST/OSTIA"
data_vars = ["sst"]
[ostia.variants.rep]
dataset_id = "METOFFICE-GLO-SST-L4-REP-OBS-SST"
filestamp = "{dtm}120000-UKMO-L4_GHRSST-SSTfnd-OSTIA-GLOB_REP-v02.0-fv02.0.nc"
[ostia.variants.nrt]
dataset_id = "SST_GLO_SST_L4_NRT_OBSERVATIONS_010_001"
filestamp = "{dtm}120000-UKMO-L4_GHRSST-SSTfnd-OSTIA-GLOB-v02.0-fv02.0.nc"
[ostia.timetypes.daily]
dtm_min = "1982-01-01"
dtm_max = "2022-12-31"
dtm_freq = "1D"
```

### 2.5 Tests

These are the three levels described in CLAUDE.md (`--level=quick|install|full`).
The full level is generated from the registry: for each source × variant ×
timetype × resolution it runs `check_remote` on `dtm_min`, `dtm_max` and a
middle date, downloads and opens the smallest item, and reports per-source
pass/fail, so a dead server or a shifted time range is caught. The current
`test_input_fields.py` (ifado and mercator12 depend on local disks) moves to
the full level, skipped when the data directory is absent.

### 2.6 Docs

Sphinx with pydata-sphinx-theme, myst, autosummary and napoleon (numpydoc
style), the same set up as tracmass_jax and the xarray/numpy docs. Sphinx is
preferred over mkdocs because autosummary, intersphinx to
numpy/xarray/pyresample and numpydoc rendering are first-class there. A
per-source reference page is generated from the registry and settings
(product, DOI, variables, time ranges, credentials needed). Published to
GitHub Pages by a workflow.

## 3. Phases

Each phase leaves the quick suite green.

Status (2026-11-20): phase 1 done (commit `aa72a56`); phase 2 done
(`seagrid.grids`, `seagrid.timetypes`, `seagrid.typing`). (commit `4ff7185`); phase 3 done
(`seagrid.download` layer and `seagrid.inventory`).  The sources still have
their own HTTP loops (acspo, avhrr, gebco, longhurst, tiho_psd, bicep); they
move onto `download.http` when they are migrated to `DataSource` in phases 4
and 5.  `download/obdaac.py` (vendored NASA script) is unused and is deleted
in phase 5 unless a source needs it.

Phase 4 (pilots) done: `seagrid.sources` with `DataSource`, the four family
classes and the registry; MODIS, OC-CCI, OSTIA and ACSPO migrated, with
source modules (`seagrid.ostia`, ...).  The full-level remote checks (24 cases) pass, and the
download tests pass for MODIS (daily, 8-day, monthly) and OSTIA (REP, NRT).  The
ACSPO and OC-CCI download tests were not run (464 MB and ~150 MB per file); the
ACSPO grid was verified by reading only the coordinates over HTTP byte ranges.

Phase 5 (migration) done: every source is a `DataSource` (29 in the
registry), with two new families (`EarthdataSource`, `LocalSource`), ZIP
archives and per-time-type settings, and a source module each.  Deleted:
`nasa`, `gebco_climatology`, `download/obdaac.py`.  Configuration checked
against the archives on 2026-11-20 (see the changelog for what was wrong).
Not verifiable from this machine: CEDA (`bicep_poc`, `bicep_cp`, `gebco`;
TLS handshake refused), NCEI (throttled; AVHRR now uses PO.DAAC), Pangaea
1998 files (`tiho_psd`, HTTP 503), the Longhurst share (HTTP 404, listed in
`KNOWN_UNAVAILABLE`), and local disks that are not mounted here.  Left for
phase 6: the CBIOMES `cbiomes()` builders and GEBCO distance/area helpers
(kept in `seagrid.gebco`), `pp/read_pp.ll2ij`, `utils/`.

Phase 6 (analysis layer) done: `resample` (`regrid`, `BinResampler` on
pyresample's `BucketResampler`, `nearest`), `climatology.build`, `match`
and `geospatial` work on `Grid`, and every source has `regrid`, `match` and
`climatology` members.  `Grid.nearest` replaces the BallTree/KD-tree code;
`scikit-learn` and `haversine` are no longer dependencies.  Derived means
(8-day, monthly from daily files) skip missing files with a warning and
record them (`seagrid_n_files`, `seagrid_missing`); they fail only if no
file exists or the period is not complete yet (decided with the user
2026-11-21).

Phase 7 (model readers) in seagrid done: `glorys`, `ecco2` and `scrippsgog`
are `ModelSource` subclasses (`sources/model/ocean_model.py`) with the
tracmass layout (z/y/x, staggered coordinates), checked to give identical
data, chunks and grid definitions on the caches in `/data/raid`.
`zarr_cache` is `download.cache`, `coast` is `geospatial.landmask_from_kmt`
and `distance_to_mask`, `inventory` was ported in phase 3; tracmass's
`debug.trace_lines` is not ported.  The PSY4V3R1 product (a variant in
tracmass) is not offered: the server answers 403.  The APDRC server answered
404 on 2026-11-21 (ECCO2 is `KNOWN_UNAVAILABLE` in the full tests).
tracmass imports seagrid since tracmass `1a3098e` (branch
`seagrid_upstream`, editable path dependency): its full suite passes.
`copernicusmarine`, `earthaccess` and `pyhdf` are imported only when used,
so a clean install (uv `exclude-dependencies`) works (`34f3d1e`).

Phase 8 (2026-11-22): docs content checked (credentials, model settings
keys, README), full-level run against the servers, changelog, merge.

**Interface review before phase 5** — confirmed by the user on 2026-11-20,
except point 4:

1. Variants are chosen when the source is created (`get_source(name,
   variant=...)`), not per call.
2. `open_dataset(dtm, data_var=None)` returns all variables unless `data_var`
   is given; for one-variable-per-file sources the default variable picks the
   file.
3. Coarser time types are built automatically as cached NaN-aware means.
4. ~~Legacy wrappers warn with `DeprecationWarning` on every call.~~ Changed:
   source modules are permanent and do not warn (see decision 2).
5. `time` is a scalar coordinate (the period start) when a file has no time
   dimension; `open_mfdataset` concatenates along it.

1. **Infrastructure.** Fix credentials. Update pyproject (version 2.5.0,
   Python >=3.11, ruff/mypy/pytest config, `docs` and `test` dependency
   groups, `seagrid` click entry point). Write `config.py` and
   `settings_template.toml` on the tracmass pattern. Set up the
   `tests/conftest.py` levels, the Sphinx skeleton and CI (quick on push,
   install on PR, full weekly on a schedule). Remove `poetry.lock`,
   `MANIFEST` and the `~` files.
2. **Core types.** Write `timetypes`, `typing`, and `grids` (Grid, factories,
   metrics) with tests, and keep the old grid helpers as aliases.
3. **Download layer.** Write `http`, `earthdata`, `copernicus`, `opendap`,
   `obpg`, and `inventory` (ported from tracmass), with mocked tests.
4. **DataSource base and registry**, plus one pilot per family: modis
   (OBPG), ostia (Copernicus), oc_cci (OPeNDAP), acspo (HTTP). Review the
   interface at this point before migrating the rest.
5. **Migrate the remaining sources.** Delete `nasa` and
   `gebco_climatology`, and fix or delete the other broken modules (see open
   decisions).
6. **Analysis layer.** Port `resample`, `match`, `climatology` (a generic
   builder replacing the three `cbiomes()` copies) and `geospatial` to `Grid`.
7. **Model readers from tracmass_jax** (glorys, ecco2, scrippsgog,
   zarr_cache, coast), then switch tracmass to import seagrid.
8. **Docs content, full-level test run, changelog**, then merge to master.

## 4. Decisions (2026-11-20)

1. **tracmass_jax:** seagrid becomes the upstream. The tracmass `seagrid`
   subpackage (glorys, ecco2, scrippsgog, inventory, zarr_cache, coast) is
   ported here in phase 7, and tracmass then depends on seagrid.
2. **Source modules (revised 2026-11-20):** `seagrid.<source>` modules are a
   permanent, first-class interface, not deprecated wrappers: every
   `DataSource` member is a module attribute (`ostia.open_dataset`,
   `ostia.grid`, ...), implemented by `seagrid.sources.module.bind`, and
   `seagrid.ostia` works after `import seagrid`. No `DeprecationWarning`.
   Module functions use the `DataSource` signatures; 2.x functions without an
   equivalent (`modis.pydap`, `acspo.remotedir`, `oc_cci.thredds_url`,
   `ostia.open_dataset(nrt=True)`) are kept. Motivation: seagrid should remove
   complexity for the user, so the user works with the `ostia` object.
3. **Broken or site-specific modules:** delete `nasa` and
   `gebco_climatology`. Port `ifado`, `mercator12`, `oc_cci_local` and
   `kd_cci` as `LocalSource` with paths in settings, fix `olci`, and move
   `ghrsst` (MUR) to Earthdata.
4. **pytroll:** grids are built on pyresample geometries, with grid
   definitions in pyresample's area format, and `BucketResampler` replaces
   `coarsegrid`. satpy is not a dependency; an optional swath source can
   come later.

## 5. Decisions after phase 8 (2026-11-22 – 2026-12-01)

5. **Dependencies:** the download packages (`copernicusmarine`,
   `earthaccess`, `pyhdf`) stay default dependencies but are imported
   lazily, so a clean install (uv `exclude-dependencies`) works; a source
   that needs a missing one raises `optional.missing(...)`.  tracmass
   dropped scikit-learn.  keyring is not a dependency.
6. **Geographic fields** on every source are cached methods: `lats()`,
   `lons()`, `dx()`, `dy()`, `area()` (numpy, memory only) and
   `landmask()`, `distance_from_land()` (DataArrays, memory and Zarr in
   `geodir()`, checked against a grid fingerprint).  Land comes from the
   source's own flags or NaNs where it has them (`land_from`), else GEBCO.
7. **Longhurst:** provinces, biomes and basins on any source grid, cached
   like `landmask`.  `version="2007"` (57 provinces, grid file, default) or
   `"1995"` (54 polygons from VLIZ, SAERI mirror; warns).  No source for
   the 2007 grid is known.
8. **Releases and publishing:** 2.5.0, 2.5.1 (MIT license) and 2.5.2
   (credentials guide and `seagrid credentials`) on PyPI; the version is
   changed with `uv version`; the sdist is an explicit include list.  Docs
   on GitHub Pages from `.github/workflows/docs.yml`.
9. **Credentials:** documented per provider; `seagrid.download.credentials`
   reports which accounts are set up without network access, and
   `seagrid init` warns when one is missing.

## 6. Decisions after 2.5.2 (2026-12-04)

10. **Bounding boxes:** every source has `bbox` (`latmin`, `latmax`,
    `lonmin`, `lonmax`; settings, keywords or assignment), and with a box
    everything the source returns covers only the box: data, `grid()`, the
    geographic fields, derived means, matching and climatologies.
    `distance_from_land` and Longhurst are cut from the whole-grid field.
    `subset_download = true` downloads only the box where the server can
    (Copernicus subsets, OPeNDAP); those files have the box in their names
    (`_N30-N60_W40-E0`).  The tracmass model sources ignore boxes (global
    `i`/`j`).  Boxes across the dateline are left for later (`TODO.md`).

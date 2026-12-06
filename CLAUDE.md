# CLAUDE.md — seagrid

seagrid gives one interface for downloading, caching, opening, regridding and
matching gridded ocean data: satellite ocean colour (MODIS, VIIRS, SeaWiFS,
OLCI, OC-CCI), SST (OSTIA, ACSPO, AVHRR-OI, GHRSST MUR), models (GLORYS,
SMOC, CMEMS BGC, GLORYS12 reanalysis, MIMOC), static fields (GEBCO, Longhurst)
and primary production products (VGPM, Eppley, CbPM, CAFE, S05, PSM).

The **2.5 refactoring** (phases 1–8) is done and released (2.5.0 on
2026-11-30, then 2.5.1 and 2.5.2 on PyPI); 2.6.0 (2026-12-04) added
bounding boxes, 2.7.0 (2026-12-06) the `globcolour` source and every Rrs band,
2.8.0 (2026-12-06) `duacs`, GlobColour NRT and 300 m, box limits, NRT
refresh, reads from original files and Zarr for generated files. Work continues on branch `devel` (it replaced `2_5`), which
is fast-forwarded into `master`. The plan, inventory and decisions are
in `docs/dev/refactor_2_5.md`. Read it before changing package structure,
and keep it and this file updated when a decision changes. The decisions in
this file are binding; change them only after asking the user.

## Goals of the 2.5 refactoring

1. **One interface for every data source.** Every source exposes the same
   functions with the same argument names (see *Data-source interface*).
   Functionality that exists for one source only (monthly aggregation from
   daily files, OPeNDAP caching, C-grid interpolation, CBIOMES climatologies,
   grid metrics, inventories of downloaded files) lives in shared code and
   works for all sources.
2. **One systematic grid definition** (`seagrid.grids`), with conversion to
   pyresample where resampling needs it.
3. **One download layer** (`seagrid.download`): a single streamed HTTP
   download, plus Earthdata, Copernicus Marine and OPeNDAP back ends.
   Sources never write their own `requests.get` loops.
4. **All configuration in Dynaconf settings files**, loaded the same way as
   `~/code/tracmass/tracmass_jax/src/tracmass/config.py`. No paths, hosts,
   date ranges or credentials in module code.
5. **NumPy-style docstrings, type hints, and Sphinx docs** published to GitHub
   Pages.
6. **Three test levels**: quick, install, full (see *Testing*).
7. Follow NumPy and xarray conventions for code, naming and documentation.

## Running Python

Always use **uv**:

```bash
uv run python script.py
uv run pytest                      # quick tests (the default)
uv run pytest --level=install      # + config, packaging, all sources import
uv run pytest --level=full         # + every remote source and time range (network, slow)
uv run ruff check src tests
uv run ruff format src tests
uv run mypy src/seagrid
uv run --group docs sphinx-build -b html docs docs/_build/html
```

`old_njord/` is the archived predecessor package. It is git-ignored, not
importable, and must not be collected by pytest (`testpaths = ["tests"]`).

## Shell and git safety

- Open work that is not part of the current task goes in `TODO.md` at the
  repository root (not published: it is outside the sdist include list).
- **Never use `sed -i`.** On this machine it can silently zero a file when
  the pattern does not match. Use the Edit/Write tools or an inline
  `uv run python - <<'EOF' ... EOF` script.
- Stage only files that are tracked or that you created in the current task.
  **Never `git add` untracked files you did not create.** The repository root
  holds user data (`*.zarr`, `*.nc`, `*.csv`) and scratch scripts
  (`par_calculations.py`, `passow.py`).
- **Never commit credentials.** Usernames, passwords and tokens go in
  `.secrets.toml` (git-ignored), `~/.netrc`, environment variables or the
  system keyring, never in `settings.toml` or the template.
- Don't commit or push unless asked.
- Another session may be working in the same checkout. Leave changes you
  did not make alone (don't revert, stage or reformat them).

## Dependencies and packaging

- **Build:** hatchling. The version exists only in `pyproject.toml`
  (change it with `uv version`); `seagrid.__version__` and the docs read it
  from the installed package metadata.
- **The sdist is an explicit include list** (`src/seagrid`, `tests`, `docs`
  without `docs/dev`, `README.md`, `LICENSE`, `pyproject.toml`). The
  repository root holds user data and scratch scripts that must never be
  published; extend the list rather than removing it.
- **License:** MIT (`LICENSE`, `license = "MIT"`).
- **Python** `>=3.11, <3.15`.
- **Download packages are dependencies by default but optional at run
  time.** `copernicusmarine`, `earthaccess` and `pyhdf` (and any new package
  that only some sources need) are imported only where they are used, inside
  the function or module that needs them, and a failed import raises
  `seagrid.download.optional.missing("<package>")`. Add a new one to
  `optional.PACKAGES` and to the table in
  `docs/getting_started/installation.md`. A "clean" install leaves them out
  with uv's `exclude-dependencies`; `import seagrid` and every other source
  must still work (`tests/quick/test_optional_packages.py`,
  `tests/install/test_package.py::test_wheel_installs_clean`).
- `h5py` (with `h5netcdf` and `fsspec[http]`) is optional too: without it
  `copernicus.read_box` falls back to netCDF4's byte-range reads (ten
  times slower) instead of raising.
- **Not dependencies:** satpy, scikit-learn, haversine, keyring. `shapely`
  (polygon rasterizing) and `pyshp` (shapefiles) are.

## Target package layout

```
src/seagrid/
  __init__.py            # public API, __all__, __version__ from importlib.metadata
  config.py              # Dynaconf loader, init(), check_settings(), change_env()
  settings_template.toml # commented template written by seagrid.init(); no secrets
  timetypes.py           # canonical time types and their aliases
  typing.py              # DatetimeLike and other shared type aliases
  sources/
    base.py              # DataSource base class + _postprocess helpers
    families.py          # OBPG, Copernicus, OPeNDAP, HTTP, Earthdata, Local
    registry.py          # BUILTIN_MODULES, get_source, list_sources
    module.py            # bind(): module-level access (seagrid.ostia.open_dataset)
    ocean_colour/        # modis, viirs, seawifs, olci, oc_cci, carbon (psd, bicep)
    sst/                 # ostia, acspo, ghrsst (avhrr, mur25)
    model/               # smoc, cmems_globgc, glorys_carb, glorys_phy, mimoc; ocean_model.py
                         # (ModelSource) with glorys, ecco2, scrippsgog
    static/              # gebco, longhurst
    pp/                  # ocean_productivity (vgpm, eppley, cbpm, cafe), psm
    local.py             # sources on local disks: ifado, oc_cci_local, kd_cci, mercator12
  <name>.py              # one source module per source (bind), e.g. ostia.py; sources
                         # that had a 2.x subpackage path keep it (gcm/smoc.py,
                         # pp/cafe.py, bicep/bicep_cp.py); see seagrid.SOURCE_MODULES
  longhurst.py           # source module + province tables, resample(grid)
  download/
    errors.py            # DownloadError, AuthenticationError (a DownloadError)
    cache.py             # .partial writes, completeness checks of cached files
    optional.py          # PACKAGES a clean install may leave out; missing(), status()
    credentials.py       # PROVIDERS needing an account; status(), report()
    http.py              # the one streamed HTTP download (retries, atomic write, progress)
    earthdata.py         # NASA Earthdata session + CMR search
    copernicus.py        # copernicusmarine get/subset
    eumetsat.py          # EUMETSAT Data Store search, product-entry downloads (swaths)
    opendap.py           # pydap/xarray remote open + local cache (netCDF/Zarr)
    obpg.py              # OBPG/NASA L3 filename rules
  grids/
    grid.py              # Grid: the systematic grid definition
    factories.py         # regular_latlon, nasa_l3, cbiomes_halfdeg, from_dataset
    metrics.py           # dx, dy, area, (dz, kmt for models)
  inventory.py           # which dates are downloaded (from tracmass_jax)
  resample.py            # regrid, BinResampler (pyresample bucket), nearest
  match.py               # Match: point observations -> any source (Grid.nearest)
  climatology.py         # build(): monthly climatology of any source on any Grid
  geospatial.py          # landmask(_from_elevation/_flags/_kmt), distance_from_land,
                         # rasterize, sample_nearest, fill_nearest, cell_area
  utils/, gridtools.py   # 2.x helpers, thin wrappers on grids.metrics
  cli.py                 # click CLI: seagrid init, sources, describe, download, check,
                         # downloaded, credentials, config files/check/show
tests/
  conftest.py            # --level option, markers, fixtures, synthetic data
  quick/  install/  full/
docs/                    # Sphinx (myst, autodoc, autosummary, napoleon)
```

**Source modules are a permanent, first-class interface.** Every source has a
module (`seagrid/ostia.py`, `seagrid/modis.py`, ...) whose attributes are the
members of its default source object, so `from seagrid import ostia;
ostia.open_dataset("2010-06-01")` is the same as
`seagrid.get_source("ostia").open_dataset("2010-06-01")`, and `seagrid.ostia`
works after a plain `import seagrid`. The aim of seagrid is to remove
complexity for the user, so this is the interface the docs lead with. A source
module is `__getattr__, __dir__, source = bind("<name>")` from
`seagrid.sources.module`, plus only those 2.x names that have no
`DataSource` equivalent (e.g. `acspo.remotedir`), with the same argument
conventions. They never emit `DeprecationWarning`. `ostia.source(variant=...,
**overrides)` returns a separate object.

## Data-source interface

Every source is a `DataSource` subclass (`src/seagrid/sources/base.py`),
registered automatically under its `name`, which is also its settings section
(for example `"modis_a"`, `"ostia"`). Every source has these members. Sources
override hooks, not the public methods.

| Member | Purpose |
|---|---|
| `name`, `settings` | registry name; a *read-only* view of its settings section |
| `data_vars`, `timetypes`, `resolutions` | what the source offers (from settings) |
| `time_range(timetype)` / `dtm_vec(timetype)` | available dates |
| `filename(dtm, ...)`, `local_path(dtm, ...)`, `remote_url(dtm, ...)` | naming |
| `download(dtm, ..., force=False)` | fetch one file through `seagrid.download` |
| `download_range(start, end, ...)` | many files, skips cached ones |
| `open_dataset(dtm=None, data_var=None, timetype=..., resolution=..., **xr_kwargs)` | open, download first if needed; `dtm=None` is the *first* available date (stable, so it stays cached) |
| `open_dataarray(dtm, data_var, ...)` | one variable |
| `open_mfdataset(start, end, ...)` | time series as one Dataset |
| `grid(resolution=..., full=False)` | the source's `seagrid.grids.Grid` (the part in `bbox`; `full=True` the whole grid) |
| `bbox` | bounding box `(latmin, latmax, lonmin, lonmax)` or None; see *Bounding boxes* |
| `downloaded(...)` | inventory of cached files |
| `check_remote(dtm, ...)` | is this date reachable on the server (used by the full tests) |
| `regrid(grid, dtm, data_var, method=..., stat=...)` | one time step on another grid (`seagrid.resample.regrid`) |
| `match(lon, lat, time, data_var, nei=..., days_behind=..., days_ahead=...)` | values at point observations (`seagrid.match.Match`) |
| `climatology(data_var, grid=..., start=..., end=..., stat=...)` | cached monthly climatology (`seagrid.climatology.build`) |
| `lats()`, `lons()`, `dx()`, `dy()`, `area()` | numpy fields of the grid, kept in `source._cache` (`cache=False` keeps nothing) |
| `landmask()`, `distance_from_land()` | DataArrays, kept in memory and as Zarr in `geodir()`; land from `land_from` (`"flags"`, `"nan"`, else GEBCO) |
| `longhurst_provinces()`, `longhurst_biomes()`, `longhurst_basins()` | Longhurst provinces on the source grid, `version="2007"` (57, grid, default) or `"1995"` (54 polygons, warns); `fill=True` fills coastal ocean cells; cached like `landmask` |

Source-specific behaviour goes in hooks: `_filename`, `_remote_url`,
`_fetch`, `_remote_exists`, `_open_file`, `_grid` and `_postprocess(ds)`
(renames, unit conversion, lat flip, coordinate harmonisation; use the helpers
`rename_vars`, `ascending_lat`, `lon_to_180`, `kelvin_to_celsius`,
`snap_to_grid` and `add_history` in `sources/base.py`).
Pick the family class that matches the provider (`sources/families.py`):
`OBPGSource` (NASA OB.DAAC L3), `CopernicusSource` (original files or
subsets; settings may be tables per time type), `OpendapSource`,
`HTTPSource` (URL templates, optional ZIP `archive`), `EarthdataSource`
(PO.DAAC etc., CMR `short_name`) or `LocalSource` (files on a mounted disk,
no download).  Ocean models read by tracmass (`glorys`, `ecco2`,
`scrippsgog`) are `ModelSource`/`OpendapModelSource`
(`sources/model/ocean_model.py`): they keep the model layout (`z`/`y`/`x`,
staggered C-grid coordinates) that tracmass expects, add `grid_definition`,
`landmask(k)`, `distance_to_land(k)`, `fetch_day` and `mask_fill`, and
their output must stay identical to what tracmass reads (cache layout and
file names included). Hooks receive the *start* of the period for `8day`, `monthly`
and `climatology`; `static` sources ignore `dtm`.

### Bounding boxes

Decided 2026-12-04 (`docs/dev/refactor_2_5.md`, decision 10):

- Every source has `bbox`, `(latmin, latmax, lonmin, lonmax)` or None, from
  the `latmin`/`latmax`/`lonmin`/`lonmax` settings (`[default]` for a
  project, or the source's section), keyword overrides, or assignment
  (`src.bbox = ...`, validated by `check_bbox`).  The whole globe is None.
  These names, not `lat1`/`lon1`.
- With a box the source behaves as if its grid were the box: `open_dataset`
  (cut in `_subset` after `_postprocess`), `grid()` (`grid(full=True)` is
  the whole grid; `_postprocess` hooks and `snap_to_grid` use the whole
  grid), `lats()` & co., `landmask()` (built on the box),
  `distance_from_land()` and Longhurst (cut from the whole-grid field, via
  `_unboxed()`, so neighbours outside the box count), derived means,
  `match` (positions outside are unmatched) and `climatology`.  Cache keys
  and store names get the box tag (`_tag()`, `bbox_tag`: `N30-N60_W40-E0`).
- `subset_download = true` asks the server for the box only, where the
  family can (`_can_subset_download`: Copernicus `method = "subset"`,
  `OpendapSource`); the region requested is `_download_bounds()` (the cells
  of the box, widened by a quarter cell).  Only such files, and derived
  files of a boxed source, have the box tag in their names; the inventory
  database too.  Other sources download whole files (logged once).
- `ModelSource` (`glorys`, `ecco2`, `scrippsgog`) has `supports_bbox =
  False`: it ignores the settings and refuses `bbox`; tracmass needs global
  `i`/`j` and cuts regions itself.
- Products too large to download whole set `require_bbox = true` (the
  GlobColour OLCI 300 m variants): downloading without a box raises
  `ValueError`, the box is always fetched alone (as if `subset_download`),
  and `check_box_size()` (called before every fetch) warns above
  `warn_box_cells` and raises above `max_box_cells`.
- Boxes across the dateline (`lonmin > lonmax`) raise `ValueError`; they
  are on `TODO.md`.

### Near-real-time files

Products whose latest days are rewritten on the server (DUACS NRT,
GlobColour NRT) set `provisional` (e.g. `"7D"`) and `refresh` (default
`"12h"`): a cached native or derived file of a time step within
`provisional` of today is downloaded or built again when its mtime is older
than `refresh` (`download` stamps the mtime after each fetch).  Rolling NRT
archives use relative `dtm_min` (`"-20D"`): copernicusmarine uses the newest
dataset version, which may hold only the last weeks.

### Geographic fields and Longhurst provinces

Every source has the geographic fields of its own grid as *methods* (not
properties), all with `cache=True`:

- `lats()`, `lons()`, `dx()`, `dy()`, `area()` return numpy arrays (2-D;
  read-only broadcast views for rectilinear grids), kept only in memory in
  `source._cache`, keyed by `(field, tag)`. `cache=False` computes and
  keeps nothing.
- `landmask()`, `distance_from_land()` and the Longhurst methods return
  DataArrays. They go through `_stored_field`: memory, then a Zarr store in
  `geodir()`, then build and write. A stored field carries
  `attrs["seagrid_grid"]`, a hash of the grid coordinates
  (`_grid_fingerprint`), and is rebuilt when the grid changes. The tag in
  the store name includes every argument that changes the result (for
  Longhurst: resolution, version, `nofill`). `clear_cache(disk=True)` also
  deletes the stores.
- `geodir()` is the `geodir` setting, else `<datadir>/geo` (`geo_<variant>`
  for a variant); `LocalSource` uses `<basedatadir>/geo/<name>`, so nothing
  is written next to the user's own files.
- Land comes from the source itself when it can (`land_from`, a class
  attribute): `"flags"` (the GHRSST L4 `mask` bit, OSTIA, MUR, AVHRR),
  `"nan"` (always-NaN cells of a model field: SMOC, CMEMS BGC, the
  Copernicus GLORYS products, Mercator12), otherwise `"gebco"` (GEBCO elevation averaged onto the grid,
  land where more than half the cell is above sea level).
- The name is `distance_from_land`. Model sources (`ModelSource`) keep
  tracmass's `landmask(k)` and `distance_to_land(k)` for depth level `k`.
- Longhurst: `longhurst_provinces()`, `longhurst_biomes()`,
  `longhurst_basins()` (`version=`, `fill=`, `cache=`). Version `"2007"`
  (the default; 57 provinces, the 1/6° grid `Longhurst_Regions_2007.nc`,
  2.x numbering, its raw codes mapped by the explicit table
  `RAW_CODES_2007`, never by rank) or `"1995"` (54 polygons from the Marine
  Regions WFS at VLIZ, SAERI as mirror, rasterized with shapely; **using it
  warns**, because its provinces and numbers differ). No server offers the
  2007 grid any more: it must be copied into the data directory, and a
  missing file raises `FileNotFoundError` saying where to put it.
  `fill=True` gives ocean cells outside every province the nearest province.
  `seagrid.longhurst.resample(grid)` does the same for any grid, without
  filling.

### Adding a source

0. Check the real archive first (CMR, `copernicusmarine get --dry-run`,
   directory listings, HEAD requests) and write the observed first/last
   dates, file names and grid into the settings, with the date you checked.
1. Add a settings section to `settings_template.toml`: `datadir`, `dtm_min`,
   `dtm_max` (`"today"`, or relative such as `"-720D"`), `latency` if the
   product is published with a delay, `timetypes`, `data_vars`, `resolutions`,
   `grid`, provider keys, and `variants` sub-tables (`[name.variants.nrt]`).
2. Subclass the family in `sources/<family>/<name>.py` with `name`, `title`,
   `family` and defaults, and override only the hooks you need.
3. Add the module to `registry.BUILTIN_MODULES`, and any aliases to
   `registry._BUILTIN_ALIASES`.
4. Add the source module `src/seagrid/<module>.py` (`bind("<name>")`, see
   `seagrid/ostia.py`) and its name to `seagrid.SOURCE_MODULES`. If a 2.x
   module exists, replace it, keeping only 2.x functions that have no
   `DataSource` equivalent.
5. Write quick tests with the back end mocked (see
   `tests/quick/test_sources_pilots.py`). The install and full levels test
   the new source automatically from the registry. Run
   `pytest --level=full -k <name>` (or at least `-k time_range_on_server`)
   once before committing.
6. Classes defined in tests use `class X(HTTPSource, register=False)`.
7. If the source needs an account, add it to the provider's `sources` in
   `download/credentials.py` (`PROVIDERS`), or add a new provider there and
   a section in `docs/getting_started/credentials.md`. If it needs a
   package other sources don't, see *Dependencies and packaging*. Set
   `land_from` if the data mark land themselves.

### Conventions all sources follow

- Argument names: `dtm` (anything `pandas.Timestamp` accepts), `data_var`,
  `timetype`, `resolution`, `force`. Never `res`, `fieldname` or `field`.
- `timetype` is one of the canonical values in `seagrid.timetypes`
  (`"hourly"`, `"daily"`, `"8day"`, `"monthly"`, `"climatology"`,
  `"static"`). Aliases (`"day"`, `"DAY"`, `"mo"`, `"MO"`, `"8D"`) are
  normalised by `timetypes.normalize()` at the public entry points only.
- Returned datasets use CF/xarray conventions: dimension and coordinate
  names `time`, `lat`, `lon`, `depth` (1-D if the grid is rectilinear, else
  2-D `lat`/`lon` on `y`/`x`); latitude ascending; longitude in -180–180;
  SST in °C; `units` and `long_name` attributes set; original names and any
  conversions recorded in `ds.attrs["seagrid_history"]`.
- No work at import time: no `mkdir`, no network, no opening files. Create
  directories when writing to them.
- Files seagrid generates itself (derived means, climatologies, geographic
  fields, subsets) are Zarr, written with `sources.base.write_zarr` (format
  2, encodings dropped).  Downloaded originals keep their format; model
  caches read by tracmass keep theirs.
- Copernicus `method = "subset"` falls back to `copernicus.read_box` (a
  region of the original file over HTTP, matched by `file_filter`) for
  datasets whose subset request raises `NoSubsetService`; `check_remote`
  then lists the original files.
- Never mutate global settings to switch product variants (no
  `settings.setenv(...)` inside a source). Variants (NRT vs reprocessed,
  daily vs monthly product IDs) are sub-tables of the source's settings
  section, chosen when the source is created:
  `get_source("ostia", variant="nrt")`. Precedence: section < variant <
  keyword overrides. Variants are chosen when the source is created, never
  per call.
- `open_dataset(dtm, data_var=None)` returns every variable unless
  `data_var` is given; for sources with one variable per file the default
  variable picks the file. When a file has no time dimension, `time` is a
  scalar coordinate (the start of the period), and `open_mfdataset`
  concatenates along it.
- Coarser time types (8-day, monthly from daily files) are built
  automatically as cached NaN-aware means. Missing input files are skipped
  with a warning and recorded (`seagrid_n_files`, `seagrid_missing`
  attributes); the mean fails only if no file exists or the period is not
  complete yet.
- Credentials: never in module code, and sources add no password prompts
  of their own (only the provider tools may ask). Missing or refused
  credentials raise
  `seagrid.download.AuthenticationError` (a `DownloadError`) naming where
  the login should be (see *Configuration*).
- Errors: raise `FileNotFoundError` for a date that does not exist,
  `seagrid.download.DownloadError` for server or transfer failures,
  `ValueError` for bad arguments. Never use bare `except:`, and never
  swallow the original exception (`raise ... from err`).
- Logging through `logging.getLogger("seagrid.<module>")`, not `print`.

## Grid definitions

- Grids build on pytroll's **pyresample**. `seagrid.grids.Grid` is the one
  grid type. It wraps a pyresample geometry (`Grid.area_def`): an
  `AreaDefinition` for regular or projected grids, a `GridDefinition` for
  curvilinear model grids. On top of that it adds xarray `lat`/`lon`
  coordinates, cell metrics (`dx`, `dy`, `area`, and for models `dz`, `kmt`,
  `mask`), and the index arrays `Match` needs (`ivec`, `jvec`, `iarr`,
  `jarr`).
- Grid definitions in settings use pyresample's area format (projection,
  shape, area extent), loadable with `pyresample.create_area_def`.
- Resample with pyresample's resamplers (`BucketResampler` for binned means
  and counts, nearest-neighbour), through `seagrid.resample`. Don't write new
  KD-tree binning. pyresample 1.35's `BucketResampler.get_max` ignores
  `skipna`; `BinResampler` computes max as `-min(-x)`.
- Point lookups (matching, distance from land) use `Grid.nearest`: exact
  index arithmetic for regular grids, otherwise a cached KD-tree of unit
  vectors on the sphere (`grids.metrics.unit_vectors`). No lon/lat KD-trees
  or sklearn BallTrees.
- Anything that takes a grid accepts what `grids.as_grid` accepts (Grid,
  pyresample geometry, grid name, xarray object, source).
- satpy is not a dependency.
- Grids come from the factories (`regular_latlon`, `nasa_l3(resolution)`,
  `cbiomes_halfdeg`, `from_dataset`, `from_settings`), never from copy-pasted
  `meshgrid` code in a source module.
- Metrics are computed once in `grids.metrics` and cached in the source's
  data directory as Zarr.

## Configuration (Dynaconf)

`seagrid.config` follows `tracmass.config`. Files are read in this order and
a later file wins (missing files are skipped):

1. `/etc/seagrid/seagrid.toml` (+ `.secrets.toml`)
2. `~/.config/seagrid/seagrid.toml` (+ `.secrets.toml`)
3. `./seagrid.toml` (+ `.secrets.toml`)
4. `./sg_*.toml` in the current directory, sorted
5. `$SEAGRID_SETTINGS_FILE_FOR_DYNACONF`

The package's `settings_template.toml` is preloaded as defaults. It has a
`[default]` section (`basedatadir`, bounding box, verbosity) and one section
per source holding everything about that source: hosts, paths, filename
templates, dataset IDs, `dtm_min`/`dtm_max`/`dtm_freq` per time type, data
variables, resolutions, DOIs. Environment variables use the `SEAGRID_`
prefix. `seagrid.init(path)` writes the commented template, and
`config.check_settings()` warns about unknown keys. When you add a key,
update `KNOWN_KEYS`, the template and `docs/configuration/settings.md`
together. Keys that may be absent from the template (such as `geodir`) go
in `OPTIONAL_KEYS`.

Credentials are looked for in this order: a source's `username`/`password`
settings (from a `.secrets.toml`; `CREDENTIAL_KEYS` are masked by
`seagrid config show`), then the provider's own mechanism:
`copernicusmarine login` or `COPERNICUSMARINE_SERVICE_*` (Copernicus
Marine), `~/.netrc` or `EARTHDATA_*` (NASA Earthdata, via earthaccess),
`~/.netrc` (Mercator THREDDS). `seagrid credentials` (and `seagrid init`)
report which providers are set up without contacting a server. No keyring.

## Coding standards

- Follow NumPy and xarray conventions. `snake_case` for functions, variables
  and modules, `PascalCase` for classes. Maximum line length 88
  (ruff-formatted).
- Type hints on every public signature (`from __future__ import annotations`,
  `X | None`). Use `DatetimeLike = str | pd.Timestamp | np.datetime64 |
  datetime` from `seagrid.typing`. mypy must pass on `src/seagrid`.
- Python `>=3.11`.
- Every public module, class, function and method has a NumPy-style
  docstring with a one-line summary ending in a period, then `Parameters`,
  `Returns`, `Raises`, `See Also`, `Notes`, `Examples` as relevant. Examples
  should be doctest-able where they need no network.

```python
def open_dataset(
    self,
    dtm: DatetimeLike,
    data_var: str | None = None,
    *,
    timetype: str = "daily",
    force: bool = False,
    **xr_kwargs: Any,
) -> xr.Dataset:
    """Open one time step, downloading it first if it is not cached.

    Parameters
    ----------
    dtm : str or pandas.Timestamp
        Date of the time step.
    data_var : str, optional
        Return only this variable.  Default: all variables.
    timetype : {"hourly", "daily", "8day", "monthly"}, optional
        Temporal resolution.  Default ``"daily"``.
    force : bool, optional
        Download again even if the file is cached.  Default False.
    **xr_kwargs
        Passed to :func:`xarray.open_dataset`.

    Returns
    -------
    xarray.Dataset
        Dataset on the source grid with ``lat``/``lon`` coordinates.

    Raises
    ------
    FileNotFoundError
        If *dtm* is outside the source's time range or missing on the server.

    Examples
    --------
    >>> ds = seagrid.get_source("ostia").open_dataset("2010-01-01")
    """
```

## Testing

There are three levels, selected with `pytest --level` (implemented in
`tests/conftest.py`). Markers: `install`, `remote`, `slow`.

| Level | Command | What runs | Budget |
|---|---|---|---|
| quick | `uv run pytest` | Unit tests on synthetic data and mocked transports: filename rules, time types, grid factories and metrics, resampling, matching, config merging. No network, writes only to `tmp_path`. | < 30 s |
| install | `uv run pytest --level=install` | quick + every registered source imports and has a valid settings section, template round-trips through `seagrid.init`, CLI entry points work, `uv build` wheel installs into a clean venv, docs build without warnings. | minutes |
| full | `uv run pytest --level=full` | install + for every source × timetype × resolution: `check_remote` for `dtm_min`, `dtm_max` and a middle date, one real small download and open, credentials present. Parametrised from the registry, so a new source is covered automatically. | long, network |

Rules:
- `tests/install/test_package.py` has `KNOWN_BROKEN` (modules that fail to
  import) and `KNOWN_IMPORT_WRITES` (modules that write into the working
  directory at import). They are expected failures. Remove a module from the
  list when you fix it; the test fails if a listed module starts working, so
  the lists cannot go stale.
- Full-level tests run from a temporary working directory. Never run seagrid
  code from the repository root in a way that can write relative paths.
- Every new function gets a quick test. Every bug fix gets a regression test.
- Mock the network in quick tests (`monkeypatch`, `unittest.mock`). Never
  rely on files under `~/.seagrid` or `/data`.
- Point `basedatadir` at `tmp_path` through a fixture that sets up an
  isolated Dynaconf environment.
- `tests/full/test_sources.py` has `KNOWN_UNAVAILABLE`, keyed by source name
  or `"name-variant"`, with the reason and date: sources whose server is
  gone or down are expected failures there, not removed from the registry.
- Doctests of public modules run in the quick suite
  (`tests/quick/test_doctests.py`); add new modules to its list.

## Releasing

The steps are in `docs/development/index.md` (*Releasing*): `uv version
--bump ...`, date the changelog, `pytest --level=install`, commit, tag
`vX.Y.Z`, `uv build`, `uvx twine check`, `uv publish`. Publish only when
asked; PyPI versions cannot be replaced.

Remotes: `origin` (njord.git) gets the local history as is:
`git push origin devel master vX.Y.Z`.

`github` (public, github.com/brorfred/seagrid) has a **separate history**
that starts from a fresh root commit. **Never push local commits, branches
or tags to `github` directly**; the local history must not be published.
Replay the new commits on top of `github/master` instead (same trees and
messages, new parents; merge commits become linear):

```bash
git fetch github
gt=$(git rev-parse 'github/master^{tree}')
base=$(git rev-list HEAD | while read c; do
  [ "$(git rev-parse "${c}^{tree}")" = "$gt" ] && echo "$c" && break; done)
parent=$(git rev-parse github/master)
for c in $(git rev-list --reverse "${base}..HEAD"); do
  parent=$(git log -1 --format=%B "$c" | git commit-tree "${c}^{tree}" -p "$parent")
done
git tag -a gh-tmp -m "seagrid X.Y.Z" "$parent"
git push github "${parent}:refs/heads/master" "${parent}:refs/heads/devel" \
  "refs/tags/gh-tmp:refs/tags/vX.Y.Z"
git tag -d gh-tmp
```

If `base` is empty, `github/master` matches no local commit: stop and
check. Write `${var}`, not `$var`, before a colon: zsh reads `$var:r` as
a modifier. Pushing `master` builds the docs and deploys GitHub Pages.

## Documentation

Sphinx with `myst_parser`, `autodoc`, `autosummary`, `napoleon`,
`intersphinx` (numpy, xarray, pandas, pyresample), `sphinx_copybutton`, and
`pydata-sphinx-theme` (the same theme as xarray and numpy). Layout:
`docs/index.md`, `docs/getting_started/`, `docs/configuration/`,
`docs/sources/` (one page per source: product, DOI, variables, time
ranges, credentials), `docs/user_guide/` (grids, resampling, matching,
climatologies), `docs/api/`, `docs/dev/` (excluded from the build).
GitHub Pages is published by `.github/workflows/docs.yml`. Update docs in the
same change as code.

- The site is <https://brorfred.github.io/seagrid/>; `docs/conf.py` sets
  `html_baseurl` and the GitHub link. Pushing `master` to `github` deploys it.
- `docs/sources/_generated.md` is written from the registry by
  `docs/conf.py` at build time; don't edit it.
- `docs/getting_started/credentials.md` has one section per provider that
  needs an account, and lists the sources that need none.
- `docs/changelog.md` gets an `## X.Y.Z (unreleased)` entry with every
  user-visible change.
- `README.md` follows the readme-best-practices template
  (<https://github.com/jehna/readme-best-practices>): tagline, intro,
  Installing / Getting started (+ Initial configuration), Features,
  Configuration, Developing (Building, Deploying / Publishing),
  Contributing, Links, Licensing. It is also the PyPI page, so links are
  absolute URLs, and its code examples must run.

## tracmass

seagrid is the upstream of the ocean-model readers that tracmass
(`~/code/tracmass/tracmass_jax`, branch `seagrid_upstream`) uses: `glorys`,
`ecco2`, `scrippsgog`, `inventory`, `download.cache` (tracmass's
`zarr_cache`) and the coast helpers in `geospatial`. tracmass depends on
seagrid (a path dependency for now; it can move to `seagrid>=2.5` from
PyPI). Changes to these readers must keep their output, chunking, cache
layout and file names identical to what tracmass reads, and should be
checked with tracmass's test suite.

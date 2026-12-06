# seagrid

> One interface for downloading, caching, opening, regridding and matching
> gridded ocean data.

seagrid gives every ocean data product the same Python functions. Whether a
product comes from NASA, Copernicus Marine, an OPeNDAP server or a local
disk, you open it with `open_dataset`, get its grid with `grid()`, put it on
another grid with `regrid`, and look up values at ship or float positions
with `match`. seagrid downloads the files the first time you ask for them
and keeps them in a local cache. Every dataset comes back as an
[xarray](https://xarray.dev) object with the same conventions: `lat`/`lon`
coordinates, latitude ascending, longitude in -180 to 180, and SST in °C.

Supported products:

- **Ocean colour:** MODIS, VIIRS, SeaWiFS, OLCI, OC-CCI, Copernicus-GlobColour
- **Sea surface temperature:** OSTIA, ACSPO, AVHRR OI, MUR
- **Sea level:** DUACS altimetry (sea level and geostrophic currents)
- **Ocean models:** SMOC, CMEMS BGC, MIMOC, the GLORYS12 reanalysis on its
  regular grid, and GLORYS12, ECCO2 and the Scripps Gulf of Guinea run on
  their own grids (used by tracmass)
- **Primary production:** VGPM, Eppley-VGPM, CbPM, CAFE (Oregon State),
  the BICEP product of Kulk et al. (2020) and Copernicus-GlobColour
- **Static fields:** bathymetry (GEBCO) and Longhurst biogeographical
  provinces

## Installing / Getting started

seagrid needs Python 3.11 or newer.

```bash
pip install seagrid                 # or, in a uv project: uv add seagrid
seagrid init ~/.config/seagrid      # write a commented settings file
```

```python
from seagrid import ostia

sst = ostia.open_dataset("2010-06-01")
```

`pip install` installs seagrid and the `seagrid` command.
`seagrid init` writes `~/.config/seagrid/seagrid.toml`, a commented copy of
every default setting. The Python line downloads the OSTIA SST field for
1 June 2010 into the cache and returns it as an `xarray.Dataset`. Later
calls open the cached file. OSTIA needs a free Copernicus Marine account
(see *Initial configuration*).

### Initial configuration

1. **Choose where data are cached.** Set `basedatadir` in
   `~/.config/seagrid/seagrid.toml`. The default is `~/.seagrid`.
2. **Set up accounts for the providers you use.** Three providers need a
   free account; all other sources, OC-CCI included, need none:

   | Provider | Sources |
   |---|---|
   | Copernicus Marine | OSTIA, SMOC, CMEMS BGC, GlobColour |
   | NASA Earthdata | MODIS, VIIRS, SeaWiFS, OLCI, AVHRR OI, MUR |
   | Mercator Ocean | GLORYS12 |

   The [credentials guide](https://brorfred.github.io/seagrid/getting_started/credentials.html)
   shows how to set up each one. `seagrid init` warns about the ones that
   are missing.

3. **Check the result:**

   ```bash
   seagrid config files   # which settings files seagrid reads
   seagrid credentials    # which provider accounts seagrid can find
   seagrid sources        # every source, its variants and time ranges
   ```

If `copernicusmarine`, `earthaccess` or `pyhdf` will not install, you can
leave them out; see the
[installation guide](https://brorfred.github.io/seagrid/getting_started/installation.html).

## Features

- **The same functions for every source.** `open_dataset`, `open_mfdataset`,
  `download_range`, `time_range`, `grid` and the rest work the same way
  everywhere, on a module per source:

  ```python
  from seagrid import modis, ostia

  chl = modis.open_dataset("2023-06-01", "chlor_a", timetype="monthly")
  july = ostia.open_mfdataset("2010-07-01", "2010-07-31")
  ostia.time_range()                   # first and last available date
  nrt = ostia.source(variant="nrt")    # near-real-time product
  ```

- **Regridding** of one time step onto any other grid, with
  [pyresample](https://pyresample.readthedocs.io):
  `modis.regrid(ostia.grid(), "2023-06-01", "chlor_a")`.
- **Matching** point observations to any source in space and time:
  `ostia.match(lon, lat, time, "sst", days_behind=1)`.
- **Monthly climatologies** of any source on any grid, cached:
  `modis.climatology("chlor_a", grid=ostia.grid())`.
- **Geographic fields** on every source's grid, cached in memory and on
  disk: `lats()`, `lons()`, `area()`, `landmask()`, `distance_from_land()`,
  and the Longhurst provinces, biomes and basins (`longhurst_provinces()`).
- **Regions.** Give a project one bounding box, and every source returns
  only that box; where the server allows it, only the box is downloaded
  (see *Working on one region* below).
- **A command-line tool** for downloads and checks:

  ```bash
  seagrid download ostia 2010-06-01 2010-06-30
  seagrid downloaded ostia               # which dates are cached
  seagrid check modis_a 2023-06-01       # is the date on the server?
  ```

### Working on one region

Most projects study one region. Set a bounding box once in the project's
settings file, for example `./seagrid.toml` in the directory you work in:

```toml
[default]
latmin = 30
latmax = 60
lonmin = -40
lonmax = 0
subset_download = true   # download only the box where the server can
```

Every source now covers only the box:

```python
from seagrid import ostia

ostia.bbox                              # (30.0, 60.0, -40.0, 0.0)
sst = ostia.open_dataset("2010-06-01")  # lat 30 to 60, lon -40 to 0
ostia.grid(), ostia.landmask()          # the grid and land mask of the box
```

The grid, the geographic fields (`lats()`, `area()`, `landmask()`,
`distance_from_land()`, the Longhurst provinces), monthly means,
`match` and `climatology` all follow the box. A box can also be given to
one source object, and changed later:

```python
import seagrid

nwa = seagrid.get_source("ostia", latmin=30, latmax=60, lonmin=-40, lonmax=0)
nwa.bbox = (35, 50, -30, -10)           # (latmin, latmax, lonmin, lonmax)
nwa.bbox = None                         # the whole globe again
```

With `subset_download = true`, Copernicus Marine subsets (`glorys_phy`,
`globcolour`, `duacs`)
and OPeNDAP sources (`oc_cci`) download only the box, into files with the
box in their names (`glorys12_my_201006_N30-N60_W40-E0.zarr`). Other
sources download whole files and cut out the box when they are opened.
The ocean models read by tracmass (`glorys`, `ecco2`, `scrippsgog`) always
cover their whole grid. Boxes across the dateline are not supported yet.
The [regions guide](https://brorfred.github.io/seagrid/user_guide/regions.html)
has the details.

## Configuration

seagrid reads its settings from TOML files with
[Dynaconf](https://www.dynaconf.com). A later file overrides an earlier one:

1. `/etc/seagrid/seagrid.toml`, for every user on the machine
2. `~/.config/seagrid/seagrid.toml`, your own defaults
3. `./seagrid.toml`, this project's settings
4. `./sg_*.toml`, per-run files, sorted by name
5. the file named by `$SEAGRID_SETTINGS_FILE_FOR_DYNACONF`

Each of the first three locations can also hold a `.secrets.toml` for
credentials. Any key can be set from an environment variable with the
`SEAGRID_` prefix, for example `SEAGRID_BASEDATADIR=/data/seagrid`. The
most common keys are below. All of them are listed in the
[settings reference](https://brorfred.github.io/seagrid/configuration/settings.html).

#### basedatadir

Type: `String`
Default: `"~/.seagrid"`

Root directory of the cache. Each source keeps its files in a directory
below it.

```toml
[default]
basedatadir = "/data/seagrid"
```

#### datadir

Type: `String`
Default: a directory below `basedatadir`, per source

Where one source keeps its files. Set it in that source's section.

```toml
[ostia]
datadir = "/scratch/ostia"
```

#### latmin / latmax / lonmin / lonmax

Type: `Number`
Default: `-90`, `90`, `-180`, `180` (the whole globe)

Bounding box of every source, in degrees with longitudes from -180 to
180. Set it in `[default]` for a project, or in one source's section.

#### subset_download

Type: `Boolean`
Default: `false`

Download only the bounding box from servers that can cut out a region
(Copernicus Marine subsets, OPeNDAP).

#### progress

Type: `Boolean`
Default: `false`

Show progress bars for downloads.

#### timeout

Type: `Integer`
Default: `60`

Seconds to wait for a server to respond.

#### username / password

Type: `String`
Default: not set

Credentials for a Copernicus Marine source, in its section of
`.secrets.toml`, never in `seagrid.toml`:

```toml
# ~/.config/seagrid/.secrets.toml
[ostia]
username = "my-copernicus-user"
password = "..."
```

## Developing

```bash
git clone https://github.com/brorfred/seagrid.git
cd seagrid/
uv sync
uv run pytest
```

`uv sync` creates `.venv` with seagrid in editable mode and the development
tools (pytest, ruff, mypy). `uv run pytest` runs the quick tests, which use
synthetic data and need no network. The longer test levels are:

```bash
uv run pytest --level=install  # + settings, packaging, a clean install, docs
uv run pytest --level=full     # + every remote source (network, slow)
```

### Building

```bash
uv build
uv run --group docs sphinx-build -b html docs docs/_build/html
```

`uv build` writes the wheel and source archive to `dist/`. The second
command builds the documentation into `docs/_build/html`.

### Deploying / Publishing

Releases are published to [PyPI](https://pypi.org/project/seagrid/) with
`uv version --bump ...`, `uv build` and `uv publish`. The steps are in the
[development guide](https://brorfred.github.io/seagrid/development/index.html).
The documentation is built and published to GitHub Pages by GitHub Actions
on every push to `master`.

## Contributing

If you'd like to contribute, please fork the repository and use a feature
branch. Pull requests are warmly welcome, and so are reports of sources that
have moved or stopped working.

Code follows the NumPy and xarray conventions: NumPy-style docstrings, type
hints, and `ruff` formatting (`uv run ruff format src tests`). Every new
function needs a quick test. To add a data source, follow *Adding a source*
in [`CLAUDE.md`](https://github.com/brorfred/seagrid/blob/master/CLAUDE.md). The
[development guide](https://brorfred.github.io/seagrid/development/index.html)
describes the test levels.

## Links

- Documentation: https://brorfred.github.io/seagrid/
- Repository: https://github.com/brorfred/seagrid
- Issue tracker: https://github.com/brorfred/seagrid/issues
- PyPI: https://pypi.org/project/seagrid/
- Changelog: https://brorfred.github.io/seagrid/changelog.html
- Related projects:
  - pyresample: https://github.com/pytroll/pyresample
  - xarray: https://github.com/pydata/xarray
  - Copernicus Marine Toolbox: https://github.com/mercator-ocean/copernicus-marine-toolbox
  - earthaccess: https://github.com/nsidc/earthaccess

## Licensing

The code in this project is licensed under the MIT license; see
[`LICENSE`](https://github.com/brorfred/seagrid/blob/master/LICENSE).

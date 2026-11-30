# seagrid

seagrid gives one interface for downloading, caching, opening, regridding
and matching gridded ocean data: satellite ocean colour (MODIS, VIIRS,
SeaWiFS, OLCI, OC-CCI), sea surface temperature (OSTIA, ACSPO, AVHRR OI,
MUR), ocean models (SMOC, CMEMS BGC, MIMOC, and GLORYS12, ECCO2 and the
Scripps Gulf of Guinea run on their own grids for tracmass), primary
production (CAFE), bathymetry (GEBCO) and biogeographic regions
(Longhurst).

```python
from seagrid import ostia

ds = ostia.open_dataset("2010-06-01")   # downloads the file on first use
```

## Installation

```bash
uv add seagrid        # or: pip install seagrid
seagrid init ~/.config/seagrid
```

`seagrid init` writes a commented settings file.  Set `basedatadir` in that
file to the directory where downloaded data should be cached.  Credentials
for Copernicus Marine, NASA Earthdata and Mercator Ocean go in
`~/.config/seagrid/.secrets.toml` or the providers' own login files
(`copernicusmarine login`, `~/.netrc`).  If `copernicusmarine`,
`earthaccess` or `pyhdf` will not install, seagrid can be installed without
them (`docs/getting_started/installation.md`).  Documentation:
<https://brorfred.github.io/seagrid/>.

## Development

```bash
uv sync
uv run pytest                  # quick tests
uv run pytest --level=install  # + configuration, packaging, docs
uv run pytest --level=full     # + every remote data source (network, slow)
uv run --group docs sphinx-build -b html docs docs/_build/html
```

See `CLAUDE.md` for the coding conventions and `docs/dev/refactor_2_5.md` for
the ongoing 2.5 refactoring.

## License

MIT; see `LICENSE`.

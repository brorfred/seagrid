# Quickstart

## Write a settings file

```bash
seagrid init ~/.config/seagrid     # commented template with every default
seagrid config files               # which files seagrid reads
seagrid sources                    # the configured sources and their time ranges
```

Edit `basedatadir` in `~/.config/seagrid/seagrid.toml` to choose where
downloaded data are cached.

## Open a dataset

```python
from seagrid import ostia, modis

sst = ostia.open_dataset("2010-06-01")                 # °C, lat ascending
par = modis.open_dataset("2023-06-01", "par", timetype="monthly")
series = ostia.open_mfdataset("2010-06-01", "2010-06-30")
ostia.time_range(), ostia.grid()
```

The first call downloads the file into the cache, and later calls open the
cached copy.  Every source module has the same functions, listed in
{doc}`../user_guide/sources`.  For a near-real-time or otherwise configured
variant, ask the module for another source object:

```python
nrt = ostia.source(variant="nrt")
nrt.open_dataset("today")
```

## Work on one region

Put a bounding box in the project's `seagrid.toml` (or `sg_project.toml`)
and every source returns only that region; with `subset_download`, the
servers that can cut out a region send only the box:

```toml
[default]
latmin = 30
latmax = 60
lonmin = -40
lonmax = 0
subset_download = true
```

```python
ostia.bbox                          # (30.0, 60.0, -40.0, 0.0)
ostia.open_dataset("2010-06-01")    # lat 30–60, lon -40–0
```

See {doc}`../user_guide/regions` for what follows the box and which
servers send only the box.

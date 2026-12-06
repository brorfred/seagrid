# Regions (bounding boxes)

Most projects need one region, not the whole globe.  Give every source a
bounding box once, and everything it returns covers only that box.

## One box for a project

Put the box in the project's settings file, e.g. `sg_project.toml` in the
directory you work in (see [Configuration](../configuration/index.md)):

```toml
[default]
latmin = 30
latmax = 60
lonmin = -40
lonmax = 0
```

Every source now has this box:

```python
from seagrid import ostia

ostia.bbox                          # (30.0, 60.0, -40.0, 0.0)
ds = ostia.open_dataset("2010-06-01")   # lat 30–60, lon -40–0
```

The box can also be set for one source only (in its own section, such as
`[ostia]`), or for one source object:

```python
import seagrid

src = seagrid.get_source("ostia", latmin=30, latmax=60, lonmin=-40, lonmax=0)
src.bbox = (30, 60, -40, 0)         # (latmin, latmax, lonmin, lonmax); None removes it
```

`seagrid.ostia` is one object shared by the whole session, so setting
`seagrid.ostia.bbox` changes it for every caller.  Use `ostia.source(...)`
or `get_source(...)` for a separate object.

Latitudes and longitudes are in degrees, with longitudes from -180 to 180.
A cell is in the box if its centre is (edges included).  Boxes across the
dateline (`lonmin > lonmax`) are not supported yet.

## What follows the box

With a box, a source works as if its grid were only the box:

| Member | With a box |
|---|---|
| `open_dataset`, `open_dataarray`, `open_mfdataset` | only the cells in the box |
| `grid()` | the part of the grid in the box (`grid(full=True)` gives the whole grid) |
| `lats()`, `lons()`, `dx()`, `dy()`, `area()` | on the box |
| `landmask()` | on the box, stored with the box in its name |
| `distance_from_land()`, `longhurst_*()` | cut from the whole-grid field, so land and provinces just outside the box count |
| monthly and 8-day means | built from the box and cached with the box in the file name |
| `match()` | positions outside the box are not matched (NaN) |
| `climatology()` | built from the box; the box is in the cache name |

`open_dataset(..., lat_bounds=..., lon_bounds=...)` cuts out another box
for one call.

`distance_from_land()` and the filled Longhurst provinces are computed once
on the whole grid and shared by every box.  For sources that take land from
their own data (OSTIA, SMOC, ...; see [Data sources](sources.md)), this
opens one whole time step.

## Downloading only the box

Without more settings the whole file is downloaded and the box is cut out
when it is opened, so the cache can serve any box.  To download only the
box, where the server can send a region, add:

```toml
[default]
subset_download = true
```

| Sources | With `subset_download = true` |
|---|---|
| Copernicus Marine sources with `method = "subset"` (`glorys_phy`, `globcolour`, `duacs`) | the box is passed to `copernicusmarine subset`; for datasets without a subset service the box is read from the original file over HTTP |
| OPeNDAP sources (`oc_cci`) | only the box is read from the server |
| all others (NASA OB.DAAC, HTTP, Earthdata, Copernicus original files) | the whole file is downloaded, as without the setting (logged once) |

Files downloaded this way carry the box in their names, so files of
different boxes and whole files never mix:

```text
glorys12_my_201006_N30-N60_W40-E0.zarr      # glorys_phy, June 2010
```

The request covers exactly the grid cells whose centres are in the box, so
the data are the same as those cut from a whole file.  A different box means a
new download.

## Products too large to download whole

Some products cannot be downloaded for the whole globe: GlobColour's OLCI
300 m variants (`variant="olci_300m"` and `"olci_300m_nrt"`) have 64800 x
32400 cells, about 8 GB per variable and day.  They have
`require_bbox = true`, so they

- refuse to download without a box (`ValueError`, before anything is
  fetched),
- always download only the box, with or without `subset_download`,
- warn above `warn_box_cells` (25 million cells, about 100 MB per variable
  and day: a box of about 25° x 30°), and refuse above `max_box_cells`
  (200 million cells, about 800 MB).

```python
from seagrid import globcolour

hr = globcolour.source(variant="olci_300m_nrt",
                       latmin=-40, latmax=-30, lonmin=10, lonmax=25)
hr.check_box_size()          # cells in the box; warns or raises if too large
chl = hr.open_dataarray("2026-12-01", "chlor_a", timetype="daily")
```

Raise the limits in the settings (`[globcolour.variants.olci_300m]`,
`max_box_cells = ...`) if you need a larger box and have the disk for it.

## Models read by tracmass

The ocean models read by tracmass (`glorys`, `ecco2`, `scrippsgog`) ignore
the box and the setting: tracmass indexes their grid with global `i`/`j`
and cuts out regions itself.

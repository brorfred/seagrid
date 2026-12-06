# Data sources

Every source has the same interface (see {doc}`../user_guide/sources`):

```python
import seagrid

src = seagrid.get_source("ostia")            # or variant="nrt"
ds = src.open_dataset("2010-06-01")          # downloads on first use
monthly = src.open_dataset("2010-06-01", timetype="monthly")
series = src.open_mfdataset("2010-06-01", "2010-06-30")
```

```bash
seagrid sources                 # this table in the terminal
seagrid describe ostia
```

Every source also has a module with the same members, e.g.
`from seagrid import ostia; ostia.open_dataset("2010-06-01")`.  The ocean
models on their own grids (`glorys`, `ecco2`, `scrippsgog`) are described in
{doc}`../user_guide/models`.

## Remote-sensing reflectance

The ocean-colour sources offer every band of remote-sensing reflectance
(sr⁻¹) in their archive as a variable, named as in SeaDAS (`Rrs_<nm>`).
Each band is one file, downloaded when it is first asked for:

```python
from seagrid import modis

rrs = modis.open_dataset("2023-06-01", "Rrs_443", timetype="monthly")
[v for v in modis.data_vars if v.startswith("Rrs_")]
```

| Source | Rrs bands (nm) |
|---|---|
| `modis_a` (MODIS-Aqua) | 412, 443, 469, 488, 531, 547, 555, 645, 667, 678 |
| `viirs` (Suomi-NPP) | 410, 443, 486, 551, 671 |
| `viirs`, `variant="noaa20"` | 411, 445, 489, 556, 667 |
| `seawifs` | 412, 443, 490, 510, 555, 670 |
| `olci` (Sentinel-3A, and `variant="s3b"`) | 400, 412, 443, 490, 510, 560, 620, 665, 674, 681, 709 |
| `oc_cci`, `oc_cci_local` | 412, 443, 490, 510, 560, 665 |
| `globcolour` (merged multi-sensor) | 412, 443, 490, 555, 670 |
| `globcolour`, `variant="olci"` | 400, 412, 443, 490, 510, 560, 620, 665, 674, 681, 709 |

The NASA bands are the same for daily, 8-day and monthly files and for
both resolutions.  The OC-CCI bands come from its `RRS` files (`oc_cci`)
or the all-products files (`oc_cci_local`).  GlobColour's bands are the
same daily (L3) and monthly (L4).

## Copernicus-GlobColour

`globcolour` reads the merged multi-sensor GlobColour products of
Copernicus Marine (4 km): daily L3 fields, which have gaps under clouds, and
monthly L4 fields.  GlobColour spreads its variables over several
datasets; seagrid picks the dataset from the variable, and gives the
variables SeaDAS names (`CHL` is `chlor_a`, `RRS443` is `Rrs_443`, `KD490`
is `kd_490`):

| Variables | Daily | Monthly |
|---|---|---|
| `chlor_a` and the phytoplankton groups `diato`, `dino`, `green`, `hapto`, `micro`, `nano`, `pico`, `prochlo`, `prokar` | yes | yes |
| `Rrs_412` ... `Rrs_670`, `kd_490`, `zsd`, `spm`, `bbp`, `cdm`, `poc`, `doc` | yes | yes |
| `pp` (primary production) | – | yes |

```python
from seagrid import globcolour

pp = globcolour.open_dataarray("2010-06-01", "pp")   # monthly, the default
chl = globcolour.source(variant="gapfree").open_dataarray(
    "2010-06-15", "chlor_a", timetype="daily")     # daily, gaps filled
```

Variant `gapfree` has the daily gap-free L4 `chlor_a`, `kd_490` and
`zsd`; variant `olci` has Sentinel-3 OLCI alone (from April 2016).  Each
variable and time step is one Zarr store, so with `subset_download = true`
only the bounding box is downloaded (see {doc}`../user_guide/regions`).
A Copernicus Marine account is needed.

## All sources

```{include} _generated.md
```

# seagrid

**seagrid** gives one interface for downloading, caching, opening, regridding
and matching gridded ocean data: satellite ocean colour, sea surface
temperature, ocean models, bathymetry and biogeographic regions.

```python
from seagrid import ostia

ds = ostia.open_dataset("2010-06-01")   # downloads the file on first use
ds.sst.sel(lat=slice(30, 60), lon=slice(-40, 0)).plot()

ostia.bbox = (30, 60, -40, 0)           # or set latmin, ... once per project
ostia.open_dataset("2010-06-01")        # only the box from now on
```

::::{grid} 1 2 2 2
:gutter: 3

:::{grid-item-card} Getting started
:link: getting_started/index
:link-type: doc
Install seagrid, set up credentials and open your first dataset.
:::

:::{grid-item-card} Configuration
:link: configuration/index
:link-type: doc
Where the settings files live, and every key they can hold.
:::

:::{grid-item-card} Data sources
:link: sources/index
:link-type: doc
The products seagrid can read, their time ranges and variables.
:::

:::{grid-item-card} Regions
:link: user_guide/regions
:link-type: doc
One bounding box for a project: every source returns, and where it can
downloads, only that region.
:::

:::{grid-item-card} User guide
:link: user_guide/index
:link-type: doc
Grids, time types, downloads, resampling, matching and climatologies.
:::

:::{grid-item-card} API reference
:link: api/index
:link-type: doc
Every public module, class and function.
:::
::::

```{toctree}
:hidden:
:maxdepth: 2

getting_started/index
configuration/index
sources/index
user_guide/index
api/index
development/index
changelog
```

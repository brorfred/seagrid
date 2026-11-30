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

```{include} _generated.md
```

"""seagrid's data sources: one interface for every product.

Every source is a :class:`DataSource` with the same methods, whatever the
provider: ``filename``, ``local_path``, ``remote_url``, ``download``,
``download_range``, ``check_remote``, ``downloaded``, ``open_dataset``,
``open_dataarray``, ``open_mfdataset``, ``grid``, ``time_range``,
``dtm_vec`` and ``describe``.

Examples
--------
>>> import seagrid
>>> seagrid.list_sources()  # doctest: +SKIP
['acspo', 'modis_a', 'oc_cci', 'ostia']
>>> sst = seagrid.get_source("ostia")  # doctest: +SKIP
>>> ds = sst.open_dataset("2010-06-01")  # doctest: +SKIP
>>> monthly = sst.open_dataset("2010-06-01", timetype="monthly")  # doctest: +SKIP
"""

from seagrid.sources import registry
from seagrid.sources.base import DataSource  # noqa: F401
from seagrid.sources.families import (  # noqa: F401
    CopernicusSource,
    EarthdataSource,
    HTTPSource,
    LocalSource,
    OBPGSource,
    OpendapSource,
)
from seagrid.sources.registry import get_source, list_sources, register, source_class

# The classes are importable from here but documented in their own modules.
__all__ = ["get_source", "list_sources", "register", "registry", "source_class"]

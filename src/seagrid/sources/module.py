"""Module-level access to a data source: ``from seagrid import ostia``.

Each built-in source has a module (``seagrid.ostia``, ``seagrid.modis``,
...) whose attributes are those of the source object, so

>>> from seagrid import ostia
>>> ostia.filename("2010-06-01")
'20100601120000-UKMO-L4_GHRSST-SSTfnd-OSTIA-GLOB_REP-v02.0-fv02.0.nc'

is the same as ``seagrid.get_source("ostia").filename("2010-06-01")``.
The module attributes always reflect the current settings, so a changed
configuration environment (:func:`seagrid.config.change_env`) takes effect
at the next call.  ``ostia.source(variant="nrt", datadir=...)`` returns a
separate source object for a variant or with overridden settings.

A source module is two lines::

    from seagrid.sources.module import bind

    __getattr__, __dir__, source = bind("ostia")
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from seagrid.sources.base import DataSource

__all__ = ["bind"]


def _key(name: str) -> str:
    from seagrid import config

    section = config.source_settings(name).as_dict()
    return f"{config.settings.current_env}:{sorted(section.items())!r}"


def bind(
    name: str, extra: tuple[str, ...] = ()
) -> tuple[Callable[[str], Any], Callable[[], list[str]], Callable[..., DataSource]]:
    """Return ``__getattr__``, ``__dir__`` and ``source`` for a source module.

    Parameters
    ----------
    name : str
        The registry name of the source, e.g. ``"ostia"``.
    extra : tuple of str, optional
        Names the module defines itself, listed by ``dir()``.

    Returns
    -------
    getattr : callable
        Module ``__getattr__`` delegating to the default source object.
    dir : callable
        Module ``__dir__`` listing the source's public members.
    source : callable
        ``source(variant=None, **overrides)``, returning a new source object.

    Notes
    -----
    The default object is created on first use and kept while the source's
    settings stay the same, so its cached grids are reused between calls.
    """
    cache: dict[str, DataSource] = {}

    def source(variant: str | None = None, **overrides: Any) -> DataSource:
        """Return a source object, optionally for a variant or with overrides.

        Parameters
        ----------
        variant : str, optional
            Product variant, e.g. ``"nrt"``.
        **overrides
            Settings that replace the configured ones for this object.

        Returns
        -------
        DataSource
        """
        from seagrid.sources.registry import get_source

        return get_source(name, variant, **overrides)

    # Belongs to the calling module, so documentation tools list it there.
    source.__module__ = sys._getframe(1).f_globals.get("__name__", __name__)

    def default() -> DataSource:
        key = _key(name)
        if key not in cache:
            cache.clear()
            cache[key] = source()
        return cache[key]

    def __getattr__(attr: str) -> Any:
        if attr.startswith("__"):
            raise AttributeError(attr)
        try:
            return getattr(default(), attr)
        except AttributeError:
            raise AttributeError(
                f"seagrid source {name!r} has no attribute {attr!r}"
            ) from None

    def __dir__() -> list[str]:
        from seagrid.sources.registry import source_class

        members = {m for m in dir(source_class(name)) if not m.startswith("_")}
        return sorted(members | {"source", *extra})

    return __getattr__, __dir__, source

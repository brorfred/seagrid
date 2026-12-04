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

The bounding box can be set on the module, for the rest of the session:

>>> ostia.bbox = (30, 60, -40, 0)
>>> ostia.grid().shape
(600, 800)
>>> ostia.bbox = None

The module's own object, the one its attributes come from, is
``ostia.source.default()``.

A source module is two lines::

    from seagrid.sources.module import bind

    __getattr__, __dir__, source = bind("ostia")
"""

from __future__ import annotations

import sys
import types
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from seagrid.sources.base import DataSource

__all__ = ["SETTABLE", "SourceFactory", "bind"]


class SourceFactory(Protocol):
    """The ``source`` function of a source module."""

    def __call__(self, variant: str | None = None, **overrides: Any) -> DataSource:
        """Return a new source object."""
        ...

    def default(self) -> DataSource:
        """Return the module's own source object."""
        ...


#: Attributes that can be set on a source module (``ostia.bbox = ...``); they
#: are set on the module's object and kept when it is created again.
SETTABLE = frozenset({"bbox"})


def _key(name: str) -> str:
    from seagrid import config

    section = config.source_settings(name).as_dict()
    return f"{config.settings.current_env}:{sorted(section.items())!r}"


def bind(
    name: str, extra: tuple[str, ...] = ()
) -> tuple[Callable[[str], Any], Callable[[], list[str]], SourceFactory]:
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
    state: dict[str, Any] = {}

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
            obj = source()
            for attr, value in state.items():
                setattr(obj, attr, value)
            cache[key] = obj
        return cache[key]

    source.default = default  # type: ignore[attr-defined]

    class SourceModule(types.ModuleType):
        """A source module whose :data:`SETTABLE` attributes set the source's."""

        def __setattr__(self, attr: str, value: Any) -> None:
            if attr in SETTABLE:
                obj = default()
                setattr(obj, attr, value)  # validates; raises for a bad value
                state[attr] = getattr(obj, attr)
                return
            super().__setattr__(attr, value)

    module = sys.modules.get(source.__module__)
    if module is not None and type(module) is types.ModuleType:
        module.__class__ = SourceModule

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

    return __getattr__, __dir__, source  # type: ignore[return-value]

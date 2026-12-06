"""The registry of seagrid data sources.

Every :class:`~seagrid.sources.DataSource` subclass with a ``name`` is
registered when its module is imported.  The modules of the built-in sources
are listed in :data:`BUILTIN_MODULES` and imported on first use, so
``get_source("ostia")`` works without importing anything first.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from seagrid.sources.base import DataSource

__all__ = ["BUILTIN_MODULES", "get_source", "list_sources", "register", "source_class"]

#: Registered source classes by name and alias (lower case).
_REGISTRY: dict[str, type[DataSource]] = {}

#: Module of each built-in source, imported when the source is first requested.
BUILTIN_MODULES: dict[str, str] = {
    "modis_a": "seagrid.sources.ocean_colour.modis",
    "oc_cci": "seagrid.sources.ocean_colour.oc_cci",
    "ostia": "seagrid.sources.sst.ostia",
    "acspo": "seagrid.sources.sst.acspo",
    "viirs": "seagrid.sources.ocean_colour.viirs",
    "seawifs": "seagrid.sources.ocean_colour.seawifs",
    "olci": "seagrid.sources.ocean_colour.olci",
    "globcolour": "seagrid.sources.ocean_colour.globcolour",
    "smoc": "seagrid.sources.model.smoc",
    "cmems_globgc": "seagrid.sources.model.cmems_globgc",
    "glorys_carb": "seagrid.sources.model.glorys_carb",
    "glorys_phy": "seagrid.sources.model.glorys_phy",
    "duacs": "seagrid.sources.sealevel.duacs",
    "glorys": "seagrid.sources.model.glorys",
    "ecco2": "seagrid.sources.model.ecco2",
    "scrippsgog": "seagrid.sources.model.scrippsgog",
    "avhrr": "seagrid.sources.sst.ghrsst",
    "mur25": "seagrid.sources.sst.ghrsst",
    "tiho_psd": "seagrid.sources.ocean_colour.carbon",
    "bicep_poc": "seagrid.sources.ocean_colour.carbon",
    "bicep_cp": "seagrid.sources.ocean_colour.carbon",
    "vgpm": "seagrid.sources.pp.ocean_productivity",
    "eppley": "seagrid.sources.pp.ocean_productivity",
    "cbpm": "seagrid.sources.pp.ocean_productivity",
    "cafe": "seagrid.sources.pp.ocean_productivity",
    "gebco": "seagrid.sources.static.gebco",
    "longhurst": "seagrid.sources.static.longhurst",
    "mimoc": "seagrid.sources.model.mimoc",
    "oc_cci_local": "seagrid.sources.local",
    "kd_cci": "seagrid.sources.local",
    "ifado": "seagrid.sources.local",
    "psm": "seagrid.sources.pp.psm",
    "mercator12": "seagrid.sources.local",
}

# Aliases of the built-in sources, so they resolve before their module is imported.
_BUILTIN_ALIASES: dict[str, str] = {
    "modis": "modis_a",
    "modis_aqua": "modis_a",
    "occci": "oc_cci",
    "cmems-globgc": "cmems_globgc",
    "avhrr_oi": "avhrr",
    "oisst": "avhrr",
    "ghrsst": "mur25",
    "mur": "mur25",
    "tiho-psd": "tiho_psd",
    "psd": "tiho_psd",
    "oc-cci-local": "oc_cci_local",
    "s05": "ifado",
    "kulk2020": "psm",
    "eppley_vgpm": "eppley",
    "glorys12": "glorys",
    "glorys12_my": "glorys_phy",
    "cube92": "ecco2",
    "gog": "scrippsgog",
}


def register(cls: type[DataSource]) -> type[DataSource]:
    """Add a source class to the registry under its name and aliases.

    Called automatically for every :class:`DataSource` subclass that sets
    ``name`` (pass ``register=False`` in the class statement to opt out).

    Parameters
    ----------
    cls : type
        The source class.

    Returns
    -------
    type
        *cls*, so this can be used as a decorator.

    Raises
    ------
    ValueError
        If another class is already registered under one of the names.
    """
    for key in (cls.name, *cls.aliases):
        key = key.lower()
        other = _REGISTRY.get(key)
        if other is not None and other.__qualname__ != cls.__qualname__:
            raise ValueError(
                f"source name {key!r} is already used by {other.__qualname__}"
            )
        _REGISTRY[key] = cls
    return cls


def source_class(name: str) -> type[DataSource]:
    """Return the class of a source.

    Parameters
    ----------
    name : str
        Source name or alias, e.g. ``"ostia"`` or ``"modis"``.

    Returns
    -------
    type

    Raises
    ------
    KeyError
        If no source has that name.
    """
    key = name.lower()
    key = _BUILTIN_ALIASES.get(key, key)
    if key not in _REGISTRY and key in BUILTIN_MODULES:
        importlib.import_module(BUILTIN_MODULES[key])
    try:
        return _REGISTRY[key]
    except KeyError:
        raise KeyError(
            f"Unknown data source {name!r}; available: {', '.join(list_sources())}"
        ) from None


def get_source(name: str, variant: str | None = None, **overrides: Any) -> DataSource:
    """Return a data source object.

    Parameters
    ----------
    name : str
        Source name or alias, e.g. ``"ostia"`` or ``"modis"``.
    variant : str, optional
        Product variant, e.g. ``"nrt"`` (see the source's ``variants``).
    **overrides
        Settings that replace the configured ones for this object only,
        e.g. ``datadir="/scratch/ostia"``.

    Returns
    -------
    DataSource

    Examples
    --------
    >>> import seagrid
    >>> ostia = seagrid.get_source("ostia")
    >>> ostia.name, ostia.timetypes
    ('ostia', ('daily', '8day', 'monthly'))
    """
    return source_class(name)(variant=variant, **overrides)


def list_sources() -> list[str]:
    """Return the names of all available data sources (without aliases).

    Returns
    -------
    list of str
        Sorted source names.
    """
    names = {cls.name for cls in _REGISTRY.values()} | set(BUILTIN_MODULES)
    return sorted(names)

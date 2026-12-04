"""Configuration management for seagrid.

Settings are handled by Dynaconf_ in the same way as in ``tracmass``.  The
package template :data:`TEMPLATE` (``settings_template.toml``) is always
loaded first and gives the defaults.  It is followed by these files, in order
of increasing priority (missing files are skipped):

1. Global settings: ``/etc/seagrid/seagrid.toml``
2. User settings: ``~/.config/seagrid/seagrid.toml``
3. Current directory settings: ``./seagrid.toml``
4. Any ``sg_*.toml`` file in the current directory, sorted by filename
5. The file named by the environment variable
   ``SEAGRID_SETTINGS_FILE_FOR_DYNACONF``

Each of the first three directories may also hold a ``.secrets.toml`` for
credentials, which must never be committed to version control.

Every ``[section]`` is a Dynaconf *environment*.  ``[default]`` applies to
all of them, and every data source reads its own section (``[ostia]``,
``[modis_a]``, ...) with :func:`source_settings`.  Environment variables
prefixed with ``SEAGRID_`` override single keys, e.g.
``SEAGRID_BASEDATADIR=/data/seagrid``.

.. _Dynaconf: https://www.dynaconf.com

Attributes
----------
USER_DIR : pathlib.Path
    User configuration directory, ``~/.config/seagrid``.
GLOB_DIR : pathlib.Path
    Machine-wide configuration directory, ``/etc/seagrid``.
CURR_DIR : pathlib.Path
    The working directory when seagrid was imported.
TEMPLATE : pathlib.Path
    The commented settings template shipped with the package.
settings_files : list of pathlib.Path
    Every settings file checked, in loading order (after :data:`TEMPLATE`).
settings : dynaconf.Dynaconf
    The settings object.

Examples
--------
>>> from seagrid import config
>>> config.source_settings("ostia")["doi"]
'10.48670/moi-00168'
"""

from __future__ import annotations

import functools
import os
import pathlib
import tomllib
import warnings
from collections.abc import Mapping
from typing import Any

from dynaconf import Dynaconf

__all__ = [
    "CREDENTIAL_KEYS",
    "CURR_DIR",
    "DYNACONF_KEYS",
    "GLOB_DIR",
    "TEMPLATE",
    "USER_DIR",
    "change_env",
    "check_settings",
    "init",
    "settings",
    "settings_files",
    "source_names",
    "source_settings",
]

USER_DIR = pathlib.Path("~/.config/seagrid").expanduser()
GLOB_DIR = pathlib.Path("/etc/seagrid")
CURR_DIR = pathlib.Path.cwd()
TEMPLATE = pathlib.Path(__file__).with_name("settings_template.toml")

#: Name of the environment variable naming an extra settings file.
EXTRA_FILE_ENVVAR = "SEAGRID_SETTINGS_FILE_FOR_DYNACONF"


def _settings_files() -> list[pathlib.Path]:
    """Return the settings files to load, in order of increasing priority."""
    files = [
        GLOB_DIR / "seagrid.toml",
        GLOB_DIR / ".secrets.toml",
        USER_DIR / "seagrid.toml",
        USER_DIR / ".secrets.toml",
        CURR_DIR / "seagrid.toml",
        CURR_DIR / ".secrets.toml",
        *sorted(CURR_DIR.glob("sg_*.toml")),
    ]
    extra = os.getenv(EXTRA_FILE_ENVVAR)
    if extra:
        files.append(pathlib.Path(extra).expanduser().absolute())
    return files


settings_files = _settings_files()

settings = Dynaconf(
    environments=True,
    envvar_prefix="SEAGRID",
    preload=[str(TEMPLATE)],
    settings_files=[str(path) for path in settings_files],
    merge_enabled=False,
    load_dotenv=False,
)


#: Dynaconf's own entries in a settings object, not from any settings file.
DYNACONF_KEYS = frozenset({"load_dotenv", "envvar_prefix", "environments"})
#: Credential keys, accepted in any section (they belong in a .secrets.toml).
CREDENTIAL_KEYS = frozenset({"username", "password", "token", "appkey"})

#: Keys any section may set that the template does not show.
OPTIONAL_KEYS = frozenset({"geodir"})


@functools.cache
def _template() -> dict[str, dict[str, Any]]:
    """Return the template as ``{section: {key: value}}`` with lower-case keys.

    Read once; do not modify the result.
    """
    with TEMPLATE.open("rb") as fh:
        raw = tomllib.load(fh)
    return {
        sec.lower(): {k.lower(): v for k, v in table.items()}
        for sec, table in raw.items()
        if isinstance(table, Mapping)
    }


def source_names() -> list[str]:
    """Return the names of all data-source sections in the template.

    Returns
    -------
    list of str
        Section names (Dynaconf environments) other than ``default``, in
        the order they appear in :data:`TEMPLATE`.

    Examples
    --------
    >>> "ostia" in source_names()
    True
    """
    return [name for name in _template() if name != "default"]


def source_settings(name: str) -> Any:
    """Return the settings of one data source.

    The result is an independent Dynaconf object for environment *name*:
    the ``[default]`` keys overlaid with the keys of ``[name]`` from every
    settings file.  Changing its active environment does not affect
    :data:`settings` or any other source.

    Parameters
    ----------
    name : str
        Section (environment) name, e.g. ``"ostia"`` or ``"modis_a"``.

    Returns
    -------
    dynaconf.LazySettings
        The settings of *name*.  Read keys with ``s["key"]`` or
        ``s.get("key", default)``.

    Examples
    --------
    >>> source_settings("acspo")["host"]
    'https://coastwatch.noaa.gov'

    Notes
    -----
    Dynaconf caches one object per environment.  The cache is cleared when a
    ``SEAGRID_*`` environment variable or a settings file changes, so such
    changes take effect at the next call.
    """
    _refresh_cache()
    return settings.from_env(name)


_fingerprint: tuple[Any, ...] | None = None


def _refresh_cache() -> None:
    """Clear Dynaconf's per-environment cache if the inputs have changed."""
    global _fingerprint
    files: list[tuple[str, int | None]] = []
    for path in settings_files:
        for candidate in (
            pathlib.Path(path),
            pathlib.Path(path).with_name(".secrets.toml"),
        ):
            try:
                files.append((str(candidate), candidate.stat().st_mtime_ns))
            except OSError:
                files.append((str(candidate), None))
    env = sorted((k, v) for k, v in os.environ.items() if k.startswith("SEAGRID_"))
    fingerprint = (tuple(env), tuple(files))
    if fingerprint != _fingerprint:
        cache = getattr(settings, "_env_cache", None)
        if isinstance(cache, dict):
            cache.clear()
        _fingerprint = fingerprint


def change_env(new_env: str) -> None:
    """Change the active environment of :data:`settings`.

    Parameters
    ----------
    new_env : str
        The environment (section) to switch to.

    Notes
    -----
    Data sources read their own section with :func:`source_settings` and
    are not affected by the active environment.
    """
    settings.setenv(new_env)


def check_settings(name: str | None = None, *, warn: bool = True) -> list[str]:
    """Find settings keys that seagrid does not know.

    A misspelt key does nothing, silently, because the default from the
    template is used instead.  This compares the keys of each section with
    the keys the template defines for that section and for ``[default]``.
    Keys listed in a section's ``extra_keys`` are accepted too.

    Parameters
    ----------
    name : str, optional
        Section to check.  Default: every section in the template.
    warn : bool, optional
        Issue a :class:`UserWarning` for each unknown key.  Default True.

    Returns
    -------
    list of str
        Unknown keys as ``"section.key"``.

    Warns
    -----
    UserWarning
        For each unknown key, if *warn* is True.
    """
    template = _template()
    default_keys = set(template.get("default", {}))
    names = [name] if name is not None else list(template)
    unknown: list[str] = []
    for section in names:
        known = default_keys | set(template.get(section.lower(), {}))
        loaded = settings.from_env(section).as_dict()
        extra = {str(k).lower() for k in loaded.get("EXTRA_KEYS", []) or []}
        for key in loaded:
            low = str(key).lower()
            if low.endswith("_for_dynaconf") or low in DYNACONF_KEYS:
                continue
            if low not in known | extra | CREDENTIAL_KEYS | OPTIONAL_KEYS | {
                "extra_keys"
            }:
                unknown.append(f"{section}.{low}")
    if warn:
        for key in unknown:
            warnings.warn(
                f"'{key}' is not a seagrid setting and is ignored (misspelt or "
                "retired?).  If your own code reads it, list it in extra_keys.",
                UserWarning,
                stacklevel=2,
            )
    return unknown


def init(
    path: str | os.PathLike[str] = "seagrid.toml", overwrite: bool = False
) -> pathlib.Path:
    """Write the commented settings template to a file.

    Parameters
    ----------
    path : str or os.PathLike, optional
        File to write (a ``.toml`` name), or a directory to write
        ``seagrid.toml`` into.  ``~`` is expanded and missing directories
        are created.  Default ``"seagrid.toml"`` in the current directory.
        Use ``"~/.config/seagrid"`` (:data:`USER_DIR`) for settings that
        apply to every project.
    overwrite : bool, optional
        Replace an existing file.  Default False.

    Returns
    -------
    pathlib.Path
        The file written.

    Raises
    ------
    FileExistsError
        If the file exists and *overwrite* is False.

    Examples
    --------
    >>> import seagrid
    >>> seagrid.config.init("~/.config/seagrid")  # doctest: +SKIP
    PosixPath('/home/user/.config/seagrid/seagrid.toml')
    """
    target = pathlib.Path(path).expanduser().absolute()
    if target.is_dir() or target.suffix != ".toml":
        target = target / "seagrid.toml"
    if target.exists() and not overwrite:
        raise FileExistsError(f"{target} exists; pass overwrite=True to replace it")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(TEMPLATE.read_text())
    if target.absolute() in [p.absolute() for p in settings_files]:
        settings.reload()
    return target

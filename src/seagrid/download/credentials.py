"""Which data providers need an account, and whether its credentials are set up.

Three providers need a (free) account; every other source downloads without
one.  :func:`status` checks, without contacting any server, whether
credentials for each provider can be found in the places seagrid and the
provider's own tools look.  It does not check that they are correct: use
``seagrid check SOURCE`` (or ``glorys.check_auth()``) for that.

See :doc:`/getting_started/credentials` for how to set up each account.

Examples
--------
>>> from seagrid.download import credentials
>>> sorted(credentials.PROVIDERS)
['copernicus', 'earthdata', 'mercator']
>>> sorted(credentials.status())
['copernicus', 'earthdata', 'mercator']
"""

from __future__ import annotations

import netrc
import os
import pathlib
from dataclasses import dataclass

__all__ = ["PROVIDERS", "Provider", "netrc_login", "report", "status"]


@dataclass(frozen=True)
class Provider:
    """A data provider that needs an account.

    Attributes
    ----------
    title : str
        Name of the provider.
    sources : tuple of str
        The seagrid sources that need the account.
    register : str
        Where to create an account.
    """

    title: str
    sources: tuple[str, ...]
    register: str


#: Provider key -> :class:`Provider`.
PROVIDERS: dict[str, Provider] = {
    "copernicus": Provider(
        "Copernicus Marine",
        (
            "cmems_globgc",
            "duacs",
            "globcolour",
            "glorys_carb",
            "glorys_phy",
            "ostia",
            "smoc",
        ),
        "https://data.marine.copernicus.eu/register",
    ),
    "earthdata": Provider(
        "NASA Earthdata",
        ("avhrr", "modis_a", "mur25", "olci", "seawifs", "viirs"),
        "https://urs.earthdata.nasa.gov/users/new",
    ),
    "mercator": Provider(
        "Mercator Ocean",
        ("glorys",),
        "https://www.mercator-ocean.eu",
    ),
}

#: netrc machine names.
EARTHDATA_MACHINE = "urs.earthdata.nasa.gov"
MERCATOR_MACHINE = "tds.mercator-ocean.fr"

DOCS_URL = "https://brorfred.github.io/seagrid/getting_started/credentials.html"


def _netrc_path() -> pathlib.Path:
    """Return the netrc file that requests and earthaccess read."""
    return pathlib.Path(os.environ.get("NETRC") or "~/.netrc").expanduser()


def netrc_login(machine: str, path: str | os.PathLike[str] | None = None) -> bool:
    """Return True if a netrc file has a login and password for *machine*.

    Parameters
    ----------
    machine : str
        Host name, e.g. ``"urs.earthdata.nasa.gov"``.
    path : str or os.PathLike, optional
        netrc file.  Default ``$NETRC``, else ``~/.netrc``.

    Returns
    -------
    bool
        False if the file is missing, cannot be parsed, or has no complete
        entry for *machine*.

    Examples
    --------
    >>> netrc_login("example.org", "/nonexistent/.netrc")
    False
    """
    file = pathlib.Path(path).expanduser() if path else _netrc_path()
    if not file.is_file():
        return False
    try:
        auth = netrc.netrc(file).authenticators(machine)
    except (netrc.NetrcParseError, OSError):
        return False
    return bool(auth and auth[0] and auth[2])


def _settings_login(sources: tuple[str, ...]) -> list[str]:
    """Return the sources whose settings set both username and password."""
    from seagrid import config

    found = []
    for name in sources:
        try:
            section = config.source_settings(name)
        except KeyError:
            continue
        if section.get("username") and section.get("password"):
            found.append(name)
    return found


def _copernicus() -> str | None:
    if os.environ.get("COPERNICUSMARINE_SERVICE_USERNAME") and os.environ.get(
        "COPERNICUSMARINE_SERVICE_PASSWORD"
    ):
        return "COPERNICUSMARINE_SERVICE_USERNAME/_PASSWORD"
    directory = pathlib.Path(
        os.environ.get("COPERNICUSMARINE_CREDENTIALS_DIRECTORY")
        or "~/.copernicusmarine"
    ).expanduser()
    file = directory / ".copernicusmarine-credentials"
    if file.is_file():
        return f"{file}"
    in_settings = _settings_login(PROVIDERS["copernicus"].sources)
    if in_settings:
        return f"settings: {', '.join(in_settings)}"
    return None


def _earthdata() -> str | None:
    if os.environ.get("EARTHDATA_TOKEN"):
        return "EARTHDATA_TOKEN"
    if os.environ.get("EARTHDATA_USERNAME") and os.environ.get("EARTHDATA_PASSWORD"):
        return "EARTHDATA_USERNAME/EARTHDATA_PASSWORD"
    if netrc_login(EARTHDATA_MACHINE):
        return f"{_netrc_path()}"
    return None


def _mercator() -> str | None:
    if netrc_login(MERCATOR_MACHINE):
        return f"{_netrc_path()}"
    return None


def status() -> dict[str, str | None]:
    """Return where each provider's credentials were found.

    Nothing is sent to any server, so a credential that is found may still
    be wrong.

    Returns
    -------
    dict of str to str or None
        Provider key (see :data:`PROVIDERS`) -> where the credentials were
        found (a file, environment variables or settings sections), or None.

    Notes
    -----
    The places checked, in order:

    - ``copernicus``: ``COPERNICUSMARINE_SERVICE_USERNAME`` and
      ``_PASSWORD``; the file written by ``copernicusmarine login``
      (``~/.copernicusmarine/.copernicusmarine-credentials``, or in
      ``$COPERNICUSMARINE_CREDENTIALS_DIRECTORY``); ``username`` and
      ``password`` in a Copernicus source's settings (``.secrets.toml``).
    - ``earthdata``: ``EARTHDATA_TOKEN``; ``EARTHDATA_USERNAME`` and
      ``EARTHDATA_PASSWORD``; ``machine urs.earthdata.nasa.gov`` in
      ``~/.netrc`` (or ``$NETRC``).
    - ``mercator``: ``machine tds.mercator-ocean.fr`` in ``~/.netrc``.
    """
    return {
        "copernicus": _copernicus(),
        "earthdata": _earthdata(),
        "mercator": _mercator(),
    }


def report(found: dict[str, str | None] | None = None) -> str:
    """Return a readable summary of :func:`status`.

    Parameters
    ----------
    found : dict, optional
        The result of :func:`status`.  Default: call it.

    Returns
    -------
    str
        One line per provider, then where to read how to set up the
        missing ones.

    Examples
    --------
    >>> print(report({"copernicus": None, "earthdata": "~/.netrc",
    ...               "mercator": None}))  # doctest: +ELLIPSIS
    Credentials (needed only for these sources; all others are open):
      Copernicus Marine  missing  cmems_globgc, duacs, ..., smoc
      NASA Earthdata     found    avhrr, modis_a, ... (~/.netrc)
      Mercator Ocean     missing  glorys
    How to set them up: https://brorfred.github.io/seagrid/...
    """
    found = status() if found is None else found
    lines = ["Credentials (needed only for these sources; all others are open):"]
    for key, provider in PROVIDERS.items():
        where = found.get(key)
        state = "found  " if where else "missing"
        line = f"  {provider.title:18s} {state}  {', '.join(provider.sources)}"
        if where:
            line += f" ({where})"
        lines.append(line)
    lines.append(f"How to set them up: {DOCS_URL}")
    return "\n".join(lines)

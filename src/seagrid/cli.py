"""Command-line interface for seagrid.

Installed as the ``seagrid`` command::

    seagrid init [PATH] [--overwrite]   write the commented settings template
    seagrid credentials                 which provider accounts are set up
    seagrid sources                     list the data sources
    seagrid describe SOURCE             what a source offers
    seagrid download SOURCE START [END] download a date range
    seagrid check SOURCE [DATES...]     are these dates on the server?
    seagrid downloaded SOURCE           which dates are cached
    seagrid config files                list the settings files, marking loaded ones
    seagrid config check                warn about unknown settings keys
    seagrid config show SOURCE          print the resolved settings of a source
"""

from __future__ import annotations

import pathlib
import sys
from typing import TYPE_CHECKING

import click

from seagrid import config

if TYPE_CHECKING:
    from seagrid.sources import DataSource


@click.group()
@click.version_option(package_name="seagrid")
def main() -> None:
    """Download, cache, open, regrid and match gridded ocean data."""


@main.command("init")
@click.argument("path", default="seagrid.toml", type=click.Path())
@click.option("--overwrite", is_flag=True, help="Replace an existing file.")
def init_cmd(path: str, overwrite: bool) -> None:
    """Write the commented settings template to PATH."""
    try:
        written = config.init(path, overwrite=overwrite)
    except FileExistsError as err:
        raise click.ClickException(str(err)) from err
    click.echo(f"Wrote {written}")
    _credentials_notice()


def _credentials_notice() -> None:
    """Print which provider credentials are set up, as a warning if any are missing."""
    from seagrid.download import credentials

    found = credentials.status()
    click.echo("")
    if not all(found.values()):
        click.secho(
            "Warning: some data sources need an account that is not set up yet.",
            fg="yellow",
            err=True,
        )
    click.echo(credentials.report(found))


@main.command("credentials")
def credentials_cmd() -> None:
    """Show which data-provider accounts are set up (no network access)."""
    _credentials_notice()


@main.command("sources")
def sources_cmd() -> None:
    """List the data sources, their variants and time ranges."""
    from seagrid.sources import get_source, list_sources

    for name in list_sources():
        info = get_source(name).describe()
        span = " – ".join(info["time_range"]) if info["time_range"] else ""
        variants = (
            f"  (variants: {', '.join(info['variants'])})" if info["variants"] else ""
        )
        click.echo(f"{name:12s} {span:25s} {info['title']}{variants}")


def _source(name: str, variant: str | None) -> DataSource:
    from seagrid.sources import get_source

    try:
        return get_source(name, variant)
    except (KeyError, ValueError) as err:
        raise click.ClickException(str(err)) from err


_variant = click.option("--variant", default=None, help="Product variant, e.g. nrt.")
_data_var = click.option("--data-var", "-v", default=None, help="Variable.")
_timetype = click.option(
    "--timetype", "-t", default=None, help="daily, 8day, monthly, ..."
)
_resolution = click.option("--resolution", "-r", default=None, help="e.g. 4km.")


@main.command("describe")
@click.argument("source")
@_variant
def describe_cmd(source: str, variant: str | None) -> None:
    """Show what SOURCE offers."""
    for key, value in _source(source, variant).describe().items():
        if isinstance(value, tuple):
            value = ", ".join(str(v) for v in value)
        click.echo(f"{key:18s} {value}")


@main.command("download")
@click.argument("source")
@click.argument("start")
@click.argument("end", required=False)
@_variant
@_data_var
@_timetype
@_resolution
@click.option("--force", is_flag=True, help="Download again even if cached.")
def download_cmd(
    source: str,
    start: str,
    end: str | None,
    variant: str | None,
    data_var: str | None,
    timetype: str | None,
    resolution: str | None,
    force: bool,
) -> None:
    """Download SOURCE from START to END (default: START only)."""
    from seagrid.download import DownloadError

    src = _source(source, variant)
    try:
        paths = src.download_range(
            start,
            end or start,
            data_var,
            timetype=timetype,
            resolution=resolution,
            force=force,
            errors="warn",
        )
    except ValueError as err:
        raise click.ClickException(str(err)) from err
    except DownloadError as err:
        raise click.ClickException(str(err)) from err
    for path in paths:
        click.echo(str(path))


@main.command("check")
@click.argument("source")
@click.argument("dates", nargs=-1)
@_variant
@_data_var
@_timetype
@_resolution
def check_remote_cmd(
    source: str,
    dates: tuple[str, ...],
    variant: str | None,
    data_var: str | None,
    timetype: str | None,
    resolution: str | None,
) -> None:
    """Check that SOURCE has DATES on its server (default: first and last date)."""
    src = _source(source, variant)
    if not dates:
        first, last = src.time_range(timetype)
        dates = (str(first.date()), str(last.date()))
    missing = 0
    for dtm in dates:
        ok = src.check_remote(dtm, data_var, timetype=timetype, resolution=resolution)
        missing += not ok
        click.echo(
            f"{dtm}  {'available' if ok else 'MISSING'}  "
            f"{src.remote_url(dtm, data_var, timetype=timetype, resolution=resolution)}"
        )
    if missing:
        sys.exit(1)


@main.command("downloaded")
@click.argument("source")
@click.argument("start", required=False)
@click.argument("end", required=False)
@_variant
@_timetype
@_resolution
def downloaded_cmd(
    source: str,
    start: str | None,
    end: str | None,
    variant: str | None,
    timetype: str | None,
    resolution: str | None,
) -> None:
    """Summarize which time steps of SOURCE are cached."""
    _source(source, variant).downloaded(
        start, end, timetype=timetype, resolution=resolution
    )


@main.group("config")
def config_grp() -> None:
    """Inspect the settings."""


@config_grp.command("files")
def files_cmd() -> None:
    """List every settings file seagrid reads, in order of priority."""
    click.echo(f"  [template] {config.TEMPLATE}")
    for path in config.settings_files:
        mark = "[loaded]  " if pathlib.Path(path).is_file() else "[missing] "
        click.echo(f"  {mark} {path}")


@config_grp.command("check")
def check_cmd() -> None:
    """Report settings keys that seagrid does not know."""
    unknown = config.check_settings(warn=False)
    for key in unknown:
        click.echo(f"unknown key: {key}")
    if unknown:
        sys.exit(1)
    click.echo("All settings keys are known.")


@config_grp.command("show")
@click.argument("source")
def show_cmd(source: str) -> None:
    """Print the resolved settings of SOURCE (credentials are masked)."""
    if source.lower() not in config.source_names():
        raise click.ClickException(f"Unknown source {source!r}")
    resolved = config.source_settings(source).as_dict()
    for key in sorted(resolved):
        low = key.lower()
        if low.endswith("_for_dynaconf") or low in config.DYNACONF_KEYS:
            continue
        value = "****" if low in config.CREDENTIAL_KEYS else resolved[key]
        click.echo(f"{low} = {value!r}")


if __name__ == "__main__":  # pragma: no cover
    main()

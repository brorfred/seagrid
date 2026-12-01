"""Provider credentials (seagrid.download.credentials) and the CLI notice."""

from __future__ import annotations

import pytest
from click.testing import CliRunner

from seagrid import cli, config
from seagrid.download import credentials
from seagrid.sources.registry import get_source

ENV_VARS = (
    "COPERNICUSMARINE_SERVICE_USERNAME",
    "COPERNICUSMARINE_SERVICE_PASSWORD",
    "COPERNICUSMARINE_CREDENTIALS_DIRECTORY",
    "EARTHDATA_USERNAME",
    "EARTHDATA_PASSWORD",
    "EARTHDATA_TOKEN",
)


@pytest.fixture
def clean(tmp_path, monkeypatch):
    """No credentials anywhere: empty netrc, empty Copernicus directory, no settings."""
    for var in ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    netrc = tmp_path / "netrc"
    netrc.write_text("")
    monkeypatch.setenv("NETRC", str(netrc))
    cmdir = tmp_path / "cm"
    cmdir.mkdir()
    monkeypatch.setenv("COPERNICUSMARINE_CREDENTIALS_DIRECTORY", str(cmdir))
    monkeypatch.setattr(config, "source_settings", lambda name: {})
    return tmp_path


def test_nothing_found(clean):
    assert credentials.status() == {
        "copernicus": None,
        "earthdata": None,
        "mercator": None,
    }


def test_netrc_entries(clean):
    (clean / "netrc").write_text(
        "machine urs.earthdata.nasa.gov login u password p\n"
        "machine tds.mercator-ocean.fr login u password p\n"
    )
    found = credentials.status()
    assert found["earthdata"] == str(clean / "netrc")
    assert found["mercator"] == str(clean / "netrc")
    assert found["copernicus"] is None


def test_netrc_without_password_is_missing(clean):
    (clean / "netrc").write_text("machine urs.earthdata.nasa.gov login u\n")
    assert credentials.netrc_login("urs.earthdata.nasa.gov") is False


def test_broken_netrc_is_missing(clean):
    (clean / "netrc").write_text("machine\n")
    assert credentials.netrc_login("urs.earthdata.nasa.gov") is False


def test_environment_variables(clean, monkeypatch):
    monkeypatch.setenv("EARTHDATA_TOKEN", "t")
    monkeypatch.setenv("COPERNICUSMARINE_SERVICE_USERNAME", "u")
    monkeypatch.setenv("COPERNICUSMARINE_SERVICE_PASSWORD", "p")
    found = credentials.status()
    assert found["earthdata"] == "EARTHDATA_TOKEN"
    assert found["copernicus"].startswith("COPERNICUSMARINE_SERVICE")


def test_username_alone_is_missing(clean, monkeypatch):
    monkeypatch.setenv("EARTHDATA_USERNAME", "u")
    assert credentials.status()["earthdata"] is None


def test_copernicusmarine_login_file(clean):
    file = clean / "cm" / ".copernicusmarine-credentials"
    file.write_text("[credentials]\n")
    assert credentials.status()["copernicus"] == str(file)


def test_copernicus_settings(clean, monkeypatch):
    sections = {"smoc": {"username": "u", "password": "p"}, "ostia": {"username": "u"}}
    monkeypatch.setattr(config, "source_settings", lambda name: sections.get(name, {}))
    assert credentials.status()["copernicus"] == "settings: smoc"


def test_report_lists_every_provider():
    text = credentials.report({"copernicus": "x", "earthdata": None, "mercator": None})
    assert "Copernicus Marine  found" in text
    assert "NASA Earthdata     missing" in text
    assert "glorys" in text
    assert credentials.DOCS_URL in text


@pytest.mark.parametrize("key", list(credentials.PROVIDERS))
def test_provider_sources_exist(key):
    for name in credentials.PROVIDERS[key].sources:
        assert get_source(name).name == name


def test_providers_match_families():
    """Every Copernicus and Earthdata source is listed under its provider."""
    from seagrid.sources.families import CopernicusSource, EarthdataSource, OBPGSource
    from seagrid.sources.registry import list_sources

    for name in list_sources():
        src = get_source(name)
        if isinstance(src, CopernicusSource):
            assert name in credentials.PROVIDERS["copernicus"].sources
        if isinstance(src, (EarthdataSource, OBPGSource)):
            assert name in credentials.PROVIDERS["earthdata"].sources


def test_init_warns_when_missing(clean):
    res = CliRunner().invoke(cli.main, ["init", str(clean / "cfg")])
    assert res.exit_code == 0, res.output
    assert "Warning: some data sources need an account" in res.output
    assert "Copernicus Marine  missing" in res.output
    assert (clean / "cfg" / "seagrid.toml").is_file()


def test_credentials_command_no_warning_when_all_found(clean, monkeypatch):
    monkeypatch.setattr(
        credentials, "status", lambda: dict.fromkeys(credentials.PROVIDERS, "x")
    )
    res = CliRunner().invoke(cli.main, ["credentials"])
    assert res.exit_code == 0, res.output
    assert "Warning" not in res.output
    assert "Mercator Ocean     found" in res.output

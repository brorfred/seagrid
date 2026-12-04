"""Quick tests for seagrid.config."""

from __future__ import annotations

import tomllib

import pytest

from seagrid import config


def test_template_is_valid_toml():
    with config.TEMPLATE.open("rb") as fh:
        data = tomllib.load(fh)
    assert "default" in data
    assert "basedatadir" in data["default"]


def test_source_names_excludes_default():
    names = config.source_names()
    assert "default" not in names
    assert {"ostia", "modis_a", "smoc", "acspo"} <= set(names)


def test_source_settings_are_independent():
    ostia = config.source_settings("ostia")
    acspo = config.source_settings("acspo")
    assert ostia["dataset_id"] == "METOFFICE-GLO-SST-L4-REP-OBS-SST"
    assert acspo.get("dataset_id") is None
    # Default keys are inherited, and @format templates are resolved.
    assert ostia["latmin"] == -90
    assert ostia["datadir"].endswith("/GHRSST/OSTIA")
    assert "{" not in ostia["datadir"]


def test_settings_files_order():
    files = [str(p) for p in config.settings_files]
    user = str(config.USER_DIR / "seagrid.toml")
    project = str(config.CURR_DIR / "seagrid.toml")
    assert files.index(str(config.GLOB_DIR / "seagrid.toml")) < files.index(user)
    assert files.index(user) < files.index(project)


def test_init_writes_template(tmp_path):
    path = config.init(tmp_path / "sub")
    assert path == tmp_path / "sub" / "seagrid.toml"
    assert path.read_text() == config.TEMPLATE.read_text()


def test_init_refuses_overwrite(tmp_path):
    path = config.init(tmp_path / "s.toml")
    path.write_text("# mine\n")
    with pytest.raises(FileExistsError):
        config.init(path)
    config.init(path, overwrite=True)
    assert path.read_text() == config.TEMPLATE.read_text()


def test_source_settings_follow_environment_changes(monkeypatch):
    """Regression: Dynaconf cached from_env(), so later SEAGRID_* changes were lost."""
    monkeypatch.setenv("SEAGRID_BASEDATADIR", "/first")
    assert config.source_settings("smoc")["datadir"] == "/first/CMEMS/SMOC"
    monkeypatch.setenv("SEAGRID_BASEDATADIR", "/second")
    assert config.source_settings("smoc")["datadir"] == "/second/CMEMS/SMOC"


def test_user_variant_keys_merge_over_the_template(tmp_path, monkeypatch):
    """A user file that sets one key of a variant keeps its other keys."""
    import seagrid

    (tmp_path / "seagrid.toml").write_text(
        '[vgpm.variants.seawifs]\ndatadir = "/elsewhere/seawifs"\n'
    )
    monkeypatch.chdir(tmp_path)
    from seagrid import config

    monkeypatch.setattr(config, "CURR_DIR", tmp_path)
    files = config._settings_files()
    monkeypatch.setattr(config, "settings_files", files)
    monkeypatch.setattr(
        config,
        "settings",
        config.Dynaconf(
            environments=True,
            envvar_prefix="SEAGRID",
            preload=[str(config.TEMPLATE)],
            settings_files=[str(p) for p in files],
            merge_enabled=False,
            load_dotenv=False,
        ),
    )
    src = seagrid.get_source("vgpm", variant="seawifs")
    assert str(src.datadir()) == "/elsewhere/seawifs"
    assert "vgpm.r2022.s.chl.a.sst" in src.settings["remotedir"]
    assert str(src.settings["dtm_min"]) == "1997-10-01"

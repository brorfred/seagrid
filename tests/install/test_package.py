"""Install-level tests: modules import, the CLI works, and the wheel is complete."""

from __future__ import annotations

import importlib.metadata
import os
import pathlib
import pkgutil
import shutil
import subprocess
import sys
import zipfile

import pytest
from click.testing import CliRunner

import seagrid
from seagrid import cli, config

ROOT = pathlib.Path(__file__).resolve().parents[2]

# Modules that are known to be broken and are fixed or removed in later
# refactoring phases (see docs/dev/refactor_2_5.md).  Remove entries as they
# are fixed; the test fails if a listed module starts importing.
KNOWN_BROKEN: dict[str, str] = {}

# Modules that create files in the working directory at import time.  The
# test fails if a listed module stops.
KNOWN_IMPORT_WRITES: dict[str, str] = {}

MODULES = sorted(m.name for m in pkgutil.walk_packages(seagrid.__path__, "seagrid."))


def test_version_matches_metadata():
    assert seagrid.__version__ == importlib.metadata.version("seagrid")


@pytest.mark.parametrize("module", MODULES)
def test_module_imports(module: str, tmp_path: pathlib.Path):
    # A fresh interpreter in an empty directory: catches import-time side
    # effects (writes to relative paths) and import-order dependencies.
    out = subprocess.run(
        [sys.executable, "-c", f"import {module}"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    if module in KNOWN_BROKEN:
        if out.returncode == 0:
            pytest.fail(f"{module} imports now; remove it from KNOWN_BROKEN")
        pytest.xfail(KNOWN_BROKEN[module])
    assert out.returncode == 0, out.stderr
    written = sorted(p.name for p in tmp_path.iterdir())
    if module in KNOWN_IMPORT_WRITES:
        if not written:
            pytest.fail(
                f"{module} no longer writes at import; update KNOWN_IMPORT_WRITES"
            )
        pytest.xfail(KNOWN_IMPORT_WRITES[module])
    assert not written, f"importing {module} wrote {written} into the working directory"


@pytest.mark.parametrize("name", config.source_names())
def test_source_settings_resolve(name: str):
    st = config.source_settings(name)
    assert st.get("datadir"), f"[{name}] has no datadir"
    if st.get("dtm_min") is not None:
        import pandas as pd

        assert pd.Timestamp(st["dtm_min"]) <= pd.Timestamp(st["dtm_max"])


def test_template_has_no_credentials():
    text = config.TEMPLATE.read_text().lower()
    for line in text.splitlines():
        if line.lstrip().startswith("#"):
            continue
        key = line.split("=", 1)[0].strip()
        assert key not in config.CREDENTIAL_KEYS, f"credential in template: {line}"


class TestCLI:
    def test_version(self):
        res = CliRunner().invoke(cli.main, ["--version"])
        assert res.exit_code == 0
        assert seagrid.__version__ in res.output

    def test_sources(self):
        res = CliRunner().invoke(cli.main, ["sources"])
        assert res.exit_code == 0
        assert "ostia" in res.output

    def test_config_files(self):
        res = CliRunner().invoke(cli.main, ["config", "files"])
        assert res.exit_code == 0
        assert "settings_template.toml" in res.output

    def test_config_show_masks_credentials(self):
        res = CliRunner().invoke(cli.main, ["config", "show", "ostia"])
        assert res.exit_code == 0
        assert "dataset_id" in res.output
        for line in res.output.splitlines():
            if line.startswith(("username", "password")):
                assert "****" in line

    def test_init(self, tmp_path):
        target = tmp_path / "seagrid.toml"
        res = CliRunner().invoke(cli.main, ["init", str(target)])
        assert res.exit_code == 0
        assert target.read_text() == config.TEMPLATE.read_text()
        res = CliRunner().invoke(cli.main, ["init", str(target)])
        assert res.exit_code != 0
        assert "exists" in res.output


@pytest.fixture(scope="module")
def wheel(tmp_path_factory) -> pathlib.Path:
    uv = shutil.which("uv")
    if uv is None:
        pytest.skip("uv not available")
    out = tmp_path_factory.mktemp("dist")
    subprocess.run(
        [uv, "build", "--wheel", "--out-dir", str(out), str(ROOT)],
        check=True,
        capture_output=True,
    )
    return next(out.glob("seagrid-*.whl"))


def test_wheel_contents(wheel: pathlib.Path):
    names = zipfile.ZipFile(wheel).namelist()
    assert "seagrid/settings_template.toml" in names
    assert "seagrid/cli.py" in names
    assert not any(n.endswith("settings.toml") for n in names)
    entry = [n for n in names if n.endswith("entry_points.txt")]
    assert entry, "no entry_points.txt"
    assert (
        "seagrid = seagrid.cli:main" in zipfile.ZipFile(wheel).read(entry[0]).decode()
    )


@pytest.mark.slow
def test_wheel_installs_in_clean_venv(wheel: pathlib.Path, tmp_path: pathlib.Path):
    uv = shutil.which("uv")
    venv = tmp_path / "venv"
    py = f"{sys.version_info.major}.{sys.version_info.minor}"
    subprocess.run([uv, "venv", "-q", "--python", py, str(venv)], check=True)
    python = venv / "bin" / "python"
    subprocess.run(
        [uv, "pip", "install", "-q", "--python", str(python), str(wheel)],
        check=True,
    )
    env = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}
    env["HOME"] = str(tmp_path)
    out = subprocess.run(
        [str(venv / "bin" / "seagrid"), "sources"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "ostia" in out.stdout


@pytest.mark.slow
def test_wheel_installs_clean(wheel: pathlib.Path, tmp_path: pathlib.Path):
    # The "clean" install: the optional download packages and everything
    # they pull in are left out, and seagrid still works.
    from seagrid.download import optional

    uv = shutil.which("uv")
    venv = tmp_path / "venv"
    py = f"{sys.version_info.major}.{sys.version_info.minor}"
    subprocess.run([uv, "venv", "-q", "--python", py, str(venv)], check=True)
    python = venv / "bin" / "python"
    excludes = tmp_path / "clean.txt"
    excludes.write_text("\n".join(optional.PACKAGES) + "\n")
    subprocess.run(
        [uv, "pip", "install", "-q", "--python", str(python)]
        + ["--excludes", str(excludes), str(wheel)],
        check=True,
    )
    listed = subprocess.run(
        [uv, "pip", "list", "--python", str(python)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    for pkg in [*optional.PACKAGES, "boto3", "s3fs", "pydantic"]:
        assert f"\n{pkg} " not in listed, f"{pkg} was installed"
    env = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}
    env["HOME"] = str(tmp_path)
    code = (
        "import seagrid\n"
        "from seagrid import glorys, ostia\n"
        "from seagrid.download import optional\n"
        "assert not any(optional.status().values())\n"
        "print(len(seagrid.list_sources()), glorys.filename('2010-01-01'))\n"
    )
    out = subprocess.run(
        [str(python), "-c", code],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert out.returncode == 0, out.stderr


@pytest.mark.slow
def test_docs_build(tmp_path: pathlib.Path):
    pytest.importorskip("sphinx", reason="install the docs group: uv sync --group docs")
    out = subprocess.run(
        [
            sys.executable,
            "-m",
            "sphinx",
            "-b",
            "html",
            "-W",
            "--keep-going",
            "-q",
            str(ROOT / "docs"),
            str(tmp_path / "html"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert out.returncode == 0, out.stderr


# -- data sources ----------------------------------------------------------------


def _source_variants() -> list:
    import seagrid

    out = []
    for name in seagrid.list_sources():
        out.append((name, None))
        out.extend((name, v) for v in seagrid.get_source(name).variants)
    return out


def _data_var(src, timetype: str) -> str | None:
    """Return a variable with *timetype* files (GlobColour lacks some)."""
    from seagrid.sources.families import CopernicusSource

    if not (isinstance(src, CopernicusSource) and src.settings.get("variables")):
        return None
    for var in src.data_vars:
        try:
            src._dataset(timetype, var)
        except ValueError:
            continue
        return var
    return None


@pytest.mark.parametrize(("name", "variant"), _source_variants())
def test_every_source_is_configured(name, variant):
    import seagrid
    from seagrid.sources import DataSource

    src = seagrid.get_source(name, variant)
    info = src.describe()
    assert info["title"], f"{name} has no title"
    static = src.native_timetypes == ("static",)
    if not static:
        assert info["time_range"] is not None, f"[{name}] has no dtm_min/dtm_max"
        first, last = src.time_range()
        assert first <= last
    for tt in src.native_timetypes:
        dtm = None if tt == "static" else src.dtm_vec(tt)[-1]
        var = _data_var(src, tt)
        assert src.filename(dtm, var, timetype=tt)
        path = src.local_path(dtm, var, timetype=tt)
        assert str(path).startswith(str(src.datadir()))
        assert src.remote_url(dtm, var, timetype=tt)
    # Sources without a grid setting read the grid from a data file, and
    # model sources build theirs from downloaded data: neither is checked here.
    if hasattr(src, "grid_definition"):
        return
    if src.settings.get("grid") or type(src)._grid is not DataSource._grid:
        grid = src.grid()
        assert grid.lat_ascending and min(grid.shape) > 1


class TestSourceCLI:
    def test_describe(self):
        res = CliRunner().invoke(cli.main, ["describe", "ostia", "--variant", "nrt"])
        assert res.exit_code == 0
        assert "METOFFICE" not in res.output  # settings are not dumped
        assert "variant            nrt" in res.output

    def test_describe_unknown_source(self):
        res = CliRunner().invoke(cli.main, ["describe", "nope"])
        assert res.exit_code != 0 and "Unknown data source" in res.output

    def test_check(self, monkeypatch):
        from seagrid.sources import DataSource

        monkeypatch.setattr(
            DataSource, "check_remote", lambda self, dtm, *a, **k: dtm != "2020-01-02"
        )
        res = CliRunner().invoke(cli.main, ["check", "acspo", "2020-01-01"])
        assert res.exit_code == 0 and "available" in res.output
        res = CliRunner().invoke(cli.main, ["check", "acspo", "2020-01-02"])
        assert res.exit_code == 1 and "MISSING" in res.output

    def test_download(self, monkeypatch, tmp_path):
        from seagrid.sources import DataSource

        def fake(self, start, end, *a, **k):
            return [tmp_path / f"{start}.nc", tmp_path / f"{end}.nc"]

        monkeypatch.setattr(DataSource, "download_range", fake)
        res = CliRunner().invoke(
            cli.main, ["download", "ostia", "2010-01-01", "2010-01-02"]
        )
        assert res.exit_code == 0 and "2010-01-02.nc" in res.output

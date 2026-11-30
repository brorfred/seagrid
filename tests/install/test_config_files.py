"""Install-level tests: settings files are found and layered in the right order.

seagrid reads its settings files once, at import, relative to the working
directory.  Each test therefore runs a fresh Python process in a temporary
directory with ``HOME`` pointing at a temporary home, so the user's real
``~/.config/seagrid`` is never read or written.
"""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
import textwrap

import pytest


def run_py(code: str, cwd: pathlib.Path, home: pathlib.Path, **env: str) -> dict:
    """Run *code* in a clean interpreter and return the JSON it prints."""
    environ = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("SEAGRID_") and k != "HOME"
    }
    environ.update(HOME=str(home), **env)
    out = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        cwd=cwd,
        env=environ,
        capture_output=True,
        text=True,
        check=False,
    )
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout.strip().splitlines()[-1])


SHOW = """
import json
from seagrid import config
st = config.source_settings("ostia")
print(json.dumps({"basedatadir": st["basedatadir"], "datadir": st["datadir"],
                  "username": st.get("username"),
                  "unknown": config.check_settings(warn=False)}))
"""


@pytest.fixture
def dirs(tmp_path: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    home = tmp_path / "home"
    work = tmp_path / "work"
    home.mkdir()
    work.mkdir()
    return home, work


def test_template_defaults(dirs):
    home, work = dirs
    res = run_py(SHOW, work, home)
    assert res["basedatadir"] == f"{home}/.seagrid"
    assert res["datadir"] == f"{home}/.seagrid/GHRSST/OSTIA"
    assert res["username"] is None
    assert res["unknown"] == []


def test_user_then_project_then_sg_files(dirs):
    home, work = dirs
    user = home / ".config" / "seagrid"
    user.mkdir(parents=True)
    (user / "seagrid.toml").write_text('[default]\nbasedatadir = "/user"\n')
    (user / ".secrets.toml").write_text('[ostia]\nusername = "alice"\n')
    res = run_py(SHOW, work, home)
    assert res["datadir"] == "/user/GHRSST/OSTIA"
    assert res["username"] == "alice"

    (work / "seagrid.toml").write_text('[default]\nbasedatadir = "/project"\n')
    assert run_py(SHOW, work, home)["basedatadir"] == "/project"

    (work / "sg_run.toml").write_text('[ostia]\ndatadir = "/run/ostia"\n')
    res = run_py(SHOW, work, home)
    assert res["basedatadir"] == "/project"
    assert res["datadir"] == "/run/ostia"


def test_extra_file_and_envvar(dirs, tmp_path):
    home, work = dirs
    extra = tmp_path / "extra.toml"
    extra.write_text('[default]\nbasedatadir = "/extra"\n')
    res = run_py(SHOW, work, home, SEAGRID_SETTINGS_FILE_FOR_DYNACONF=str(extra))
    assert res["basedatadir"] == "/extra"
    res = run_py(SHOW, work, home, SEAGRID_BASEDATADIR="/env")
    assert res["datadir"] == "/env/GHRSST/OSTIA"


def test_unknown_key_detected(dirs):
    home, work = dirs
    (work / "seagrid.toml").write_text('[ostia]\ndtm_mni = "2000-01-01"\n')
    assert run_py(SHOW, work, home)["unknown"] == ["ostia.dtm_mni"]


def test_init_writes_loadable_template(dirs):
    home, work = dirs
    code = """
    import json, pathlib
    from seagrid import config
    path = config.init()
    print(json.dumps({"path": str(path), "unknown": config.check_settings(warn=False)}))
    """
    res = run_py(code, work, home)
    assert pathlib.Path(res["path"]) == work / "seagrid.toml"
    assert res["unknown"] == []

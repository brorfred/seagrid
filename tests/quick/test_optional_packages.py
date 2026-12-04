"""seagrid works without the optional download packages (a "clean" install)."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

from seagrid.download import optional

# Run in a fresh interpreter where the packages cannot be imported: a None
# entry in sys.modules makes ``import pkg`` raise ImportError.
BLOCK = "import sys\nfor p in {pkgs!r}:\n    sys.modules[p] = None\n"


def _run(code: str, cwd, pkgs=tuple(optional.PACKAGES)) -> subprocess.CompletedProcess:
    # HOME and the working directory in tmp_path: nothing lands in ~/.seagrid.
    env = {**os.environ, "HOME": str(cwd), "SEAGRID_BASEDATADIR": str(cwd)}
    return subprocess.run(
        [sys.executable, "-c", BLOCK.format(pkgs=list(pkgs)) + code],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_status_lists_every_package():
    assert set(optional.status()) == set(optional.PACKAGES)


def test_missing_names_package_and_sources():
    msg = str(optional.missing("copernicusmarine"))
    assert "copernicusmarine is not installed" in msg
    assert "ostia" in msg and "uv add copernicusmarine" in msg


def test_seagrid_works_without_download_packages(tmp_path):
    code = (
        "import seagrid\n"
        "from seagrid.download import optional\n"
        "assert not any(optional.status().values())\n"
        "names = seagrid.list_sources()\n"
        "for n in names:\n"
        "    seagrid.get_source(n)\n"
        "from seagrid import glorys, ostia, modis\n"
        "print(len(names), ostia.filename('2010-01-01'))\n"
    )
    out = _run(code, tmp_path)
    assert out.returncode == 0, out.stderr


@pytest.mark.parametrize(
    ("package", "code"),
    [
        ("copernicusmarine", "seagrid.get_source('ostia').download('2010-01-01')"),
        ("earthaccess", "seagrid.get_source('mur25').download('2010-01-01')"),
        ("pyhdf", "from seagrid.sources.pp import cafe; cafe.read_hdf4('x.hdf')"),
        ("eumdac", "from seagrid.download import eumetsat; eumetsat.datastore()"),
    ],
)
def test_source_names_missing_package(package, code, tmp_path):
    out = _run("import seagrid\n" + code, tmp_path, pkgs=[package])
    assert out.returncode != 0
    assert f"ImportError: {package} is not installed" in out.stderr

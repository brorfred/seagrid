"""Shared pytest configuration: test levels, markers and fixtures.

Tests run at one of three levels, chosen with ``--level``:

``quick`` (default)
    Unit tests in ``tests/quick``.  No network, writes only to ``tmp_path``.
    Meant to run constantly during development (< 30 s).
``install``
    Adds ``tests/install``: configuration layering, packaging, every source
    imports, CLI, docs build.  Run before pushing.
``full``
    Adds ``tests/full``: every remote data source, variant and time range is
    contacted and real files are downloaded.  Needs network and credentials;
    slow.

Tests in ``tests/install`` are automatically marked ``install``, and tests in
``tests/full`` are marked ``remote``.  A test anywhere can also use the
markers directly.  ``slow`` tests run at the ``install`` level and above.
"""

from __future__ import annotations

import pathlib

import pytest

LEVELS = ("quick", "install", "full")
TESTS_DIR = pathlib.Path(__file__).parent


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--level",
        action="store",
        default="quick",
        choices=LEVELS,
        help="Test level: quick (default), install or full.",
    )


def pytest_report_header(config: pytest.Config) -> str:
    return f"seagrid test level: {config.getoption('--level')}"


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    level = LEVELS.index(config.getoption("--level"))
    for item in items:
        path = pathlib.Path(str(item.fspath))
        if TESTS_DIR / "install" in path.parents:
            item.add_marker(pytest.mark.install)
        elif TESTS_DIR / "full" in path.parents:
            item.add_marker(pytest.mark.remote)

        if "remote" in item.keywords and level < 2:
            item.add_marker(pytest.mark.skip(reason="remote test: use --level=full"))
        elif ("install" in item.keywords or "slow" in item.keywords) and level < 1:
            item.add_marker(
                pytest.mark.skip(reason="install-level test: use --level=install")
            )


@pytest.fixture
def basedatadir(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    """Point ``basedatadir`` at a temporary directory.

    Sets ``SEAGRID_BASEDATADIR``, which every settings object created after
    this point (e.g. :func:`seagrid.config.source_settings`) picks up.

    Returns
    -------
    pathlib.Path
        The temporary data directory.
    """
    path = tmp_path / "seagrid_data"
    path.mkdir()
    monkeypatch.setenv("SEAGRID_BASEDATADIR", str(path))
    return path

"""Run the docstring examples of modules that need no network or data files."""

from __future__ import annotations

import doctest
import importlib

import pytest

MODULES = [
    "seagrid.timetypes",
    "seagrid.grids",
    "seagrid.grids.grid",
    "seagrid.grids.factories",
    "seagrid.grids.metrics",
    "seagrid.download.cache",
    "seagrid.download.obpg",
    "seagrid.download.optional",
    "seagrid.download.credentials",
    "seagrid.download.opendap",
    "seagrid.sources.base",
    "seagrid.sources.families",
    "seagrid.sources.module",
    "seagrid.sources.ocean_colour.modis",
    "seagrid.sources.ocean_colour.oc_cci",
    "seagrid.sources.ocean_colour.viirs",
    "seagrid.sources.ocean_colour.seawifs",
    "seagrid.sources.ocean_colour.olci",
    "seagrid.sources.ocean_colour.globcolour",
    "seagrid.sources.sealevel.duacs",
    "seagrid.sources.sst.ostia",
    "seagrid.sources.model.smoc",
    "seagrid.sources.model.cmems_globgc",
    "seagrid.sources.model.glorys_carb",
    "seagrid.sources.sst.acspo",
    "seagrid.sources.sst.ghrsst",
    "seagrid.resample",
    "seagrid.match",
    "seagrid.climatology",
    "seagrid.geospatial",
    "seagrid.sources.model.ecco2",
    "seagrid.sources.model.glorys",
    "seagrid.sources.model.scrippsgog",
    "seagrid.sources.static.longhurst",
]


@pytest.mark.parametrize("name", MODULES)
def test_docstring_examples(name):
    module = importlib.import_module(name)
    result = doctest.testmod(module, optionflags=doctest.ELLIPSIS)
    assert result.attempted > 0, f"{name} has no examples"
    assert result.failed == 0

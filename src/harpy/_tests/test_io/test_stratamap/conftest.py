"""
Fixtures for the tests of `harpy.io.stratamap()`, which read a small synthetic DRAGEN output
folder (see synthetic.py) instead of real data.
"""

import dataclasses
import shutil
import warnings

import pytest
from spatialdata import read_zarr

from harpy._tests.test_io.test_stratamap.helpers import DATASET_ID, read
from harpy._tests.test_io.test_stratamap.synthetic import SyntheticSample, make_sample


@pytest.fixture(scope="session")
def sample(tmp_path_factory: pytest.TempPathFactory) -> SyntheticSample:
    """The synthetic sample. Tests must not modify it; see `sample_copy`."""
    return make_sample(tmp_path_factory.mktemp("dragen"))


@pytest.fixture
def sample_copy(sample: SyntheticSample, tmp_path) -> SyntheticSample:
    """A copy of the synthetic sample, which a test may modify."""
    path = tmp_path / sample.path.name
    shutil.copytree(sample.path, path)
    return dataclasses.replace(sample, path=path)


@pytest.fixture(scope="session")
def default_read(sample: SyntheticSample):
    """The sample read in memory with the default options, and the warnings that this raised."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sdata = read(sample)
    return sdata, caught


@pytest.fixture(scope="session")
def sdata(default_read):
    return default_read[0]


@pytest.fixture(scope="session")
def read_warnings(default_read) -> list[warnings.WarningMessage]:
    return default_read[1]


@pytest.fixture(scope="session")
def backed_read(sample: SyntheticSample, tmp_path_factory: pytest.TempPathFactory):
    """
    The sample read with the default options into a zarr store. Returns the store, the SpatialData
    object that `stratamap()` returned, and the store read back.
    """
    output = tmp_path_factory.mktemp("zarr") / f"{DATASET_ID}.zarr"
    returned = read(sample, output=output)
    return output, returned, read_zarr(output)

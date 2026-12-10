"""
Tests of the pyramids of the images and labels of `stratamap()`, whose depth follows the size of
the sample (see `harpy.io._stratamap._reader._PYRAMID_MAX_SIZE`).
"""

import numpy as np
import pytest
import xarray as xr
from spatialdata import read_zarr

from harpy._tests.test_io.test_stratamap.helpers import DATASET_ID, bin_table_name, read, scales, values
from harpy._tests.test_io.test_stratamap.synthetic import BIN_SIZES, FULL_SHAPE, SHAPE_1UM
from harpy.io._stratamap import _reader
from harpy.io._stratamap._reader import _pyramid_scale_factors

# Expected for the degenerate contours of the synthetic sample (see synthetic.py).
# test_reader.py::test_missing_contours_warn checks these warnings.
pytestmark = pytest.mark.filterwarnings("ignore:.* contours in .* are missing from:UserWarning")

D = DATASET_ID
# The images and labels on the pixel grid of the full-resolution image, those on the pixel grid of
# the 1 µm image, and those that are always single-scale.
FULL_GRID = ["full_image", "spot_labels"]
GRID_1UM = ["1um_image", "cell_labels", "nucleus_labels"]
SINGLE_SCALE = ["tissue_mask", *(f"{bin_table_name(size)}_labels" for size in BIN_SIZES)]
# Pyramids of at most 48 pixels halve the full-resolution image (326 x 372) three times
# (372 -> 186 -> 93 -> 46), and the 1 µm image (56 x 64) once (64 -> 32).
MAX_SIZE = 48
N_LEVELS = {
    **dict.fromkeys(FULL_GRID, 4),
    **dict.fromkeys(GRID_1UM, 2),
    **dict.fromkeys(SINGLE_SCALE, 1),
}


@pytest.mark.parametrize(
    "shape, expected",
    [
        # The images of a real StrataMap sample: 7 levels for the full-resolution image, as in
        # DRAGEN's OME-TIFF, and 5 for the 1 µm image. The full resolution is 0.172 µm/px.
        ((54036, 41712), [2] * 6),
        ((9294, 7174), [2] * 4),
        ((1024, 1024), None),
        ((1025, 1), [2]),
        ((1, 2048), [2]),
        ((2049, 1), [2, 2]),  # 2049 is halved to 1025: rounded up, as in Harpy
    ],
)
def test_pyramid_scale_factors(shape, expected):
    assert _pyramid_scale_factors(shape) == expected


def test_small_images_are_single_scale(sdata):
    # The synthetic images need no pyramid. A pyramid of one level would be multiscale in memory,
    # but single-scale when read back from a zarr store.
    assert max(*FULL_SHAPE, *SHAPE_1UM) <= _reader._PYRAMID_MAX_SIZE
    for name in [*FULL_GRID, *GRID_1UM, *SINGLE_SCALE]:
        assert isinstance(sdata[f"{D}_{name}"], xr.DataArray), name


@pytest.fixture(scope="module")
def pyramid_read(sample, tmp_path_factory) -> list:
    """
    The sample read into a zarr store with pyramids of at most MAX_SIZE pixels: the SpatialData
    object that `stratamap()` returned, and the store read back.
    """
    output = tmp_path_factory.mktemp("zarr") / f"{D}.zarr"
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(_reader, "_PYRAMID_MAX_SIZE", MAX_SIZE)
        returned = read(sample, output=output, transcripts=False, cell_table=False, clusters=False)
    return [returned, read_zarr(output)]


@pytest.mark.parametrize("name", N_LEVELS)
def test_pyramids(pyramid_read, sdata, name):
    for other in pyramid_read:
        levels = scales(other[f"{D}_{name}"])
        assert len(levels) == N_LEVELS[name]
        if len(levels) > 1:
            assert max(levels[-1].shape[-2:]) <= MAX_SIZE < max(levels[-2].shape[-2:])
        # The full resolution is that of the sample read without pyramids.
        np.testing.assert_array_equal(levels[0].values, values(sdata[f"{D}_{name}"]))

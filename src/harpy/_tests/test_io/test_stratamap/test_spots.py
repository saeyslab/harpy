"""Tests of `harpy.io._stratamap._spots`: rasterizing the spots into labels."""

import warnings

import numpy as np
import pytest

from harpy.io._stratamap._spots import rasterize_spots

SHAPE = (12, 16)  # (y, x)
PIXEL_SIZE = {"x": 0.25, "y": 0.3}
LEFT, TOP = 10.0, 20.0
RADIUS = 0.4
# Spots 1 and 2 are 0.5 µm apart, so their discs overlap. Spot 3 is near the right edge.
SPOTS = np.array([[11.1, 21.1], [11.6, 21.1], [13.8, 22.0]])


def _brute_force(spots: np.ndarray, radius: float) -> np.ndarray:
    """Label each pixel with the spot nearest to its centre, if that is within `radius`."""
    row, col = np.indices(SHAPE)
    x = LEFT + (col + 0.5) * PIXEL_SIZE["x"]
    y = TOP + (row + 0.5) * PIXEL_SIZE["y"]
    distance = np.hypot(x[..., None] - spots[:, 0], y[..., None] - spots[:, 1])
    nearest = distance.argmin(axis=-1)
    return np.where(distance.min(axis=-1) <= radius, nearest + 1, 0)


def _rasterize(spots=SPOTS, chunks=100):
    return rasterize_spots(spots, SHAPE, PIXEL_SIZE, left=LEFT, top=TOP, radius=RADIUS, chunks=chunks)


def test_rasterize_spots():
    labels = _rasterize()
    assert labels.shape == SHAPE
    assert labels.dtype == np.uint32
    expected = _brute_force(SPOTS, RADIUS)
    np.testing.assert_array_equal(labels.compute(), expected)
    assert set(np.unique(expected)) == {0, 1, 2, 3}
    # Spot k labels the pixel it lies in with k + 1.
    col = np.floor((SPOTS[:, 0] - LEFT) / PIXEL_SIZE["x"]).astype(int)
    row = np.floor((SPOTS[:, 1] - TOP) / PIXEL_SIZE["y"]).astype(int)
    np.testing.assert_array_equal(expected[row, col], [1, 2, 3])


@pytest.mark.parametrize("chunks", [3, 5, 7])
def test_rasterize_spots_by_block(chunks):
    labels = _rasterize(chunks=chunks)
    assert labels.numblocks[0] > 1 and labels.numblocks[1] > 1
    np.testing.assert_array_equal(labels.compute(), _brute_force(SPOTS, RADIUS))


def test_no_warning_if_every_spot_labels_its_pixel():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _rasterize()


def test_warns_if_a_spot_may_be_missing():
    # Two spots in the same pixel: only the one nearer to the pixel centre labels it.
    spots = np.array([[11.06, 21.1], [11.14, 21.1]])
    with pytest.warns(UserWarning, match="1 spots are not the nearest spot to the pixel"):
        labels = _rasterize(spots)
    np.testing.assert_array_equal(labels.compute(), _brute_force(spots, RADIUS))

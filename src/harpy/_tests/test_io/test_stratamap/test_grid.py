"""Tests of `harpy.io._stratamap._grid`: the bins of grid-binned tables as squares and labels."""

import numpy as np
import pandas as pd
import pytest

from harpy.io._stratamap._grid import bin_labels, bin_squares


def test_bin_squares():
    index = pd.Index([7, 9], name="cell_ID")
    squares = bin_squares(np.array([[4.0, 4.0], [12.0, 20.0]]), 8, index=index)
    pd.testing.assert_index_equal(squares.index, index)
    np.testing.assert_array_equal(squares.geometry.bounds, [[0, 0, 8, 8], [8, 16, 16, 24]])


def test_bin_labels():
    # Bins of 8 µm with centres (x, y), away from the origin: the corner of the first is at
    # (3368, 3000) µm, which is column 421 and row 375 of the 8 µm grid.
    centres = np.array([[3380.0, 3004.0], [3372.0, 3020.0], [3388.0, 3020.0]])
    labels, corner = bin_labels(centres, 8)
    np.testing.assert_array_equal(labels, [[0, 1, 0], [0, 0, 0], [2, 0, 3]])
    assert labels.dtype == np.uint32
    # The top-left corner (x, y) of pixel (0, 0), which covers the bin with that corner.
    assert corner == (3368.0, 3000.0)


def test_bin_labels_not_on_grid():
    with pytest.raises(ValueError, match="not on a 8 µm grid"):
        bin_labels(np.array([[4.0, 4.0], [13.0, 4.0]]), 8)


def test_bin_labels_same_centre():
    with pytest.raises(ValueError, match="Some bins have the same centre"):
        bin_labels(np.array([[4.0, 4.0], [4.0, 4.0]]), 8)

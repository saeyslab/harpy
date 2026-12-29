"""Tests of `find_ids`, the lookup of `index` that `MomentAggregator` and `DistributionAggregator` share."""

import numpy as np
import pytest

from harpy.aggregation._index import find_ids


# NaN and negative floats make the cast warn, unless `find_ids` silences it
@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize(
    ("ids", "index", "rows", "found"),
    [
        # in float64, 2**60 + 2 is 2**60; and -1 is 2**64 - 1 in uint64, which only the sign check rejects
        (
            np.array([2**60, 2**60 + 1, 2**64 - 1], dtype=np.uint64),
            np.array([2**60 + 1, -1, 2**60 + 2, 2**60], dtype=np.int64),
            [1, 0, 0, 0],
            [True, False, False, True],
        ),
        # 2**32 + 3 is 3 in int32, and 9 sorts after the last id
        (
            np.array([3, 5], dtype=np.int32),
            np.array([5, 2**32 + 3, 9, 3], dtype=np.int64),
            [1, 0, 0, 0],
            [True, False, False, True],
        ),
        # 2**63 + 3 is -2**63 + 3 in int64, which only the sign check rejects
        (
            np.array([-(2**63) + 3, 3], dtype=np.int64),
            np.array([2**63 + 3, 3], dtype=np.uint64),
            [0, 1],
            [False, True],
        ),
        (
            np.array([0, 7], dtype=np.uint64),
            np.array([np.nan, 1.5, -1.0, 7.0]),
            [0, 0, 0, 1],
            [False, False, False, True],
        ),
        (np.array([], dtype=np.uint64), np.array([1, 2], dtype=np.int64), [0, 0], [False, False]),
        (np.array([], dtype=np.uint64), np.array([], dtype=np.int64), [], []),
    ],
    ids=[
        "int64 index, uint64 ids",
        "int64 index, int32 ids",
        "uint64 index, int64 ids",
        "float index",
        "no ids",
        "empty index",
    ],
)
def test_find_ids(ids, index, rows, found):
    """A value is found only if the cast to the dtype of the ids keeps it; a value not found gets row 0."""
    actual_rows, actual_found = find_ids(ids, index)
    np.testing.assert_array_equal(actual_found, found)
    np.testing.assert_array_equal(actual_rows, rows)
    assert actual_rows.dtype == np.intp

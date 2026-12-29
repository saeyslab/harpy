"""Find the ids of `index` among the ids of a mask, for :class:`MomentAggregator` and :class:`DistributionAggregator`."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def find_ids(ids: NDArray, index: NDArray) -> tuple[NDArray[np.intp], NDArray[np.bool_]]:
    """
    The row of every value of `index` in `ids`, and whether `ids` holds that value.

    The search is in the dtype of `ids`: :func:`numpy.searchsorted` compares uint64 with int64 as
    float64, which cannot tell ids above 2**53 apart. A value that the cast to that dtype changes, in
    sign or in size, such as -1, 1.5 or NaN for uint64 ids, is not found.

    Parameters
    ----------
    ids
        Sorted ids, of an integer dtype.
    index
        The values to find, of any numeric dtype.

    Returns
    -------
    The row of every value of `index` in `ids`, 0 for a value that `ids` does not hold, and a boolean
    array that is `True` where `ids` holds the value.
    """
    with np.errstate(invalid="ignore"):  # NaN and negative floats cast to an arbitrary integer
        cast = index.astype(ids.dtype, copy=False)
    found = (cast.astype(index.dtype) == index) & ((cast >= 0) == (index >= 0))
    rows = np.searchsorted(ids, cast)
    found &= rows < ids.size
    found[found] = ids[rows[found]] == cast[found]
    return np.where(found, rows, 0), found

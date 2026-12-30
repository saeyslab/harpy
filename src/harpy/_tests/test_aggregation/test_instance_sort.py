"""
Component tests of `_instance_sort.py`: the runs of the instances, and the sort and selection within an instance.

The reference is NumPy, one instance at a time. `test_reference.py` compares the statistics with scipy.
"""

import numpy as np
import pytest

from harpy.aggregation.distribution._instance_sort import (
    _INSERTION_SORT_SIZE,
    Runs,
    _digits,
    _index_dtype,
    find_runs,
    select_ranks,
    sort_instances,
)
from harpy.aggregation.distribution._order_statistics import ranks_around

DTYPES = (
    *(np.bool_, np.uint8, np.int8, np.uint16, np.int16, np.uint32, np.int32, np.uint64, np.int64),
    *(np.float16, np.float32, np.float64),
)
QUANTILES = (0.0, 0.1, 0.5, 0.75, 1.0)


def _sorted(values: np.ndarray) -> np.ndarray:
    """`values` in ascending order, -0.0 before 0.0 and NaN last."""
    if values.dtype.kind != "f":
        return np.sort(values)
    return values[np.lexsort((~np.signbit(values), values))]


def _assert_same_values(actual: np.ndarray, expected: np.ndarray) -> None:
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual, expected)
    if expected.dtype.kind == "f":  # assert_array_equal takes -0.0 for 0.0
        valid = ~np.isnan(expected)
        np.testing.assert_array_equal(np.signbit(actual[valid]), np.signbit(expected[valid]))


def _assert_matches_numpy(flat: np.ndarray, mask: np.ndarray, ids: np.ndarray) -> None:
    """The sort and the selection of `ids`, against NumPy per instance."""
    runs = find_runs(mask, ids)
    sorted_values, n_valid = sort_instances(flat, runs)
    expected = [_sorted(flat[mask == i]) for i in ids]
    _assert_same_values(sorted_values, np.concatenate(expected))
    expected_valid = [np.count_nonzero(values == values) for values in expected]  # NaN is not equal to itself
    np.testing.assert_array_equal(n_valid, expected_valid)
    has_values = n_valid > 0
    for q in QUANTILES:
        *selected, n_selected = select_ranks(flat, runs, q)
        np.testing.assert_array_equal(n_selected, expected_valid)
        below, above, _ = ranks_around(n_valid[has_values], q)
        with_values = [values for values, has in zip(expected, has_values, strict=True) if has]
        for actual, ranks in zip(selected, (below, above), strict=True):
            reference = [values[rank] for values, rank in zip(with_values, ranks, strict=True)]
            _assert_same_values(actual[has_values], np.array(reference, dtype=flat.dtype))


def _values(dtype, size: int, spread: str, rng: np.random.Generator) -> np.ndarray:
    """Random values: over the whole range of `dtype`, close together, or close together with a few extreme ones."""
    dtype = np.dtype(dtype)
    if dtype.kind == "b":
        return rng.random(size) < 0.5
    if dtype.kind == "f":
        if spread == "full":  # every bit pattern: subnormal, infinite and NaN values, of both signs
            bits = rng.integers(0, 2 ** (8 * dtype.itemsize), size, dtype=f"u{dtype.itemsize}")
            return bits.view(dtype)
        values = rng.normal(0, 1, size).astype(dtype)
        extreme = [np.finfo(dtype).max, np.finfo(dtype).min, np.inf, -np.inf, np.nan, -np.nan, 0.0, -0.0]
    else:
        info = np.iinfo(dtype)
        if spread == "full":
            return rng.integers(info.min, info.max, size, endpoint=True, dtype=dtype)
        values = rng.integers(20, 60, size).astype(dtype)
        extreme = [info.min, info.max]
    if spread == "extreme":
        where = rng.random(size) < 0.02
        values[where] = rng.choice(np.array(extreme, dtype=dtype), np.count_nonzero(where))
    return values


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("spread", ["full", "narrow", "extreme"])
def test_sort_and_selection_match_numpy(dtype, spread):
    """Instances from 1 pixel to one large enough for digits of more than 8 bits, in runs, with background between."""
    rng = np.random.default_rng(0)
    sizes = [1, 2, 3, _INSERTION_SORT_SIZE, _INSERTION_SORT_SIZE + 1, 100, 300, 5000, 40_000]
    labels = np.concatenate([np.full(n, 3 * k) for k, n in enumerate([2000, *sizes])])
    # runs of up to 9 pixels, in random order
    parts = np.array_split(labels, np.flatnonzero(np.diff(labels) != 0) + 1)
    pieces = [piece for part in parts for piece in np.split(part, np.arange(9, part.size, 9))]
    mask = np.concatenate([pieces[i] for i in rng.permutation(len(pieces))]).astype(np.int32)
    _assert_matches_numpy(_values(dtype, mask.size, spread, rng), mask, np.unique(mask)[1:])


def test_instances_of_one_value_and_without_valid_values():
    mask = np.array([1, 1, 2, 2, 0, 3, 3, 3, 1, 4], dtype=np.uint8)
    flat = np.array([5, 5, np.nan, np.nan, 7, np.nan, -np.inf, np.inf, 5, -0.0], dtype=np.float32)
    _assert_matches_numpy(flat, mask, np.array([1, 2, 3, 4], dtype=np.uint8))


@pytest.mark.parametrize("dtype", [np.uint8, np.int8, np.int32, np.uint32, np.int64, np.uint64])
@pytest.mark.parametrize("sparse", [False, True], ids=["lookup table", "binary search"])
def test_find_runs(dtype, sparse):
    """The runs of the owned ids, whose range is below the number of pixels (a table) or above it."""
    info = np.iinfo(dtype)
    labels = [0, 3, 7, 9, 10]
    if sparse:
        labels += [info.max, info.max - 5] + ([info.min, -4] if info.min < 0 else [])
    mask = np.random.default_rng(0).choice(np.array(labels, dtype=dtype), size=120)
    owned_ids = np.sort(np.array([label for label in labels if label not in (0, 7)], dtype=dtype))  # 7: another chunk's
    if sparse:
        assert int(owned_ids[-1]) - int(owned_ids[0]) + 1 > mask.size
    runs = find_runs(mask, owned_ids)

    last = np.cumsum(runs.runs_per_instance)
    for k, instance in enumerate(owned_ids):
        own = slice(last[k] - runs.runs_per_instance[k], last[k])
        ranges = [np.arange(a, a + n) for a, n in zip(runs.starts[own], runs.lengths[own], strict=True)]
        np.testing.assert_array_equal(np.concatenate(ranges), np.flatnonzero(mask == instance))
        assert all(mask[a - 1] != instance for a in runs.starts[own] if a > 0)  # a run is as long as it can be
    assert runs.starts.size == runs.lengths.size == last[-1]
    np.testing.assert_array_equal(runs.counts, [(mask == instance).sum() for instance in owned_ids])
    assert runs.starts.dtype == runs.lengths.dtype == np.int32  # a tile of fewer than 2**31 pixels


def test_owned_instance_without_pixels():
    """As when `depth` clips an instance out of its tile."""
    mask = np.array([5, 5, 0], dtype=np.int32)
    runs = find_runs(mask, np.array([4, 5], dtype=np.int32))
    np.testing.assert_array_equal(runs.counts, [0, 2])
    sorted_values, n_valid = sort_instances(np.array([2, 1, 0], dtype=np.uint16), runs)
    np.testing.assert_array_equal(sorted_values, [1, 2])
    np.testing.assert_array_equal(n_valid, [0, 2])


def test_int64_runs_give_the_same_values():
    """A tile of 2**31 pixels or more has int64 runs."""
    rng = np.random.default_rng(0)
    mask = rng.integers(0, 5, 1000)
    flat = rng.normal(size=1000).astype(np.float32)
    runs = find_runs(mask, np.arange(1, 5))
    wide = Runs(runs.starts.astype(np.int64), runs.lengths.astype(np.int64), runs.runs_per_instance, runs.counts)
    np.testing.assert_array_equal(sort_instances(flat, wide)[0], sort_instances(flat, runs)[0])
    np.testing.assert_array_equal(select_ranks(flat, wide, 0.5), select_ranks(flat, runs, 0.5))


@pytest.mark.parametrize(
    ("n_pixels", "expected"),
    [(1, np.int32), (2**31 - 1, np.int32), (2**31, np.int64), (2**40, np.int64)],
)
def test_index_dtype_switches_to_int64_at_2_31_pixels(n_pixels, expected):
    """
    The starts and lengths of the runs in a tile are int32 below 2**31 pixels and int64 from 2**31 on.

    A run in a tile of 2**31 - 1 pixels has at most 2**31 - 1 pixels, which fits int32.
    """
    assert _index_dtype(n_pixels) == expected


@pytest.mark.parametrize("n_bits", [0, 1, 7, 8, 12, 16, 23, 32, 63, 64])
@pytest.mark.parametrize("n", [25, 300, 100_000, 10**8])
def test_digits_cover_every_bit(n, n_bits):
    passes, digit_bits = _digits(n, n_bits)
    assert passes * digit_bits >= n_bits
    assert (passes == 0) == (n_bits == 0)  # equal values need no pass
    assert digit_bits <= 14

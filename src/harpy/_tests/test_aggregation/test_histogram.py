"""
Component tests of the histograms of `DistributionAggregator`, for images of 32 bits or less.

The reference is the sort of `_order_statistics.py`, whose values `test_reference.py` compares with scipy:
the histograms must give the same results, to the bit.
"""

import numpy as np
import pytest

from harpy.aggregation._partials import _group_labels
from harpy.aggregation.distribution._histogram import (
    Histograms,
    _decode,
    count_chunk,
    count_search,
    encode,
    finish_mad,
    finish_quantiles,
    histogram_stats,
    merge_histograms,
    n_bins,
    next_search,
    start_mad_search,
    start_quantile_search,
)
from harpy.aggregation.distribution._order_statistics import (
    build_stat_spec,
    compute_instance_stats,
    derive_stats,
    sort_by_instance,
)

pytestmark = pytest.mark.filterwarnings("error::RuntimeWarning")

DTYPES = (np.bool_, np.int8, np.uint8, np.int16, np.uint16, np.float16)
DTYPES_32 = (np.int32, np.uint32, np.float32)
# q in no order, with both ends and a duplicate rank for small instances
SPEC = build_stat_spec(("median", "quantiles", "iqr", "mad"), (0.9, 0.0, 0.37, 1.0, 0.1))


def _every_value(dtype) -> np.ndarray:
    """Every value of `dtype`, in the order of its bits."""
    if dtype is np.bool_:
        return np.array([False, True])
    return np.arange(n_bins(np.dtype(dtype)), dtype=f"u{np.dtype(dtype).itemsize}").view(dtype)


def _assert_same_bits(actual: np.ndarray, expected: np.ndarray) -> None:
    np.testing.assert_array_equal(actual, expected)
    valid = ~np.isnan(expected)  # assert_array_equal takes -0.0 for 0.0
    np.testing.assert_array_equal(np.signbit(actual[valid]), np.signbit(expected[valid]))


def _stats_by_sort(mask: np.ndarray, image: np.ndarray, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The statistics and NaN counts of `ids` from one sort per channel, as `_tile_statistics` computes them."""
    owned = np.isin(mask, ids)
    instance_index = np.searchsorted(ids, mask[owned])
    counts = np.bincount(instance_index, minlength=ids.size)
    offsets = np.r_[0, np.cumsum(counts)[:-1]]
    stats, n_nan = [], []
    for channel in image:
        values = channel[owned]
        is_nan = np.isnan(values) if values.dtype.kind == "f" else np.zeros(values.size, dtype=bool)
        n_nan.append(np.bincount(instance_index[is_nan], minlength=ids.size))
        sorted_values = sort_by_instance(instance_index, values)
        stats.append(compute_instance_stats(sorted_values, offsets, counts, counts - n_nan[-1], SPEC))
    return np.stack(stats, axis=1), np.stack(n_nan, axis=1)


@pytest.mark.parametrize("dtype", DTYPES)
def test_encode_keeps_the_order_and_every_value(dtype):
    values = _every_value(dtype)
    is_nan = np.isnan(values) if dtype is np.float16 else np.zeros(values.size, dtype=bool)
    codes = encode(values)
    assert codes.dtype.kind == "u"
    assert codes.dtype.itemsize == np.dtype(dtype).itemsize
    _assert_same_bits(_decode(codes[~is_nan], np.dtype(dtype)), values[~is_nan].astype(np.float64))
    in_code_order = values[~is_nan][np.argsort(codes[~is_nan])]
    assert (in_code_order[1:] >= in_code_order[:-1]).all()
    # NaN, of either sign and any payload, has the last code, and no other value has it
    if dtype is np.float16:
        last = n_bins(np.dtype(dtype)) - 1
        assert (codes[is_nan] == last).all()
        assert (codes[~is_nan] < last).all()


@pytest.mark.parametrize("count_dtype", [np.uint32, np.uint64])
@pytest.mark.parametrize("dtype", DTYPES)
def test_histograms_give_the_values_of_the_sort(dtype, count_dtype):
    """Instances spread over every chunk, as pixel clusters, counted per chunk and merged in pairs."""
    rng = np.random.default_rng(0)
    # 0: background; 7: not requested; 50 has one pixel and 60 two; 80 holds one value, and 90 only NaN
    mask = rng.choice(np.array([0, 3, 7, 12, 80, 90], dtype=np.int32), size=(48, 40))
    mask[5, 5] = 50
    mask[30, 7:9] = 60
    ids = np.array([3, 12, 50, 60, 80, 90], dtype=np.int32)
    # draw from every value of the dtype in channel 0, and from a few in channel 1, so that values repeat
    every_value = _every_value(dtype)
    if dtype is np.float16:
        every_value = every_value[np.isfinite(every_value)]
    image = np.stack(
        [rng.choice(every_value, mask.shape), rng.choice(every_value[:: every_value.size // 2], mask.shape)]
    )
    image[:, mask == 80] = every_value[1]
    if dtype is np.float16:
        # few enough infinite values to leave the median of 3 finite, and enough for that of 12 to be infinite
        image[0][(mask == 3) & (rng.random(mask.shape) < 0.05)] = np.inf
        image[0][(mask == 12) & (rng.random(mask.shape) < 0.7)] = -np.inf
        image[1][(mask == 3) & (rng.random(mask.shape) < 0.3)] = np.nan
        image[1][(mask == 12) & (rng.random(mask.shape) < 0.5)] = -0.0
        image[:, mask == 90] = np.nan

    parts = [
        count_chunk(_group_labels(mask[y : y + 16, x : x + 20]), image[:, y : y + 16, x : x + 20], ids, count_dtype)
        for y in (0, 16, 32)
        for x in (0, 20)
    ]
    while len(parts) > 1:
        parts = [merge_histograms(*parts[i : i + 2]) for i in range(0, len(parts), 2)]
    (merged,) = parts
    np.testing.assert_array_equal(merged.ids, ids)
    assert merged.counts.dtype == count_dtype
    np.testing.assert_array_equal(merged.counts.sum(axis=2)[:, 0], [(mask == i).sum() for i in ids])

    stats, n_nan = histogram_stats(merged.counts, np.dtype(dtype), SPEC)
    with np.errstate(invalid="ignore"):
        expected_stats, expected_n_nan = _stats_by_sort(mask, image, ids)
    _assert_same_bits(stats, expected_stats)
    np.testing.assert_array_equal(n_nan, expected_n_nan)


def test_count_chunk_and_merge_of_the_docstring_example():
    """The example of the module docstring, with background, an instance that is not requested, and large ids."""
    big = 2**63 + 5  # does not fit int64
    requested = np.array([4, big], dtype=np.uint64)
    first = count_chunk(
        _group_labels(np.array([[4, 4, 0, 9]], dtype=np.uint64)),
        np.array([[[5, 9, 1, 1]]], dtype=np.uint8),
        requested,
        np.uint32,
    )
    second = count_chunk(
        _group_labels(np.array([[big, 4, 4, 0]], dtype=np.uint64)),
        np.array([[[200, 3, 5, 1]]], dtype=np.uint8),
        requested,
        np.uint32,
    )
    empty = count_chunk(
        _group_labels(np.array([[0, 9]], dtype=np.uint64)), np.zeros((1, 1, 2), dtype=np.uint8), requested, np.uint32
    )
    assert first.ids.tolist() == [4]
    assert second.ids.tolist() == [4, big]
    assert empty.counts.shape == (0, 1, 256)
    before = [part.counts.copy() for part in (first, second)]

    merged = merge_histograms(first, second, empty)
    assert merged.ids.tolist() == [4, big]
    assert {int(b): int(merged.counts[0, 0, b]) for b in np.flatnonzero(merged.counts[0, 0])} == {3: 1, 5: 2, 9: 1}
    assert {int(b): int(merged.counts[1, 0, b]) for b in np.flatnonzero(merged.counts[1, 0])} == {200: 1}
    # Dask may give a part to another task too
    for part, counts in zip((first, second), before, strict=True):
        np.testing.assert_array_equal(part.counts, counts)

    stats, _ = histogram_stats(merged.counts, np.dtype(np.uint8), build_stat_spec(("median", "mad")))
    np.testing.assert_array_equal(stats[:, 0], [[5, 1], [200, 0]])  # deviations of 3 5 5 9: 0 0 2 4


def test_histogram_stats_of_counts_above_2_32():
    """Counts and ranks past 32 bits: 2**33 pixels of value 1, and as many of value 3 but one."""
    counts = np.zeros((1, 1, 256), dtype=np.uint64)
    counts[0, 0, 1] = 2**33
    counts[0, 0, 3] = 2**33 - 1
    stats, _ = histogram_stats(counts, np.dtype(np.uint8), build_stat_spec(("median", "quantiles"), (0.75,)))
    np.testing.assert_array_equal(stats[0, 0], [1, 3])


def test_histogram_stats_without_instances():
    empty = Histograms(np.empty(0, dtype=np.int32), np.zeros((0, 2, 256), dtype=np.uint32))
    stats, n_nan = histogram_stats(empty.counts, np.dtype(np.uint8), SPEC)
    assert stats.shape == (0, 2, len(SPEC.names))
    assert n_nan.shape == (0, 2)


def _merged(parts: list[Histograms]) -> Histograms:
    while len(parts) > 1:
        parts = [merge_histograms(*parts[i : i + 2]) for i in range(0, len(parts), 2)]
    return parts[0]


def _stats_32_bit(mask, image, ids, spec, n_chunks=(3, 2)) -> tuple[np.ndarray, np.ndarray, int]:
    """The statistics, NaN counts and number of MAD passes, every pass over spatial and channel chunks."""
    chunks = [
        (_group_labels(mask[rows][:, columns]), image[:, rows][:, :, columns])
        for rows in np.array_split(np.arange(mask.shape[0]), n_chunks[0])
        for columns in np.array_split(np.arange(mask.shape[1]), n_chunks[1])
    ]

    def one_pass(search):
        # one channel per task, as for an image with a chunk per channel
        parts = [
            count_search(group, chunk[c : c + 1], c, ids, search, np.uint32)
            for group, chunk in chunks
            for c in range(image.shape[0])
        ]
        return next_search(search, _merged(parts))

    first = _merged([count_chunk(group, chunk, ids, np.uint32) for group, chunk in chunks])
    search, n_valid, n_nan = start_quantile_search(first.counts, image.dtype, spec)
    if not search.done:
        search = one_pass(search)
    assert search.done
    table = finish_quantiles(search, n_valid, image.dtype, spec)
    n_passes = 0
    mad = None
    if "mad" in spec.names:
        search = start_mad_search(n_valid, table[:, spec.quantiles.index(0.5)])
        while not search.done:
            search = one_pass(search)
            n_passes += 1
        mad = finish_mad(search, n_valid)
    stats = derive_stats(spec, table, lambda median: mad)
    # groups are numbered by channel first
    return stats.reshape(image.shape[0], ids.size, -1).transpose(1, 0, 2), n_nan, n_passes


@pytest.mark.parametrize("dtype", DTYPES_32)
def test_encode_and_decode_32_bit(dtype):
    """The order and the values, at both ends of the dtype and at random; and the first pass has a bin for NaN only."""
    bits = np.random.default_rng(0).integers(0, 2**32, 100_000, dtype=np.uint32)
    values = np.r_[bits, np.uint32([0, 1, 2**31 - 1, 2**31, 2**31 + 1, 2**32 - 1])].view(dtype)
    if dtype is np.float32:
        values = np.r_[values, np.float32([np.inf, -np.inf, 0.0, -0.0])]
        is_nan = np.isnan(values)
        assert is_nan.any()
        assert (encode(values)[is_nan] == 2**32 - 1).all()
        values = values[~is_nan]
        assert (encode(values) >> 16).max() < 2**16 - 1
    codes = encode(values)
    _assert_same_bits(_decode(codes, np.dtype(dtype)), values.astype(np.float64))
    in_code_order = values[np.argsort(codes)]
    assert (in_code_order[1:] >= in_code_order[:-1]).all()


@pytest.mark.parametrize("dtype", DTYPES_32)
def test_search_gives_the_values_of_the_sort(dtype):
    """
    Instances spread over every chunk, as pixel clusters, in channels whose values differ in different bits.

    Channel 0 holds any value of the dtype, so that ranks lie in different bins of the first pass; channel 1
    values that share their high 16 bits, so that they lie in one; and channel 2 few values, that repeat.
    """
    rng = np.random.default_rng(0)
    mask = rng.choice(np.array([0, 3, 7, 12, 80, 90], dtype=np.int32), size=(48, 40))  # 7 is not requested
    mask[5, 5] = 50
    mask[30, 7:9] = 60
    ids = np.array([3, 12, 50, 60, 80, 90], dtype=np.int32)
    image = np.stack(
        [
            rng.integers(0, 2**32, mask.shape, dtype=np.uint32).view(dtype),
            (rng.integers(0, 2**16, mask.shape, dtype=np.uint32) + np.uint32(0x41200000)).view(dtype),
            rng.choice(np.array([0, 1, 5, 70_000], dtype=dtype), mask.shape),
        ]
    )
    image[:, mask == 80] = np.array(123_456_789, dtype=dtype)
    if dtype is np.float32:
        image[0][np.isnan(image[0]) & (mask != 3)] = 0.1
        image[1][(mask == 12) & (rng.random(mask.shape) < 0.7)] = -np.inf  # its median is infinite
        image[2][(mask == 3) & (rng.random(mask.shape) < 0.05)] = np.inf
        image[2][(mask == 12) & (rng.random(mask.shape) < 0.5)] = -0.0
        image[:, mask == 90] = np.nan
        assert np.isnan(image[0][mask == 3]).any()

    stats, n_nan, n_passes = _stats_32_bit(mask, image, ids, SPEC)
    with np.errstate(invalid="ignore"):
        expected_stats, expected_n_nan = _stats_by_sort(mask, image, ids)
    _assert_same_bits(stats, expected_stats)
    np.testing.assert_array_equal(n_nan, expected_n_nan)
    assert 1 <= n_passes <= 4


def test_search_of_the_docstring_example():
    image = np.array([[[3, 65541, 65543, 131072]]], dtype=np.uint32)
    group = _group_labels(np.ones((1, 4), dtype=np.int32))
    ids = np.array([1], dtype=np.int32)
    spec = build_stat_spec("median")
    search, n_valid, _ = start_quantile_search(count_chunk(group, image, ids, np.uint32).counts, image.dtype, spec)
    assert search.prefix.tolist() == [1, 1]
    assert search.rank.tolist() == [0, 1]
    counted = count_search(group, image, 0, ids, search, np.uint32)
    assert np.flatnonzero(counted.counts[0, 0]).tolist() == [5, 7]  # both ranks share one histogram
    search = next_search(search, counted)
    assert search.prefix.tolist() == [65541, 65543]
    np.testing.assert_array_equal(finish_quantiles(search, n_valid, image.dtype, spec), [[65542]])


@pytest.mark.parametrize(
    ("values", "n_passes"),
    [
        ([7.5, 7.5, 7.5, 7.5], 1),  # every deviation is 0
        # 0 0 2 2: pass 1 puts the two middle ranks in two bins, pass 2 finds one deviation in each
        ([-2.0, 0.0, 0.0, 2.0], 2),
        # 0 1 1.00001 100: the middle, rank 2 of the five, is the largest of the two in its bin after pass 1
        ([-100.0, -1.00001, 0.0, 1.0, 100.0], 2),
        ([np.nan, np.nan, np.nan, np.nan], 0),
        ([np.inf, np.inf, np.inf, 1.0], 0),  # the median is infinite
    ],
    ids=["one value", "two deviations", "largest in its bin", "no value", "infinite median"],
)
def test_mad_search_ends_when_the_deviations_are_known(values, n_passes):
    mask = np.ones((1, len(values)), dtype=np.int32)
    image = np.array(values, dtype=np.float32)[None, None]
    ids = np.array([1], dtype=np.int32)
    stats, _, actual_passes = _stats_32_bit(mask, image, ids, SPEC, n_chunks=(1, 2))
    assert actual_passes == n_passes
    with np.errstate(invalid="ignore"):
        _assert_same_bits(stats, _stats_by_sort(mask, image, ids)[0])


def test_next_search_raises_when_the_pixels_changed():
    group = _group_labels(np.ones((1, 4), dtype=np.int32))
    ids = np.array([1], dtype=np.int32)
    image = np.array([[[3, 65541, 65543, 131072]]], dtype=np.uint32)
    first = count_chunk(group, image, ids, np.uint32)
    search, _, _ = start_quantile_search(first.counts, image.dtype, build_stat_spec("median"))
    with pytest.raises(RuntimeError, match=r"gave other pixels in a later pass.*'persist\(\)'"):
        next_search(search, count_search(group, np.zeros_like(image), 0, ids, search, np.uint32))

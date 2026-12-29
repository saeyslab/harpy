"""
Tests of the histograms of `DistributionAggregator`, for images of 32 bits or less.

The components first, then the aggregator with ``method="histogram"`` and ``"auto"``. The reference is the
sort of `_order_statistics.py`, whose values `test_reference.py` compares with scipy: the histograms must
give the same results, to the bit.
"""

from collections import defaultdict
from contextlib import contextmanager

import dask
import dask.array as da
import numpy as np
import pytest
from dask.callbacks import Callback
from dask.task_spec import DataNode
from dask.utils import key_split
from loguru import logger

from harpy.aggregation import DistributionAggregator
from harpy.aggregation._partials import _group_labels
from harpy.aggregation.distribution import _histogram_plan
from harpy.aggregation.distribution._histogram import (
    Histograms,
    _decode,
    count_chunk,
    count_search,
    finish_mad,
    finish_quantiles,
    histogram_stats,
    merge_histograms,
    n_bins,
    next_search,
    start_mad_search,
    start_quantile_search,
)
from harpy.aggregation.distribution._histogram_plan import (
    FirstPassBatch,
    bundle_batches,
    choose_path,
    chunks_of_boxes,
    count_dtype,
    describe_passes,
    first_pass_batches,
    rows_that_fit,
    tile_task_bytes,
)
from harpy.aggregation.distribution._order_statistics import (
    build_stat_spec,
    compute_instance_stats,
    derive_stats,
    sort_by_instance,
)
from harpy.utils._encode import encode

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


ALL_STATS = {"stats_funcs": ("median", "quantiles", "iqr", "mad"), "q": (0.9, 0.0, 0.37, 1.0, 0.1)}


def _mask_and_image(dtype, ndim: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """
    A mask with cells of 7 x 9 pixels, which cross chunk borders, and three labels spread over it as pixel clusters.

    The image has three channels: values over the whole range of the dtype, a few that repeat, and 32-bit
    values close together, which share their high 16 bits. Float images also hold NaN and infinite values.
    """
    rng = np.random.default_rng(3)
    shape = (3, 40, 50)[-ndim:]
    cells = np.kron(np.arange(1, 37, dtype=np.int32).reshape(6, 6), np.ones((7, 9), dtype=np.int32))[: shape[-2], :50]
    mask = np.broadcast_to(cells, shape).copy()
    clusters = rng.random(shape)
    mask[clusters < 0.3] = 0
    for i, label in enumerate((100, 101, 102)):
        mask[(clusters > 0.4 + 0.1 * i) & (clusters < 0.5 + 0.1 * i)] = label
    dtype = np.dtype(dtype)
    if dtype.kind == "f":
        image = rng.normal(0, 1000, size=(3, *shape)).astype(dtype)
        image[2] = 1000 + rng.random(shape)
        image[0][mask == 2] = np.nan
        image[0][(mask == 100) & (rng.random(shape) < 0.2)] = np.nan
        image[1][(mask == 101) & (rng.random(shape) < 0.1)] = np.inf
        image[1][(mask == 102) & (rng.random(shape) < 0.7)] = -np.inf
    elif dtype.kind == "b":
        image = rng.random((3, *shape)) < 0.4
    else:
        info = np.iinfo(dtype)
        image = rng.integers(info.min, info.max, size=(3, *shape), endpoint=True, dtype=dtype)
        image[2] = rng.integers(0, 100, size=shape)
    image[1][mask == 5] = image[1].flat[0]  # all values equal
    image[1] = np.where(rng.random(shape) < 0.5, image[1], image[1].flat[1])  # values that repeat
    return mask, image


def _aggregator(mask: np.ndarray, image: np.ndarray, method: str = "histogram", **kwargs) -> DistributionAggregator:
    """With other spatial chunks for the image than for the mask, and channel chunks of two channels and of one."""
    mask_chunks, image_chunks = ((3, 16, 20), (2, 13, 24)) if mask.ndim == 3 else ((16, 20), (13, 24))
    return DistributionAggregator(
        da.from_array(mask, chunks=mask_chunks),
        da.from_array(image, chunks=(2, *image_chunks)),
        method=method,
        **kwargs,
    )


def _assert_same_frames(actual: dict, expected: dict) -> None:
    assert list(actual) == list(expected)
    for name in expected:
        np.testing.assert_array_equal(actual[name].to_numpy(), expected[name].to_numpy(), err_msg=name)


@pytest.mark.parametrize("ndim", [2, 3], ids=["2d", "3d"])
@pytest.mark.parametrize("dtype", DTYPES + DTYPES_32)
def test_histograms_and_tiles_give_equal_results(dtype, ndim):
    mask, image = _mask_and_image(dtype, ndim)
    histograms, tiles = _aggregator(mask, image), _aggregator(mask, image, "tiles")
    with np.errstate(invalid="ignore"):
        for nan_policy in ("propagate", "omit"):
            kwargs = {**ALL_STATS, "nan_policy": nan_policy}
            _assert_same_frames(histograms.aggregate_stats(**kwargs), tiles.aggregate_stats(**kwargs))
        # without the MAD, the last pass of a 32-bit image is that of the quantiles
        kwargs = {"stats_funcs": ("iqr", "median"), "index": np.array([101, 2, 9])}
        _assert_same_frames(histograms.aggregate_stats(**kwargs), tiles.aggregate_stats(**kwargs))


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32])
def test_histograms_in_batches_give_equal_results(dtype, monkeypatch):
    """With room for a few rows per task, the instances and the channels are split, in every pass."""
    mask, image = _mask_and_image(dtype)
    kwargs = {**ALL_STATS, "nan_policy": "omit"}
    with np.errstate(invalid="ignore"):
        expected = _aggregator(mask, image, "tiles").aggregate_stats(**kwargs)
        for n_rows in (7, 60):  # fewer than the instances; more than those, but not for two channels
            monkeypatch.setattr(_histogram_plan, "MAX_TASK_BYTES", 3 * n_rows * n_bins(np.dtype(dtype)) * 4)
            _assert_same_frames(_aggregator(mask, image).aggregate_stats(**kwargs), expected)


def test_histograms_of_an_empty_index_and_of_an_empty_mask():
    mask, image = _mask_and_image(np.float32)
    for aggregator, index in ((_aggregator(mask, image), []), (_aggregator(np.zeros_like(mask), image), None)):
        ids, stats, names = aggregator.aggregate_stats_lazy(("median", "mad"), index=index)
        assert ids.shape == (0,)
        assert stats.compute().shape == (0, 3, 2)
        assert names == ("median", "mad")


class _CountRuns(Callback):
    """The computations that Dask runs while this is active, and the image chunks each reads."""

    def __init__(self, image: da.Array):
        super().__init__(start=self._record)
        self._image_name = image.name
        self.image_chunks = []

    def _record(self, dsk):
        self.image_chunks.append(sum(isinstance(key, tuple) and key[0] == self._image_name for key in dsk))

    @property
    def passes(self) -> int:
        """The computations that read the image."""
        return sum(n > 0 for n in self.image_chunks)


def _constant_deviations(dtype) -> tuple[np.ndarray, np.ndarray]:
    """One instance over two chunks, whose deviations from the median are all equal: the first MAD pass finds them."""
    image = np.where(np.arange(16) % 2, 5, 7).astype(dtype).reshape(1, 1, 16)
    return np.ones((1, 16), dtype=np.int32), image


def _general_values(dtype) -> tuple[np.ndarray, np.ndarray]:
    values = np.random.default_rng(0).permutation(100_000)[:4000].reshape(1, 40, 100)
    return np.ones((40, 100), dtype=np.int32), (values % 251 if np.dtype(dtype).itemsize == 1 else values).astype(dtype)


@pytest.mark.parametrize(
    ("dtype", "make", "stats_funcs", "at_call", "at_compute"),
    [
        (np.uint8, _general_values, ("median", "mad"), 0, 1),
        (np.uint16, _general_values, ("median", "mad"), 0, 1),
        (np.float16, _constant_deviations, ("median", "mad"), 0, 1),
        (np.float32, _general_values, ("median", "iqr"), 1, 1),
        (np.int32, _general_values, ("median",), 1, 1),
        # how many passes the MAD takes depends on the values
        (np.float32, _constant_deviations, ("mad",), 2 + 1, 0),
        # 32 of the 64 bits tell these deviations apart, so in the third pass every row holds one
        (np.int32, _general_values, ("mad",), 2 + 3, 0),
    ],
)
def test_aggregate_stats_lazy_runs_the_passes_that_others_need(dtype, make, stats_funcs, at_call, at_compute):
    """
    `aggregate_stats_lazy` runs every pass but the last, and all of them for the MAD of a 32-bit image.

    The number of passes the MAD takes is known only once they have run, so none can be left for later: the
    array then holds the computed values.
    """
    mask, image = make(dtype)
    image = da.from_array(image, chunks=(1, *(max(1, n // 2) for n in mask.shape)))
    aggregator = DistributionAggregator(da.from_array(mask, chunks=image.chunks[1:]), image, method="histogram")
    aggregator.instance_table  # the bounding boxes  # noqa: B018
    with _CountRuns(image) as call:
        _, stats, _ = aggregator.aggregate_stats_lazy(stats_funcs)
    assert call.passes == at_call
    assert isinstance(stats, da.Array)
    with _CountRuns(image) as compute:
        stats.compute()
    assert compute.passes == at_compute
    with _CountRuns(image) as eager:
        aggregator.aggregate_stats(stats_funcs)
    assert eager.passes == at_call + at_compute


@pytest.mark.parametrize(
    ("dtype", "stats_funcs"),
    [(np.int16, ("median", "mad")), (np.float32, ("median", "iqr")), (np.float32, ("median", "mad"))],
    ids=["16 bits", "32 bits", "32 bits with the MAD"],
)
def test_aggregate_stats_lazy_equals_aggregate_stats(dtype, stats_funcs):
    mask, image = _mask_and_image(dtype)
    aggregator = _aggregator(mask, image)
    with np.errstate(invalid="ignore"):
        dfs = aggregator.aggregate_stats(stats_funcs)
        ids, stats, names = aggregator.aggregate_stats_lazy(stats_funcs)
        values = stats.compute()
    assert stats.dtype == values.dtype == np.float32
    assert stats.chunks == ((ids.size,), (2, 1), (2,))
    np.testing.assert_array_equal(ids, np.unique(mask)[1:])  # sorted
    assert names == stats_funcs
    for s, name in enumerate(names):
        np.testing.assert_array_equal(dfs[name]["cell_ID"].to_numpy(), ids)
        np.testing.assert_array_equal(values[:, :, s], dfs[name].drop(columns="cell_ID").to_numpy())


def test_nan_policy_raise_of_the_histograms():
    """A 32-bit image raises when `aggregate_stats_lazy` is called, as the pass it runs finds the NaN pixels."""
    message = r"2 instances have NaN pixels \(instances per channel, by position along 'c': 2: 2\), e.g. ids \[4, 100\]"
    mask, _ = _mask_and_image(np.float32)
    for dtype in (np.float16, np.float32):
        image = np.ones((3, *mask.shape), dtype=dtype)
        image[2][(mask == 4) | (mask == 100)] = np.nan  # in the second chunk of channels
        aggregator = _aggregator(mask, image)
        with pytest.raises(ValueError, match=message):
            aggregator.aggregate_stats(nan_policy="raise")
        if dtype is np.float16:
            _, stats, _ = aggregator.aggregate_stats_lazy(nan_policy="raise")
            with pytest.raises(ValueError, match=message):
                stats.compute()
        else:
            with pytest.raises(ValueError, match=message):
                aggregator.aggregate_stats_lazy(nan_policy="raise")


def test_histograms_read_only_the_chunks_of_the_instances():
    """`index` leaves out the chunks without a pixel of its instances."""
    mask = np.zeros((40, 40), dtype=np.int32)
    mask[2:5, 8:12] = 1  # across two chunks
    mask[30:, 30:] = 2
    image = da.from_array(np.ones((1, 40, 40), dtype=np.uint8), chunks=(1, 10, 10))
    aggregator = DistributionAggregator(da.from_array(mask, chunks=10), image, method="histogram")
    with _CountRuns(image) as runs:
        aggregator.aggregate_stats(index=[1])
    assert max(runs.image_chunks) == 2


def test_chunks_of_boxes_matches_the_chunks_each_box_overlaps():
    rng = np.random.default_rng(0)
    for shape, chunks in (
        ((30,), ((7, 1, 12, 10),)),
        ((20, 30), ((5, 5, 10), (30,))),
        ((6, 9, 8), ((2,) * 3, (4, 5), (3, 5))),
    ):
        for n_boxes in (0, 1, 4):
            corners = rng.integers(0, shape, size=(2, n_boxes, len(shape)))
            low, high = corners.min(axis=0), corners.max(axis=0)
            covered = np.zeros(shape, dtype=bool)
            for a, b in zip(low, high, strict=True):
                covered[tuple(slice(x, y + 1) for x, y in zip(a, b, strict=True))] = True
            blocks = da.from_array(covered, chunks=chunks).blocks
            expected = [chunk for chunk in np.ndindex(*map(len, chunks)) if blocks[chunk].compute().any()]
            assert chunks_of_boxes(chunks, low, high) == expected


def test_count_dtype_and_the_rows_that_fit():
    """2**32 pixels cannot be tested by size, so the functions are tested instead."""
    assert count_dtype(2**32 - 1) == np.uint32
    assert count_dtype(2**32) == np.uint64
    uint32, uint64 = np.dtype(np.uint32), np.dtype(np.uint64)
    assert rows_that_fit(65_536, uint32) == 341
    assert rows_that_fit(65_536, uint64) == 170
    assert rows_that_fit(256, uint32) == 87_381
    assert rows_that_fit(2, uint32) == 11_184_810


@pytest.mark.parametrize(
    ("n_instances", "n_channels", "expected"),
    [
        (100, 7, [((0, 100), (0, 3)), ((0, 100), (3, 6)), ((0, 100), (6, 7))]),  # 341 rows: three channels fit
        (341, 2, [((0, 341), (0, 1)), ((0, 341), (1, 2))]),
        (342, 1, [((0, 341), (0, 1)), ((341, 682), (0, 1))]),  # one channel does not fit
    ],
)
def test_first_pass_batches(n_instances, n_channels, expected):
    ids = np.arange(1, n_instances + 1)
    batches = first_pass_batches(ids, n_channels, np.dtype(np.uint16), np.dtype(np.uint32), SPEC)
    assert [((b.instances.start, b.instances.stop), (b.channels.start, b.channels.stop)) for b in batches] == expected
    for batch in batches:
        np.testing.assert_array_equal(batch.ids, ids[batch.instances])


def test_first_pass_batch_raises_when_an_instance_disappeared():
    ids = np.array([1, 2], dtype=np.int32)
    spec = build_stat_spec("median")
    batch = FirstPassBatch(ids, slice(0, 2), slice(0, 1), np.dtype(np.uint8), np.dtype(np.uint32), spec)
    counts = batch.count(_group_labels(np.ones((1, 4), dtype=np.int32)), np.ones((1, 1, 4), dtype=np.uint8))
    with pytest.raises(RuntimeError, match=r"gave other pixels .*'persist\(\)'"):
        batch.read(counts)


MIB = 2**20
UINT32 = np.dtype(np.uint32)


def test_tile_task_bytes():
    """21 bytes per pixel for the mask, one image value per pixel, and 30 bytes per owned pixel."""
    for dtype, per_pixel in ((np.uint8, 22), (np.float32, 25), (np.float64, 29)):
        estimate = tile_task_bytes(np.array([1000, 10]), np.array([100, 10]), np.dtype(dtype))
        np.testing.assert_array_equal(estimate, [1000 * per_pixel + 3000, 10 * per_pixel + 300])


@pytest.mark.parametrize(
    ("dtype", "n_instances", "depth", "tile_mib", "histograms", "reason"),
    [
        (np.uint8, 87_381, None, 1, True, "they are usually faster for images of 8 bits or less"),
        (np.uint8, 87_382, None, 1, False, "the histograms of one channel fit in a task for 87,381 instances at most"),
        (np.bool_, 100_000, None, 1, True, "they are usually faster for images of 8 bits or less"),
        (np.uint8, 20, (10, 10), 1, False, "'depth' is set, which bounds the tiles"),
        (np.uint16, 20, None, 256, False, "the largest tile is within the budget of 256.00 MiB"),
        (np.uint16, 341, None, 257, True, "the largest tile is over the budget of 256.00 MiB"),
        (np.uint16, 342, None, 257, False, "the histograms of one channel fit in a task for 341 instances at most"),
        (np.float16, 20, None, 1, False, "the largest tile is within the budget of 256.00 MiB"),
        (np.float32, 20, None, 256, False, "the largest tile is within the budget of 256.00 MiB"),
        (np.float32, 342, None, 1, False, "the largest tile is within the budget of 256.00 MiB"),
        (np.float32, 20, None, 257, True, "the largest tile is over the budget of 256.00 MiB"),
        (np.float32, 342, None, 257, False, "the histograms of one channel fit in a task for 341 instances at most"),
        (np.float64, 20, None, 1, False, "the histograms do not support float64, only images of 32 bits or less"),
        (np.int64, 20, None, 257, False, "the histograms do not support int64, only images of 32 bits or less"),
    ],
)
def test_choice_of_auto_and_its_reason(dtype, n_instances, depth, tile_mib, histograms, reason):
    choice = choose_path("auto", np.dtype(dtype), depth, n_instances, UINT32, tile_mib * MIB, MIB)
    assert choice.histograms is histograms
    path = "histograms" if histograms else "tiles"
    assert choice.info.startswith(f"Statistics from {path}: {reason}")
    assert choice.info.endswith(
        f"Image {np.dtype(dtype)}, {n_instances:,} instances, largest tile about {tile_mib}.00 MiB per channel, "
        f"depth={depth}, method='auto'."
    )
    # a warning only for tiles over the budget
    assert (choice.warning is not None) is (not histograms and tile_mib > 256)


@pytest.mark.parametrize("method", ["tiles", "histogram"])
def test_choice_forced_by_method(method):
    """No warning, also with a tile over the budget: `method` says what to use."""
    choice = choose_path(method, np.dtype(np.float32), None, 400, UINT32, 1024 * MIB, 1024 * MIB)
    assert choice.histograms is (method == "histogram")
    path = "histograms" if choice.histograms else "tiles"
    assert choice.info.startswith(f"Statistics from {path}: method='{method}' asks for them.")
    assert choice.warning is None


@pytest.mark.parametrize(
    ("dtype", "n_instances", "depth", "advice"),
    [
        (
            np.float64,
            20,
            None,
            "cast the image to float32 with 'image.astype(np.float32)', which rounds its values",
        ),
        (np.int64, 20, None, "cast the image to int32 with 'image.astype(np.int32)', if its values fit"),
        (np.uint64, 20, None, "cast the image to uint32 with 'image.astype(np.uint32)', if its values fit"),
        (
            np.float32,
            400,
            None,
            "pass method='histogram' to harpy.aggregation.DistributionAggregator, which counts the instances in "
            "batches and takes longer",
        ),
        (np.uint16, 20, (10, 10), "pass depth=None"),
        (
            np.float64,
            400,
            (10, 10),
            "cast the image to float32 with 'image.astype(np.float32)', which rounds its values, and pass depth=None, "
            "and pass method='histogram' to harpy.aggregation.DistributionAggregator, which counts the instances in "
            "batches and takes longer",
        ),
    ],
)
def test_warning_of_auto_for_tiles_over_the_budget(dtype, n_instances, depth, advice):
    for largest_instance_mib in (1024, 1):
        choice = choose_path(
            "auto", np.dtype(dtype), depth, n_instances, UINT32, 1024 * MIB, largest_instance_mib * MIB
        )
        assert not choice.histograms
        reason = choice.info.removeprefix("Statistics from tiles: ").split(". Image ")[0]
        smaller_chunks = ""
        if largest_instance_mib == 1:  # it is the chunks of the mask that make the tile large, not an instance
            smaller_chunks = (
                "rechunk the mask to smaller chunks, which gives smaller tiles, as no instance is too large for the "
                "budget by itself (with a harpy.tb function, pass smaller 'chunks' to it, as it rechunks the labels "
                "to the chunks of the image); or "
            )
        assert choice.warning == (
            "The largest tile needs about 1.00 GiB per channel, more than the budget of 256.00 MiB per task, so the "
            "computation may run out of memory. The histograms, which need no tiles, are not used because "
            f"{reason}. To need less memory, {smaller_chunks}{advice}."
        )


@contextmanager
def _path_logs():
    """The level and the message of what the aggregator logs."""
    records = []
    sink_id = logger.add(
        lambda message: records.append((message.record["level"].name, message.record["message"])),
        filter="harpy.aggregation.distribution",
        level="INFO",
    )
    try:
        yield records
    finally:
        logger.remove(sink_id)


@pytest.mark.parametrize("lazy", [False, True], ids=["eager", "lazy"])
def test_the_path_is_logged(lazy, monkeypatch):
    mask, image = _mask_and_image(np.uint8)
    float64 = image.astype(np.float64)

    def logs_of(aggregator, **kwargs):
        with _path_logs() as records:
            if lazy:
                aggregator.aggregate_stats_lazy("median", **kwargs)
            else:
                aggregator.aggregate_stats("median", **kwargs)
        info = [message for level, message in records if level == "INFO" and message.startswith("Statistics from ")]
        assert len(info) == 1
        return info[0], [message for level, message in records if level == "WARNING"]

    info, warnings = logs_of(_aggregator(mask, image, "auto"))
    assert info.startswith("Statistics from histograms: they are usually faster for images of 8 bits or less")
    assert warnings == []
    info, warnings = logs_of(_aggregator(mask, image, "tiles"))
    assert info.startswith("Statistics from tiles: method='tiles' asks for them. Image uint8, 39 instances,")
    assert warnings == []
    info, warnings = logs_of(_aggregator(mask, float64, "auto"))
    assert info.startswith("Statistics from tiles: the histograms do not support float64")
    assert warnings == []

    # label 100 is spread over the image: its bounding box is over the budget, whatever the chunks
    monkeypatch.setattr(_histogram_plan, "MAX_TASK_BYTES", 25 * 40 * 48)
    info, warnings = logs_of(_aggregator(mask, float64, "auto"), index=[100])
    assert "1 instance, largest tile" in info
    assert len(warnings) == 1
    assert "cast the image to float32" in warnings[0]
    assert "smaller chunks" not in warnings[0]
    # every cell is small, and one chunk owns them all
    cells = np.where(mask < 100, mask, 0)
    aggregator = DistributionAggregator(da.from_array(cells, chunks=-1), da.from_array(float64), method="auto")
    _, warnings = logs_of(aggregator)
    assert len(warnings) == 1
    assert "rechunk the mask to smaller chunks" in warnings[0]


def test_auto_and_the_errors_of_histogram(monkeypatch):
    mask, image = _mask_and_image(np.float32)

    def computed_from(aggregator, index=None):
        _, stats, _ = aggregator.aggregate_stats_lazy("median", index=index)
        kinds = {key_split(key) for key in stats.__dask_graph__()}
        return "histogram" if "count" in kinds else "tiles"

    with np.errstate(invalid="ignore"):
        assert computed_from(_aggregator(mask, image, "auto")) == "tiles"
        assert computed_from(_aggregator(mask, image, "auto", depth=30)) == "tiles"
        assert computed_from(_aggregator(mask, image.astype(np.float16), "auto")) == "tiles"
        assert computed_from(_aggregator(mask, image > 0, "auto")) == "histogram"
        assert computed_from(_aggregator(mask, image > 0, "auto", depth=30)) == "tiles"
        assert computed_from(_aggregator(mask, image.astype(np.float64), "auto")) == "tiles"
        # label 100 is spread over the image, 40 x 50 pixels, and its tile needs more than 23 bytes for each
        monkeypatch.setattr(_histogram_plan, "MAX_TASK_BYTES", 23 * 40 * 48)
        for dtype in (np.float16, np.float32):
            aggregator = _aggregator(mask, image.astype(dtype), "auto")
            assert computed_from(aggregator, index=[100]) == "histogram"
            assert computed_from(aggregator, index=[9]) == "tiles"

    with pytest.raises(ValueError, match=r"does not support the dtype of 'image_dask_array', 'float64'"):
        _aggregator(mask, image.astype(np.float64))
    with pytest.raises(ValueError, match=r"does not support 'depth', which is \(30, 30\)"):
        _aggregator(mask, image, depth=30)
    with pytest.raises(ValueError, match=r"'method' is 'sort'; choose 'auto'"):
        _aggregator(mask, image, "sort")


def test_describe_passes():
    uint32 = np.dtype(np.uint32)
    median, mad = build_stat_spec("median"), build_stat_spec("mad")
    assert describe_passes(20, np.dtype(np.float32), uint32, median) == (
        "Histograms: 20 instances, float32, 2 passes, 65,536 bins × 4 bytes = 5 MiB per channel in the first pass."
    )
    assert "2 passes and 1 to 4 more for the MAD" in describe_passes(20, np.dtype(np.float32), uint32, mad)
    assert "uint8, 1 pass, 256 bins" in describe_passes(20, np.dtype(np.uint8), uint32, mad)


def test_two_histogram_arrays_computed_together_keep_their_own_values():
    mask, image = _mask_and_image(np.float32)
    aggregator = _aggregator(mask, image)
    with np.errstate(invalid="ignore"):
        arrays = [aggregator.aggregate_stats_lazy("median", index=index)[1] for index in ([1, 100], [9, 101])]
        together = dask.compute(*arrays)
        alone = [array.compute() for array in arrays]
    assert not np.array_equal(alone[0], alone[1], equal_nan=True)
    for computed_together, computed_alone in zip(together, alone, strict=True):
        np.testing.assert_array_equal(computed_together, computed_alone)


@pytest.mark.parametrize("method", ["tiles", "histogram"])
@pytest.mark.parametrize("dtype", [np.uint16, np.int16, np.float16, np.uint32, np.float32, np.int64, np.float64])
def test_mask_and_image_in_another_byte_order(dtype, method):
    """numba only takes arrays in the byte order of the machine, so the aggregator converts the mask and the image."""
    if method == "histogram" and np.dtype(dtype).itemsize == 8:
        pytest.skip("the histograms are for images of 32 bits or less")
    mask, image = _mask_and_image(dtype)
    swapped_mask, swapped_image = (array.astype(array.dtype.newbyteorder("S")) for array in (mask, image))
    with np.errstate(invalid="ignore"):
        expected = _aggregator(mask, image, method).aggregate_stats(**ALL_STATS)
        for arrays in ((swapped_mask, image), (mask, swapped_image)):
            _assert_same_frames(_aggregator(*arrays, method).aggregate_stats(**ALL_STATS), expected)


def test_bundle_batches(monkeypatch):
    """A bundle takes the batches in order, as long as their counts and their image chunks fit in a task."""
    ids = np.arange(1, 11)
    spec = build_stat_spec("median")
    row = 65_536 * 4  # the counts of one instance in one channel

    def bundles_of(channel_chunks, image_chunk_bytes, room):
        monkeypatch.setattr(_histogram_plan, "MAX_TASK_BYTES", 3 * room * row)
        batches = [first_pass_batches(ids, n, np.dtype(np.uint16), UINT32, spec) for n in channel_chunks]
        return bundle_batches(batches, image_chunk_bytes)

    # room for two channels of 10 instances: chunks of one channel go together in pairs
    assert bundles_of((1, 1, 1), [0] * 3, room=20) == [[(0, 0), (1, 0)], [(2, 0)]]
    # a chunk of 3 channels takes two batches, the second with room for the channel of the next chunk
    assert bundles_of((3, 1), [0] * 2, room=20) == [[(0, 0)], [(0, 1), (1, 0)]]
    # fewer rows than instances: each batch fills a bundle
    assert bundles_of((1,), [0], room=4) == [
        [(0, 0)],
        [
            (0, 1),
        ],
        [(0, 2)],
    ]
    # the image chunks do not fit together, and one alone may be larger than the limit
    assert bundles_of((1, 1, 1), [40 * row, 40 * row, 90 * row], room=30) == [[(0, 0), (1, 0)], [(2, 0)]]


@pytest.mark.parametrize("channels_per_chunk", [1, 4])
def test_bundles_share_no_reads(channels_per_chunk, monkeypatch):
    """
    With several bundles, no task that reads the mask or the image feeds more than one of them.

    A shared read makes Dask hold the counts of every bundle, or the mask of the whole image, at the same
    time (see `_pass_tasks`). The mask is rechunked to the chunks of the image, so its reads have several steps.
    """
    mask = np.random.default_rng(0).integers(0, 4, size=(24, 24), dtype=np.int32)
    image = da.from_array(
        np.random.default_rng(1).integers(0, 99, (4, 24, 24)).astype(np.uint16), (channels_per_chunk, 8, 8)
    )
    monkeypatch.setattr(_histogram_plan, "MAX_TASK_BYTES", 3 * 3 * 65_536 * 4)  # one channel of the 3 instances
    aggregator = DistributionAggregator(da.from_array(mask, chunks=(10, 12)), image + 1, method="histogram")
    _, stats, _ = aggregator.aggregate_stats_lazy("median")
    graph = dict(stats.__dask_graph__())

    bundles_of_key = defaultdict(set)
    counting = [key for key in graph if key_split(key) == "count"]
    assert {key[1] for key in counting} == {0, 1, 2, 3}
    for count_key in counting:
        to_visit = [count_key]
        while to_visit:
            key = to_visit.pop()
            bundles_of_key[key].add(count_key[1])
            to_visit.extend(graph[key].dependencies)
    shared = [key for key, bundles in bundles_of_key.items() if len(bundles) > 1]
    assert all(isinstance(graph[key], DataNode) for key in shared), shared  # the arrays in memory
    expected = [[np.median(channel[mask == i]) + 1 for channel in image.compute()] for i in (1, 2, 3)]
    np.testing.assert_array_equal(stats.compute()[:, :, 0], expected)

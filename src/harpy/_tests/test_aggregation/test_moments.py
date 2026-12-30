"""
Contract and component tests of `MomentAggregator`.

`test_reference.py` compares the values of its statistics with scipy. The tests here compare the
aggregator with itself, and check its messages, errors and components.
"""

import re
from contextlib import contextmanager

import dask.array as da
import numpy as np
import pandas as pd
import pytest
from loguru import logger
from scipy import ndimage

from harpy.aggregation import MomentAggregator
from harpy.aggregation._partials import _group_labels, _use_lookup_table
from harpy.aggregation.moments._aggregator import (
    _channel_batches,
    _chunk_partial,
    _merge,
    _merge_numba,
    _Partial,
    _Request,
)

STATS = ("sum", "mean", "count", "var", "kurtosis", "skew")
IMAGE_STATS = ("sum", "mean", "var", "skew", "kurtosis", "min", "max")  # the statistics nan_policy applies to
ALL_STATS = (*STATS, "min", "max", "center_of_mass")


def _mask(shape=(1, 120, 150), n_seeds=120, radius=6, seed=0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    seeds = np.zeros(shape, dtype=np.int32)
    seeds[tuple(rng.integers(0, s, n_seeds) for s in shape)] = rng.permutation(np.arange(1, 10 * n_seeds))[:n_seeds]
    distance, indices = ndimage.distance_transform_edt(seeds == 0, return_indices=True)
    mask = seeds[tuple(indices)]
    mask[distance > radius] = 0
    return mask


def _raise(chunk: np.ndarray) -> np.ndarray:
    raise RuntimeError("the image was read")


@contextmanager
def _aggregation_logs():
    records = []
    sink_id = logger.add(
        records.append, format="{message}", filter=lambda record: record["name"].startswith("harpy.aggregation")
    )
    try:
        yield records
    finally:
        logger.remove(sink_id)


def _messages(records) -> list[str]:
    return [record.record["message"] for record in records]


def _nan_image(mask: np.ndarray) -> tuple[np.ndarray, dict[str, int]]:
    """A float32 image of 3 channels with NaN pixels in some labels, for chunks of ``(1, 40, 50)``."""
    image = (np.random.default_rng(11).normal(size=(3, *mask.shape)) + 10).astype(np.float32)
    ids = np.unique(mask)[1:]
    # on both sides of the chunk border y = 40: channel 1 is all NaN in the upper chunk only
    across = next(label for label in ids if (mask[0, :40] == label).any() and (mask[0, 40:] == label).any())
    others = ids[ids != across]
    labels = {
        "across": across,
        "some_nan": others[0],  # channel 0: two NaN pixels
        "all_nan": others[1],  # channel 2: all pixels NaN
        "constant": others[2],  # channel 0: constant, with one NaN pixel
    }
    upper = mask == labels["across"]
    upper[:, 40:] = False
    image[1][upper] = np.nan
    image[0][tuple(np.argwhere(mask == labels["some_nan"])[:2].T)] = np.nan
    image[2][mask == labels["all_nan"]] = np.nan
    image[0][mask == labels["constant"]] = 5.0
    image[0][tuple(np.argwhere(mask == labels["constant"])[0])] = np.nan
    image[1][tuple(np.argwhere(mask == 0)[:5].T)] = np.nan  # background
    return image, labels


# the infinite value must not make NumPy warn; see `_chunk_image_stats` and `_merge`
@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("engine", ["numba", "numpy"])
@pytest.mark.parametrize("nan_policy", ["propagate", "omit"])
def test_nan_report(nan_policy, engine):
    mask = _mask()
    image, labels = _nan_image(mask)
    # an infinite value is not NaN, so its label is not reported; on both sides of the chunk border x = 50,
    # so that the merge meets the infinite mean
    others = np.setdiff1d(np.unique(mask)[1:], list(labels.values()))
    infinite = next(label for label in others if (mask[0, :, :50] == label).any() and (mask[0, :, 50:] == label).any())
    image[2][tuple(np.argwhere(mask == infinite)[0])] = np.inf
    aggregator = MomentAggregator(
        da.from_array(mask, chunks=(1, 40, 50)), da.from_array(image, chunks=(2, 1, 40, 50)), engine=engine
    )
    with _aggregation_logs() as records:
        dfs = aggregator.aggregate_stats(IMAGE_STATS, nan_policy=nan_policy)

    reports = [r.record for r in records if "have NaN pixels" in r.record["message"]]
    assert len(reports) == 1
    assert reports[0]["level"].name == ("WARNING" if nan_policy == "propagate" else "INFO")
    # background is not reported; channel 0: some_nan and constant, 1: across, 2: all_nan
    assert reports[0]["message"].startswith(
        "4 instances have NaN pixels (instances per channel, by position along 'c': 0: 2, 1: 1, 2: 1), "
        f"e.g. ids {sorted(int(label) for label in labels.values())}."
    )
    assert "moment statistics" in reports[0]["message"]
    # the constant channel has a NaN pixel: its variance is 0 only when NaN pixels are left out
    assert any("variance 0" in message for message in _messages(records)) == (nan_policy == "omit")

    if nan_policy == "propagate":  # the default
        for default, propagated, name in zip(aggregator.aggregate_stats(IMAGE_STATS), dfs, IMAGE_STATS, strict=True):
            pd.testing.assert_frame_equal(default, propagated, obj=name)


@pytest.mark.parametrize("engine", ["numba", "numpy"])
def test_nan_policy_raise(engine):
    mask = _mask()
    image, labels = _nan_image(mask)
    mask_da = da.from_array(mask, chunks=(1, 40, 50))
    aggregator = MomentAggregator(mask_da, da.from_array(image, chunks=(2, 1, 40, 50)), engine=engine)
    with pytest.raises(ValueError, match=r"4 instances have NaN pixels .* nan_policy='raise' allows no NaN pixels"):
        aggregator.aggregate_stats(("mean", "count"), nan_policy="raise")
    with pytest.raises(ValueError, match=re.escape(f"e.g. ids {sorted(int(label) for label in labels.values())}.")):
        aggregator.aggregate_stats(("mean", "count"), nan_policy="raise")

    # NaN pixels in the background only: no error and no message; background gets the statistics of "propagate"
    image = np.random.default_rng(12).normal(size=(2, *mask.shape)).astype(np.float32)
    image[1][tuple(np.argwhere(mask == 0)[:5].T)] = np.nan
    aggregator = MomentAggregator(mask_da, da.from_array(image, chunks=(1, 1, 40, 50)), engine=engine)
    index = np.unique(mask)  # 0 included
    with _aggregation_logs() as records:
        raised = aggregator.aggregate_stats(IMAGE_STATS, index=index, nan_policy="raise")
        propagated = aggregator.aggregate_stats(IMAGE_STATS, index=index)
        aggregator.aggregate_stats(IMAGE_STATS, nan_policy="raise")
    assert _messages(records) == []
    for r, p, name in zip(raised, propagated, IMAGE_STATS, strict=True):
        pd.testing.assert_frame_equal(r, p, obj=name)
        assert np.isnan(r.iloc[0, 1]) and not np.isnan(r.drop(index=0).drop(columns="cell_ID").to_numpy()).any()

    # an infinite value is not NaN: no error
    image[0][tuple(np.argwhere(mask == np.unique(mask)[1])[0])] = np.inf
    aggregator = MomentAggregator(mask_da, da.from_array(image, chunks=(1, 1, 40, 50)), engine=engine)
    aggregator.aggregate_stats(("mean",), nan_policy="raise")

    with pytest.raises(ValueError, match="'nan_policy' is 'ignore'; choose 'propagate'"):
        aggregator.aggregate_stats(("mean",), nan_policy="ignore")


@pytest.mark.parametrize("engine", ["numba", "numpy"])
def test_nan_policy_without_nan(engine):
    """Images without NaN, integer or float, give the same statistics under every policy and store no valid counts."""
    mask = _mask()
    rng = np.random.default_rng(13)
    for image in (
        rng.integers(0, 1000, size=(2, *mask.shape)).astype(np.uint16),
        rng.normal(size=(2, *mask.shape)).astype(np.float32),
    ):
        aggregator = MomentAggregator(
            da.from_array(mask, chunks=(1, 40, 50)), da.from_array(image, chunks=(1, 1, 40, 50)), engine=engine
        )
        stats_funcs = (*IMAGE_STATS, "count")
        with _aggregation_logs() as records:
            results = [aggregator.aggregate_stats(stats_funcs, nan_policy=p) for p in ("propagate", "omit", "raise")]
        assert not any("NaN pixels" in message for message in _messages(records))
        for dfs in results[1:]:
            for actual, expected, name in zip(dfs, results[0], stats_funcs, strict=True):
                pd.testing.assert_frame_equal(actual, expected, obj=name)
        partial = _chunk_partial(
            mask[:, :40, :50], None, _Request.from_stats(stats_funcs), engine, image[:, :, :40, :50]
        )
        assert partial.valid is None
    image[1, 0, 0, 0] = np.nan
    partial = _chunk_partial(mask[:, :40, :50], None, _Request.from_stats(stats_funcs), engine, image[:, :, :40, :50])
    np.testing.assert_array_equal(partial.valid[:, 0], partial.counts)
    assert partial.valid[:, 1].sum() == partial.counts.sum() - 1


@pytest.mark.parametrize("stats_funcs", [("mean",), ("sum", "var"), ("skew", "count"), ("max", "center_of_mass")])
def test_subset_of_statistics(stats_funcs):
    """A request for some statistics, which computes fewer moments, gives the values of a request for all of them."""
    mask = _mask()
    image = np.random.default_rng(4).integers(0, 500, size=(2, *mask.shape)).astype(np.uint16)
    aggregator = MomentAggregator(da.from_array(mask, chunks=(1, 40, 50)), da.from_array(image, chunks=(2, 1, 40, 50)))
    everything = dict(zip(ALL_STATS, aggregator.aggregate_stats(ALL_STATS), strict=True))
    for name, df in zip(stats_funcs, aggregator.aggregate_stats(stats_funcs), strict=True):
        pd.testing.assert_frame_equal(df, everything[name], check_exact=False, rtol=1e-6, obj=name)


def test_index_subset_order_and_missing_labels():
    mask = _mask()
    image = np.random.default_rng(3).integers(0, 100, size=(2, *mask.shape)).astype(np.uint16)
    aggregator = MomentAggregator(da.from_array(mask, chunks=(1, 40, 50)), da.from_array(image, chunks=(1, 1, 40, 50)))
    present = np.unique(mask)[1:4]
    missing = mask.max() + 1
    index = np.array([present[2], 0, missing, present[0]])
    everything = aggregator.aggregate_stats(ALL_STATS, index=np.unique(mask))
    subset = aggregator.aggregate_stats(ALL_STATS, index=index)

    found = [0, 1, 3]
    rows = np.searchsorted(everything[0]["cell_ID"].to_numpy(), index[found])
    # a label absent from the mask gets the documented fills
    info = np.iinfo(image.dtype)
    fills = {"sum": 0, "mean": np.nan, "count": 0, "var": np.nan, "kurtosis": 0, "skew": 0}
    fills |= {"min": info.max, "max": info.min, "center_of_mass": np.nan}
    for name, df, df_all in zip(ALL_STATS, subset, everything, strict=True):
        np.testing.assert_array_equal(df["cell_ID"].to_numpy(), index, err_msg=name)
        # the ids keep the dtype of `index`
        values, values_all = df.drop(columns="cell_ID"), df_all.drop(columns="cell_ID")
        pd.testing.assert_frame_equal(
            values.iloc[found].reset_index(drop=True), values_all.iloc[rows].reset_index(drop=True), obj=name
        )
        np.testing.assert_array_equal(values.iloc[2].to_numpy(np.float64), fills[name], name)


@pytest.mark.parametrize("engine", ["numba", "numpy"])
def test_background_only_on_request(engine):
    """Without an index, the result has a row for every label except 0, with the values an index with 0 gives."""
    mask = _mask()
    image = np.random.default_rng(3).integers(0, 100, size=(2, *mask.shape)).astype(np.uint16)
    aggregator = MomentAggregator(
        da.from_array(mask, chunks=(1, 40, 50)), da.from_array(image, chunks=(1, 1, 40, 50)), engine=engine
    )
    labels = np.unique(mask)
    assert labels[0] == 0
    default = aggregator.aggregate_stats(ALL_STATS)
    with_background = aggregator.aggregate_stats(ALL_STATS, index=labels)
    for name, df, df_all in zip(ALL_STATS, default, with_background, strict=True):
        np.testing.assert_array_equal(df["cell_ID"].to_numpy(), labels[1:], err_msg=name)
        np.testing.assert_array_equal(df_all["cell_ID"].to_numpy(), labels, err_msg=name)
        pd.testing.assert_frame_equal(df, df_all.iloc[1:].reset_index(drop=True), obj=name)


@pytest.mark.parametrize("nan_policy", ["propagate", "omit", "raise"])
@pytest.mark.parametrize("engine", ["numba", "numpy"])
def test_mask_without_instances(engine, nan_policy):
    """A mask that holds only background gives frames without rows, with the columns and dtypes of other masks."""
    mask = _mask()
    image = np.random.default_rng(3).normal(size=(2, *mask.shape)).astype(np.float32)
    image[0, 0, 0, 0] = np.nan  # a NaN pixel in the background is not reported
    mask[0, 0, 0] = 0
    image_da = da.from_array(image, chunks=(1, 1, 40, 50))

    def frames(mask: np.ndarray) -> list[pd.DataFrame]:
        aggregator = MomentAggregator(da.from_array(mask, chunks=(1, 40, 50)), image_da, engine=engine)
        return aggregator.aggregate_stats(ALL_STATS, nan_policy=nan_policy)

    with _aggregation_logs() as records:
        empty = frames(np.zeros_like(mask))
    assert _messages(records) == []
    for name, df, other in zip(ALL_STATS, empty, frames(mask), strict=True):
        assert len(df) == 0, name
        pd.testing.assert_frame_equal(df, other.iloc[:0], obj=name)


def test_int64_index_finds_uint64_labels_above_2_53():
    """np.searchsorted compares uint64 with int64 as float64, which cannot tell labels above 2**53 apart."""
    mask = np.zeros((1, 8, 8), dtype=np.uint64)
    mask[0, :2, :2] = 2**60  # values 0, 1, 8, 9
    mask[0, 6:, :2] = 2**60 + 1  # values 48, 49, 56, 57
    mask[0, :2, 6:] = 2**64 - 1  # what -1 becomes in uint64
    image = np.arange(64, dtype=np.float32).reshape(1, 1, 8, 8)
    aggregator = MomentAggregator(da.from_array(mask, chunks=(1, 4, 4)), da.from_array(image, chunks=(1, 1, 4, 4)))
    # 2**60 + 2 is 2**60 in float64, and -1 is no uint64 label
    index = np.array([2**60 + 1, 2**60, 2**60 + 2, -1], dtype=np.int64)
    count, mean = aggregator.aggregate_stats(("count", "mean"), index=index)

    np.testing.assert_array_equal(count[0], [4, 4, 0, 0])
    np.testing.assert_array_equal(mean[0], [52.5, 4.5, np.nan, np.nan])
    # the ids keep the dtype of `index`
    assert mean["cell_ID"].dtype == np.int64
    np.testing.assert_array_equal(mean["cell_ID"], index)


@pytest.mark.parametrize("engine", ["numba", "numpy"])
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.uint32, np.int32, np.int64, np.uint64])
def test_group_labels_matches_unique(dtype, engine):
    chunk = np.random.default_rng(7).choice(np.array([0, 3, 7, 200], dtype=dtype), size=(2, 30, 40))
    labels, counts, instance_index = _group_labels(chunk, engine)
    expected_labels, expected_index, expected_counts = np.unique(chunk, return_inverse=True, return_counts=True)
    assert labels.dtype == chunk.dtype
    np.testing.assert_array_equal(labels, expected_labels)
    np.testing.assert_array_equal(counts, expected_counts)
    np.testing.assert_array_equal(instance_index, expected_index.reshape(-1))


@pytest.mark.parametrize(
    ("dtype", "largest_label"),
    [
        (np.int32, 200),  # lookup table
        (np.int64, 5_000_000),  # pd.factorize: the label range is too large for a chunk this small
        (np.uint64, 2**63 + 5),  # pd.factorize: the mask is uint64
    ],
    ids=["lookup table", "sparse labels", "uint64 above 2**63"],
)
@pytest.mark.parametrize("engine", ["numba", "numpy"])
def test_group_labels_counts_runs_and_a_remainder(dtype, largest_label, engine):
    """Runs of equal labels, as in a mask, over a number of pixels that the four copies of the counts do not divide."""
    rng = np.random.default_rng(7)
    run_labels = rng.choice(np.array([0, 3, 7, largest_label], dtype=dtype), size=100)
    chunk = np.repeat(run_labels, rng.integers(3, 12, size=100))[: 3 * 7 * 11].reshape(3, 7, 11)  # 231 pixels
    labels, counts, instance_index = _group_labels(chunk, engine)
    expected_labels, expected_index, expected_counts = np.unique(chunk, return_inverse=True, return_counts=True)
    np.testing.assert_array_equal(labels, expected_labels)
    np.testing.assert_array_equal(counts, expected_counts)
    np.testing.assert_array_equal(instance_index, expected_index.reshape(-1))


@pytest.mark.parametrize(
    ("dtype", "largest_label"),
    [
        (np.int64, 5_000_000),  # the label range is too large for a lookup table over a chunk this small
        (np.uint64, 2**63 + 5),  # ids of 2**63 and more wrap in the int64 arithmetic of the lookup table
    ],
    ids=["sparse labels", "uint64 above 2**63"],
)
@pytest.mark.parametrize("engine", ["numba", "numpy"])
def test_group_labels_without_lookup_table_matches_unique(dtype, largest_label, engine):
    """Labels a lookup table cannot hold go through pd.factorize, with the same result as np.unique."""
    chunk = np.random.default_rng(7).choice(np.array([0, 3, 7, largest_label], dtype=dtype), size=(2, 30, 40))
    labels, counts, instance_index = _group_labels(chunk, engine)
    expected_labels, expected_index, expected_counts = np.unique(chunk, return_inverse=True, return_counts=True)
    assert labels.dtype == chunk.dtype
    np.testing.assert_array_equal(labels, expected_labels)
    np.testing.assert_array_equal(counts, expected_counts)
    np.testing.assert_array_equal(instance_index, expected_index.reshape(-1))


def test_use_lookup_table_limits():
    """The table of 16 bytes per id may take 8 bytes per pixel or 8 MiB, whichever is larger."""
    dtype = np.dtype(np.int32)
    # a small chunk: the 8 MiB floor decides
    largest = (8 << 20) // 16
    assert _use_lookup_table(largest, 600, dtype)
    assert not _use_lookup_table(largest + 1, 600, dtype)
    # a large chunk, 4 times the pixels of the floor: 8 bytes per pixel decides
    n_pixels = 1 << 22
    largest = 8 * n_pixels // 16
    assert _use_lookup_table(largest, n_pixels, dtype)
    assert not _use_lookup_table(largest + 1, n_pixels, dtype)


def test_use_lookup_table_never_for_uint64():
    """Ids of 2**63 and more wrap in the int64 arithmetic of the table."""
    assert not _use_lookup_table(1, 600, np.dtype(np.uint64))
    assert _use_lookup_table(1, 600, np.dtype(np.int64))


def test_use_lookup_table_never_for_2_31_pixels():
    """The table counts in int32, so a chunk of 2**31 pixels or more goes through pd.factorize."""
    dtype = np.dtype(np.int32)
    assert _use_lookup_table(1, 2**31 - 1, dtype)
    assert not _use_lookup_table(1, 2**31, dtype)


def test_channel_batches():
    assert _channel_batches((1, 1, 1, 1, 1), channel_nbytes=10, budget=25) == [[0, 1], [2, 3], [4]]
    assert _channel_batches((2, 2), channel_nbytes=10, budget=40) == [[0, 1]]
    # a channel chunk above the budget forms a batch on its own
    assert _channel_batches((3, 1, 1), channel_nbytes=10, budget=25) == [[0], [1, 2]]


def test_channel_batches_follow_max_task_bytes(monkeypatch):
    mask = _mask()
    image = np.random.default_rng(9).integers(0, 1000, size=(5, *mask.shape)).astype(np.uint16)
    mask_da = da.from_array(mask, chunks=(1, 40, 50))
    image_da = da.from_array(image, chunks=(1, 1, 40, 50))
    stats = (*STATS, "min", "max", "center_of_mass")
    expected = MomentAggregator(mask_da, image_da).aggregate_stats(stats)

    chunks_per_task = []

    def record(mask_chunk, offset, request, engine, *image_chunks):
        chunks_per_task.append(len(image_chunks))
        return _chunk_partial(mask_chunk, offset, request, engine, *image_chunks)

    monkeypatch.setattr("harpy.aggregation.moments._aggregator._chunk_partial", record)
    # one channel of a spatial chunk is 40 * 50 * 2 bytes, so a task gets at most two channel chunks
    actual = MomentAggregator(mask_da, image_da, max_task_bytes="8000B").aggregate_stats(stats)
    assert sorted(chunks_per_task) == [1] * 9 + [2] * 18  # 9 spatial chunks, channel batches [0, 1], [2, 3], [4]
    for e, a, name in zip(expected, actual, stats, strict=True):
        pd.testing.assert_frame_equal(a, e, check_exact=True, obj=name)


@pytest.mark.parametrize(
    "fields",
    [
        ("mean", "m2", "m3", "m4", "minimum", "maximum", "coordinate_sum"),
        ("mean",),
        ("mean", "m2"),
        ("maximum", "coordinate_sum"),
        (),
    ],
)
@pytest.mark.parametrize("dtype", [np.uint16, np.float32])
def test_merge_engines_agree(fields, dtype):
    rng = np.random.default_rng(10)
    # float partials hold NaN pixels: every other one stores valid counts, as the kernels do
    with_valid = np.issubdtype(dtype, np.floating) and bool(set(fields) - {"coordinate_sum"})
    partials = []
    expected_valid = np.zeros((200, 3), dtype=np.int64)
    for i in range(5):
        # 80 of 200 labels per partial, so most labels occur in several partials
        labels = np.sort(rng.choice(200, 80, replace=False)).astype(np.uint32)
        k = labels.size
        counts = rng.integers(1, 50, k)
        values = {name: rng.normal(size=(k, 3)) for name in ("mean", "m2", "m3", "m4")}
        values["coordinate_sum"] = rng.random((k, 3))
        values["minimum"], values["maximum"] = rng.integers(0, 1000, size=(2, k, 3)).astype(dtype)
        valid = None
        if with_valid and i % 2 == 0:
            valid = rng.integers(0, counts[:, None] + 1, size=(k, 3))
            valid[:2, 0] = 0
            # what the kernels give a label without valid values in a chunk
            for name in ("mean", "m2", "m3", "m4"):
                values[name][valid == 0] = 0.0
            values["minimum"][valid == 0], values["maximum"][valid == 0] = np.inf, -np.inf
        np.add.at(expected_valid, labels, np.broadcast_to(counts[:, None], (k, 3)) if valid is None else valid)
        partials.append(_Partial(labels, counts, valid=valid, **{name: values[name] for name in fields}))
    expected, actual = _merge(*partials), _merge_numba(*partials)
    for name in ("labels", "counts", "valid", "minimum", "maximum"):
        e, a = getattr(expected, name), getattr(actual, name)
        assert (a is None) == (e is None), name
        np.testing.assert_array_equal(a, e, err_msg=name)
    if with_valid:
        np.testing.assert_array_equal(actual.valid, expected_valid[actual.labels])
    for name in ("mean", "m2", "m3", "m4", "coordinate_sum"):
        e, a = getattr(expected, name), getattr(actual, name)
        assert (a is None) == (e is None), name
        if e is not None:
            np.testing.assert_allclose(a, e, rtol=1e-12, atol=1e-12 * np.abs(e).max(), err_msg=name)


def test_mask_statistics_skip_image_and_validation():
    mask = _mask()
    image = da.zeros((1, *mask.shape), dtype=np.uint8, chunks=(1, 1, 40, 50)).map_blocks(_raise, dtype=np.uint8)
    mask_da = da.from_array(mask, chunks=(1, 40, 50))
    actual = MomentAggregator(mask_da, image).aggregate_stats(("count", "center_of_mass"))
    # the same as from a request that reads the image
    ones = da.ones((1, *mask.shape), dtype=np.uint8, chunks=(1, 1, 40, 50))
    expected = MomentAggregator(mask_da, ones).aggregate_stats(("count", "center_of_mass", "mean"))[:2]
    for a, e, name in zip(actual, expected, ("count", "center_of_mass"), strict=True):
        pd.testing.assert_frame_equal(a, e, obj=name)
    with pytest.raises(ValueError, match="Unsupported statistic"):
        MomentAggregator(mask_da, image).aggregate_stats(("median",))
    with pytest.raises(ValueError, match="different spatial chunk sizes"):
        MomentAggregator(mask_da, image.rechunk((1, 1, 30, 50)))
    # same chunk size, other boundaries, as a crop off the chunk grid gives
    with pytest.raises(ValueError, match="different spatial chunk boundaries"):
        MomentAggregator(mask_da, image.rechunk(((1,), (1,), (20, 40, 40, 20), (50, 50, 50))))
    with pytest.raises(ValueError, match="max_task_bytes"):
        MomentAggregator(mask_da, image, max_task_bytes=0)


def test_mask_only():
    mask = _mask(shape=(2, 120, 150))
    mask_da = da.from_array(mask, chunks=(1, 40, 50))
    aggregator = MomentAggregator(mask_da)
    index = np.r_[np.unique(mask)[::2], mask.max() + 1]
    actual = aggregator.aggregate_stats(("center_of_mass", "count"), index=index)
    # the same as with an image, also for a label absent from the mask
    ones = da.ones((1, *mask.shape), dtype=np.uint8, chunks=(1, 1, 40, 50))
    expected = MomentAggregator(mask_da, ones).aggregate_stats(("center_of_mass", "count", "mean"), index=index)[:2]
    for a, e, name in zip(actual, expected, ("center_of_mass", "count"), strict=True):
        pd.testing.assert_frame_equal(a, e, obj=name)

    with pytest.raises(ValueError, match=r"\['mean', 'max'\] in 'stats_funcs' need an image"):
        aggregator.aggregate_stats(("count", "mean", "max"))


@pytest.mark.parametrize("engine", ["numba", "numpy"])
@pytest.mark.parametrize("dtype", [np.uint16, np.int32, np.float16, np.float32, np.float64])
def test_mask_and_image_in_another_byte_order(dtype, engine):
    """numba only takes arrays in the byte order of the machine, so the aggregator converts the mask and the image."""
    mask = _mask()
    image = np.random.default_rng(4).integers(0, 1000, size=(2, *mask.shape)).astype(dtype)
    swapped_mask, swapped_image = (array.astype(array.dtype.newbyteorder("S")) for array in (mask, image))

    def frames(mask: np.ndarray, image: np.ndarray | None, stats_funcs: tuple[str, ...]) -> list[pd.DataFrame]:
        chunks = (1, 40, 50)
        image = None if image is None else da.from_array(image, chunks=(1, *chunks))
        return MomentAggregator(da.from_array(mask, chunks=chunks), image, engine=engine).aggregate_stats(stats_funcs)

    for arrays, native, stats_funcs in (
        ((swapped_mask, image), (mask, image), ALL_STATS),
        ((mask, swapped_image), (mask, image), ALL_STATS),
        ((swapped_mask, None), (mask, None), ("count", "center_of_mass")),
    ):
        for actual, expected in zip(frames(*arrays, stats_funcs), frames(*native, stats_funcs), strict=True):
            pd.testing.assert_frame_equal(actual, expected)

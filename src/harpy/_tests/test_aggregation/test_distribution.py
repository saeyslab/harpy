"""
Contract and component tests of `DistributionAggregator`.

`test_reference.py` compares the values of its statistics with scipy. The tests here compare the
aggregator with itself, and check its messages, errors and components.
"""

import math
import os
import re
import subprocess
import sys
import textwrap
from collections import defaultdict

import dask
import dask.array as da
import numpy as np
import pandas as pd
import pytest
from dask.core import flatten, get_dependencies
from dask.utils import key_split
from loguru import logger
from scipy import ndimage

from harpy.aggregation import DistributionAggregator
from harpy.aggregation.distribution import _aggregator
from harpy.aggregation.distribution._aggregator import _cut, _group_tile
from harpy.aggregation.distribution._layout import (
    ChunkPlan,
    _chunk_instance_boxes,
    assign_owner_chunks,
    compute_instance_boxes,
    plan_cuts,
    plan_tiles,
    tile_pieces,
)
from harpy.aggregation.distribution._order_statistics import (
    build_stat_spec,
    instance_mad,
    instance_quantiles,
)

Q = (0.1, 0.25, 0.9)
STATS = ("median", "quantiles", "iqr", "mad")


def _synthetic_mask(shape=(1, 160, 200), n_seeds=150, radius=7, seed=0) -> np.ndarray:
    """Voronoi-like cells, plus a bar spanning several chunks and a ring whose bounding-box midpoint is outside it."""
    rng = np.random.default_rng(seed)
    seeds = np.zeros(shape, dtype=np.int32)
    idx = tuple(rng.integers(0, s, n_seeds) for s in shape)
    seeds[idx] = np.arange(1, n_seeds + 1, dtype=np.int32)
    distance, indices = ndimage.distance_transform_edt(seeds == 0, return_indices=True)
    mask = seeds[tuple(indices)]
    mask[distance > radius] = 0
    z = slice(None)
    mask[z, 100:103, 5:190] = 1000  # bar crossing many chunks along x
    yy, xx = np.ogrid[: shape[1], : shape[2]]
    ring = (np.hypot(yy - 60, xx - 60) >= 25) & (np.hypot(yy - 60, xx - 60) < 28)
    mask[:, ring] = 2000
    return mask


def _image(mask_shape, n_channels, dtype, seed=1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    info = np.iinfo(dtype)
    shape = (n_channels, *mask_shape)
    return rng.integers(max(info.min, -3000), min(info.max, 3000), size=shape, endpoint=True).astype(dtype)


def _logs():
    records = []
    sink_id = logger.add(records.append, format="{message}", filter="harpy.aggregation._nan_policy")
    return records, sink_id


def _computed(aggregator, lazy, **kwargs) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Instance ids and the statistics per name, sorted by id, from `aggregate_stats` or `aggregate_stats_lazy`."""
    if not lazy:
        dfs = aggregator.aggregate_stats(**kwargs)
        ids = next(iter(dfs.values()))["cell_ID"].to_numpy()
        return ids, {name: df.drop(columns="cell_ID").to_numpy() for name, df in dfs.items()}
    ids, stats, names = aggregator.aggregate_stats_lazy(**kwargs)
    assert stats.shape[-1] == len(names)
    order = np.argsort(ids)
    stats = stats.compute()[order]
    return ids[order], {name: stats[:, :, s] for s, name in enumerate(names)}


@pytest.mark.parametrize("lazy", [False, True])
def test_nan_policy(lazy):
    mask = _synthetic_mask()
    image = np.random.default_rng(2).normal(100, 30, size=(3, *mask.shape)).astype(np.float32)
    ids = np.unique(mask)[1:]
    some, both = ids[0], ids[5]
    for c, instances in ((0, (some, both)), (2, (both, 1000))):  # 1000: the bar across many chunks
        for instance in instances:
            image[c][tuple(np.argwhere(mask == instance)[:3].T)] = np.nan
    image[1][tuple(np.argwhere(mask == 0)[:5].T)] = np.nan  # background is never returned
    aggregator = DistributionAggregator(
        mask_dask_array=da.from_array(mask, chunks=(1, 48, 48)),
        image_dask_array=da.from_array(image, chunks=(2, 1, 48, 48)),
    )

    records, sink_id = _logs()
    try:
        _computed(aggregator, lazy, stats_funcs=STATS, q=Q, nan_policy="omit")
        propagated = _computed(aggregator, lazy, stats_funcs=STATS, q=Q, nan_policy="propagate")
        default = _computed(aggregator, lazy, stats_funcs=STATS, q=Q)
    finally:
        logger.remove(sink_id)
    np.testing.assert_array_equal(default[0], propagated[0])
    for name in propagated[1]:
        np.testing.assert_array_equal(default[1][name], propagated[1][name], err_msg=name)

    if lazy:
        assert records == []  # the lazy graph logs nothing
    else:
        assert [r.record["level"].name for r in records] == ["INFO", "WARNING", "WARNING"]
        assert (
            records[0]
            .record["message"]
            .startswith(
                "3 instances have NaN pixels (instances per channel, by position along 'c': 0: 2, 2: 2), "
                f"e.g. ids {[int(some), int(both), 1000]}."
            )
        )
        assert "distribution statistics" in records[0].record["message"]
        with pytest.raises(ValueError, match=r"3 instances have NaN pixels .* nan_policy='raise' allows no NaN"):
            aggregator.aggregate_stats(stats_funcs=STATS, q=Q, nan_policy="raise")
        return

    # lazy "raise" raises from the task of the tile, naming its instances and their channels along 'c'
    image[0] = np.where(np.isnan(image[0]), 1.0, image[0])
    image[2] = np.where(np.isnan(image[2]) & (mask != 1000), 1.0, image[2])
    aggregator = DistributionAggregator(
        mask_dask_array=da.from_array(mask, chunks=(1, 48, 48)),
        image_dask_array=da.from_array(image, chunks=(2, 1, 48, 48)),
    )
    _, stats, _ = aggregator.aggregate_stats_lazy(stats_funcs=("median",), nan_policy="raise")
    message = "1 instances have NaN pixels (instances per channel, by position along 'c': 2: 1), e.g. ids [1000]."
    with pytest.raises(ValueError, match=re.escape(message)):
        stats.compute()


def test_quantile_names():
    """Names are the shortest decimal that reads back as the quantile, so different quantiles get different names."""
    q = (1e-5, 0.1234561, 0.1234562, -0.0, 1.0, 0.5)
    spec = build_stat_spec(("quantiles",), q)
    assert spec.names == ("q0.00001", "q0.1234561", "q0.1234562", "q0", "q1", "q0.5")
    assert [float(name[1:]) for name in spec.names] == list(q)


def test_depth_cap_truncates_only_large_instances():
    mask = _synthetic_mask()
    image = _image(mask.shape, n_channels=2, dtype=np.uint16)
    mask_da = da.from_array(mask, chunks=(1, 48, 48))
    image_da = da.from_array(image, chunks=(2, 1, 48, 48))
    capped = DistributionAggregator(mask_dask_array=mask_da, image_dask_array=image_da, depth=10)
    table = capped.instance_table
    truncated = set(table.loc[table["truncated"], "cell_ID"])
    assert 1000 in truncated  # the bar spans far more than its owner chunk plus 10 px
    assert truncated <= {1000, 2000}

    # a 0-d array is one depth for every axis, as an int
    zero_d = DistributionAggregator(mask_dask_array=mask_da, image_dask_array=image_da, depth=np.array(10))
    pd.testing.assert_frame_equal(zero_d.instance_table, table)

    exact = DistributionAggregator(mask_dask_array=mask_da, image_dask_array=image_da)
    assert not exact.instance_table["truncated"].any()
    actual = capped.aggregate_stats(stats_funcs=("median",))["median"]
    expected = exact.aggregate_stats(stats_funcs=("median",))["median"]
    complete = ~actual["cell_ID"].isin(truncated)
    pd.testing.assert_frame_equal(actual[complete], expected[complete])


@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize(
    ("shape", "chunks", "depth"),
    [((160, 200), (48, 48), (10, 3)), ((6, 160, 200), (2, 48, 48), (1, 3, 0))],
    ids=["2D", "3D"],
)
def test_depth_limits_the_pixels_of_an_instance(shape, chunks, depth, lazy):
    """Every instance gets the statistics of its pixels in its owner chunk grown by `depth`, against NumPy."""
    mask = _synthetic_mask((1, *shape)[-3:]).reshape(shape)
    # a frame along the border of the mask: its owner chunk, in the middle, holds none of its pixels
    frame = np.ones(shape[-2:], dtype=bool)
    frame[1:-1, 1:-1] = False
    mask[..., frame] = 3000
    image = np.random.default_rng(2).normal(100, 30, size=(2, *shape)).astype(np.float32)
    image[0, ..., 100, 189] = np.nan  # the end of the bar, outside its tile: it changes nothing
    aggregator = DistributionAggregator(
        da.from_array(mask, chunks=chunks), da.from_array(image, chunks=(1, *chunks)), depth=depth
    )
    table = aggregator.instance_table.set_index("cell_ID")

    # the default policy: a NaN pixel inside the tile would make the statistics NaN
    ids, actual = _computed(aggregator, lazy, stats_funcs=STATS, q=Q)

    np.testing.assert_array_equal(ids, table.index)
    truncated = []
    for row, instance in enumerate(ids):
        owner = table.loc[instance, [f"chunk_{axis}" for axis in "zyx"[-len(shape) :]]]
        grown = tuple(
            slice(max(i * size - d, 0), (i + 1) * size + d) for i, size, d in zip(owner, chunks, depth, strict=True)
        )
        values = image[(slice(None), *grown)][:, mask[grown] == instance].astype(np.float64)
        if values.shape[1] < np.count_nonzero(mask == instance):
            truncated.append(instance)
        if values.shape[1] == 0:
            assert instance == 3000
            assert all(np.isnan(actual[name][row]).all() for name in actual)
            continue
        median = np.median(values, axis=1)
        expected = {f"q{q}": np.quantile(values, q, axis=1) for q in Q} | {
            "median": median,
            "iqr": np.quantile(values, 0.75, axis=1) - np.quantile(values, 0.25, axis=1),
            "mad": np.median(np.abs(values - median[:, None]), axis=1),
        }
        assert expected.keys() == actual.keys()
        for name in expected:
            np.testing.assert_allclose(actual[name][row], expected[name], rtol=1e-6, err_msg=f"{name} of {instance}")
    assert {1000, 2000, 3000} <= set(truncated)
    assert len(truncated) < ids.size
    np.testing.assert_array_equal(table.index[table["truncated"]], truncated)


def test_index_subset_and_lazy_output():
    mask = _synthetic_mask()
    image = _image(mask.shape, n_channels=2, dtype=np.uint16)
    aggregator = DistributionAggregator(
        mask_dask_array=da.from_array(mask, chunks=(1, 48, 48)),
        image_dask_array=da.from_array(image, chunks=(1, 1, 48, 48)),
    )
    index = np.array([2000, 3, 1000])
    instance_ids, stats, names = aggregator.aggregate_stats_lazy(stats_funcs=("quantiles",), q=(0.5,), index=index)
    assert names == ("q0.5",)
    assert stats.shape == (3, 2, 1)
    assert sorted(instance_ids.tolist()) == [3, 1000, 2000]
    computed = stats.compute()
    everything = aggregator.aggregate_stats(stats_funcs=("quantiles",), q=(0.5,))["q0.5"].set_index("cell_ID")
    np.testing.assert_array_equal(computed[:, :, 0], everything.loc[instance_ids].to_numpy())


def _three_instances(ids: list[int], dtype) -> DistributionAggregator:
    """Three square instances with `ids` in an 8 × 8 mask of chunks of 4 × 4, and the image 0 to 63."""
    mask = np.zeros((8, 8), dtype=dtype)
    for label, (y, x) in zip(ids, ((0, 0), (6, 0), (4, 4)), strict=True):
        mask[y : y + 2, x : x + 2] = label
    image = np.arange(64, dtype=np.float32).reshape(1, 8, 8)
    return DistributionAggregator(da.from_array(mask, chunks=4), da.from_array(image, chunks=(1, 4, 4)))


def test_uint64_ids_of_2_63_and_more():
    """Ids that do not fit int64 sort by their value, and `index` finds every id."""
    big = 2**63 + 5
    aggregator = _three_instances([5, 7, big], np.uint64)
    assert aggregator.instance_table["cell_ID"].tolist() == [5, 7, big]
    medians = aggregator.aggregate_stats(stats_funcs=("median",))["median"]
    assert medians["cell_ID"].tolist() == [5, 7, big]
    np.testing.assert_array_equal(medians[0], [4.5, 52.5, 40.5])
    for index in ([5], [big], [5, 7, big]):
        subset = aggregator.aggregate_stats(stats_funcs=("median",), index=np.array(index, dtype=np.uint64))
        expected = medians[medians["cell_ID"].isin(index)].reset_index(drop=True)
        pd.testing.assert_frame_equal(subset["median"], expected)


def test_index_of_another_dtype_than_the_ids():
    """int64 values find uint64 ids above 2**53, which float64 cannot tell apart, and -1 is no uint64 id."""
    aggregator = _three_instances([2**60, 2**60 + 1, 2**64 - 1], np.uint64)
    medians = aggregator.aggregate_stats(stats_funcs=("median",), index=np.array([2**60 + 1], dtype=np.int64))
    assert medians["median"]["cell_ID"].tolist() == [2**60 + 1]
    np.testing.assert_array_equal(medians["median"][0], [52.5])
    # cast to uint64, -1 is 2**64 - 1, an id of the mask
    with pytest.raises(ValueError, match=re.escape("not in the mask, e.g. [-1]")):
        aggregator.aggregate_stats(stats_funcs=("median",), index=np.array([-1]))


def test_invalid_arguments():
    mask = da.from_array(_synthetic_mask(), chunks=(1, 48, 48))
    image = da.from_array(_image(mask.shape, n_channels=1, dtype=np.uint8), chunks=(1, 1, 48, 48))
    with pytest.raises(ValueError, match="integer dtype"):
        DistributionAggregator(mask.astype(np.float32), image)
    with pytest.raises(ValueError, match="expected"):
        DistributionAggregator(mask, image[0])
    # boolean indexing with a dask array leaves the chunk sizes along that axis unknown
    with pytest.raises(ValueError, match=r"'mask_dask_array' has unknown chunk sizes.*compute_chunk_sizes\(\)"):
        DistributionAggregator(mask[mask[:, 0, 0] >= 0], image)
    with pytest.raises(ValueError, match=r"'image_dask_array' has unknown chunk sizes.*compute_chunk_sizes\(\)"):
        DistributionAggregator(mask, image[image[:, 0, 0, 0] >= 0])
    with pytest.raises(ValueError, match="no channels"):
        DistributionAggregator(mask, image[:0])
    aggregator = DistributionAggregator(mask, image)
    with pytest.raises(ValueError, match="Unsupported statistic"):
        aggregator.aggregate_stats(stats_funcs=("mean",))
    with pytest.raises(ValueError, match="'q' is None"):
        aggregator.aggregate_stats(stats_funcs=("quantiles",))
    with pytest.raises(ValueError, match="background"):
        aggregator.aggregate_stats(index=np.array([0, 1]))
    with pytest.raises(ValueError, match="not in the mask"):
        aggregator.aggregate_stats(index=np.array([123456]))
    for method in (aggregator.aggregate_stats, aggregator.aggregate_stats_lazy):
        with pytest.raises(ValueError, match="'nan_policy' is 'ignore'; choose 'propagate'"):
            method(nan_policy="ignore")


def test_dask_arrays_as_expressions_raise_a_clear_error():
    # Dask reads 'array.query-planning' once per process, when dask.array is first imported
    code = textwrap.dedent(
        """
        import dask.array as da

        from harpy.aggregation import DistributionAggregator

        assert da.array_expr_enabled(), "DASK_ARRAY__QUERY_PLANNING=True did not turn the setting on"
        mask = da.ones((8, 8), dtype="int32", chunks=4)
        DistributionAggregator(mask, mask[None].astype("float32"))
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "DASK_ARRAY__QUERY_PLANNING": "True"},
        capture_output=True,
        text=True,
    )
    last_line = result.stderr.strip().splitlines()[-1] if result.stderr.strip() else ""
    assert last_line.startswith("NotImplementedError: Dask's setting 'array.query-planning' is on"), result.stderr
    assert "DASK_ARRAY__QUERY_PLANNING=False" in last_line


def test_empty_mask():
    mask = da.zeros((1, 32, 32), dtype=np.int32, chunks=16)
    image = da.ones((2, 1, 32, 32), dtype=np.uint16, chunks=16)
    aggregator = DistributionAggregator(mask, image)
    dfs = aggregator.aggregate_stats(stats_funcs=("median",))
    assert dfs["median"].shape == (0, 3)
    with pytest.raises(ValueError, match=re.escape("not in the mask, e.g. [3]")):
        aggregator.aggregate_stats(index=np.array([3]))


@pytest.mark.parametrize(
    ("shape", "chunks", "dtype"),
    [
        ((11, 13), ((3, 0, 5, 3), (4, 4, 5)), np.int32),
        ((5, 7, 9), ((2, 3), (0, 7), (4, 0, 5)), np.uint16),
        ((8, 8), ((4, 4), (3, 5)), np.uint64),
    ],
    ids=["2D", "3D", "uint64 above 2**63"],
)
def test_compute_instance_boxes_matches_numpy(shape, chunks, dtype):
    """Area and bounding box of every id, sorted by id, on irregular chunks, some of size 0."""
    labels = np.array([0, 3, 5, 2**63 + 5 if dtype is np.uint64 else 7, 9], dtype=dtype)
    mask = np.random.default_rng(0).choice(labels, size=shape)
    boxes = compute_instance_boxes(da.from_array(mask, chunks=chunks))
    expected_ids = np.unique(mask[mask != 0])
    assert boxes.ids.dtype == mask.dtype
    np.testing.assert_array_equal(boxes.ids, expected_ids)
    for k, label in enumerate(expected_ids):
        where = np.argwhere(mask == label)
        assert boxes.area[k] == len(where)
        np.testing.assert_array_equal(boxes.bbox_min[k], where.min(axis=0))
        np.testing.assert_array_equal(boxes.bbox_max[k], where.max(axis=0))


@pytest.mark.parametrize(
    ("mask", "offset"),
    [
        (_synthetic_mask()[0], (30, 7)),
        (_synthetic_mask(shape=(4, 40, 50), n_seeds=30), (2, 30, 7)),
        (np.random.default_rng(0).integers(0, 21, size=(30, 40)), (30, 7)),
        # with a table entry per id, this label range would take 16 GB: these ids are grouped with pd.factorize
        (np.random.default_rng(0).choice([0, 3, 10**9], size=(30, 40)), (30, 7)),
        (np.random.default_rng(0).choice([-4, 0, 6], size=(30, 40)), (30, 7)),
        (np.full((3, 5), 8), (30, 7)),
        # a run at the end of a row and one at the start of the next are two runs, not one
        (np.array([[0, 0, 5], [5, 0, 0]]), (30, 7)),
    ],
    ids=["cells 2D", "cells 3D", "scattered", "wide id range", "negative id", "no background", "run across rows"],
)
def test_chunk_instance_boxes_matches_find_objects(mask, offset):
    """The table of one chunk, in coordinates of the whole mask, against `scipy.ndimage.find_objects`."""
    ids, index = np.unique(mask, return_inverse=True)
    index = index.reshape(mask.shape)
    boxes = ndimage.find_objects(index + 1)  # it takes labels from 1 on
    expected = []
    for position in np.flatnonzero(ids):
        low = [axis.start + start for axis, start in zip(boxes[position], offset, strict=True)]
        high = [axis.stop - 1 + start for axis, start in zip(boxes[position], offset, strict=True)]
        expected.append([ids[position], np.count_nonzero(index == position), *low, *high])
    table = _chunk_instance_boxes(mask, offset)
    assert table.dtype == np.int64
    np.testing.assert_array_equal(table[np.argsort(table[:, 0])], expected)


@pytest.mark.parametrize("shape", [(4, 5), (2, 4, 5), (0, 5)], ids=["2D", "3D", "no pixels"])
def test_chunk_instance_boxes_without_instances(shape):
    table = _chunk_instance_boxes(np.zeros(shape, dtype=np.int32), (0,) * len(shape))
    assert table.shape == (0, 2 + 2 * len(shape))
    assert table.dtype == np.int64


@pytest.mark.parametrize(
    ("dtype", "largest_id"),
    [
        (np.int32, 12),
        (np.int64, 5_000_000),  # owned ids far apart
        (np.uint64, 2**63 + 5),  # an id that does not fit int64
    ],
    ids=["int32", "sparse ids", "uint64 above 2**63"],
)
def test_group_tile_finds_the_owned_pixels(dtype, largest_id):
    """`_group_tile` returns the runs of the owned pixels, by instance, in a tile stitched from two pieces."""
    rng = np.random.default_rng(0)
    mask = rng.choice(np.array([0, 3, 7, 9, largest_id], dtype=dtype), size=(20, 30))
    owned_ids = np.array([3, 9, largest_id], dtype=dtype)  # 0 is background, 7 is owned by another chunk
    rows = slice(0, 20)
    # two chunks of 15 columns: the first whole, the second as the copy of its cut for tile 0
    pieces = [
        ((0, 0), (rows, slice(0, 15)), (rows, slice(0, 15))),
        ((0, 1), (rows, slice(0, 15)), (rows, slice(15, 30))),
    ]
    runs = _group_tile(0, pieces, mask.shape, mask.dtype, owned_ids, mask[:, :15], {0: mask[:, 15:].copy()})
    positions = np.concatenate([np.arange(a, a + n) for a, n in zip(runs.starts, runs.lengths, strict=True)])
    flat = mask.reshape(-1)
    np.testing.assert_array_equal(positions, np.concatenate([np.flatnonzero(flat == label) for label in owned_ids]))
    np.testing.assert_array_equal(runs.counts, [(flat == label).sum() for label in owned_ids])


@pytest.mark.parametrize(
    ("tile_2", "guarded"),
    [((slice(0, 4), slice(7, 12)), False), ((slice(0, 4), slice(6, 12)), True)],
    ids=["cut", "guard"],
)
def test_plan_cuts_row_of_three_chunks(tile_2, guarded):
    """
    A mask of 4 x 12 pixels in chunks of 4 x 4, where tiles 0 and 2 reach into chunk (0, 1) and tile 1 covers it whole.

    Tile 0 needs columns 4:6 of the mask from chunk (0, 1), 8 pixels, and tile 2 columns 7:8, 4 pixels, or 6:8, 8
    pixels. The cut of chunk (0, 1) then holds 12 pixels, fewer than the 16 of the chunk, or 16, as many, and the
    guard gives the chunk whole to every tile.
    """
    chunks = ((4,), (4, 4, 4))
    tiles = [(slice(0, 4), slice(0, 6)), (slice(0, 4), slice(4, 8)), tile_2]
    if guarded:
        chunk_1 = ChunkPlan(whole=(0, 1, 2), cut={})
    else:
        # tile 1 has the largest piece of chunk (0, 1) and receives it whole
        chunk_1 = ChunkPlan(whole=(1,), cut={0: (slice(0, 4), slice(0, 2)), 2: (slice(0, 4), slice(3, 4))})
    # chunks (0, 0) and (0, 2) have one tile each
    assert plan_cuts(tiles, chunks) == {
        (0, 0): ChunkPlan(whole=(0,), cut={}),
        (0, 1): chunk_1,
        (0, 2): ChunkPlan(whole=(2,), cut={}),
    }


def test_plan_cuts_tie_in_a_chunk_without_tile():
    """Chunk (0, 1) owns no instance; tiles 0 and 1 reach 2 columns into it each, and the first receives it whole."""
    chunks = ((4,), (4, 4, 4))
    tiles = [(slice(0, 4), slice(0, 6)), (slice(0, 4), slice(6, 12))]
    assert plan_cuts(tiles, chunks) == {
        (0, 0): ChunkPlan(whole=(0,), cut={}),
        (0, 1): ChunkPlan(whole=(0,), cut={1: (slice(0, 4), slice(2, 4))}),
        (0, 2): ChunkPlan(whole=(1,), cut={}),
    }


@pytest.mark.parametrize(
    ("shape", "chunks"),
    [((160, 200), (40, 50)), ((160, 200), (8, 8)), ((4, 120, 160), (2, 30, 40))],
    ids=["2D", "2D, chunks small for the cells", "3D"],
)
def test_plan_cuts_gives_every_piece_one_source(shape, chunks):
    """
    On a synthetic mask, every tile that needs a chunk receives it whole, or its piece from the cut of the chunk.

    A chunk goes whole to the first tile with its largest piece and is cut for the others, unless one tile needs it,
    or the guard applies: then every tile receives it whole. The tiles of the bar and the ring reach far into the
    chunks around them, and chunks of 8 x 8 pixels are small for every cell, so the guard applies to some chunks in
    each case.
    """
    array = _synthetic_mask((1, *shape))[0] if len(shape) == 2 else _synthetic_mask(shape)
    mask = da.from_array(array, chunks=chunks)
    boxes = compute_instance_boxes(mask)
    plans = plan_tiles(boxes, assign_owner_chunks(boxes, mask.chunks), np.arange(boxes.ids.size), mask.chunks, None)
    chunk_plans = plan_cuts([p.tile for p in plans], mask.chunks)

    users = defaultdict(list)  # chunk -> (tile, slices of its piece within the chunk), in tile order
    for t, plan in enumerate(plans):
        for chunk, in_chunk, _ in tile_pieces(mask.chunks, plan.tile):
            users[chunk].append((t, in_chunk))
    assert chunk_plans.keys() == users.keys()

    guarded = 0
    for chunk, chunk_users in users.items():
        whole, cut = chunk_plans[chunk].whole, chunk_plans[chunk].cut
        tiles = [t for t, _ in chunk_users]
        assert sorted((*whole, *cut)) == tiles  # each tile once: in `whole` or a key of `cut`
        chunk_size = math.prod(axis_chunks[i] for axis_chunks, i in zip(mask.chunks, chunk, strict=True))
        sizes = [math.prod(s.stop - s.start for s in in_chunk) for _, in_chunk in chunk_users]
        if cut:
            assert whole == (tiles[sizes.index(max(sizes))],)
            assert cut == {t: in_chunk for t, in_chunk in chunk_users if t not in whole}
            assert sum(sizes) - max(sizes) < chunk_size
        else:
            # one tile needs the chunk, or the guard applies: every tile receives it whole
            assert whole == tuple(tiles)
            if len(tiles) > 1:
                assert sum(sizes) - max(sizes) >= chunk_size
                guarded += 1
    assert any(chunk_plan.cut for chunk_plan in chunk_plans.values())
    assert guarded > 0


def _pixels_received(chunk_plans, chunks):
    """
    Per chunk, the pixels its tasks receive, before and with the cuts.

    A pair: the pixels if every tile that needs the chunk receives it whole, and the pixels with the cut plan.
    """
    received = {}
    for chunk, chunk_plan in chunk_plans.items():
        chunk_size = math.prod(axis_chunks[i] for axis_chunks, i in zip(chunks, chunk, strict=True))
        cut_size = sum(math.prod(s.stop - s.start for s in slices) for slices in chunk_plan.cut.values())
        n_tiles = len(chunk_plan.whole) + len(chunk_plan.cut)
        # every tile that uses the cut receives all of it, not only its own piece
        with_cuts = len(chunk_plan.whole) * chunk_size + len(chunk_plan.cut) * cut_size
        received[chunk] = (n_tiles * chunk_size, with_cuts)
    return received


@pytest.mark.parametrize(
    ("tile_2", "expected"),
    [((slice(0, 4), slice(7, 12)), (48, 40)), ((slice(0, 4), slice(6, 12)), (48, 48))],
    ids=["cut", "guard"],
)
def test_plan_cuts_pixels_received_in_a_row_of_three_chunks(tile_2, expected):
    """
    The pixels that chunk (0, 1) sends, the middle one of a row of three chunks of 4 x 4 pixels.

    The tiles are those of `test_plan_cuts_row_of_three_chunks`: tile 1 covers chunk (0, 1), 16 pixels, and tiles 0
    and 2 reach into it, tile 0 for 8 pixels and tile 2 for 4, or 8. If every tile that needs the chunk receives it
    whole, as before the cuts, it sends 3 x 16 = 48 pixels. With the cut, tile 1 receives it whole and tiles 0 and 2
    each receive its cut of 8 + 4 = 12 pixels: 16 + 2 x 12 = 40. Under the guard the cut would hold 8 + 8 = 16
    pixels, and every tile receives the chunk whole: 48, as before the cuts. Chunks (0, 0) and (0, 2) have one tile
    each and send as many pixels either way.
    """
    chunks = ((4,), (4, 4, 4))
    tiles = [(slice(0, 4), slice(0, 6)), (slice(0, 4), slice(4, 8)), tile_2]
    received = _pixels_received(plan_cuts(tiles, chunks), chunks)
    assert received == {(0, 0): (16, 16), (0, 1): expected, (0, 2): (16, 16)}


@pytest.mark.parametrize(
    ("shape", "chunks"),
    [((160, 200), (40, 50)), ((160, 200), (8, 8)), ((4, 120, 160), (2, 30, 40))],
    ids=["2D", "2D, chunks small for the cells", "3D"],
)
def test_plan_cuts_never_sends_more_than_whole_chunks(shape, chunks):
    """
    With the cut plan, the tasks receive no more pixels of a chunk than when every tile that needs it receives it whole.

    `_pixels_received` gives two numbers per chunk. The first is what the tiles received before the cuts, when every
    tile that needs a chunk received it whole, as "The problem" in the module docstring of `_layout.py` describes.
    The second is what they receive with the cut plan: fewer pixels for a chunk with a cut, as the guard keeps its cut
    smaller than the chunk, and as many for a chunk without one. Over the whole mask, fewer.
    """
    array = _synthetic_mask((1, *shape))[0] if len(shape) == 2 else _synthetic_mask(shape)
    mask = da.from_array(array, chunks=chunks)
    boxes = compute_instance_boxes(mask)
    plans = plan_tiles(boxes, assign_owner_chunks(boxes, mask.chunks), np.arange(boxes.ids.size), mask.chunks, None)
    chunk_plans = plan_cuts([p.tile for p in plans], mask.chunks)

    received = _pixels_received(chunk_plans, mask.chunks)
    for chunk, (before_cuts, with_cuts) in received.items():
        if chunk_plans[chunk].cut:
            assert with_cuts < before_cuts
        else:
            assert with_cuts == before_cuts
    total_with_cuts = sum(with_cuts for _, with_cuts in received.values())
    assert total_with_cuts < sum(before_cuts for before_cuts, _ in received.values())


def _assert_dependents_follow_the_plans(graph, dependents, chunk_plans, read_prefix, cut_prefix, tile_keys):
    """
    Per chunk, the tasks that depend on its read task, and on its cut task, are those its `ChunkPlan` gives.

    `read_prefix` and `cut_prefix` are the keys of the read and the cut tasks without the chunk index, and
    `tile_keys[t]` the key of the task of tile t that receives the chunk or its cut.
    """
    for chunk, chunk_plan in chunk_plans.items():
        read_key, cut_key = (*read_prefix, *chunk), (*cut_prefix, *chunk)
        whole = {tile_keys[t] for t in chunk_plan.whole}
        if chunk_plan.cut:
            assert dependents[read_key] == whole | {cut_key}, chunk
            assert dependents[cut_key] == {tile_keys[t] for t in chunk_plan.cut}, chunk
        else:
            assert dependents[read_key] == whole, chunk
            assert cut_key not in graph, chunk


def test_cuts_in_the_graph_of_aggregate_stats_lazy():
    """
    What the cuts solve, in the graph: a chunk goes to its cut and to the tiles in `whole`, and nowhere else.

    The only tasks that depend on the read task of a chunk are its cut task and the tiles in `whole`, and every other
    tile that needs the chunk depends on the cut. As Dask releases a result once all its dependents have run, a chunk
    is held only until its cut and the tiles in `whole` have run, as "What it solves" in the module docstring of
    `_layout.py` says. The cut returns, per tile, a copy of its piece that shares no memory with the chunk, so a copy
    does not keep the chunk in memory. For the mask, whose chunks go to the tasks that group the tiles, and for the
    image in each channel chunk, whose chunks go to the statistics tasks. The image is chunked differently from the
    mask, so that its cuts follow plans of their own: with the same chunks, the test would also pass for a graph that
    cut the image by the plans of the mask.
    """
    mask = da.from_array(_synthetic_mask(), chunks=(1, 40, 50))
    image = da.from_array(_image(mask.shape, n_channels=2, dtype=np.uint16), chunks=(1, 1, 32, 64))
    _, stats, _ = DistributionAggregator(mask, image, method="tiles").aggregate_stats_lazy(stats_funcs=("median",))
    graph = dict(stats.__dask_graph__())
    dependents = defaultdict(set)
    for key in graph:
        for dependency in get_dependencies(graph, key):  # also for the chunks of `da.from_array`, stored as arrays
            dependents[dependency].add(key)

    boxes = compute_instance_boxes(mask)
    plans = plan_tiles(boxes, assign_owner_chunks(boxes, mask.chunks), np.arange(boxes.ids.size), mask.chunks, None)
    tiles = [plan.tile for plan in plans]
    mask_plans, image_plans = plan_cuts(tiles, mask.chunks), plan_cuts(tiles, image.chunks[1:])
    assert any(chunk_plan.cut for chunk_plan in mask_plans.values())
    assert any(chunk_plan.cut for chunk_plan in image_plans.values())

    token = stats.name.removeprefix("stats-")
    group_keys = [(f"group-{token}", t) for t in range(len(tiles))]
    _assert_dependents_follow_the_plans(graph, dependents, mask_plans, (mask.name,), (f"cut-mask-{token}",), group_keys)
    for c in range(image.numblocks[0]):
        stats_keys = [(stats.name, t, c, 0) for t in range(len(tiles))]
        _assert_dependents_follow_the_plans(
            graph, dependents, image_plans, (image.name, c), (f"cut-image-{token}", c), stats_keys
        )

    for array, chunk_plans, channel in ((mask, mask_plans, ()), (image, image_plans, (0,))):
        for chunk, chunk_plan in chunk_plans.items():
            if not chunk_plan.cut:
                continue
            chunk_array = array.blocks[(*channel, *chunk)].compute()
            copies = _cut(chunk_array, chunk_plan.cut)
            assert copies.keys() == chunk_plan.cut.keys()
            for t, in_chunk in chunk_plan.cut.items():
                np.testing.assert_array_equal(copies[t], chunk_array[(Ellipsis, *in_chunk)])
                assert not np.shares_memory(copies[t], chunk_array)


@pytest.mark.parametrize("stitch_bytes", [1, 3 * 24 * 20 * 2, 2**20])
def test_channels_of_tile_stitches_a_few_channels_at_a_time(monkeypatch, stitch_bytes):
    """One, three or all of 7 channels at a time give every channel, from one piece and from two."""
    monkeypatch.setattr(_aggregator, "_STITCH_BYTES", stitch_bytes)
    image = _image((24, 20), n_channels=7, dtype=np.uint16)
    rows, columns = slice(0, 24), slice(0, 20)
    one = [((0, 0), (rows, columns), (rows, columns))], [image]
    top, bottom = (slice(0, 10), columns), (slice(0, 14), columns)
    two = [((0, 0), top, top), ((1, 0), bottom, (slice(10, 24), columns))], [image[:, :10], image[:, 10:]]
    for pieces, arrays in (one, two):
        channels = list(_aggregator._channels_of_tile((24, 20), 7, image.dtype, pieces, arrays))
        np.testing.assert_array_equal(channels, image.reshape(7, -1))


def test_aggregate_stats_lazy_adds_one_graph_layer():
    """The graph of `aggregate_stats_lazy` has one layer besides those of the mask and the image, not one per tile."""
    mask = da.from_array(_synthetic_mask(), chunks=(1, 48, 48))
    image = da.from_array(_image(mask.shape, n_channels=2, dtype=np.uint16), chunks=(1, 1, 48, 48))
    _, stats, _ = DistributionAggregator(mask, image, method="tiles").aggregate_stats_lazy(stats_funcs=("median",))
    assert stats.numblocks[0] > 1  # several tiles
    new_layers = stats.dask.layers.keys() - mask.dask.layers.keys() - image.dask.layers.keys()
    assert new_layers == {stats.name}


@pytest.mark.parametrize("differ_in", ["nan_policy", "index"])
def test_two_arrays_computed_together_keep_their_own_values(differ_in):
    """
    Two arrays of `aggregate_stats_lazy`, computed in one `dask.compute`, each give the values they give alone.

    The tasks of each call are named with a uuid4 of their own. Names derived from the mask, the image and the number
    of tiles alone would be equal for two arrays of the same mask and image with as many tiles, and one array would
    get the values of the other, without an error. Here the arrays differ in `nan_policy`, or in two `index` subsets
    with one instance per owner chunk, so with as many tiles.
    """
    mask_array = _synthetic_mask()
    image_array = np.random.default_rng(2).normal(100, 30, size=(2, *mask_array.shape)).astype(np.float32)
    ids = np.unique(mask_array)[1:]
    for instance in ids[:5]:
        image_array[0][tuple(np.argwhere(mask_array == instance)[:2].T)] = np.nan
    aggregator = DistributionAggregator(
        mask_dask_array=da.from_array(mask_array, chunks=(1, 48, 48)),
        image_dask_array=da.from_array(image_array, chunks=(1, 1, 48, 48)),
    )
    if differ_in == "nan_policy":
        kwargs = [{"nan_policy": "propagate"}, {"nan_policy": "omit"}]
    else:
        owned = aggregator.instance_table.groupby(["chunk_z", "chunk_y", "chunk_x"])["cell_ID"].agg(list)
        owned = owned[owned.map(len) >= 2]  # chunks that own two instances or more
        kwargs = [{"index": np.array([o[0] for o in owned])}, {"index": np.array([o[1] for o in owned])}]
    arrays = [aggregator.aggregate_stats_lazy(stats_funcs=("median", "mad"), **kw)[1] for kw in kwargs]
    assert arrays[0].chunks == arrays[1].chunks

    together = dask.compute(*arrays)
    alone = [array.compute() for array in arrays]
    assert not np.array_equal(alone[0], alone[1], equal_nan=True)
    for computed_together, computed_alone in zip(together, alone, strict=True):
        np.testing.assert_array_equal(computed_together, computed_alone)


def test_aggregate_stats_without_final_task():
    """
    `aggregate_stats` runs the statistics tasks with their chunks as the outputs, and no task over all of them.

    A scheduler that records each call shows the call in which the statistics tasks run, those with dependencies: it
    asks for every chunk of the array, and no task of its graph depends on all of them. With `stats.compute()`, one
    task gathers every chunk into one array, and Dask orders the graph around it, which held more memory (see the
    comment in `aggregate_stats`). This fails if the code goes back to `stats.compute()`, or if a Dask release adds
    such a task to `persist`.
    """
    mask = da.from_array(_synthetic_mask(), chunks=(1, 48, 48))
    image = da.from_array(_image(mask.shape, n_channels=2, dtype=np.uint16), chunks=(1, 1, 48, 48))
    calls = []

    def recording_get(dsk, keys, **kwargs):
        """Record the graph and the requested keys of each call, then run it synchronously."""
        graph = dict(dsk.__dask_graph__()) if hasattr(dsk, "__dask_graph__") else dict(dsk)
        calls.append((graph, set(flatten(keys)) if isinstance(keys, list) else {keys}))
        return dask.get(dsk, keys, **kwargs)

    with dask.config.set(scheduler=recording_get):
        DistributionAggregator(mask, image, method="tiles").aggregate_stats(stats_funcs=("median",))

    def statistics_tasks(graph):
        return {key for key in graph if key_split(key) == "stats" and get_dependencies(graph, key)}

    runs = [(graph, keys) for graph, keys in calls if statistics_tasks(graph)]
    assert len(runs) == 1
    graph, keys = runs[0]
    chunk_keys = statistics_tasks(graph)
    assert len(chunk_keys) > 2  # several tiles, two channel chunks
    assert chunk_keys <= keys
    assert not [key for key in graph if chunk_keys <= get_dependencies(graph, key)]


@pytest.mark.parametrize("dtype", [np.uint16, np.int16, np.float32, np.float64])
def test_one_quantile_equals_that_of_a_request_for_more(dtype):
    """A request for one quantile selects its two values; one for more statistics sorts all. Also with NaN pixels."""
    mask = _synthetic_mask()
    image = _image(mask.shape, n_channels=2, dtype=np.int16).astype(dtype)
    if np.issubdtype(dtype, np.floating):
        image[0].reshape(-1)[::7] = np.nan
    aggregator = DistributionAggregator(
        da.from_array(mask, chunks=(1, 48, 48)), da.from_array(image, chunks=(2, 1, 48, 48)), method="tiles"
    )
    q = (0.0, 0.1, 0.5, 1.0)
    everything = aggregator.aggregate_stats(("median", "quantiles", "mad"), q=q, nan_policy="omit")
    alone = aggregator.aggregate_stats("median", nan_policy="omit")
    pd.testing.assert_frame_equal(alone["median"], everything["median"], check_exact=True)
    for value in q:
        name = f"q{value:g}"
        alone = aggregator.aggregate_stats("quantiles", q=value, nan_policy="omit")
        pd.testing.assert_frame_equal(alone[name], everything[name], check_exact=True)
    # two statistics from one quantile
    both = aggregator.aggregate_stats(("median", "quantiles"), q=0.5, nan_policy="omit")
    for name in ("median", "q0.5"):
        pd.testing.assert_frame_equal(both[name], everything["median"], check_exact=True)


@pytest.mark.parametrize("stats_funcs", ["median", STATS], ids=["selection", "sort"])
def test_longdouble_image(stats_funcs):
    """An image of more than 64 bits, which the kernels do not take, gives the statistics of its float64 values."""
    mask = _synthetic_mask()
    image = np.random.default_rng(0).normal(size=(1, *mask.shape))
    frames = [
        DistributionAggregator(
            da.from_array(mask, chunks=(1, 48, 48)), da.from_array(image.astype(dtype), chunks=(1, 1, 48, 48))
        ).aggregate_stats(stats_funcs, q=Q if stats_funcs == STATS else None)
        for dtype in (np.longdouble, np.float64)
    ]
    for name, frame in frames[0].items():
        pd.testing.assert_frame_equal(frame, frames[1][name], check_exact=True)


# the infinite values must not make NumPy warn; see `_lerp`
@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_quantiles_of_infinite_values_follow_numpy():
    """
    Quantiles at or next to an infinite value equal those of `np.quantile`, NaN included, without its warning.

    NumPy's interpolation gives NaN there, where the quantile is infinite: ``q0`` and ``q0.1`` of the
    first instance, ``q0.9`` and ``q1`` of the last. scipy gives the infinite values, except for ``q1``,
    so `test_reference.py` compares the instance with infinite values with NumPy too.
    """
    instances = ([-np.inf, 1.0, 8.0, 9.0], [0.0, 1.0, 8.0, 9.0], [0.0, 1.0, 8.0, np.inf])
    q = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)
    sorted_values = np.concatenate(instances)
    sizes = np.array([len(instance) for instance in instances])
    actual = instance_quantiles(sorted_values, np.r_[0, np.cumsum(sizes)[:-1]], sizes, q)
    with np.errstate(invalid="ignore"):  # np.quantile warns for inf - inf
        expected = np.array([np.quantile(instance, q) for instance in instances])
    np.testing.assert_array_equal(actual, expected)
    assert np.isnan(actual[[0, 0, 2, 2], [0, 1, 5, 6]]).all()


# the infinite values must not make NumPy warn; see `_lerp`
@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_mad_of_infinite_values_follows_numpy():
    """
    The MAD of instances with infinite values is the median of their deviations as `np.quantile` reads it.

    `instance_mad` walks the deviations from the median without sorting them; the infinite ones are
    at the ends of the walk. The MAD is finite while the middle rank stays clear of them (instances 1
    to 3, the third with a NaN pixel left out), NaN when it reaches one (instances 4 and 5), and NaN
    when the median itself is NaN (instance 6).
    """
    inf, nan = np.inf, np.nan
    instances = (
        [0.0, 1.0, 8.0, 9.0],
        [-inf, 1.0, 8.0, 9.0],
        [0.0, 1.0, 2.0, 3.0, 100.0, inf],
        [0.0, 1.0, 8.0, inf, nan],
        [-inf, 0.0, 1.0, 2.0, inf],
        [-inf, -inf, 0.0, 1.0, 2.0, 3.0, inf, inf],
        [1.0, 2.0, inf],
    )
    sorted_values = np.concatenate(instances)  # each instance is sorted, NaN last
    counts = np.array([len(instance) for instance in instances])
    n_valid = np.array([np.count_nonzero(~np.isnan(instance)) for instance in instances])
    offsets = np.r_[0, np.cumsum(counts)[:-1]]
    median = instance_quantiles(sorted_values, offsets, n_valid, [0.5])[:, 0]
    actual = instance_mad(sorted_values, offsets, n_valid, median)
    expected = []
    with np.errstate(invalid="ignore"):  # np.quantile warns for inf - inf
        for instance in instances:
            valid = np.asarray(instance)[~np.isnan(instance)]
            expected.append(np.quantile(np.abs(valid - np.quantile(valid, 0.5)), 0.5))
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(actual[:4], [4.0, 4.0, 2.0, 4.0])
    assert np.isnan(actual[4:]).all()

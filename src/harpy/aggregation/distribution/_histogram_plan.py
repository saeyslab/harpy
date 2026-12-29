"""
When `DistributionAggregator` uses the histograms of `_histogram.py`, and how a pass is split into batches.

A pass counts the pixels of every requested instance in every channel. Its rows, the histograms it fills,
are split into batches, so that no task holds more than `MAX_TASK_BYTES` of counts. A batch stays within
one chunk of channels, so that a task receives one chunk of the image::

    first pass       one row per instance and channel. A batch takes every instance and as many channels
                     as fit, or, when one channel of all instances does not fit, one channel and as many
                     instances as fit.
    later passes     one row per instance, channel and prefix that is still searched. A batch takes as
                     many rows as fit.

Per batch, one task per spatial chunk counts (`count`), a tree of tasks merges the counts of two tasks at
a time, and one task reads the merged counts (`read`). `DistributionAggregator` writes these tasks; this
module holds what they compute and what they need, without Dask.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from harpy.aggregation.distribution._histogram import (
    _DIGIT_BINS,
    PIXELS_CHANGED,
    Histograms,
    RankSearch,
    count_chunk,
    count_search,
    histogram_stats,
    n_bins,
    next_search,
    start_quantile_search,
)
from harpy.aggregation.distribution._order_statistics import StatSpec

Method = Literal["auto", "tiles", "histogram"]
METHODS = ("auto", "tiles", "histogram")

MAX_TASK_BYTES = 256 << 20  # 256 MiB of counts per task, or of a tile before the histograms replace it
_COPIES_PER_MERGE = 3  # a merge task holds two partial results and their sum
_TILE_BYTES_PER_PIXEL = 25  # 21 of the task that groups the mask, 4 of the stitched image
_TILE_BYTES_PER_OWNED_PIXEL = 30  # the most the statistics task needs

Group = tuple[NDArray, NDArray[np.intp], NDArray[np.intp]]  # what `_group_labels` returns


def has_histograms(dtype: np.dtype) -> bool:
    """Whether the histograms support images of `dtype`: bool, and integers and floats of 32 bits or less."""
    return dtype.kind in "buif" and dtype.itemsize <= 4


def count_dtype(largest_area: int) -> np.dtype:
    """The dtype of the counts, which must hold the pixels of the largest instance: uint32, or uint64 from 2**32 on."""
    return np.dtype(np.uint32) if largest_area < 2**32 else np.dtype(np.uint64)


def rows_that_fit(bins: int, dtype: np.dtype) -> int:
    """The rows of `bins` counts of `dtype` in a batch, at least one, so that a merge stays within `MAX_TASK_BYTES`."""
    return max(1, MAX_TASK_BYTES // (_COPIES_PER_MERGE * bins * dtype.itemsize))


def tile_task_bytes(tile_pixels: int, owned_pixels: int) -> int:
    """
    An estimate of what the tasks of a tile need for one channel, of an image of 32 bits.

    It leaves out the chunks a task receives. The histograms receive the chunks as well, so counting them
    would choose by the size of the chunks, not of the tile.
    """
    return _TILE_BYTES_PER_PIXEL * tile_pixels + _TILE_BYTES_PER_OWNED_PIXEL * owned_pixels


def use_histograms(
    method: Method,
    dtype: np.dtype,
    depth: tuple[int, ...] | None,
    n_instances: int,
    counts: np.dtype,
    largest_tile_bytes: int,
) -> bool:
    """
    Whether to compute the statistics from histograms rather than from tiles.

    Under ``"auto"``, the histograms need an image they support, no `depth`, and a first pass whose
    instances fit in one batch per channel. Then images of 16 bits or less use them, as they read the image
    once, like the tiles; 32-bit images, which they read two to six times, only when `largest_tile_bytes`,
    the largest `tile_task_bytes`, is more than a task may hold.
    """
    if method != "auto":
        return method == "histogram"
    if depth is not None or not has_histograms(dtype) or n_instances > rows_that_fit(n_bins(dtype), counts):
        return False
    return dtype.itemsize <= 2 or largest_tile_bytes > MAX_TASK_BYTES


def chunks_of_boxes(
    chunks: tuple[tuple[int, ...], ...], bbox_min: NDArray[np.int64], bbox_max: NDArray[np.int64]
) -> list[tuple[int, ...]]:
    """
    The indices of the chunks that at least one bounding box overlaps, in C order; `bbox_max` is inclusive.

    The other chunks hold no pixel of the instances, so a pass does not read them. Each box adds 1 to the
    chunks it overlaps, through the corners of its range of chunks: with one axis, +1 at its first chunk
    and -1 after its last, whose cumulative sum is 1 in between.
    """
    ends = [np.cumsum(axis_chunks) for axis_chunks in chunks]
    first = [np.searchsorted(e, bbox_min[:, a], side="right") for a, e in enumerate(ends)]
    after_last = [np.searchsorted(e, bbox_max[:, a], side="right") + 1 for a, e in enumerate(ends)]
    boxes_per_chunk = np.zeros([len(axis_chunks) + 1 for axis_chunks in chunks], dtype=np.int64)
    for corner in itertools.product((False, True), repeat=len(chunks)):
        index = tuple(after_last[a] if is_end else first[a] for a, is_end in enumerate(corner))
        np.add.at(boxes_per_chunk, index, (-1) ** sum(corner))
    for a in range(len(chunks)):
        np.cumsum(boxes_per_chunk, axis=a, out=boxes_per_chunk)
    return [tuple(chunk) for chunk in np.argwhere(boxes_per_chunk > 0).tolist()]


@dataclass(frozen=True)
class FirstPassBatch:
    """A batch of the first pass: the histograms of some instances in some channels of a chunk of channels."""

    ids: NDArray  # the instances of the batch, sorted
    instances: slice  # their positions among the requested instances
    channels: slice  # within the chunk of channels
    dtype: np.dtype  # of the image
    count_dtype: np.dtype
    spec: StatSpec

    def count(self, group: Group, image_chunk: NDArray) -> Histograms:
        """The counts of the batch in one spatial chunk, of which `image_chunk` holds one chunk of channels."""
        return count_chunk(group, image_chunk[self.channels], self.ids, self.count_dtype)

    def read(self, merged: Histograms) -> tuple:
        """The result of `histogram_stats`, or for a 32-bit image of `start_quantile_search`."""
        if merged.ids.size != self.ids.size:  # the bounding boxes, from an earlier read of the mask, had them all
            raise RuntimeError(PIXELS_CHANGED)
        if self.dtype.itemsize <= 2:
            return histogram_stats(merged.counts, self.dtype, self.spec)
        return start_quantile_search(merged.counts, self.dtype, self.spec)


def first_pass_batches(
    ids: NDArray,
    n_channels: int,
    dtype: np.dtype,
    counts: np.dtype,
    spec: StatSpec,
) -> list[FirstPassBatch]:
    """The batches of the first pass for the instances `ids`, in one chunk of `n_channels` channels."""
    n_rows = rows_that_fit(n_bins(dtype), counts)
    n_instances = min(ids.size, n_rows)
    n_batch_channels = max(1, n_rows // ids.size)
    return [
        FirstPassBatch(
            ids[i : i + n_instances], slice(i, i + n_instances), slice(c, c + n_batch_channels), dtype, counts, spec
        )
        for c in range(0, n_channels, n_batch_channels)
        for i in range(0, ids.size, n_instances)
    ]


@dataclass(frozen=True)
class SearchBatch:
    """A batch of a later pass: some rows of a `RankSearch` over the channels of one chunk of channels."""

    ids: NDArray  # every requested instance, sorted
    ranks: NDArray[np.intp]  # the positions, in the whole search, of the ranks of the batch
    search: RankSearch  # for those ranks alone
    count_dtype: np.dtype

    @property
    def instances(self) -> NDArray[np.intp]:
        """The positions among the requested instances of those the batch searches."""
        return np.unique(self.search.group % self.search.n_instances)

    def count(self, group: Group, image_chunk: NDArray) -> Histograms:
        """The counts of the batch in one spatial chunk, of which `image_chunk` holds one chunk of channels."""
        return count_search(group, image_chunk, 0, self.ids, self.search, self.count_dtype)

    def read(self, merged: Histograms) -> tuple[NDArray[np.intp], RankSearch]:
        """The positions of the ranks of the batch, and their search after the pass."""
        return self.ranks, next_search(self.search, merged)


def search_batches(ids: NDArray, search: RankSearch, counts: np.dtype) -> list[SearchBatch]:
    """The batches of the next pass of `search`; none when it is done."""
    searched = np.flatnonzero(~search.found)
    _, _, row = search.rows()
    batch_of_rank = row // rows_that_fit(_DIGIT_BINS, counts)
    batches = []
    for b in range(int(batch_of_rank.max()) + 1 if batch_of_rank.size else 0):
        ranks = searched[batch_of_rank == b]
        part = replace(
            search,
            group=search.group[ranks],
            rank=search.rank[ranks],
            prefix=search.prefix[ranks],
            found=search.found[ranks],
        )
        batches.append(SearchBatch(ids, ranks, part, counts))
    return batches


def join_stats(
    n_channels: int,
    batches: Sequence[FirstPassBatch],
    results: Sequence[tuple[NDArray[np.float64], NDArray[np.int64]]],
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """The statistics and NaN counts of a chunk of channels, from those `histogram_stats` gives per batch."""
    n_instances = batches[-1].instances.start + batches[-1].ids.size  # the last batch ends with the last instance
    stats = np.empty((n_instances, n_channels, results[0][0].shape[2]), dtype=np.float64)
    n_nan = np.empty((n_instances, n_channels), dtype=np.int64)
    for batch, (batch_stats, batch_n_nan) in zip(batches, results, strict=True):
        stats[batch.instances, batch.channels] = batch_stats
        n_nan[batch.instances, batch.channels] = batch_n_nan
    return stats, n_nan


def join_started_searches(
    n_instances: int,
    n_channels: int,
    batches: Sequence[FirstPassBatch],
    results: Sequence[tuple[RankSearch, NDArray[np.int64], NDArray[np.int64]]],
) -> tuple[RankSearch, NDArray[np.int64], NDArray[np.int64]]:
    """
    The search of a chunk of channels, from those `start_quantile_search` gives per batch.

    Returns it with the numbers of valid and of NaN pixels, as `start_quantile_search` does.
    """
    n_valid = np.empty((n_instances, n_channels), dtype=np.int64)
    n_nan = np.empty((n_instances, n_channels), dtype=np.int64)
    groups = []
    for batch, (search, batch_n_valid, batch_n_nan) in zip(batches, results, strict=True):
        n_valid[batch.instances, batch.channels] = batch_n_valid
        n_nan[batch.instances, batch.channels] = batch_n_nan
        # the groups are numbered within the batch: channel * its instances + instance
        channel, instance = np.divmod(search.group, search.n_instances)
        groups.append((channel + batch.channels.start) * n_instances + instance + batch.instances.start)
    group = np.concatenate(groups)
    order = np.argsort(group, kind="stable")  # stable: the ranks of a group stay in order

    def joined(field: str) -> NDArray:
        return np.concatenate([getattr(search, field) for search, _, _ in results])[order]

    search = RankSearch(
        n_instances=n_instances,
        n_channels=n_channels,
        group=group[order],
        rank=joined("rank"),
        prefix=joined("prefix"),
        found=joined("found"),
        shift=0,
    )
    return search, n_valid, n_nan


def join_searches(search: RankSearch, results: Sequence[tuple[NDArray[np.intp], RankSearch]]) -> RankSearch:
    """`search` after a pass, from what the batches of `search_batches` read; `search` itself without batches."""
    if not results:
        return search
    rank, prefix, found = search.rank.copy(), search.prefix.copy(), search.found.copy()
    for ranks, part in results:
        rank[ranks], prefix[ranks], found[ranks] = part.rank, part.prefix, part.found
    return replace(search, rank=rank, prefix=prefix, found=found, shift=results[0][1].shift)


def describe_passes(n_instances: int, dtype: np.dtype, counts: np.dtype, spec: StatSpec) -> str:
    """The passes of the histograms and the size of the first, for the log."""
    if dtype.itemsize <= 2:
        passes = "1 pass"
    elif "mad" in spec.names:
        passes = "2 passes and 1 to 4 more for the MAD"
    else:
        passes = "2 passes"
    bins = n_bins(dtype)
    mebibytes = math.prod((n_instances, bins, counts.itemsize)) / 2**20
    return (
        f"Histograms: {n_instances} instances, {dtype}, {passes}, {bins:,} bins × {counts.itemsize} bytes = "
        f"{mebibytes:.3g} MiB per channel in the first pass."
    )

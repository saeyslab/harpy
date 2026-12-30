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

Batches that fit together in a task form a bundle (`bundle_batches`), so that an image with a chunk per
channel does not need a task per channel. Per bundle, one task per spatial chunk counts its batches
(`count`), a tree of tasks merges the counts of two tasks at a time, and one task per batch reads its
merged counts (`read`). `DistributionAggregator` writes these tasks; this module holds what they compute
and what they need, not the Dask graph.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
from dask.utils import format_bytes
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
# the most that `find_runs` needs per pixel of the tile: 8 for the copy of the mask, 4 for the lookup table, 12 per run
_GROUP_BYTES_PER_PIXEL = 24
_RUN_BYTES = 8  # the start and the length of a run of an owned instance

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


def tile_task_bytes(tile_pixels: NDArray[np.int64], owned_pixels: NDArray[np.int64], dtype: np.dtype) -> NDArray:
    """
    An estimate, per tile, of what its tasks need for one channel of an image of `dtype`.

    The larger of its two tasks, `_group_tile` and `_tile_statistics` of `_aggregator.py`. The number of runs is not
    known before the mask is grouped, so this assumes the most there can be: a run per pixel, at 8 bytes per owned run.
    The mask of a tissue has far fewer, and then needs about half of the estimate or less.

    `_tile_statistics` stitches several channels of a small tile at a time, up to 8 MiB, which this ignores, as it is
    far below the budget of a task. It also leaves out the chunks a task receives. The histograms receive the chunks
    as well, so counting them would choose by the size of the chunks, not of the tile.
    """
    group = _GROUP_BYTES_PER_PIXEL * tile_pixels + _RUN_BYTES * owned_pixels
    # a copy of the channel, the sorted values, and two buffers for the largest instance, at most all owned pixels
    statistics = dtype.itemsize * tile_pixels + (_RUN_BYTES + 3 * dtype.itemsize) * owned_pixels
    return np.maximum(group, statistics)


@dataclass(frozen=True)
class PathChoice:
    """Whether the statistics come from histograms or from tiles, and what to log about it."""

    histograms: bool
    info: str
    warning: str | None = None


def choose_path(
    method: Method,
    dtype: np.dtype,
    depth: tuple[int, ...] | None,
    n_instances: int,
    counts: np.dtype,
    largest_tile_bytes: int,
    largest_instance_bytes: int,
) -> PathChoice:
    """
    Choose between the histograms and the tiles, and say why.

    Under ``"auto"``, the histograms need an image they support, no `depth`, and a first pass whose
    instances fit in one batch per channel. Then images of 8 bits or less use them, as they were faster than
    the tiles in our measurements. Images of 16 and 32 bits, whose 65,536 bins per instance and pass made
    them slower for most masks, use them only when `largest_tile_bytes`, the largest `tile_task_bytes`, is
    more than a task may hold.

    When ``"auto"`` takes the tiles although the largest is over that budget, the choice has a warning, with
    what to do about it. `largest_instance_bytes` is the `tile_task_bytes` of the largest instance if it had
    a tile of its own: within the budget, smaller chunks of the mask give tiles within it. The warning names
    that first, as the tiles stay the faster of the two. Its advice also serves callers of the `hp.tb`
    functions, which have a parameter `chunks`, but neither `method` nor `depth`.
    """
    fits = rows_that_fit(n_bins(dtype), counts)
    over_budget = largest_tile_bytes > MAX_TASK_BYTES
    budget = format_bytes(MAX_TASK_BYTES)
    histograms = False
    if method != "auto":
        histograms = method == "histogram"
        reason = f"method='{method}' asks for them"
    elif depth is not None:
        reason = "'depth' is set, which bounds the tiles, and the histograms have none"
    elif not has_histograms(dtype):
        reason = f"the histograms do not support {dtype}, only images of 32 bits or less"
    elif dtype.itemsize >= 2 and not over_budget:
        reason = (
            f"the largest tile is within the budget of {budget}, and the tiles are usually faster for images of 16 "
            "and 32 bits"
        )
    elif n_instances > fits:
        reason = f"the histograms of one channel fit in a task for {fits:,} instances at most"
    else:
        histograms = True
        if dtype.itemsize >= 2:
            reason = f"the largest tile is over the budget of {budget}, and the histograms need no tiles"
        else:
            reason = "they are usually faster for images of 8 bits or less, and need no tiles"
    info = (
        f"Statistics from {'histograms' if histograms else 'tiles'}: {reason}. Image {dtype}, "
        f"{n_instances:,} instance{'' if n_instances == 1 else 's'}, largest tile about "
        f"{format_bytes(largest_tile_bytes)} per channel, depth={depth}, method='{method}'."
    )
    if method != "auto" or histograms or not over_budget:
        return PathChoice(histograms, info)

    advice = _how_to_use_histograms(dtype, depth, n_instances > fits)
    if largest_instance_bytes <= MAX_TASK_BYTES:
        advice = (
            "rechunk the mask to smaller chunks, which gives smaller tiles, as no instance is too large for the "
            "budget by itself (with a harpy.tb function, pass smaller 'chunks' to it, as it rechunks the labels to "
            f"the chunks of the image); or {advice}"
        )
    warning = (
        f"The largest tile needs about {format_bytes(largest_tile_bytes)} per channel, more than the budget of "
        f"{budget} per task, so the computation may run out of memory. The histograms, which need no tiles, are not "
        f"used because {reason}. To need less memory, {advice}."
    )
    return PathChoice(histograms, info, warning)


def _how_to_use_histograms(dtype: np.dtype, depth: tuple[int, ...] | None, too_many_instances: bool) -> str:
    """What to change so that the histograms can be used: each thing that keeps ``"auto"`` from them."""
    steps = []
    if not has_histograms(dtype):
        if dtype.kind in "iu":
            target = "int32" if dtype.kind == "i" else "uint32"
            steps.append(f"cast the image to {target} with 'image.astype(np.{target})', if its values fit")
        else:
            steps.append("cast the image to float32 with 'image.astype(np.float32)', which rounds its values")
    if depth is not None:
        steps.append("pass depth=None")
    if too_many_instances:
        steps.append(
            "pass method='histogram' to harpy.aggregation.DistributionAggregator, which counts the instances in "
            "batches and takes longer"
        )
    return ", and ".join(steps)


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

    @property
    def n_bytes(self) -> int:
        """The size of the counts of every instance of the batch."""
        n_channels = self.channels.stop - self.channels.start
        return self.ids.size * n_channels * n_bins(self.dtype) * self.count_dtype.itemsize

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
            ids[i : i + n_instances],
            slice(i, i + n_instances),
            slice(c, min(c + n_batch_channels, n_channels)),
            dtype,
            counts,
            spec,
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

    @property
    def n_bytes(self) -> int:
        """The size of the counts of every row of the batch."""
        _, prefix, _ = self.search.rows()
        return prefix.size * _DIGIT_BINS * self.count_dtype.itemsize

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


def bundle_batches(
    batches: Sequence[Sequence[FirstPassBatch | SearchBatch]], image_chunk_bytes: Sequence[int]
) -> list[list[tuple[int, int]]]:
    """
    Group the batches of a pass into bundles, each counted by one task per spatial chunk.

    `batches` holds the batches per chunk of channels, and a bundle the positions ``(j, b)`` of its own. They
    are taken in order, as many as fit in a merge task. A counting task receives the image chunk of every
    chunk of channels in its bundle, of ``image_chunk_bytes[j]`` at most, and those stay within
    `MAX_TASK_BYTES` too, unless one alone is larger.
    """
    bundles: list[list[tuple[int, int]]] = []
    count_bytes = image_bytes = 0
    for j, chunk_batches in enumerate(batches):
        for b, batch in enumerate(chunk_batches):
            new_image_bytes = 0 if bundles and bundles[-1][-1][0] == j else image_chunk_bytes[j]
            if (
                not bundles
                or _COPIES_PER_MERGE * (count_bytes + batch.n_bytes) > MAX_TASK_BYTES
                or image_bytes + new_image_bytes > MAX_TASK_BYTES
            ):
                bundles.append([])
                count_bytes, image_bytes, new_image_bytes = 0, 0, image_chunk_bytes[j]
            bundles[-1].append((j, b))
            count_bytes += batch.n_bytes
            image_bytes += new_image_bytes
    return bundles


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

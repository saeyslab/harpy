from __future__ import annotations

from collections.abc import Sequence

import dask
import dask.array as da
import numpy as np
import pandas as pd
from loguru import logger as log
from numpy.typing import NDArray

from harpy.aggregation._nan_policy import NanPolicy, check_nan_policy, report_nan_pixels
from harpy.aggregation.distribution._layout import (
    InstanceBoxes,
    Piece,
    TilePlan,
    assemble_tile,
    assign_owner_chunks,
    compute_instance_boxes,
    plan_tiles,
    required_depth,
    tile_pieces,
)
from harpy.aggregation.distribution._order_statistics import (
    StatSpec,
    build_stat_spec,
    compute_instance_stats,
    sort_by_instance,
)
from harpy.utils._keys import _INSTANCE_KEY

_AXIS_NAMES = ("z", "y", "x")


class DistributionAggregator:
    """
    Per-instance distribution statistics of image intensities (median, quantiles, IQR, MAD), computed out of core.

    Unlike the statistics of :class:`harpy.aggregation.MomentAggregator`, quantiles cannot be
    combined from per-chunk partial results: they need all pixel values of an instance at
    once. This class computes them tile by tile, with Dask, on the CPU.

    The quantiles interpolate linearly between the sorted values, as :func:`numpy.quantile`
    with ``method="linear"``. NaN pixels are handled as the `nan_policy` of
    :meth:`aggregate_stats` says, per instance and channel. Infinite values are not NaN, so
    `nan_policy` does not apply to them. A quantile that falls on or next to an infinite value
    in the sorted values can still be NaN, as with :func:`numpy.quantile`, whose interpolation
    then computes ``inf - inf`` or ``inf * 0``: for example, ``q1`` of an instance whose
    largest value is ``inf`` is NaN, not ``inf``.

    Parameters
    ----------
    mask_dask_array
        Integer labels of shape ``('z', 'y', 'x')`` or ``('y', 'x')``. ``0`` is background.
        Its chunks own the instances, and each chunk that owns instances gets a tile (see
        Notes).
    image_dask_array
        Image of shape ``('c', *mask_dask_array.shape)``. Its chunks may differ from the
        chunks of the mask. Chunking along ``c`` bounds the number of channels loaded per task.
    depth
        Largest distance, in pixels, that a tile may reach beyond its chunk, per spatial axis
        (an ``int`` applies to every axis). If `None` (default), each tile holds the instances
        of its chunk completely, and all results are exact. Set `depth` to bound memory for
        labels that contain a few huge instances; instances that do not fit in their owner
        chunk plus `depth` use only the pixels inside it (see :attr:`instance_table`).
    instance_key
        Name of the instance id column in the returned DataFrames.

    See Also
    --------
    harpy.aggregation.MomentAggregator : count, sum, mean, variance, skewness, kurtosis, minimum,
        maximum and center of mass of every instance, in one pass.

    Notes
    -----
    The computation has three steps, drawn on :doc:`/development/aggregation`, with a flowchart of
    how the results are collected:

    1. One pass over the mask computes each instance's area and bounding box.
    2. Each instance is owned by one chunk of the mask: the chunk containing the midpoint of
       its bounding box. The tile of a chunk is the smallest box that holds the bounding
       boxes of the instances the chunk owns; its tasks cut it out of the mask and out of the
       image. A tile extends beyond its chunk exactly as far as those instances do, so
       instances that cross chunk borders are complete without choosing a `depth`.
    3. Per tile and per chunk of channels, one task gathers the pixel values of the owned
       instances and sorts them per instance in one sort, a radix sort in numba. The median,
       the quantiles and the IQR are read from the sorted values at their positions; the MAD is
       read from the same sorted values, without a second sort. The mask of a tile is grouped
       once and shared by the channel chunks.

    Peak memory per task is about the image chunks it receives plus 20 to 30 bytes per owned
    pixel, whichever statistics are requested. In one chunk of channels, a task receives every
    chunk its tile overlaps, whole, and a tile that crosses a chunk border also stitches a copy
    of itself from them. Instances smaller than the chunks keep a tile within its chunk and
    the neighbouring ones, up to 3 chunks per axis (9 in 2D, 27 in 3D); larger instances can
    stretch it over more. The task that groups the mask in a tile, once for all its channel
    chunks, needs about the mask chunks its tile overlaps plus 21 bytes per pixel of the tile.

    Examples
    --------
    .. code-block:: python

        import harpy as hp

        sdata = hp.datasets.pixie_example()
        image = sdata["raw_image_fov0"].data[:, None, ...]  # (c, z, y, x)
        mask = sdata["label_whole_fov0"].data[None, ...]  # (z, y, x)

        aggregator = hp.aggregation.DistributionAggregator(mask_dask_array=mask, image_dask_array=image)
        dfs = aggregator.aggregate_stats(stats_funcs=("median", "quantiles", "iqr", "mad"), q=(0.1, 0.9))
        dfs["median"]  # one row per instance, one column per channel
    """

    def __init__(
        self,
        mask_dask_array: da.Array,
        image_dask_array: da.Array,
        depth: int | Sequence[int] | None = None,
        instance_key: str = _INSTANCE_KEY,
    ):
        if not np.issubdtype(mask_dask_array.dtype, np.integer):
            raise ValueError(
                f"'mask_dask_array' has dtype '{mask_dask_array.dtype}', but labels need an integer dtype. "
                "Cast it, e.g. 'mask_dask_array.astype(np.int32)'."
            )
        if mask_dask_array.ndim not in (2, 3):
            raise ValueError(
                f"'mask_dask_array' has {mask_dask_array.ndim} dimensions {mask_dask_array.shape}; "
                "expected ('z', 'y', 'x') or ('y', 'x')."
            )
        if image_dask_array.ndim != mask_dask_array.ndim + 1 or image_dask_array.shape[1:] != mask_dask_array.shape:
            raise ValueError(
                f"'image_dask_array' has shape {image_dask_array.shape}, but the mask has shape "
                f"{mask_dask_array.shape}; expected ('c', *{mask_dask_array.shape}). "
                "Add a channel axis, or a 'z' axis to both, so the spatial shapes match."
            )
        self._mask = mask_dask_array
        self._image = image_dask_array
        self._depth = _normalize_depth(depth, mask_dask_array.ndim)
        self._instance_key = instance_key
        self._boxes: InstanceBoxes | None = None

    @property
    def instance_table(self) -> pd.DataFrame:
        """
        One row per instance: area, bounding box, owner chunk, and whether `depth` truncates it.

        The owner chunk is given by its index along every spatial axis, in columns such as
        ``chunk_y`` and ``chunk_x``. Instances with ``truncated == True`` extend beyond their
        owner chunk plus `depth`; their statistics use only the pixels inside their tile.
        """
        boxes = self._instance_boxes()
        owner = assign_owner_chunks(boxes, self._mask.chunks)
        rows = np.arange(boxes.ids.size)
        truncated = np.zeros(boxes.ids.size, dtype=bool)
        for plan in plan_tiles(boxes, owner, rows, self._mask.chunks, self._depth):
            truncated[plan.rows] = plan.truncated
        axes = _AXIS_NAMES[-self._mask.ndim :]
        table = {self._instance_key: boxes.ids, "area": boxes.area}
        for a, name in enumerate(axes):
            table[f"{name}_min"] = boxes.bbox_min[:, a]
            table[f"{name}_max"] = boxes.bbox_max[:, a]
        for a, name in enumerate(axes):
            table[f"chunk_{name}"] = owner[:, a]
        table["truncated"] = truncated
        return pd.DataFrame(table)

    def aggregate_stats(
        self,
        stats_funcs: str | Sequence[str] = ("median",),
        q: float | Sequence[float] | None = None,
        index: NDArray | None = None,
        nan_policy: NanPolicy = "propagate",
    ) -> dict[str, pd.DataFrame]:
        """
        Compute distribution statistics for every instance and channel.

        Parameters
        ----------
        stats_funcs
            Statistics to compute: ``"median"``, ``"quantiles"`` (the quantiles in `q`),
            ``"iqr"`` (interquartile range, ``q0.75 - q0.25``) and ``"mad"`` (median
            absolute deviation from the median, unscaled). All of them come from one sort per
            channel.
        q
            Quantiles in ``[0, 1]``, required if `stats_funcs` contains ``"quantiles"``.
        index
            Instance ids to compute. If `None`, all non-zero instances in the mask.
        nan_policy
            What NaN pixels do to the statistics of an instance, per channel:

            - ``"propagate"`` (default): every statistic of a channel in which the instance has
              a NaN pixel is NaN. A warning reports the instances.
            - ``"omit"``: the statistics over the values that are not NaN, as
              :func:`numpy.nanquantile` (``method="linear"``). An instance whose values in a
              channel are all NaN gets NaN there. An info message reports the instances.
            - ``"raise"``: a ``ValueError``. It is raised after the computation, which is what
              finds the NaN pixels.

        Returns
        -------
        A dict mapping each statistic name (``"median"``, ``"q0.1"``, ``"iqr"``, ``"mad"``, ...)
        to a DataFrame with one row per instance, sorted by instance id, one column per
        channel, and a column `instance_key`. A quantile is named by the shortest decimal that
        reads back as its value, e.g. ``"q0.1"`` or ``"q0.00001"``.
        """
        check_nan_policy(nan_policy)
        # the graph computes the "omit" values and the number of NaN pixels per instance and channel
        instance_ids, stats, names = self._build_graph(stats_funcs, q, index, nan_policy=None)
        stats = stats.compute()
        order = np.argsort(instance_ids, kind="stable")
        instance_ids = instance_ids[order]
        stats = stats[order]
        has_nan = stats[:, :, -1] > 0
        stats = stats[:, :, :-1]
        report_nan_pixels(has_nan, instance_ids, nan_policy, "distribution statistics")
        if nan_policy == "propagate":
            stats[has_nan] = np.nan
        dfs = {}
        for s, name in enumerate(names):
            df = pd.DataFrame(stats[:, :, s])
            df[self._instance_key] = instance_ids
            dfs[name] = df
        return dfs

    def aggregate_stats_lazy(
        self,
        stats_funcs: str | Sequence[str] = ("median",),
        q: float | Sequence[float] | None = None,
        index: NDArray | None = None,
        nan_policy: NanPolicy = "propagate",
    ) -> tuple[NDArray, da.Array, tuple[str, ...]]:
        """
        Build the Dask graph for :meth:`aggregate_stats` without computing it.

        Use this to write large results to disk, e.g. with :func:`dask.array.to_zarr` after a
        rechunk to regular chunks. The bounding-box pass (step 1) is computed eagerly.

        Parameters
        ----------
        stats_funcs, q, index
            As in :meth:`aggregate_stats`.
        nan_policy
            As in :meth:`aggregate_stats`, but applied by each task, when the array is
            computed. Nothing is logged, as nothing is computed when this method returns.
            ``"raise"`` raises from the task of a tile whose instances have NaN pixels, naming
            those instances; when the array is written with :func:`dask.array.to_zarr`, the
            chunks written before the error stay behind.

        Returns
        -------
        A 3-tuple ``(instance_ids, stats, names)``: instance ids of shape ``(i,)`` in tile order
        (not sorted), a lazy float32 array of shape ``(i, c, len(names))``, and the statistic
        name of each entry along the last axis.
        """
        check_nan_policy(nan_policy)
        return self._build_graph(stats_funcs, q, index, nan_policy=nan_policy)

    def _build_graph(
        self,
        stats_funcs: str | Sequence[str],
        q: float | Sequence[float] | None,
        index: NDArray | None,
        nan_policy: NanPolicy | None,
    ) -> tuple[NDArray, da.Array, tuple[str, ...]]:
        """
        The graph of :meth:`aggregate_stats_lazy`, whose tasks apply `nan_policy`.

        With `nan_policy` `None`, the tasks compute the ``"omit"`` values and add one entry along
        the last axis, after those of `names`: the number of NaN pixels per instance and channel.
        """
        spec = build_stat_spec(stats_funcs, q)
        n_out = len(spec.names) + (nan_policy is None)
        boxes = self._instance_boxes()
        owner = assign_owner_chunks(boxes, self._mask.chunks)
        rows = self._rows_for_index(boxes, index)
        plans = plan_tiles(boxes, owner, rows, self._mask.chunks, self._depth)
        self._log_plans(plans, boxes, owner, rows)

        n_channels = self._image.shape[0]
        if not plans:
            return (
                np.empty(0, dtype=self._mask.dtype),
                da.zeros((0, n_channels, n_out), dtype=np.float32),
                spec.names,
            )

        delayed_mask = self._mask.to_delayed()
        delayed_image = self._image.to_delayed()
        channel_chunks = self._image.chunks[0]
        channel_starts = np.cumsum((0, *channel_chunks[:-1]))
        parts: list[list[da.Array]] = [[] for _ in channel_chunks]
        for plan in plans:
            owned_ids = boxes.ids[plan.rows]
            shape = tuple(tile_slice.stop - tile_slice.start for tile_slice in plan.tile)
            mask_pieces = tile_pieces(self._mask.chunks, plan.tile)
            # the chunks go in as separate arguments: for a list argument holding Delayed objects, dask
            # culls the whole graph on every call, which dominates graph construction for many tiles
            group = dask.delayed(_group_tile)(
                mask_pieces,
                shape,
                self._mask.dtype,
                owned_ids,
                *[delayed_mask[chunk] for chunk, _, _ in mask_pieces],
            )
            # the image is cut to the same tile as the mask, so that the flat pixel positions of `group` index
            # it too; the image may be chunked differently from the mask
            image_pieces = tile_pieces(self._image.chunks[1:], plan.tile)
            for c, channel_chunk in enumerate(channel_chunks):
                stats = dask.delayed(_tile_statistics)(
                    group,
                    image_pieces,
                    (channel_chunk, *shape),
                    self._image.dtype,
                    spec,
                    owned_ids,
                    nan_policy,
                    int(channel_starts[c]),
                    *[delayed_image[(c, *chunk)] for chunk, _, _ in image_pieces],
                )
                parts[c].append(da.from_delayed(stats, shape=(owned_ids.size, channel_chunk, n_out), dtype=np.float32))

        instance_ids = np.concatenate([boxes.ids[plan.rows] for plan in plans])
        stats = da.concatenate([da.concatenate(p, axis=0) for p in parts], axis=1)
        return instance_ids, stats, spec.names

    def _instance_boxes(self) -> InstanceBoxes:
        if self._boxes is None:
            log.info("Computing area and bounding box of every instance (one pass over the mask).")
            self._boxes = compute_instance_boxes(self._mask)
            log.info(f"Found {self._boxes.ids.size} instances.")
        return self._boxes

    def _rows_for_index(self, boxes: InstanceBoxes, index: NDArray | None) -> NDArray[np.intp]:
        if index is None:
            return np.arange(boxes.ids.size)
        index = np.unique(np.asarray(index))
        if np.any(index == 0):
            raise ValueError("'index' contains 0, which is background, not an instance. Remove 0 from 'index'.")
        rows = np.searchsorted(boxes.ids, index)
        found = (rows < boxes.ids.size) & (boxes.ids[np.minimum(rows, boxes.ids.size - 1)] == index)
        if not found.all():
            missing = index[~found]
            raise ValueError(
                f"{missing.size} id(s) in 'index' are not in the mask, e.g. {missing[:10].tolist()}. "
                "Remove them from 'index', or pass 'index=None' to use every instance in the mask."
            )
        return rows

    def _log_plans(
        self, plans: list[TilePlan], boxes: InstanceBoxes, owner: NDArray[np.intp], rows: NDArray[np.intp]
    ) -> None:
        if not plans:
            return
        chunk_pixels = np.prod([max(c) for c in self._mask.chunks])
        largest = max(plans, key=lambda p: np.prod([s.stop - s.start for s in p.tile]))
        largest_shape = tuple(s.stop - s.start for s in largest.tile)
        log.info(
            f"{len(plans)} chunks own {rows.size} instances. Largest tile: {largest_shape} pixels "
            f"({np.prod(largest_shape) / chunk_pixels:.2f}x a full chunk), the tile of chunk {largest.chunk}."
        )
        n_truncated = int(sum(p.truncated.sum() for p in plans))
        if n_truncated:
            truncated_ids = np.concatenate([boxes.ids[p.rows[p.truncated]] for p in plans])
            log.warning(
                f"{n_truncated} of {rows.size} instances extend beyond their owner chunk plus depth={self._depth}, "
                f"e.g. ids {truncated_ids[:10].tolist()}. Their statistics use only the pixels inside their tile. "
                f"For exact results, set 'depth' to at least "
                f"{required_depth(boxes, owner, self._mask.chunks, rows)} or to None; "
                "see 'instance_table' for the affected instances."
            )


def _normalize_depth(depth: int | Sequence[int] | None, ndim: int) -> tuple[int, ...] | None:
    if depth is None:
        return None
    depth = (int(depth),) * ndim if np.isscalar(depth) else tuple(int(d) for d in depth)
    if len(depth) != ndim or any(d < 0 for d in depth):
        raise ValueError(
            f"'depth' is {depth}, but it needs one non-negative value per spatial axis of the mask ({ndim}), "
            "or a single non-negative int."
        )
    return depth


def _index_dtype(n_pixels: int) -> np.dtype:
    """
    The dtype of the positions and instance index that `_group_tile` returns for a tile of `n_pixels` pixels.

    int32 below 2**31 pixels, int64 from 2**31 on. Every statistics task of the tile receives them, one
    per chunk of channels, and int32 halves them, to 8 bytes per owned pixel. A position is below
    `n_pixels`, and so is an instance index, as each owned instance has a pixel in the tile.
    """
    return np.dtype(np.int32) if n_pixels < 2**31 else np.dtype(np.int64)


def _group_tile(
    pieces: list[Piece],
    shape: tuple[int, ...],
    dtype: np.dtype,
    owned_ids: NDArray,
    *arrays: NDArray,
) -> tuple[NDArray[np.signedinteger], NDArray[np.signedinteger], NDArray[np.intp]]:
    """
    Group the pixels of the tile by owned instance: their flat positions, instance index, and count.

    `arrays` are the chunks of the mask that the tile overlaps, whole, one per piece;
    `assemble_tile` stitches the tile from them.

    The only place where the statistics read the mask. The mask in the tile is flattened with
    ``reshape(-1)``, row by row (C order: x changes first, then y, then z); `pixel_positions` are the
    positions in `flat` of the pixels whose label is in `owned_ids`, and `instance_index` the
    position of that label in `owned_ids`, as the module docstring of `_order_statistics.py` defines
    it. Background and instances owned by other chunks drop out. For ``owned_ids = [4, 7]``::

        mask in the tile    flat                  pixel_positions   instance_index   counts
        4  4  0             [4, 4, 0, 7, 9, 7]    [0, 1, 3, 5]      [0, 0, 1, 1]     [2, 2]
        7  9  7

    `_tile_statistics` flattens the image in the tile in the same order, so `pixel_positions` index
    it too. `pixel_positions` and `instance_index` have the dtype of `_index_dtype`, int32 unless
    the tile has 2**31 pixels or more.
    """
    flat = assemble_tile(shape, dtype, pieces, arrays).reshape(-1)
    n_owned = owned_ids.size
    # A binary search of each label in the sorted `owned_ids`: `candidate_index` is the position the label
    # would take there, clipped to the last position for labels past the last owned id. A pixel is owned
    # when the id at that position is its label. For the example above:
    #
    #   flat                          [4, 4, 0, 7, 9, 7]
    #   candidate_index               [0, 0, 0, 1, 1, 1]
    #   owned_ids[candidate_index]    [4, 4, 4, 7, 7, 7]
    #   equal to flat                 [T, T, F, T, F, T]    ->  pixel_positions [0, 1, 3, 5]
    #
    # This works for every integer dtype, uint64 included, and needs memory per pixel only. A lookup table
    # over the owned id range was at most 1.6x faster, and its size grows with that range.
    candidate_index = np.minimum(np.searchsorted(owned_ids, flat), n_owned - 1)
    pixel_positions = np.flatnonzero(owned_ids[candidate_index] == flat)
    index_dtype = _index_dtype(flat.size)
    instance_index = candidate_index[pixel_positions].astype(index_dtype, copy=False)
    pixel_positions = pixel_positions.astype(index_dtype, copy=False)
    return pixel_positions, instance_index, np.bincount(instance_index, minlength=n_owned)


def _tile_statistics(
    group: tuple[NDArray[np.signedinteger], NDArray[np.signedinteger], NDArray[np.intp]],
    pieces: list[Piece],
    shape: tuple[int, ...],
    dtype: np.dtype,
    spec: StatSpec,
    owned_ids: NDArray,
    nan_policy: NanPolicy | None,
    channel_offset: int,
    *arrays: NDArray,
) -> NDArray[np.float32]:
    """
    Compute the statistics of the tile's instances in one chunk of channels, after `nan_policy`.

    `arrays` are the chunks of the image that the tile overlaps in this chunk of channels, whole,
    one per piece; `assemble_tile` stitches the tile from them.

    The result has shape ``(owned instances, channels in this chunk, len(spec.names))``. Per channel,
    it gathers the values of the owned pixels, counts their NaN, sorts them per instance with
    `sort_by_instance` and reads the statistics with `compute_instance_stats`. The module docstring of
    `_order_statistics.py` describes these steps and the layout of the sorted values.

    With `nan_policy` `None`: the ``"omit"`` values, and one more entry along the last axis with the
    number of NaN pixels. `channel_offset` is the position of the first channel of this chunk along
    ``c``, for the error of ``"raise"``.
    """
    pixel_positions, instance_index, counts = group
    n_channels = shape[0]
    n_stats = len(spec.names)
    out = np.full((counts.size, n_channels, n_stats + (nan_policy is None)), np.nan, dtype=np.float32)
    nan_pixels = np.zeros((counts.size, n_channels), dtype=np.int64)
    if pixel_positions.size > 0:
        image = assemble_tile(shape, dtype, pieces, arrays).reshape(n_channels, -1)
        offsets = np.zeros(counts.size, dtype=np.intp)
        np.cumsum(counts[:-1], out=offsets[1:])
        for c in range(n_channels):
            # `pixel_positions` are flat positions within the tile (see `_group_tile`). The image, cut to the
            # same tile, is flattened in the same C order as the mask, so this gathers the values of the
            # owned pixels: value i belongs to instance `instance_index[i]`.
            values = image[c][pixel_positions]
            n_valid = counts
            if values.dtype.kind == "f":
                is_nan = np.isnan(values)
                if is_nan.any():
                    nan_pixels[:, c] = np.bincount(instance_index[is_nan], minlength=counts.size)
                    n_valid = counts - nan_pixels[:, c]
            sorted_values = sort_by_instance(instance_index, values)
            out[:, c, :n_stats] = compute_instance_stats(sorted_values, offsets, counts, n_valid, spec)
    if nan_policy is None:
        # float32 counts exactly up to 2**24 pixels; the policy only tests for more than 0
        out[:, :, n_stats] = nan_pixels
    elif nan_policy != "omit":
        has_nan = nan_pixels > 0
        if nan_policy == "raise":
            report_nan_pixels(has_nan, owned_ids, nan_policy, "distribution statistics", channel_offset)
        out[has_nan] = np.nan
    return out

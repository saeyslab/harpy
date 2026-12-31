"""The prototype: run a function on windows of an image, on the tiles of `DistributionAggregator`.

The planner takes the boxes of instances. Here the boxes are the windows of a model, and it is used without a change.
"""

import uuid

import dask.array as da
import numpy as np
from dask._task_spec import Task

from harpy.aggregation._partials import _group_labels
from harpy.aggregation.distribution import _aggregator as aggregator
from harpy.aggregation.distribution import _layout as layout


def plan_windows(starts, size, mask):
    """Plan the tiles of `mask` that hold the windows of `size` pixels at `starts`, which may leave the image."""
    starts = np.asarray(starts, dtype=np.int64)
    n = len(starts)
    boxes = layout.InstanceBoxes(
        ids=np.arange(1, n + 1),
        area=np.ones(n, dtype=np.int64),
        bbox_min=np.maximum(starts, 0),
        bbox_max=np.minimum(starts + size, mask.shape) - 1,
    )
    owner = layout.assign_owner_chunks(boxes, mask.chunks)
    return layout.plan_tiles(boxes, owner, np.arange(n), mask.chunks, None)


def map_tiles(function, image, mask, plans, starts):
    """
    Call ``function(image tile, mask tile, starts within the tile, rows of the windows)`` in one task per tile.

    `image` has shape (c, y, x). Returns ``(rows, result)`` per tile, with `rows` the windows that the tile owns.
    """
    token = uuid.uuid4().hex
    tiles = [plan.tile for plan in plans]
    mask_plans = layout.plan_cuts(tiles, mask.chunks)
    image_plans = layout.plan_cuts(tiles, image.chunks[1:])
    mask_keys, image_keys = mask.__dask_keys__(), image.__dask_keys__()
    channel_chunks = image.chunks[0]

    layer = aggregator._cut_tasks(mask_plans, mask_keys, (f"cut-mask-{token}",))
    for c in range(len(channel_chunks)):
        layer |= aggregator._cut_tasks(image_plans, image_keys[c], (f"cut-image-{token}", c))
    keys = []
    for t, plan in enumerate(plans):
        shape = tuple(s.stop - s.start for s in plan.tile)
        mask_pieces = layout.tile_pieces(mask.chunks, plan.tile)
        image_pieces = layout.tile_pieces(image.chunks[1:], plan.tile)
        inputs = aggregator._piece_inputs(t, mask_pieces, mask_plans, mask_keys, (f"cut-mask-{token}",))
        for c in range(len(channel_chunks)):
            inputs += aggregator._piece_inputs(t, image_pieces, image_plans, image_keys[c], (f"cut-image-{token}", c))
        in_tile = np.asarray(starts)[plan.rows] - [s.start for s in plan.tile]
        key = (f"window-{token}", t)
        dtypes = (mask.dtype, image.dtype)
        arguments = (function, t, mask_pieces, image_pieces, shape, dtypes, channel_chunks, in_tile, plan.rows)
        layer[key] = Task(key, _run_tile, *arguments, *inputs)
        keys.append(key)
    return aggregator._compute_layer(layer, [keys], [mask, image])[0]


def _run_tile(function, t, mask_pieces, image_pieces, shape, dtypes, channel_chunks, starts, rows, *inputs):
    n = len(mask_pieces)
    mask = layout.assemble_tile(shape, dtypes[0], *aggregator._pieces_from_inputs(t, mask_pieces, inputs[:n]))
    blocks = []
    for n_channels in channel_chunks:
        chunk_inputs = inputs[n : n + len(image_pieces)]
        n += len(image_pieces)
        pieces = aggregator._pieces_from_inputs(t, image_pieces, chunk_inputs)
        blocks.append(layout.assemble_tile((n_channels, *shape), dtypes[1], *pieces))
    return rows, function(blocks[0] if len(blocks) == 1 else np.concatenate(blocks), mask, starts, rows)


def take_window(array, start, size):
    """The window of ``size x size`` pixels at `start` of the last two axes, with zeros outside the array."""
    out = np.zeros((*array.shape[:-2], size, size), dtype=array.dtype)
    source, target = [], []
    for first, length in zip(start, array.shape[-2:], strict=True):
        low, high = max(first, 0), min(first + size, length)
        source.append(slice(low, high))
        target.append(slice(low - first, high - first))
    out[(..., *target)] = array[(..., *source)]
    return out


def pool_tokens(tokens, mask, token_size):
    """
    Pool the tokens of one window, of shape (rows, columns, dim), per label of its `mask`.

    Returns the labels, the sum of the weights and the sum of weight x token. The weight is the number of pixels that
    the label and the token share, as in `compute_cell_tokens` of VirTues.
    """
    grid = tokens.shape[0]
    labels, _, instance_index = _group_labels(np.ascontiguousarray(mask))
    position = np.arange(grid * token_size) // token_size
    token_index = (position[:, None] * grid + position[None]).ravel()
    n_tokens = grid * grid
    shared = np.bincount(instance_index * n_tokens + token_index, minlength=labels.size * n_tokens)
    shared = shared.reshape(labels.size, n_tokens)[labels != 0].astype(np.float64)
    return labels[labels != 0], shared.sum(axis=1), shared @ tokens.reshape(n_tokens, -1)


def merge_pooled(parts):
    """Add up results of `pool_tokens`, or of this function."""
    labels, weights, sums = (np.concatenate(column) for column in zip(*parts, strict=True))
    unique, index = np.unique(labels, return_inverse=True)
    total = np.zeros((unique.size, sums.shape[1]))
    np.add.at(total, index, sums)
    return unique, np.bincount(index, weights), total


def embed_cells(encode, image, mask, starts, window, token_size, batch_size=32):
    """Embed the windows of a grid with `encode`, (b, c, y, x) -> (b, rows, columns, dim), and pool per cell."""

    def embed_tile(image_tile, mask_tile, tile_starts, _):
        parts = []
        for i in range(0, len(tile_starts), batch_size):
            batch = tile_starts[i : i + batch_size]
            tokens = encode(np.stack([take_window(image_tile, start, window) for start in batch]))
            for window_tokens, start in zip(tokens, batch, strict=True):
                parts.append(pool_tokens(window_tokens, take_window(mask_tile, start, window), token_size))
        return merge_pooled(parts)

    plans = plan_windows(starts, window, mask)
    labels, weights, sums = merge_pooled(
        [result for _, result in map_tiles(embed_tile, image, mask, plans, starts) if result[0].size]
    )
    return labels, sums / weights[:, None]


def channel_statistics(image, tissue, chunk=256):
    """The 99th percentile per channel on the tissue, and the mean and standard deviation of ``log1p(clipped)``."""
    from harpy.aggregation import DistributionAggregator, MomentAggregator

    mask = da.from_array(tissue.astype(np.int32)[None], chunks=(1, chunk, chunk))
    image = da.from_array(image[:, None], chunks=(8, 1, chunk, chunk))
    channels, tissue_id = list(range(image.shape[0])), np.array([1])
    aggregated = DistributionAggregator(mask_dask_array=mask, image_dask_array=image).aggregate_stats(
        ("quantiles",), q=[0.99], index=tissue_id
    )
    percentile = next(iter(aggregated.values()))[channels].to_numpy()[0].astype(np.float32)
    transformed = da.log1p(da.minimum(image.astype(np.float32), percentile[:, None, None, None]))
    mean, variance = MomentAggregator(mask_dask_array=mask, image_dask_array=transformed).aggregate_stats(
        ("mean", "var"), index=tissue_id
    )
    return percentile, mean[channels].to_numpy()[0], np.sqrt(variance[channels].to_numpy()[0])

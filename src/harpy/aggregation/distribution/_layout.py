"""Owner chunks and tiles for per-instance computations.

One pass over the labels finds the area and bounding box of every instance. Each instance is then
owned by exactly one chunk of the labels array: the chunk that contains the midpoint of its bounding
box. The tile of a chunk is the smallest box that holds the bounding boxes of the instances the chunk
owns: the pixels its tasks cut out of the labels and out of the image. Every owned instance is
complete in it, so a tile can be smaller than its chunk, reach into neighbouring chunks, and overlap
other tiles.

Every chunk that owns instances has exactly one tile, and every tile belongs to exactly one chunk,
whose index names it; a chunk that owns none has no tile. A tile always overlaps its own chunk, as it
holds the midpoints of the bounding boxes of its instances, and can overlap others: those are the
chunks of its pieces.

A block is the NumPy array of one chunk, as Dask hands it to a task. A piece is the part of one
chunk that lies inside a tile. `tile_pieces` gives each piece as (chunk index, slice within the
chunk, slice within the tile); `assemble_tile` cuts each block with the first slice and copies the
result into the tile at the second. For a mask of 8 × 8 pixels in chunks of 4 × 4, let chunk (0, 0)
own one instance, whose bounding box covers rows 2:6 and columns 1:7: the midpoint of the box,
(3.5, 3.5), lies in chunk (0, 0). The tile of chunk (0, 0) is then rows 2:6 and columns 1:7, and
reaches into the three other chunks; its four pieces are A to D:

    columns    0 1 2 3   4 5 6 7
              +-------+-------+
    row 0     |. . . .|. . . .|
        1     |. . . .|. . . .|
        2     |. A A A|B B B .|        chunk (0, 0) | chunk (0, 1)
        3     |. A A A|B B B .|
              +-------+-------+
        4     |. C C C|D D D .|        chunk (1, 0) | chunk (1, 1)
        5     |. C C C|D D D .|
        6     |. . . .|. . . .|
        7     |. . . .|. . . .|
              +-------+-------+

    piece   chunk    slice within the chunk    slice within the tile
    A       (0, 0)   rows 2:4, columns 1:4     rows 0:2, columns 0:3
    B       (0, 1)   rows 2:4, columns 0:3     rows 0:2, columns 3:6
    C       (1, 0)   rows 0:2, columns 1:4     rows 2:4, columns 0:3
    D       (1, 1)   rows 0:2, columns 0:3     rows 2:4, columns 3:6

    the tile, 4 × 6:

    A A A B B B
    A A A B B B
    C C C D D D
    C C C D D D

`tile_pieces` finds the pieces per axis and combines them: the rows 2:6 cross row chunks 0 and 1,
the columns 1:7 cross column chunks 0 and 1, so four pieces. A tile inside one chunk has one
piece, and `assemble_tile` returns a view of its block. The image is cut to the same tile with its
own pieces, as it may be chunked differently; its channel axis is copied whole.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass

import dask
import dask.array as da
import numpy as np
from numpy.typing import NDArray

_LOW_32_BITS = np.uint64(0xFFFFFFFF)

# a piece of a tile: (chunk index, slice within the chunk, slice within the tile), per spatial axis
Piece = tuple[tuple[int, ...], tuple[slice, ...], tuple[slice, ...]]


@dataclass(frozen=True)
class InstanceBoxes:
    """Area and inclusive bounding box of every non-zero instance, sorted by instance id."""

    ids: NDArray
    area: NDArray[np.int64]
    bbox_min: NDArray[np.int64]  # (i, ndim)
    bbox_max: NDArray[np.int64]  # (i, ndim), inclusive


@dataclass(frozen=True)
class TilePlan:
    """
    The plan of one tile.

    The chunk that owns its instances, those instances, and the tile: the pixels its tasks cut out.
    """

    chunk: tuple[int, ...]  # the owner chunk, whose index also names the tile
    rows: NDArray[np.intp]  # rows into InstanceBoxes, sorted by instance id
    tile: tuple[slice, ...]  # the tile, as slices of the whole mask
    truncated: NDArray[np.bool_]  # owned instances not complete inside `tile`


def _chunk_starts(chunks: tuple[tuple[int, ...], ...]) -> list[NDArray[np.int64]]:
    return [np.r_[0, np.cumsum(c)[:-1]].astype(np.int64) for c in chunks]


def _sort_labels_with_positions(labels: NDArray, positions: NDArray[np.intp]) -> tuple[NDArray, NDArray[np.intp]]:
    """Sort by label, keeping raster order within a label."""
    low = labels.min()
    span = int(labels.max()) - int(low)
    if span < 2**32 and positions.size < 2**32:
        keys = (labels - low).astype(np.uint64) << np.uint64(32)
        keys |= positions.astype(np.uint64)
        keys.sort()
        return (keys >> np.uint64(32)).astype(labels.dtype) + low, (keys & _LOW_32_BITS).astype(np.intp)
    order = np.argsort(labels, kind="stable")
    return labels[order], positions[order]


def _block_instance_boxes(block: NDArray, offset: tuple[int, ...]) -> NDArray[np.int64]:
    """Per instance in `block`: ``[id, area, min_0..min_n, max_0..max_n]`` in global coordinates."""
    ndim = block.ndim
    flat = block.reshape(-1)
    positions = np.flatnonzero(flat)
    if positions.size == 0:
        return np.empty((0, 2 + 2 * ndim), dtype=np.int64)
    labels, positions = _sort_labels_with_positions(flat[positions], positions)
    starts = np.flatnonzero(np.r_[True, labels[1:] != labels[:-1]])
    out = np.empty((starts.size, 2 + 2 * ndim), dtype=np.int64)
    out[:, 0] = labels[starts]
    out[:, 1] = np.diff(np.r_[starts, labels.size])
    for axis, coordinate in enumerate(np.unravel_index(positions, block.shape)):
        out[:, 2 + axis] = np.minimum.reduceat(coordinate, starts) + offset[axis]
        out[:, 2 + ndim + axis] = np.maximum.reduceat(coordinate, starts) + offset[axis]
    return out


def compute_instance_boxes(mask: da.Array) -> InstanceBoxes:
    """One pass over `mask`: the area and bounding box of every non-zero instance."""
    ndim = mask.ndim
    starts = _chunk_starts(mask.chunks)
    blocks = mask.to_delayed()
    tasks = [
        dask.delayed(_block_instance_boxes)(blocks[index], tuple(int(starts[a][i]) for a, i in enumerate(index)))
        for index in np.ndindex(mask.numblocks)
    ]
    table = np.concatenate(dask.compute(*tasks), axis=0)
    if table.shape[0] == 0:
        empty = np.empty((0, ndim), dtype=np.int64)
        return InstanceBoxes(np.empty(0, dtype=mask.dtype), np.empty(0, dtype=np.int64), empty, empty)
    table = table[np.argsort(table[:, 0], kind="stable")]
    first = np.flatnonzero(np.r_[True, table[1:, 0] != table[:-1, 0]])
    return InstanceBoxes(
        ids=table[first, 0].astype(mask.dtype),
        area=np.add.reduceat(table[:, 1], first),
        bbox_min=np.minimum.reduceat(table[:, 2 : 2 + ndim], first, axis=0),
        bbox_max=np.maximum.reduceat(table[:, 2 + ndim :], first, axis=0),
    )


def assign_owner_chunks(boxes: InstanceBoxes, chunks: tuple[tuple[int, ...], ...]) -> NDArray[np.intp]:
    """Owner chunk per instance: the chunk that contains the midpoint of its bounding box. Shape ``(i, ndim)``."""
    midpoint = (boxes.bbox_min + boxes.bbox_max) / 2.0
    owner = np.empty(boxes.bbox_min.shape, dtype=np.intp)
    for axis, axis_starts in enumerate(_chunk_starts(chunks)):
        index = np.searchsorted(axis_starts, midpoint[:, axis], side="right") - 1
        owner[:, axis] = np.clip(index, 0, axis_starts.size - 1)
    return owner


def required_depth(
    boxes: InstanceBoxes, owner: NDArray[np.intp], chunks: tuple[tuple[int, ...], ...], rows: NDArray[np.intp]
) -> tuple[int, ...]:
    """Smallest halo per axis around the owner chunk that contains every instance in `rows` completely."""
    depth = []
    for axis, axis_chunks in enumerate(chunks):
        starts = _chunk_starts(chunks)[axis]
        ends = starts + np.asarray(axis_chunks)
        chunk = owner[rows, axis]
        below = starts[chunk] - boxes.bbox_min[rows, axis]
        above = boxes.bbox_max[rows, axis] + 1 - ends[chunk]
        depth.append(int(max(0, below.max(initial=0), above.max(initial=0))))
    return tuple(depth)


def plan_tiles(
    boxes: InstanceBoxes,
    owner: NDArray[np.intp],
    rows: NDArray[np.intp],
    chunks: tuple[tuple[int, ...], ...],
    depth: tuple[int, ...] | None,
) -> list[TilePlan]:
    """
    Group the instances in `rows` by owner chunk, and compute the tile of each chunk.

    The tile is the smallest box that holds the bounding boxes of the owned instances. If `depth`
    is given, the tile is clipped to the owner chunk grown by `depth` on every side; instances that
    do not fit are marked as truncated.
    """
    if rows.size == 0:
        return []
    numblocks = tuple(len(c) for c in chunks)
    starts = _chunk_starts(chunks)
    flat_chunk = np.ravel_multi_index(tuple(owner[rows].T), numblocks)
    order = np.lexsort((boxes.ids[rows], flat_chunk))
    rows = rows[order]
    flat_chunk = flat_chunk[order]
    first = np.flatnonzero(np.r_[True, flat_chunk[1:] != flat_chunk[:-1]])
    last = np.r_[first[1:], rows.size]

    plans = []
    for begin, end in zip(first, last, strict=True):
        owned = rows[begin:end]
        chunk = tuple(int(i) for i in np.unravel_index(flat_chunk[begin], numblocks))
        low = boxes.bbox_min[owned].min(axis=0)
        high = boxes.bbox_max[owned].max(axis=0) + 1
        if depth is not None:
            chunk_low = np.array([starts[a][i] for a, i in enumerate(chunk)]) - np.asarray(depth)
            chunk_high = np.array([starts[a][i] + chunks[a][i] for a, i in enumerate(chunk)]) + np.asarray(depth)
            low = np.maximum(low, chunk_low)
            high = np.minimum(high, chunk_high)
        truncated = np.any(boxes.bbox_min[owned] < low, axis=1) | np.any(boxes.bbox_max[owned] + 1 > high, axis=1)
        tile = tuple(slice(int(lo), int(hi)) for lo, hi in zip(low, high, strict=True))
        plans.append(TilePlan(chunk=chunk, rows=owned, tile=tile, truncated=truncated))
    return plans


def tile_pieces(chunks: tuple[tuple[int, ...], ...], tile: tuple[slice, ...]) -> list[Piece]:
    """
    The pieces of a tile, one per chunk it overlaps.

    Each piece is ``(chunk index, slice within the chunk, slice within the tile)``; the module
    docstring draws an example.
    """
    per_axis = []
    for axis_chunks, tile_slice in zip(chunks, tile, strict=True):
        ends = np.cumsum(axis_chunks)
        starts = ends - np.asarray(axis_chunks)
        first = int(np.searchsorted(ends, tile_slice.start, side="right"))
        last = int(np.searchsorted(starts, tile_slice.stop, side="left"))
        entries = []
        for i in range(first, last):
            low = max(tile_slice.start, int(starts[i]))
            high = min(tile_slice.stop, int(ends[i]))
            entries.append(
                (
                    i,
                    slice(low - int(starts[i]), high - int(starts[i])),
                    slice(low - tile_slice.start, high - tile_slice.start),
                )
            )
        per_axis.append(entries)
    return [
        (
            tuple(e[0] for e in combination),
            tuple(e[1] for e in combination),
            tuple(e[2] for e in combination),
        )
        for combination in itertools.product(*per_axis)
    ]


def assemble_tile(
    shape: tuple[int, ...],
    dtype: np.dtype,
    pieces: Sequence[Piece],
    blocks: Sequence[NDArray],
) -> NDArray:
    """
    Stitch a tile from its pieces, given the blocks of their chunks, one per piece.

    Leading (e.g. channel) axes are copied whole. A tile inside one chunk is a view of its block.
    The module docstring draws an example.
    """
    if len(blocks) == 1:
        _, in_chunk, _ = pieces[0]
        return blocks[0][(Ellipsis, *in_chunk)]
    out = np.empty(shape, dtype=dtype)
    for block, (_, in_chunk, in_tile) in zip(blocks, pieces, strict=True):
        out[(Ellipsis, *in_tile)] = block[(Ellipsis, *in_chunk)]
    return out

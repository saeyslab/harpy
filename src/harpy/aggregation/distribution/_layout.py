"""Owner chunks and tiles for per-instance computations.

One pass over the labels finds the area and bounding box of every instance. Each instance is then
owned by exactly one chunk of the labels array: the chunk that contains the midpoint of its bounding
box. The tile of a chunk is the smallest box that holds the bounding boxes of the instances the chunk
owns: the pixels its tasks take from the labels and from the image. Every owned instance is
complete in it, so a tile can be smaller than its chunk, reach into neighbouring chunks, and overlap
other tiles.

Every chunk that owns instances has exactly one tile, and every tile belongs to exactly one chunk,
whose index names it; a chunk that owns none has no tile. A tile always overlaps its own chunk, as it
holds the midpoints of the bounding boxes of its instances, and can overlap others: those are the
chunks of its pieces.

Dask hands a task each chunk it depends on as one NumPy array, whole. A piece is the part of one
chunk that lies inside a tile: `tile_pieces` says, for each piece, which chunk it comes from,
where it lies within that chunk and where it goes within the tile, and `assemble_tile` copies
each piece from its chunk to its place in the tile. For a mask of 8 × 8 pixels in chunks of
4 × 4, let chunk (0, 0) own one instance, whose bounding box covers rows 2:6 and columns 1:7:
the midpoint of the box, (3.5, 3.5), lies in chunk (0, 0). The tile of chunk (0, 0) is then
rows 2:6 and columns 1:7, and reaches into the three other chunks; its four pieces are A to D:

    columns    0 1 2 3 4 5 6 7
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
piece, and `assemble_tile` returns a view of that chunk. The image is stitched to the same tile from
its own pieces, as it may be chunked differently; its channel axis is copied whole.

Cuts.

The problem. A task takes its pieces out of chunks, but Dask hands a task the whole result of each
task it depends on: to take a strip out of a neighbouring chunk, a tile's task must receive that
whole chunk. Every chunk would then go whole to every tile that reaches into it. With threads, a
chunk stays in memory until the last of those tiles has run; on a cluster, each of those tasks on
another worker receives a copy of the whole chunk.

The remedy. Per chunk, one tile receives the chunk whole: the tile with the largest piece of it,
the first in tile order on ties, usually the chunk's own tile. The largest piece is not cut too: it
is usually most of the chunk, so its copy would cost nearly a whole chunk more and free little. The
pieces that the other tiles need are copied out of the chunk by one small task, the cut of that
chunk. The slices it copies are known before the graph is built, from the bounding boxes of the
instances, and are written into the task; its only input from another task is the chunk, so it can
run as soon as the chunk is read. It returns the copies keyed by tile; each of the other tiles
receives them all and takes its own. One cut per chunk, not one task per piece, keeps the number of
tasks low. `plan_cuts` writes this down as a `ChunkPlan` per chunk; the docstring of `ChunkPlan`
works through a row of three chunks.

What it solves. A chunk is held only until its cut and one tile have run, and the other tiles
receive copies of their strips instead of whole chunks.

The guard. Every tile that uses a cut receives all its copies, not only its own. With instances
large for the chunks, the pieces of a chunk can overlap, and a cut can hold more pixels than its
chunk:

                          chunk 1
                +-------------------------+
      tile 1:   |=========================|   the largest piece: receives the chunk whole
      tile 0:   |=================|           needs 70% of the chunk
      tile 2:           |=================|   needs 70% of the chunk

    the cut holds 140% of the chunk, and tiles 0 and 2 each receive it:
    1 + 1.4 + 1.4 = 3.8 chunks, against 3 if every tile receives the chunk whole

So when the pieces of a cut hold as many pixels as their chunk or more, every tile receives the
chunk whole and the chunk has no cut.
"""

from __future__ import annotations

import itertools
import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

import dask.array as da
import numba
import numpy as np
from numpy.typing import NDArray

from harpy.aggregation._partials import _group_labels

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

    The chunk that owns its instances, those instances, and the tile: the pixels its tasks take.
    """

    chunk: tuple[int, ...]  # the owner chunk, whose index also names the tile
    rows: NDArray[np.intp]  # rows into InstanceBoxes, sorted by instance id
    tile: tuple[slice, ...]  # the tile, as slices of the whole mask
    truncated: NDArray[np.bool_]  # owned instances not complete inside `tile`


@dataclass(frozen=True)
class ChunkPlan:
    """
    What to do with one chunk: which tiles receive it whole, and which slices its cut copies for which other tiles.

    The plan is per chunk because a chunk is what Dask hands a task, and it hands it whole: one chunk is the output
    of one read task. `plan_cuts` makes one plan per chunk that a tile overlaps, keyed by its chunk index. Read a
    plan as: chunk (0, 0) goes whole to tile 0, and its cut copies these slices for tile 1. The module docstring
    says why chunks are cut, and when not (the guard).

    Attributes
    ----------
    whole
        The tiles that receive the chunk whole, by their position in plan order: the tile with the largest piece of
        the chunk; or every tile that needs the chunk, when one tile needs it or the guard applies.
    cut
        Per other tile that needs a piece of the chunk, keyed by its position in plan order as in `whole`, the
        slices of that piece within the chunk. The cut task of the chunk copies them and returns the copies under
        the same keys, and each of these tiles takes its own. Empty when the chunk has no cut task.

    Examples
    --------
    A row of three chunks, with each tile drawn over the columns it covers. A tile is a box set by the instances
    its chunk owns, not by the chunk grid: tile 0 is smaller than its chunk, and tile 1 reaches into both
    neighbours. The plans are keyed by chunk index, here (0, 0) to (0, 2); every number inside a plan is a tile::

        columns   0 1 2 3 | 4 5 6 7 | 8 9 10 11
        chunk     (0, 0)  | (0, 1)  | (0, 2)
        tile 0    x x x   |         |
        tile 1          P | Q Q Q Q | R
        tile 2            |         |   x  x  x

        (0, 0)   ChunkPlan(whole=(0,), cut={1: slices of P})   goes whole to tile 0; its cut copies P for tile 1
        (0, 1)   ChunkPlan(whole=(1,), cut={})                 goes whole to tile 1; no cut
        (0, 2)   ChunkPlan(whole=(2,), cut={1: slices of R})   goes whole to tile 2; its cut copies R for tile 1

    Tile 0 receives chunk (0, 0) whole, all four columns, and takes columns 0 to 2 from it. Tile 1 receives chunk
    (0, 1) whole, which is its piece Q, and takes P and R, the copies under key 1, from the cuts of chunks (0, 0)
    and (0, 2). Every tile that needs a chunk is either in `whole` or a key of `cut`, never both.

    Tile t is the tile of `plans[t]`, the plans of `plan_tiles`, numbered by position, not by chunk: a chunk that
    owns no instance has no tile, so the two numberings differ in general. Here they happen to agree.
    """

    whole: tuple[int, ...]
    cut: dict[int, tuple[slice, ...]]


def _chunk_starts(chunks: tuple[tuple[int, ...], ...]) -> list[NDArray[np.int64]]:
    return [np.r_[0, np.cumsum(c)[:-1]].astype(np.int64) for c in chunks]


@numba.njit(nogil=True, cache=True)
def _boxes_kernel(instance_index, nz, ny, nx, k):  # pragma: no cover (compiled)
    # The smallest and the largest z, y, x of every instance index, both of shape (k, 3), the largest inclusive.
    # The box is updated once per run of equal indices within a row, by the first and the last x of the run:
    # the pixels between them cannot change it.
    low = np.full((k, 3), np.iinfo(np.int64).max)
    high = np.full((k, 3), -1)
    row = 0  # position in `instance_index` of the first pixel of the row
    for z in range(nz):
        for y in range(ny):
            x = 0
            while x < nx:
                instance = instance_index[row + x]
                first = x
                x += 1
                while x < nx and instance_index[row + x] == instance:
                    x += 1
                low[instance, 0] = min(low[instance, 0], z)
                high[instance, 0] = max(high[instance, 0], z)
                low[instance, 1] = min(low[instance, 1], y)
                high[instance, 1] = max(high[instance, 1], y)
                low[instance, 2] = min(low[instance, 2], first)
                high[instance, 2] = max(high[instance, 2], x - 1)
            row += nx
    return low, high


def _chunk_instance_boxes(chunk: NDArray, offset: tuple[int, ...]) -> NDArray[np.int64]:
    """
    Per instance in `chunk`: ``[id, area, min_0..min_n, max_0..max_n]`` in global coordinates.

    `_group_labels` gives the areas and the instance index of every pixel, from which `_boxes_kernel` reads the
    boxes, without sorting the pixels.

    The table is int64, so uint64 ids of 2**63 and more wrap to negative values in it;
    `compute_instance_boxes` casts them back.
    """
    ndim = chunk.ndim
    if not chunk.any():  # only background, or no pixels at all, which `_group_labels` does not take
        return np.empty((0, 2 + 2 * ndim), dtype=np.int64)
    labels, counts, instance_index = _group_labels(chunk)
    # a 2D chunk is one plane of a 3D chunk, whose z is left out of the table
    shape_3d = (1,) * (3 - ndim) + chunk.shape
    low, high = _boxes_kernel(instance_index, *shape_3d, labels.size)
    instances = labels != 0
    out = np.empty((np.count_nonzero(instances), 2 + 2 * ndim), dtype=np.int64)
    out[:, 0] = labels[instances]
    out[:, 1] = counts[instances]
    out[:, 2 : 2 + ndim] = low[instances, 3 - ndim :] + offset
    out[:, 2 + ndim :] = high[instances, 3 - ndim :] + offset
    return out


def _chunk_instance_boxes_in_block(chunk: NDArray, block_info: dict | None = None) -> NDArray[np.object_]:
    """`_chunk_instance_boxes` of one chunk, for `map_blocks`: the table as the one element of an object array."""
    offset = tuple(start for start, _ in block_info[0]["array-location"])
    table = np.empty((1,) * chunk.ndim, dtype=object)
    table[(0,) * chunk.ndim] = _chunk_instance_boxes(chunk, offset)
    return table


def compute_instance_boxes(mask: da.Array) -> InstanceBoxes:
    """One pass over `mask`: the area and bounding box of every non-zero instance."""
    ndim = mask.ndim
    # One array with one element per chunk: the table of that chunk. We do not use a dask.delayed per chunk:
    # dask then goes through the tasks of all chunks once per output, so its overhead grows with the square
    # of the number of chunks. For 10,000 small chunks that took 8 s, against 2 s with map_blocks.
    tables = mask.map_blocks(
        _chunk_instance_boxes_in_block,
        chunks=tuple((1,) * n for n in mask.numblocks),
        dtype=object,
        meta=np.empty((0,) * ndim, dtype=object),
    ).compute()
    # `tables` is a NumPy object array of shape `mask.numblocks`. Each element is the table of one chunk, with
    # one row per instance in that chunk: [id, area, min_0..min_n, max_0..max_n]. The min and max are in
    # coordinates of the whole mask, the max inclusive. An instance that crosses chunks has a row in the table
    # of each of them, for the part inside that chunk: its area there is not its total area. For example, for
    # instances 5 and 7 in a mask of 8 × 8 pixels in chunks of 4 × 4:
    #
    #     columns    0 1 2 3 4 5 6 7
    #               +-------+-------+
    #     row 0     |. . . .|. . . .|
    #         1     |. . . .|. . . 7|        tables[0, 0]   [[5, 6, 2, 1, 3, 3]]
    #         2     |. 5 5 5|5 5 5 7|        tables[0, 1]   [[5, 6, 2, 4, 3, 6],
    #         3     |. 5 5 5|5 5 5 7|                        [7, 3, 1, 7, 3, 7]]
    #               +-------+-------+
    #         4     |. 5 5 5|5 5 5 7|        tables[1, 0]   [[5, 6, 4, 1, 5, 3]]
    #         5     |. 5 5 5|5 5 5 .|        tables[1, 1]   [[5, 6, 4, 4, 5, 6],
    #         6     |. . . .|. . . .|                        [7, 1, 4, 7, 4, 7]]
    #         7     |. . . .|. . . .|
    #               +-------+-------+
    #
    # `table` stacks these rows. The rows of one instance are then merged into one: the sum of the areas, the
    # smallest min and the largest max.
    #
    #     instance 5     area 6 + 6 + 6 + 6 = 24     min (2, 1)     max (5, 6)
    #     instance 7     area 3 + 1 = 4              min (1, 7)     max (4, 7)
    table = np.concatenate(tables.ravel().tolist(), axis=0)
    if table.shape[0] == 0:
        empty = np.empty((0, ndim), dtype=np.int64)
        return InstanceBoxes(np.empty(0, dtype=mask.dtype), np.empty(0, dtype=np.int64), empty, empty)
    # the dtype of the mask undoes the wrap of uint64 ids of 2**63 and more in the int64 table, so that the
    # ids sort by their value
    labels = table[:, 0].astype(mask.dtype)
    order = np.argsort(labels, kind="stable")
    table, labels = table[order], labels[order]
    first = np.flatnonzero(np.r_[True, labels[1:] != labels[:-1]])
    return InstanceBoxes(
        ids=labels[first],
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


def _size(slices: tuple[slice, ...]) -> int:
    return math.prod(s.stop - s.start for s in slices)


def plan_cuts(
    tiles: Sequence[tuple[slice, ...]], chunks: tuple[tuple[int, ...], ...]
) -> dict[tuple[int, ...], ChunkPlan]:
    """
    Plan, per chunk, which tiles receive it whole and which pieces its cut copies for the other tiles.

    The tile with the largest piece of a chunk receives it whole, the first in `tiles` order on ties; the pieces of
    the others go into the cut of the chunk. A chunk that one tile needs has no cut, nor does one whose cut would
    hold as many pixels as the chunk or more (the guard). `ChunkPlan` draws a cut, and the module docstring the guard.

    Parameters
    ----------
    tiles
        The tile of each plan, as slices of the whole array, in plan order.
    chunks
        The spatial chunks of the array: those of the mask, or those of the image without its channel axis.

    Returns
    -------
    A `ChunkPlan` per chunk that a tile overlaps, keyed by its chunk index.
    """
    users: defaultdict[tuple[int, ...], list[tuple[int, tuple[slice, ...]]]] = defaultdict(list)
    for t, tile in enumerate(tiles):
        for chunk, in_chunk, _ in tile_pieces(chunks, tile):
            users[chunk].append((t, in_chunk))  # in tile order
    plans = {}
    for chunk, chunk_users in users.items():
        sizes = [_size(in_chunk) for _, in_chunk in chunk_users]
        largest = sizes.index(max(sizes))  # the first on ties
        others = chunk_users[:largest] + chunk_users[largest + 1 :]
        chunk_size = math.prod(chunks[axis][i] for axis, i in enumerate(chunk))
        if not others or sum(sizes) - sizes[largest] >= chunk_size:  # one tile, or the guard
            plans[chunk] = ChunkPlan(whole=tuple(t for t, _ in chunk_users), cut={})
        else:
            plans[chunk] = ChunkPlan(whole=(chunk_users[largest][0],), cut=dict(others))
    return plans


def assemble_tile(
    shape: tuple[int, ...],
    dtype: np.dtype,
    pieces: Sequence[Piece],
    arrays: Sequence[NDArray],
) -> NDArray:
    """
    Stitch a tile from its pieces, given the arrays of their chunks, one per piece.

    Leading (e.g. channel) axes are copied whole. A tile inside one chunk is a view of that chunk.
    The module docstring draws an example.
    """
    if len(arrays) == 1:
        _, in_chunk, _ = pieces[0]
        return arrays[0][(Ellipsis, *in_chunk)]
    out = np.empty(shape, dtype=dtype)
    for array, (_, in_chunk, in_tile) in zip(arrays, pieces, strict=True):
        out[(Ellipsis, *in_tile)] = array[(Ellipsis, *in_chunk)]
    return out

"""
Draw the figures of the synthetic mask in `docs/development/aggregation.md` and `moments.md`.

Run from the repository root::

    .venv/bin/python docs/development/aggregation_figures.py

It writes three SVG files to `docs/_static/img/`, or to the folder given as the first argument:

- `distribution_aggregator_tiles.svg`: (a) chunks and instances, (b) owner chunks, (c) tiles;
- `distribution_aggregator_pieces.svg`: (d) the pieces of two tiles, (e) the cuts of every chunk;
- `moment_aggregator_chunks.svg`, for `moments.md`: (a) chunks and instances, (b) the parts of the
  instances, one per chunk, (c) the merge of the parts of the long instance.

The owner chunks, tiles, pieces and cuts come from Harpy's own functions in
`harpy.aggregation.distribution._layout`, and the parts and their merge from those of
`harpy.aggregation.moments._aggregator`, so the figures show what the code does. The same mask is
drawn in (f), one task of tile (0, 1), in `distribution_aggregator_task.svg`, but no script for that
figure is in the repository: keep the mask as it is, or redraw (f) too.
"""

from __future__ import annotations

import sys
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path

import dask.array as da
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from numpy.typing import NDArray
from scipy import ndimage

from harpy.aggregation.distribution._layout import (
    ChunkPlan,
    InstanceBoxes,
    TilePlan,
    assign_owner_chunks,
    compute_instance_boxes,
    plan_cuts,
    plan_tiles,
    tile_pieces,
)
from harpy.aggregation.moments._aggregator import _chunk_partial, _merge, _Request

SHAPE = (96, 144)
CHUNK = 48
CHUNKS = ((CHUNK, CHUNK), (CHUNK, CHUNK, CHUNK))
# (id, row, column, radius) of each disc. The ids follow the owner chunks in row-major order, so that the
# instances of tile (0, 1) are 4 to 8, as in (f).
DISCS = (
    (1, 12, 40, 6.5), (2, 14, 12, 7.5), (3, 30, 28, 8.5),
    (4, 24, 50, 7.5), (5, 10, 70, 6.5), (6, 30, 66, 7.5), (7, 20, 90, 8.5), (8, 44, 78, 7.5),
    (9, 14, 118, 7.5), (10, 34, 130, 6.5),
    (11, 50, 20, 6.5), (12, 64, 8, 6.5), (13, 86, 24, 7.5),
    (14, 58, 60, 6.5), (16, 86, 60, 7.5),
    (17, 62, 104, 6.5), (18, 84, 122, 8.5),
)  # fmt: skip
# the long instance, owned by chunk (1, 1), whose tile it stretches into both neighbouring chunks
BAR = (15, slice(70, 75), slice(36, 113))
HIGHLIGHT = {(0, 1): "blue", (1, 1): "orange"}  # the two chunks whose tiles (c) and (d) draw
# moments.md: the color of the part of the long instance in each chunk, and the mean of that part. The
# pixel values of the first drawing were lost; `synthetic_image` gives each part its mean of then.
PARTS = {(1, 0): "blue", (1, 1): "orange", (1, 2): "green"}
PART_MEANS = {(1, 0): 24.8, (1, 1): 37.0, (1, 2): 50.9}

# (fill, outline) of an instance
INSTANCE_COLORS = {
    "gray": ("#c9c9c9", "#8f8f8f"),
    "blue": ("#257de0", "#19579c"),
    "orange": ("#f47230", "#aa4f21"),
    "green": ("#00b894", "#008067"),
}
PALE_COLORS = {
    "gray": ("#e1e1e1", "#b6b6b6"),
    "blue": ("#9cc4f1", "#5b9de7"),
    "orange": ("#fabfa1", "#f69563"),
}
CROSSING = ("#8f8f8f", "#6b6b6b")  # (a): an instance that crosses a chunk border
OUTLINE = "#6b6b6b"  # (a): the outline of every instance
LINE = {"blue": "#257de0", "orange": "#f47230", "green": "#00b894", "gray": "#8f8f8f"}
BACKGROUND = "#f2f2f2"
GRID = "#4d4d4d"
TEXT = "#191919"
KEY = "#666666"
SEPARATOR = "#c9c9c9"
DASHES = (0, (4, 2.5))

WIDTH = 568.8  # points: the width of the page
TOP = 57.6  # points from the top of a figure to the top of its maps: the title and a key of two lines
KEY_LINE = 12.0  # points between the lines of a key
BOTTOM = 36.0  # points below the maps: the labels under them and the footnote
MAP_HEIGHT = 118.8  # points: the maps of (a) to (c)
LABEL_OFFSET = 3  # points between a map and the labels above or below it
GAP = 6  # pixels between the chunks in (d)
# moments.md: smaller maps, to leave room for (c), and room below for its axis
MOMENTS_MAP_HEIGHT = 106.0
MOMENTS_BOTTOM = 47.6
EXTENT = (-0.5, SHAPE[1] - 0.5, SHAPE[0] - 0.5, -0.5)  # a map of the whole mask, in pixels


@dataclass(frozen=True)
class Layout:
    """The synthetic mask, and its owner chunks, tiles and cuts from Harpy's layout functions."""

    mask: NDArray[np.int32]
    boxes: InstanceBoxes
    owner: NDArray[np.intp]  # (i, 2): the owner chunk of every instance
    plans: list[TilePlan]  # one per tile, in plan order
    cuts: dict[tuple[int, ...], ChunkPlan]  # one per chunk


def synthetic_mask() -> NDArray[np.int32]:
    """The mask of every figure on the page: discs, and one long instance, on 96 × 144 pixels."""
    rows, columns = np.mgrid[: SHAPE[0], : SHAPE[1]]
    mask = np.zeros(SHAPE, dtype=np.int32)
    for i, row, column, radius in DISCS:
        mask[(rows - row) ** 2 + (columns - column) ** 2 <= radius**2] = i
    i, row_slice, column_slice = BAR
    mask[row_slice, column_slice] = i
    return mask


def compute_layout(mask: NDArray[np.int32]) -> Layout:
    """Owner chunks, tiles and cuts of `mask` in chunks of 48 × 48, as `DistributionAggregator` plans them."""
    boxes = compute_instance_boxes(da.from_array(mask, chunks=CHUNKS))
    owner = assign_owner_chunks(boxes, CHUNKS)
    plans = plan_tiles(boxes, owner, np.arange(boxes.ids.size), CHUNKS, depth=None)
    cuts = plan_cuts([plan.tile for plan in plans], CHUNKS)
    return Layout(mask, boxes, owner, plans, cuts)


def _chunk_slices(chunk: tuple[int, int]) -> tuple[slice, slice]:
    return tuple(slice(CHUNK * i, CHUNK * (i + 1)) for i in chunk)


def synthetic_image(mask: NDArray[np.int32]) -> NDArray[np.float32]:
    """
    One channel of pixel values for `mask`, of shape ``(1, 96, 144)``.

    Each part of the long instance gets normal noise around its mean in `PART_MEANS`, shifted so that
    the mean is exact; the other pixels are 0, as no figure shows them.
    """
    rng = np.random.default_rng(0)
    image = np.zeros(SHAPE)
    for chunk, mean in PART_MEANS.items():
        part = np.zeros(SHAPE, dtype=bool)
        part[_chunk_slices(chunk)] = mask[_chunk_slices(chunk)] == BAR[0]
        noise = rng.normal(0, 4.5, int(part.sum()))
        image[part] = mean + noise - noise.mean()
    return image[None].astype(np.float32)


@dataclass(frozen=True)
class Part:
    """The pixel values, count and mean of the long instance in one chunk, or of all its pixels."""

    values: NDArray[np.float32]
    count: int
    mean: float


def merge_long_instance(
    mask: NDArray[np.int32], image: NDArray[np.float32]
) -> tuple[dict[tuple[int, int], Part], Part]:
    """
    The parts of the long instance, one per chunk, and their merge, as `MomentAggregator` computes them.

    Each part is the partial result of its chunk, from `_chunk_partial`; `_merge` merges them.
    """
    request = _Request.from_stats(("mean",))
    parts, partials = {}, []
    for chunk in PARTS:
        mask_chunk = mask[_chunk_slices(chunk)]
        image_chunk = image[(slice(None), *_chunk_slices(chunk))]
        # the moments code works on ('z', 'y', 'x') and ('c', 'z', 'y', 'x')
        partial = _chunk_partial(mask_chunk[None], None, request, "numpy", image_chunk[:, None])
        row = int(np.searchsorted(partial.labels, BAR[0]))
        values = image_chunk[0][mask_chunk == BAR[0]]
        parts[chunk] = Part(values, int(partial.counts[row]), float(partial.mean[row, 0]))
        partials.append(partial)
    merged = _merge(*partials)
    row = int(np.searchsorted(merged.labels, BAR[0]))
    values = np.concatenate([part.values for part in parts.values()])
    return parts, Part(values, int(merged.counts[row]), float(merged.mean[row, 0]))


def main(out: Path) -> None:
    """Draw the three figures into `out`."""
    layout = compute_layout(synthetic_mask())
    plt.switch_backend("agg")  # files only, no window
    plt.rcParams.update(
        {
            "font.size": 9,
            "svg.fonttype": "none",  # text stays text: smaller files, and searchable
            "svg.hashsalt": "harpy",  # the same ids in the SVG on every run
        }
    )
    _draw_tiles(layout, out / "distribution_aggregator_tiles.svg")
    _draw_pieces_and_cuts(layout, out / "distribution_aggregator_pieces.svg")
    parts, merged = merge_long_instance(layout.mask, synthetic_image(layout.mask))
    _draw_moments(layout, parts, merged, out / "moment_aggregator_chunks.svg")


def _owner_color(layout: Layout) -> dict[int, str]:
    """The color of every instance id: that of its owner chunk if highlighted, else gray."""
    return {
        int(i): HIGHLIGHT.get(tuple(int(c) for c in chunk), "gray")
        for i, chunk in zip(layout.boxes.ids, layout.owner, strict=True)
    }


def _crossing(layout: Layout) -> set[int]:
    """The ids of the instances whose bounding box crosses a chunk border."""
    low, high = layout.boxes.bbox_min // CHUNK, layout.boxes.bbox_max // CHUNK
    return {int(i) for i in layout.boxes.ids[np.any(low != high, axis=1)]}


def _render(mask: NDArray[np.int32], colors: dict[int, tuple[str, str]]) -> NDArray[np.float64]:
    """An RGB image of `mask`: every instance in its fill color, its inner boundary in its outline color."""
    image = np.empty((*mask.shape, 3))
    image[:] = to_rgb(BACKGROUND)
    for i, (fill, outline) in colors.items():
        instance = mask == i
        boundary = instance & ~ndimage.binary_erosion(instance, border_value=0)
        image[instance] = to_rgb(fill)
        image[boundary] = to_rgb(outline)
    return image


def _axes_at(fig: plt.Figure, left: float, bottom: float, width: float, height: float) -> plt.Axes:
    """Axes at a position in points."""
    fig_width, fig_height = (size * 72 for size in fig.get_size_inches())
    return fig.add_axes((left / fig_width, bottom / fig_height, width / fig_width, height / fig_height))


def _map_axes(fig: plt.Figure, left: float, bottom: float, width: float, height: float) -> plt.Axes:
    """Axes at a position in points, without ticks."""
    ax = _axes_at(fig, left, bottom, width, height)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    return ax


def _title(ax: plt.Axes, title: str, key: tuple[str, ...], left: float = -2, key_lines: int = 2) -> None:
    """
    The title of a panel and the lines of its key, above its axes, from `left` points right of the axes.

    `key_lines` is the most lines in a key of the figure: TOP leaves room for two, and every line more raises the
    titles and keys of all panels by `KEY_LINE`, so that they stay aligned.
    """
    raised = KEY_LINE * (key_lines - 2)
    ax.annotate(
        title,
        (0, 1),
        xycoords="axes fraction",
        xytext=(left, 47 + raised),
        textcoords="offset points",
        fontsize=10.5,
        fontweight="bold",
        color=TEXT,
        va="center",
    )
    for k, line in enumerate(key):
        ax.annotate(
            line,
            (0, 1),
            xycoords="axes fraction",
            xytext=(left, 29.5 + raised - KEY_LINE * k),
            textcoords="offset points",
            color=KEY,
        )


def _label(ax: plt.Axes, text: str, x: float, above: bool, bold: bool = False) -> None:
    """A label above or below a map, centered on `x`, in data coordinates of the axes."""
    ax.annotate(
        text,
        (x, 1 if above else 0),
        xycoords=("data", "axes fraction"),
        xytext=(0, LABEL_OFFSET if above else -LABEL_OFFSET),
        textcoords="offset points",
        ha="center",
        va="bottom" if above else "top",
        color=TEXT if bold else KEY,
        fontweight="bold" if bold else "normal",
    )


def _grid(ax: plt.Axes) -> None:
    """The chunk borders and the frame of a map of the whole mask."""
    height, width = SHAPE
    for row in range(0, height + 1, CHUNK):
        ax.plot([-0.5, width - 0.5], [row - 0.5, row - 0.5], color=GRID, lw=0.8)
    for column in range(0, width + 1, CHUNK):
        ax.plot([column - 0.5, column - 0.5], [-0.5, height - 0.5], color=GRID, lw=0.8)


def _chunk_labels(ax: plt.Axes, bold: Collection[tuple[int, int]] = ()) -> None:
    """The index of every chunk, above the top row and below the bottom row; those in `bold` in bold, black."""
    for row, above in ((0, True), (len(CHUNKS[0]) - 1, False)):
        for column in range(len(CHUNKS[1])):
            chunk = (row, column)
            _label(ax, str(chunk), CHUNK * column + (CHUNK - 1) / 2, above, bold=chunk in bold)


def _box(ax: plt.Axes, low: NDArray, high: NDArray, pad: float = 0.0, **kwargs) -> None:
    """A rectangle around the pixels from `low` to `high`, both inclusive, as (row, column), grown by `pad`."""
    kwargs.setdefault("fill", False)
    ax.add_patch(
        Rectangle(
            (low[1] - 0.5 - pad, low[0] - 0.5 - pad),
            high[1] - low[1] + 1 + 2 * pad,
            high[0] - low[0] + 1 + 2 * pad,
            **kwargs,
        )
    )


def _plan_of(layout: Layout, chunk: tuple[int, int]) -> TilePlan:
    return next(plan for plan in layout.plans if plan.chunk == chunk)


def _draw_chunks_and_instances(ax: plt.Axes, layout: Layout) -> None:
    """(a) of both pages: the chunks and the instances, those that cross a chunk border in dark gray."""
    crossing = _crossing(layout)
    colors = {int(i): (CROSSING[0] if i in crossing else INSTANCE_COLORS["gray"][0], OUTLINE) for i in layout.boxes.ids}
    ax.imshow(_render(layout.mask, colors), extent=EXTENT, interpolation="nearest")
    _grid(ax)
    _chunk_labels(ax)
    _title(ax, "(a) Chunks and instances", ("chunk (row, column)", "dark gray: crosses a chunk border"))


def _draw_tiles(layout: Layout, path: Path) -> None:
    """(a) chunks and instances, (b) owner chunks and (c) tiles, in a row."""
    height = TOP + MAP_HEIGHT + BOTTOM
    fig = plt.figure(figsize=(WIDTH / 72, height / 72))
    map_width = MAP_HEIGHT * SHAPE[1] / SHAPE[0]
    lefts = (4.32, 195.12, 386.64)
    axes = [_map_axes(fig, left, BOTTOM, map_width, MAP_HEIGHT) for left in lefts]
    color_of = _owner_color(layout)
    boxes = layout.boxes
    _draw_chunks_and_instances(axes[0], layout)

    # (b) the owner chunks, with the midpoint of every bounding box
    ax = axes[1]
    colors = {i: INSTANCE_COLORS[color] for i, color in color_of.items()}
    ax.imshow(_render(layout.mask, colors), extent=EXTENT, interpolation="nearest")
    _grid(ax)
    midpoint = (boxes.bbox_min + boxes.bbox_max) / 2
    ax.plot(midpoint[:, 1], midpoint[:, 0], "o", ms=2.2, color=TEXT, mec="none")
    for chunk, color in HIGHLIGHT.items():
        low = np.array(chunk) * CHUNK
        _box(ax, low, low + CHUNK - 1, edgecolor=LINE[color], lw=2, zorder=3)
    _chunk_labels(ax, bold=HIGHLIGHT)
    _title(
        ax,
        "(b) Owner chunks",
        ("dot: midpoint of the bounding box", "color: owned by chunk (0, 1) or (1, 1)"),
    )

    # (c) the tiles of the two highlighted chunks, with the bounding boxes of their instances
    ax = axes[2]
    colors = {i: PALE_COLORS[color] for i, color in color_of.items()}
    ax.imshow(_render(layout.mask, colors), extent=EXTENT, interpolation="nearest")
    _grid(ax)
    for (chunk, color), above in zip(HIGHLIGHT.items(), (True, False), strict=True):
        plan = _plan_of(layout, chunk)
        for row in plan.rows:
            _box(ax, boxes.bbox_min[row], boxes.bbox_max[row], edgecolor=LINE[color], lw=0.9)
        low = np.array([s.start for s in plan.tile])
        high = np.array([s.stop - 1 for s in plan.tile])
        _box(ax, low, high, pad=1, edgecolor=LINE[color], lw=2, linestyle=DASHES, zorder=3)
        _label(ax, f"tile {chunk}", (low[1] + high[1]) / 2, above, bold=True)
    _title(ax, "(c) Tiles", ("dashed: the tile of a chunk", "thin: bounding box of an instance"))

    _footnote(
        fig,
        "Synthetic mask of 96 × 144 pixels in chunks of 48 × 48; owner chunks and tiles from Harpy's own functions.",
    )
    _save(fig, path)


def _exploded(row: float, column: float, chunk: tuple[int, int]) -> tuple[float, float]:
    """Where a position within `chunk` lies in (d), whose chunks lie `GAP` pixels apart."""
    return row + chunk[0] * (CHUNK + GAP), column + chunk[1] * (CHUNK + GAP)


def _draw_pieces_and_cuts(layout: Layout, path: Path) -> None:
    """(d) the pieces of the two tiles of (c), on the mask with a gap at every chunk border; (e) the cuts."""
    map_height = 150.0
    key_lines = 4  # the key of (e)
    height = TOP + KEY_LINE * (key_lines - 2) + map_height + BOTTOM
    fig = plt.figure(figsize=(WIDTH / 72, height / 72))
    n_rows, n_columns = len(CHUNKS[0]), len(CHUNKS[1])
    exploded_shape = (SHAPE[0] + (n_rows - 1) * GAP, SHAPE[1] + (n_columns - 1) * GAP)
    map_width = map_height * exploded_shape[1] / exploded_shape[0]

    # (d) the pieces: every chunk drawn apart, and each piece of a tile as a box in its chunk
    ax = _map_axes(fig, 4.32, BOTTOM, map_width, map_height)
    color_of = _owner_color(layout)
    image = _render(layout.mask, {i: PALE_COLORS[color] for i, color in color_of.items()})
    exploded = np.ones((*exploded_shape, 3))  # white gaps, as the page
    for chunk in np.ndindex(n_rows, n_columns):
        row, column = _exploded(0, 0, chunk)
        exploded[row : row + CHUNK, column : column + CHUNK] = image[
            chunk[0] * CHUNK : (chunk[0] + 1) * CHUNK, chunk[1] * CHUNK : (chunk[1] + 1) * CHUNK
        ]
        ax.add_patch(Rectangle((column - 0.5, row - 0.5), CHUNK, CHUNK, fill=False, edgecolor=GRID, lw=0.8))
    ax.imshow(
        exploded,
        extent=(-0.5, exploded_shape[1] - 0.5, exploded_shape[0] - 0.5, -0.5),
        interpolation="nearest",
    )
    for (chunk, color), above in zip(HIGHLIGHT.items(), (True, False), strict=True):
        plan = _plan_of(layout, chunk)
        pieces = tile_pieces(CHUNKS, plan.tile)
        for piece_chunk, in_chunk, _ in pieces:
            low = _exploded(in_chunk[0].start, in_chunk[1].start, piece_chunk)
            high = _exploded(in_chunk[0].stop - 1, in_chunk[1].stop - 1, piece_chunk)
            _box(
                ax,
                np.array(low),
                np.array(high),
                fill=True,
                facecolor=(*to_rgb(LINE[color]), 0.15),  # a thin piece reads as an area
                edgecolor=LINE[color],
                lw=1.6,
                zorder=3,
            )
        # the middle of the tile's columns, which lie in its own chunk
        center = _exploded(0, (plan.tile[1].start + plan.tile[1].stop - 1) / 2 - chunk[1] * CHUNK, chunk)[1]
        _label(ax, f"tile {chunk}: {len(pieces)} pieces", center, above, bold=True)
    _title(
        ax,
        "(d) Pieces",
        ("gap: a chunk border", "box: a piece, the part of a tile in one chunk"),
        key_lines=key_lines,
    )

    # (e) the cuts: per chunk, the tile that receives it whole, and the pieces its cut copies for other tiles
    left = 4.32 + map_width + 30
    ax = _map_axes(fig, left, BOTTOM, WIDTH - left - 2, map_height)
    _draw_cuts(ax, layout)
    _title(
        ax,
        "(e) Cuts",
        (
            "solid: the chunk, whole, to the tile with its largest piece",
            "diamond: a cut, one task that copies pieces for other tiles",
            "dashed: a piece, from the cut to the tile that needs it",
            "no cut: no other tile needs a piece of the chunk",
        ),
        key_lines=key_lines,
    )

    _footnote(fig, "The synthetic mask of (a) to (c); pieces and cuts from Harpy's own functions.")
    _save(fig, path)


def _draw_cuts(ax: plt.Axes, layout: Layout) -> None:
    """A graph from the chunks, through their cuts, to the tiles."""
    chunks = list(np.ndindex(len(CHUNKS[0]), len(CHUNKS[1])))
    tiles = [plan.chunk for plan in layout.plans]  # a tile is named after its chunk
    row_of_chunk = {chunk: r for r, chunk in enumerate(chunks)}
    row_of_tile = {t: chunks.index(chunk) for t, chunk in enumerate(tiles)}
    color_of_tile = {t: HIGHLIGHT.get(chunk, "gray") for t, chunk in enumerate(tiles)}
    ax.set_xlim(0, 1)
    ax.set_ylim(len(chunks) - 0.35, -0.65)  # as much room above the first row as below the last
    chunk_x, cut_x, tile_x = 0.11, 0.44, 0.87
    half_width, half_height = 0.11, 0.26
    cut_offset = 0.45  # a cut lies below the row of its chunk

    for chunk, r in row_of_chunk.items():
        ax.add_patch(
            FancyBboxPatch(
                (chunk_x - half_width, r - half_height),
                2 * half_width,
                2 * half_height,
                boxstyle="round,pad=0,rounding_size=0.03",
                facecolor=BACKGROUND,
                edgecolor=GRID,
                lw=0.8,
            )
        )
        ax.text(chunk_x, r, f"chunk {chunk}", ha="center", va="center", color=TEXT)
    for t, chunk in enumerate(tiles):
        r, color = row_of_tile[t], color_of_tile[t]
        ax.add_patch(
            Rectangle(
                (tile_x - half_width + 0.01, r - half_height),
                2 * half_width - 0.02,
                2 * half_height,
                facecolor="white",
                edgecolor=LINE[color],
                lw=1.5,
                linestyle=DASHES,
            )
        )
        bold = chunk in HIGHLIGHT
        ax.text(
            tile_x, r, f"tile {chunk}", ha="center", va="center", color=TEXT, fontweight="bold" if bold else "normal"
        )

    def arrow(start, end, color, **kwargs):
        ax.add_patch(
            FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=7, color=color, shrinkA=0, shrinkB=0, **kwargs)
        )

    for chunk, plan in layout.cuts.items():
        r = row_of_chunk[chunk]
        for t in plan.whole:
            color = LINE[color_of_tile[t]]
            arrow((chunk_x + half_width, r), (tile_x - half_width, row_of_tile[t]), color, lw=1.6)
        if not plan.cut:
            # beside the chunk, where the arrow to its cut would start
            ax.text(chunk_x + half_width + 0.015, r + 0.3, "no cut", ha="left", va="center", color=KEY, fontsize=8)
            continue
        cut = (cut_x, r + cut_offset)
        arrow((chunk_x + half_width, r + 0.15), (cut_x - 0.02, r + cut_offset), GRID, lw=0.8)
        ax.plot(cut[0], cut[1], marker="D", ms=5, color=GRID, zorder=4)
        for t in plan.cut:
            color = LINE[color_of_tile[t]]
            arrow(cut, (tile_x - half_width, row_of_tile[t] + 0.12), color, lw=1.2, linestyle=(0, (3, 2)))


def _draw_moments(layout: Layout, parts: dict[tuple[int, int], Part], merged: Part, path: Path) -> None:
    """moments.md: (a) chunks and instances, (b) the parts, one per chunk, (c) the merge of the long instance."""
    height = TOP + MOMENTS_MAP_HEIGHT + MOMENTS_BOTTOM
    fig = plt.figure(figsize=(WIDTH / 72, height / 72))
    map_width = MOMENTS_MAP_HEIGHT * SHAPE[1] / SHAPE[0]
    _draw_chunks_and_instances(_map_axes(fig, 4.32, MOMENTS_BOTTOM, map_width, MOMENTS_MAP_HEIGHT), layout)

    # (b) each chunk sees only its own pixels: a white gap at every chunk border, the instances that cross one
    # in dark gray, and the parts of the long instance in the color of their chunk, each with its own outline
    ax = _map_axes(fig, 4.32 + map_width + 15.12, MOMENTS_BOTTOM, map_width, MOMENTS_MAP_HEIGHT)
    crossing = _crossing(layout) - {BAR[0]}
    colors = {int(i): CROSSING if i in crossing else PALE_COLORS["gray"] for i in layout.boxes.ids if i != BAR[0]}
    parts_mask = layout.mask.copy()
    for k, (chunk, color) in enumerate(PARTS.items()):
        part_id = int(layout.boxes.ids.max()) + 1 + k
        in_chunk = parts_mask[_chunk_slices(chunk)]  # a view
        in_chunk[in_chunk == BAR[0]] = part_id
        colors[part_id] = INSTANCE_COLORS[color]
    ax.imshow(_render(parts_mask, colors), extent=EXTENT, interpolation="nearest")
    ax.add_patch(Rectangle((-0.5, -0.5), SHAPE[1], SHAPE[0], fill=False, edgecolor=GRID, lw=1))
    for column in range(CHUNK, SHAPE[1], CHUNK):
        for color, lw in (("white", 4), (GRID, 1)):
            ax.plot([column - 0.5, column - 0.5], [-0.5, SHAPE[0] - 0.5], color=color, lw=lw)
    for row in range(CHUNK, SHAPE[0], CHUNK):
        for color, lw in (("white", 4), (GRID, 1)):
            ax.plot([-0.5, SHAPE[1] - 0.5], [row - 0.5, row - 0.5], color=color, lw=lw)
    _chunk_labels(ax, bold=PARTS)
    _title(ax, "(b) Parts, one per chunk", ("each chunk sees only its own pixels", "color: parts of the long instance"))

    # (c) the pixel values of each part as dots, one row per part with its mean, and all of them with the merged mean
    left = 392.95
    ax = _axes_at(fig, left, MOMENTS_BOTTOM, WIDTH - left - 5.69, MOMENTS_MAP_HEIGHT)
    rng = np.random.default_rng(1)  # the vertical jitter of the dots
    merged_row = len(parts) + 0.35
    for row, (chunk, part) in enumerate(parts.items()):
        for y in (row, merged_row):
            jitter = rng.uniform(-0.22, 0.22, part.values.size)
            ax.plot(part.values, y + jitter, "o", ms=2.24, color=LINE[PARTS[chunk]], alpha=0.75, mec="none")
        _mean_line(ax, part.mean, row)
    _mean_line(ax, merged.mean, merged_row, bold=True)
    ax.axhline(len(parts) - 0.4, color=SEPARATOR, lw=1)
    labels = [f"{chunk}\n{part.count} px" for chunk, part in parts.items()] + [f"merged\n{merged.count} px"]
    ax.set_yticks([*range(len(parts)), merged_row], labels=labels)
    for label in ax.get_yticklabels():
        label.set_multialignment("right")
    ax.set_ylim(len(parts) + 0.95, -0.75)
    ax.tick_params(axis="y", length=0, pad=3, labelcolor=KEY)
    ax.tick_params(axis="x", color=KEY, width=0.8, length=3.5, labelcolor=KEY)
    ax.set_xlabel("pixel value", color=KEY)
    for side in ("left", "top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(LINE["gray"])
    ax.spines["bottom"].set_linewidth(0.8)
    _title(
        ax,
        "(c) Merging the long instance",
        ("dots: pixel values; line: the mean", "merged: counts add, means weighted by count"),
        left=350.29 - left,
    )

    _footnote(
        fig,
        "Synthetic mask (96 × 144 pixels, chunks of 48 × 48) and pixel values; "
        "parts and merge from Harpy's own functions.",
    )
    _save(fig, path)


def _mean_line(ax: plt.Axes, mean: float, row: float, bold: bool = False) -> None:
    """A vertical line at `mean` across a row of dots, with the mean above it."""
    ax.plot([mean, mean], [row - 0.34, row + 0.34], color=TEXT, lw=2)
    ax.annotate(
        f"{mean:.1f}",
        (mean, row - 0.34),
        xytext=(0, 3),
        textcoords="offset points",
        ha="center",
        va="baseline",
        color=TEXT,
        fontweight="bold" if bold else "normal",
    )


def _footnote(fig: plt.Figure, text: str) -> None:
    fig.text(4.32 / WIDTH, 3 / (fig.get_size_inches()[1] * 72), text, color=KEY, va="bottom")


def _save(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, dpi=200, metadata={"Date": None})  # no date: the file changes only with the figure
    plt.close(fig)
    # Some lines of path data end in a space, which the trailing-whitespace hook strips: strip it here, so that
    # a new run writes the files as the hook leaves them.
    lines = path.read_text().splitlines()
    path.write_text("\n".join(line.rstrip() for line in lines) + "\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parents[1] / "_static" / "img")

# How `DistributionAggregator` works

% The two figures below were drawn on 2026-12-22 from the code at commit 3af6e874, with Harpy's
% own layout and statistics functions (compute_instance_boxes, assign_owner_chunks, plan_tiles,
% _group_tile, sort_by_instance, instance_quantiles) on a synthetic mask and synthetic pixel
% values; the first was redrawn on 2026-12-23 with the terms owner chunk and tile. They are 7.9
% inches wide, the width of the page column, with text of at least 9 pt, so that it shows at 12 px.
% No script in the repository draws them: redraw them by hand when the ownership of instances, the
% tiles or the sort per instance change.

% The walkthrough in the last section was run through the functions it names on 2026-12-23: every
% number in it is one they returned. Update it when one of those steps changes.

{class}`~harpy.aggregation.DistributionAggregator` computes the median, quantiles, interquartile
range (IQR) and median absolute deviation (MAD) of the pixel intensities of every instance in a
labels mask, out of core, with Dask. A sum or a mean can be merged from per-chunk partial results,
as {class}`~harpy.aggregation.MomentAggregator` does, but a quantile needs all pixel values of an
instance at once. The aggregator therefore gives every instance to exactly one chunk of the mask,
and computes the instances of each chunk from a box of pixels that holds all of them: the tile of
that chunk.

The page uses three terms:

- **Chunk**: a block of the mask, as Dask stores and loads it. The image may be chunked
  differently.
- **Owner chunk** of an instance: the chunk that holds the midpoint of its bounding box. Every
  instance has one, and the tile of that chunk computes its statistics.
- **Tile** of a chunk: the box of pixels its tasks cut out of the mask and out of the image, the
  smallest box that holds the bounding boxes of the instances the chunk owns. A tile can be smaller
  than its chunk, reach into neighbouring chunks, and overlap other tiles. A task receives every
  chunk its tile overlaps, whole, and stitches the tile from them. A tile is named after its chunk:
  tile (0, 1) is the tile of chunk (0, 1). In the code it is `TilePlan.region`, in coordinates of
  the whole mask.

The code is in `src/harpy/aggregation/distribution/`: `_layout.py` computes the bounding boxes,
owner chunks and tiles of (b) and (c), `_aggregator.py` builds the Dask graph and its tasks,
and `_order_statistics.py` computes the statistics of one task (d); its module docstring describes
the sort and how each statistic is read from it. The last section follows one small mask through
these functions.

## From chunks to tasks

```{figure} /_static/img/distribution_aggregator_tiles.svg
:alt: Three panels on a small labels mask in six chunks. (a) The chunks and the instances, some of which cross a chunk border. (b) Each instance colored by its owner chunk, the chunk that holds the midpoint of its bounding box, for two chunks. (c) The tiles of those two chunks, boxes around the bounding boxes of the instances they own, one stretched by a long instance.
:width: 100%

From chunks to tiles, on a synthetic mask of 96 × 144 pixels in chunks of 48 × 48.
```

**Chunks and instances (a).** An instance that crosses a chunk border has pixels in more than one
chunk, so no chunk alone holds all of them.

**Owner chunks (b).** One pass over the mask finds the area and bounding box of every instance. It
runs when statistics are first requested, and the aggregator keeps its result. Each instance is
then owned by one chunk: the chunk that holds the midpoint of its bounding box.

**Tiles (c).** The tile of a chunk is the smallest box that holds the bounding boxes of the
instances the chunk owns. It extends beyond the chunk exactly as far as those instances do, so every
owned instance is complete, whatever the chunk size. A long instance stretches the tile of its
chunk, as for tile (1, 1), into both neighbouring chunks; for labels whose instances are scattered
over the image, such as pixel clusters, a tile can be the whole image.

- With `depth`, a tile is clipped to its chunk grown by `depth` pixels on every side. An instance
  that then does not fit uses only its pixels inside, and
  {attr}`~harpy.aggregation.DistributionAggregator.instance_table` marks it as truncated.
- With `index`, a chunk gets a tile for the requested instances it owns only, so its tile covers
  only those, and a chunk that owns none gets no tile and no tasks.

```{figure} /_static/img/distribution_aggregator_task.svg
:alt: The sorted pixel values of the five instances of tile (0, 1) in one channel, side by side, with the positions of q0.25, the median and q0.75; below, the sorted deviations of each instance from its median, whose median is the MAD.
:width: 100%

One task of tile (0, 1), in one channel, on synthetic pixel values.
```

**One task (d).** One task per tile groups the mask in the tile: it finds the pixels of each owned
instance, once for all channels. Then one task per tile and chunk of channels gathers
the pixel values of the owned instances and sorts them per instance, in one vectorized sort for
all of them. The median and the quantiles are read at their positions in the sorted values, with
linear interpolation as {func}`numpy.quantile`; the IQR is `q0.75 - q0.25` from the same sort. The
MAD sorts the absolute deviations from the median a second time. NaN pixels sort after the valid
values of their instance, and are counted, so that `nan_policy` can be applied.

The peak memory of each task is in the Notes of
{class}`~harpy.aggregation.DistributionAggregator`. The chunking of the image along `c` sets how
many channels one task loads.

## Collecting the results

Each statistics task returns a block of its owned instances × the channels of its chunk × the
statistics. The blocks of all tiles are stacked along the instances, per chunk of channels, and the
chunks of channels are joined along the channels, into one array of instances × channels ×
statistics.

{meth}`~harpy.aggregation.DistributionAggregator.aggregate_stats` computes that array, sorts its
rows by instance id, applies `nan_policy` and returns one DataFrame per statistic.
{meth}`~harpy.aggregation.DistributionAggregator.aggregate_stats_lazy` returns the array without
computing it, with the instance ids in tile order; each task applies `nan_policy` when the array
is computed.

```mermaid
flowchart TD
    call(["aggregate_stats or<br/>aggregate_stats_lazy"]) --> spec["Quantiles to read: the median is q0.5,<br/>the IQR needs q0.25 and q0.75"]
    spec --> boxes["Bounding box of every instance:<br/>one pass over the mask, computed now"]
    boxes --> owners["Owner chunk of every instance:<br/>the chunk with its box's midpoint"]
    owners --> plans["Per owner chunk: the instances<br/>it owns and its tile"]
    plans --> tasks
    subgraph tasks ["Dask graph (lazy)"]
        direction LR
        group["Per tile:<br/>group the tile<br/>of the mask"] --> stats["Per tile and channel chunk:<br/>sort per instance, read the<br/>quantiles (MAD: sort again).<br/>A block of instances ×<br/>channels × statistics"]
        stats --> rows["Stack the blocks<br/>of all tiles along<br/>the instances"]
        rows --> array["Join the<br/>channel chunks<br/>along the channels"]
    end
    tasks -- "aggregate_stats" --> compute["Compute, and sort<br/>the rows by instance id"]
    tasks -- "aggregate_stats_lazy" --> lazy(["Instance ids in tile order,<br/>the lazy array and the names.<br/>Each task applies nan_policy"])
    compute --> policy{"nan_policy, for<br/>instances with NaN<br/>pixels in a channel"}
    policy -- "propagate (default)" --> propagate["NaN in that channel,<br/>and a warning"]
    policy -- "omit" --> omit["Values over the other<br/>pixels, and an info message"]
    policy -- "raise" --> error[/"ValueError"/]
    propagate --> frames(["One DataFrame per statistic:<br/>a row per instance,<br/>a column per channel"])
    omit --> frames
```

## The steps in the code, on one small mask

This section follows a mask of 4 × 8 pixels in two chunks of 4 × 4 through the functions of
`src/harpy/aggregation/distribution/`, with the values they return.

| Step                                                                                  | Function                                                     | Runs                                  | Reads     |
| ------------------------------------------------------------------------------------- | ------------------------------------------------------------ | ------------------------------------- | --------- |
| 1. The bounding box of every instance                                                 | `_layout.compute_instance_boxes`                             | once, one pass over the mask          | the mask  |
| 2. The owner chunk of every instance: the chunk with the midpoint of its box (b)      | `_layout.assign_owner_chunks`                                | once                                  |           |
| 3. Per owner chunk, the instances it owns and its tile (c)                            | `_layout.plan_tiles`                                         | once                                  |           |
| 4. Which pixels of the tile belong to which owned instance (d)                        | `_aggregator._group_tile`                                    | a task per tile                       | the mask  |
| 5. Gather the values of those pixels, sort them per instance, read the statistics (d) | `_aggregator._tile_statistics`                               | a task per tile and chunk of channels | the image |
| 6. Stack the results of all tiles                                                     | the end of `_aggregator.DistributionAggregator._build_graph` | once                                  |           |

The whole mask: 4 × 8 pixels, stored as two chunks of 4 × 4, with three instances. Instance 7
crosses the border between the chunks.

```text
            chunk (0, 0)   │  chunk (0, 1)
  column    0  1  2  3     │  4  5  6  7
  row 0     4  4  0  0     │  9  9  9  0          0 = background
  row 1     4  4  7  7     │  7  9  9  0
  row 2     0  0  7  7     │  7  0  0  0
  row 3     0  0  0  0     │  0  0  0  0
```

**Steps 1 to 3: which chunk owns each instance, and the tile of each chunk.**

| Instance | Bounding box (rows, columns) | Midpoint   | Owner chunk                                   |
| -------- | ---------------------------- | ---------- | --------------------------------------------- |
| 4        | 0–1, 0–1                     | (0.5, 0.5) | (0, 0)                                        |
| 7        | 1–2, 2–4                     | (1.5, 3)   | (0, 0), although it crosses into chunk (0, 1) |
| 9        | 0–1, 4–6                     | (0.5, 5)   | (0, 1)                                        |

The tile of each chunk is the union of the bounding boxes of the instances it owns. Drawn on the
whole mask, with the pixels outside the tile left blank:

```text
tile (0, 0): rows 0–2, columns 0–4          blank: outside the tile

            chunk (0, 0)   │  chunk (0, 1)
  column    0  1  2  3     │  4  5  6  7
  row 0     4  4  0  0     │  9
  row 1     4  4  7  7     │  7
  row 2     0  0  7  7     │  7
  row 3                    │

tile (0, 1): rows 0–1, columns 4–6

            chunk (0, 0)   │  chunk (0, 1)
  column    0  1  2  3     │  4  5  6  7
  row 0                    │  9  9  9
  row 1                    │  7  9  9
  row 2                    │
  row 3                    │
```

Tile (0, 0) leaves out row 3, which none of its instances reaches, and takes column 4 from chunk
(0, 1), so that instance 7 is complete. Tile (0, 1) holds a pixel of instance 7, at row 1, column
4, which its chunk does not own. The two tiles overlap in rows 0–1 of column 4. `plan_tiles` sorts
the instances of each tile by id, so `owned_ids` is `[4, 7]` for tile (0, 0).

**Step 4: `_group_tile` for tile (0, 0).** Step 4 is the only step that reads the mask. It cuts the
mask to the tile, from both chunks, and finds the positions of the owned pixels and the instance
each belongs to; step 5 uses those positions on the image cut to the same tile. The mask in the
tile is flattened row by row. A binary search (`np.searchsorted`) gives each label a
`candidate_index`, the index where the label would fit in `owned_ids`: 0 for labels up to 4, 1 for
5 to 7, and 2 above 7, clipped to 1, the last index. A pixel is owned when the id at that index is
its label:

```text
the mask in tile (0, 0):

  4  4  0  0  9      ← instance 9 is owned by chunk (0, 1)
  4  4  7  7  7
  0  0  7  7  7

  position          0  1  2  3  4    5  6  7  8  9    10 11 12 13 14
  label             4  4  0  0  9    4  4  7  7  7     0  0  7  7  7
  candidate_index   0  0  0  0  1    0  0  1  1  1     0  0  1  1  1
  owned_ids[...]    4  4  4  4  7    4  4  7  7  7     4  4  7  7  7
  same as label?    ✓  ✓  ✗  ✗  ✗    ✓  ✓  ✓  ✓  ✓     ✗  ✗  ✓  ✓  ✓

  pixel_positions = [0, 1, 5, 6, 7, 8, 9, 12, 13, 14]
  instance_index  = [0, 0, 0, 0, 1, 1, 1,  1,  1,  1]     0 is instance 4,
  counts          = [4, 6]                                1 is instance 7
```

- The check drops the two kinds of pixels a tile holds that are not its own: the background (0 is
  not 4), and instances owned by another chunk (9 is not 7). So every instance is counted once, by
  one tile.
- `_group_tile` runs once per tile. `_build_graph` gives its result to the `_tile_statistics` task of
  every chunk of channels, so a tile with 40 channels in 4 chunks has one `_group_tile` task and four
  `_tile_statistics` tasks.

**Step 5: `_tile_statistics` for tile (0, 0), in one channel.** The image is cut to the same tile
and flattened in the same order, so `pixel_positions` index it too. The values are sorted per
instance with `sort_by_instance`, and `compute_instance_stats` reads the statistics from the sorted
values, as the module docstring of `_order_statistics.py` describes:

```text
the image in tile (0, 0):       flattened in the same order:

  10 12  1  2 99                10 12 1 2 99 | 11 13 20 25 21 | 3 4 22 30 24
  11 13 20 25 21
   3  4 22 30 24

  values = image[pixel_positions] → [10, 12, 11, 13,  20, 25, 21, 22, 30, 24]
  sort_by_instance                → [10, 11, 12, 13 | 20, 21, 22, 24, 25, 30]
  compute_instance_stats          → median 11.5 (instance 4), 23 (instance 7)
```

The value 99, at position 4, belongs to instance 9 and is not gathered.

**Steps 4 and 5 for tile (0, 1).** The same two tasks for the other tile. Its mask holds a pixel of
instance 7, at row 1, column 4, which chunk (0, 0) owns. The search drops that pixel, so its value
21 is used only by tile (0, 0), for the median of instance 7.

```text
the mask in tile (0, 1):

  9  9  9
  7  9  9      ← instance 7 is owned by chunk (0, 0)

  position          0  1  2    3  4  5
  label             9  9  9    7  9  9
  candidate_index   0  0  0    0  0  0
  owned_ids[...]    9  9  9    9  9  9
  same as label?    ✓  ✓  ✓    ✗  ✓  ✓

  pixel_positions = [0, 1, 2, 4, 5]
  instance_index  = [0, 0, 0, 0, 0]     0 is instance 9
  counts          = [5]
```

`owned_ids` is `[9]` here, so `candidate_index` is 0 for every label up to 9. The pixel at position
3 has label 7, so it also gets `candidate_index` 0, but `owned_ids[0]` is 9, not 7. The pixel is
dropped, and 3 is missing from `pixel_positions`.

```text
the image in tile (0, 1):       flattened in the same order:

  99 98 97                      99 98 97 | 21 96 95
  21 96 95

  values = image[pixel_positions] → [99, 98, 97, 96, 95]
  sort_by_instance                → [95, 96, 97, 98, 99]
  compute_instance_stats          → median 97 (instance 9)
```

**Step 6: collecting the results.** The blocks of the two tiles are stacked along the instances:
instances 4, 7 and 9 get the medians 11.5, 23 and 97, as `aggregate_stats(stats_funcs="median")`
returns them.

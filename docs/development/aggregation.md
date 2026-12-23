# How `DistributionAggregator` works

% The two figures below were drawn on 2026-12-22 from the code at commit 3af6e874, with Harpy's
% own layout and statistics functions (compute_instance_boxes, assign_owner_tiles, plan_tiles,
% _group_tile, sort_by_instance, instance_quantiles) on a synthetic mask and synthetic pixel
% values. They are 7.9 inches wide, the width of the page column, with text of at least 9 pt, so
% that it shows at 12 px. No script in the repository draws them: redraw them by hand when the
% ownership of instances, the read regions or the sort per instance change.

% The walkthrough in the last section was run through the functions it names on 2026-12-23: every
% number in it is one they returned. Update it when one of those steps changes.

{class}`~harpy.aggregation.DistributionAggregator` computes the median, quantiles, interquartile
range (IQR) and median absolute deviation (MAD) of the pixel intensities of every instance in a
labels mask, out of core, with Dask. A sum or a mean can be merged from per-chunk partial results,
as {class}`~harpy.aggregation.MomentAggregator` does, but a quantile needs all pixel values of an
instance at once. The aggregator therefore gives every instance to exactly one tile, a chunk of the
mask, and lets that tile read all of the instance's pixels.

The code is in `src/harpy/aggregation/distribution/`: `_layout.py` computes the bounding boxes,
owner tiles and read regions of (b) and (c), `_aggregator.py` builds the Dask graph and its tasks,
and `_order_statistics.py` computes the statistics of one task (d); its module docstring describes
the sort and how each statistic is read from it. The last section follows one small mask through
these functions.

## From chunks to tasks

```{figure} /_static/img/distribution_aggregator_tiles.svg
:alt: Three panels on a small labels mask in six chunks. (a) The chunks and the instances, some of which cross a chunk border. (b) Each instance colored by the chunk that holds the midpoint of its bounding box, for two tiles. (c) The read region of those two tiles, a box around the bounding boxes of the instances they own, one stretched by a long instance.
:width: 100%

From chunks to read regions, on a synthetic mask of 96 × 144 pixels in chunks of 48 × 48.
```

**Chunks and instances (a).** The chunks of the mask are the tiles. An instance that crosses a
chunk border has pixels in more than one chunk, so no chunk alone holds all of them.

**Owner tiles (b).** One pass over the mask finds the area and bounding box of every instance. It
runs when statistics are first requested, and the aggregator keeps its result. Each instance is
then owned by one tile: the chunk that holds the midpoint of its bounding box.

**Read regions (c).** A tile reads the smallest box that holds the bounding boxes of the instances
it owns: its read region. The read region extends beyond the chunk exactly as far as those
instances do, so every owned instance is complete, whatever the chunk size. A long instance
stretches the read region of its tile, as for tile (1, 1), into both neighbouring chunks; for
labels whose instances are scattered over the image, such as pixel clusters, a read region can be
the whole image.

- With `depth`, the read region is clipped to the tile grown by `depth` pixels on every side. An
  instance that then does not fit uses only its pixels inside, and
  {attr}`~harpy.aggregation.DistributionAggregator.instance_table` marks it as truncated.
- With `index`, a tile plans only the requested instances it owns, so its read region covers only
  those, and a tile that owns none gets no tasks.

```{figure} /_static/img/distribution_aggregator_task.svg
:alt: The sorted pixel values of the five instances of tile (0, 1) in one channel, side by side, with the positions of q0.25, the median and q0.75; below, the sorted deviations of each instance from its median, whose median is the MAD.
:width: 100%

One task of tile (0, 1), in one channel, on synthetic pixel values.
```

**One task (d).** One task per tile groups the read region of the mask: it finds the pixels of
each owned instance, once for all channels. Then one task per tile and chunk of channels gathers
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
    boxes --> owners["Owner tile of every instance:<br/>the chunk with its box's midpoint"]
    owners --> plans["Per tile: the instances it owns<br/>and its read region"]
    plans --> tasks
    subgraph tasks ["Dask graph (lazy)"]
        direction LR
        group["Per tile:<br/>group the read<br/>region of the mask"] --> stats["Per tile and channel chunk:<br/>sort per instance, read the<br/>quantiles (MAD: sort again).<br/>A block of instances ×<br/>channels × statistics"]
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
| 2. The owner tile of every instance: the chunk with the midpoint of its box (b)       | `_layout.assign_owner_tiles`                                 | once                                  |           |
| 3. Per tile, the instances it owns and its read region (c)                            | `_layout.plan_tiles`                                         | once                                  |           |
| 4. Which pixels of the read region belong to which owned instance (d)                 | `_aggregator._group_tile`                                    | a task per tile                       | the mask  |
| 5. Gather the values of those pixels, sort them per instance, read the statistics (d) | `_aggregator._tile_statistics`                               | a task per tile and chunk of channels | the image |
| 6. Stack the results of all tiles                                                     | the end of `_aggregator.DistributionAggregator._build_graph` | once                                  |           |

Step 4 is the only place where the statistics read the mask. It turns the read region of the mask
into the positions of the owned pixels and the instance each belongs to; the later steps work on
those.

```text
            chunk (0, 0)   │  chunk (0, 1)
  column    0  1  2  3     │  4  5  6  7
  row 0     4  4  ·  ·     │  9  9  9  ·          · = background (0)
  row 1     4  4  7  7     │  7  9  9  ·
  row 2     ·  ·  7  7     │  7  ·  ·  ·
  row 3     ·  ·  ·  ·     │  ·  ·  ·  ·
```

**Steps 1 to 3: who owns what, and what each tile reads.**

| Instance | Bounding box (rows, columns) | Midpoint   | Owner tile                                    |
| -------- | ---------------------------- | ---------- | --------------------------------------------- |
| 4        | 0–1, 0–1                     | (0.5, 0.5) | (0, 0)                                        |
| 7        | 1–2, 2–4                     | (1.5, 3)   | (0, 0), although it crosses into chunk (0, 1) |
| 9        | 0–1, 4–6                     | (0.5, 5)   | (0, 1)                                        |

Tile (0, 0) owns instances 4 and 7. Its read region is the union of their bounding boxes, rows 0–2
and columns 0–4: one column more than its chunk, so that instance 7 is complete. Tile (0, 1) owns
instance 9 and reads rows 0–1 and columns 4–6. `plan_tiles` sorts the instances of each tile by id,
so `owned_ids` is `[4, 7]` for tile (0, 0).

**Step 4: `_group_tile` for tile (0, 0).** The read region is stitched from both chunks and
flattened row by row. A binary search (`np.searchsorted`) gives, for each label, the position where
it would fit in `owned_ids`: 0 for labels up to 4, 1 for 5 to 7, and 2 above 7, clipped to 1, the
last position. A pixel is owned when the id at that position is its label:

```text
read region of the mask:

  4  4  ·  ·  9      ← instance 9 is owned by tile (0, 1)
  4  4  7  7  7
  ·  ·  7  7  7

  position          0  1  2  3  4    5  6  7  8  9    10 11 12 13 14
  label             4  4  0  0  9    4  4  7  7  7     0  0  7  7  7
  candidate_index   0  0  0  0  1    0  0  1  1  1     0  0  1  1  1
  owned_ids[...]    4  4  4  4  7    4  4  7  7  7     4  4  7  7  7
  same as label?    ✓  ✓  ✗  ✗  ✗    ✓  ✓  ✓  ✓  ✓     ✗  ✗  ✓  ✓  ✓

  pixel_positions = [0, 1, 5, 6, 7, 8, 9, 12, 13, 14]
  instance_index  = [0, 0, 0, 0, 1, 1, 1,  1,  1,  1]     0 is instance 4,
  counts          = [4, 6]                                1 is instance 7
```

- The check drops the two kinds of pixels a read region holds that are not its own: the background
  (0 is not 4), and instances owned by another tile (9 is not 7). So every instance is counted once,
  by one tile.
- `_group_tile` runs once per tile. `_build_graph` gives its result to the `_tile_statistics` task of
  every chunk of channels, so a tile with 40 channels in 4 chunks has one `_group_tile` task and four
  `_tile_statistics` tasks.

**Step 5: `_tile_statistics` for tile (0, 0), in one channel.** The image is cut to the same read
region and flattened in the same order, so `pixel_positions` index it too. The values are sorted per
instance with `sort_by_instance`, and `compute_instance_stats` reads the statistics from the sorted
values, as the module docstring of `_order_statistics.py` describes:

```text
read region of the image:       flattened in the same order:

  10 12  1  2 99                10 12 1 2 99 | 11 13 20 25 21 | 3 4 22 30 24
  11 13 20 25 21
   3  4 22 30 24

  values = image[pixel_positions] → [10, 12, 11, 13,  20, 25, 21, 22, 30, 24]
  sort_by_instance                → [10, 11, 12, 13 | 20, 21, 22, 24, 25, 30]
  compute_instance_stats          → median 11.5 (instance 4), 23 (instance 7)
```

The value 99, at position 4, belongs to instance 9 and is not gathered.

**Step 6: collecting the results.** Tile (0, 1) does the same on its own read region, the mask on
the left and the image on the right:

```text
  9  9  9        99 98 97
  7  9  9        21 96 95
```

It drops the 7, whose value 21 tile (0, 0) has already gathered, and finds the median 97 of instance
9 from 99, 98, 97, 96 and 95. The blocks of the two tiles are stacked along the instances: instances
4, 7 and 9 get the medians 11.5, 23 and 97, as `aggregate_stats(stats_funcs="median")` returns them.

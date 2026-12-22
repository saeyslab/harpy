# How `DistributionAggregator` works

% The two figures below were drawn on 2026-12-22 from the code at commit 3af6e874, with Harpy's
% own layout and statistics functions (compute_instance_boxes, assign_owner_tiles, plan_tiles,
% _group_tile, sort_within_segments, segment_quantiles) on a synthetic mask and synthetic pixel
% values. They are 7.9 inches wide, the width of the page column, with text of at least 9 pt, so
% that it shows at 12 px. No script in the repository draws them: redraw them by hand when the
% ownership of instances, the read regions or the sort per instance change.

{class}`~harpy.aggregation.DistributionAggregator` computes the median, quantiles, interquartile
range (IQR) and median absolute deviation (MAD) of the pixel intensities of every instance in a
labels mask, out of core, with Dask. A sum or a mean can be merged from per-chunk partial results,
as {class}`~harpy.aggregation.MomentAggregator` does, but a quantile needs all pixel values of an
instance at once. The aggregator therefore gives every instance to exactly one tile, a chunk of the
mask, and lets that tile read all of the instance's pixels.

The code is in `src/harpy/aggregation/distribution/`: `_layout.py` computes the bounding boxes,
owner tiles and read regions of (b) and (c), `_aggregator.py` builds the Dask graph and its tasks,
and `_order_statistics.py` computes the statistics of one task (d); its module docstring describes
the sort and how each statistic is read from it.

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

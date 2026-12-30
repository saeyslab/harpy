# How `DistributionAggregator` works

{class}`~harpy.aggregation.DistributionAggregator` computes the median, quantiles, interquartile
range (IQR) and median absolute deviation (MAD) of the pixel intensities of every instance in a
labels mask, out of core, with Dask. A sum or a mean can be merged from per-chunk partial results,
as {class}`~harpy.aggregation.MomentAggregator` does, but a quantile needs all pixel values of an
instance at once. The aggregator therefore gives every instance to exactly one chunk of the mask,
and computes the instances of each chunk from a box of pixels that holds all of them: the tile of
that chunk.

This page describes the tiles. For some images the aggregator counts the pixel values of every
instance in histograms instead, which can be merged, and gives the same results:
[How `DistributionAggregator` uses histograms](histograms.md) describes those, and
[Tiles or histograms](#tiles-or-histograms) says when it uses which.

The page uses five terms:

- **Chunk**: a block of the mask, as Dask stores and loads it. The image may be chunked
  differently.
- **Owner chunk** of an instance: the chunk that holds the midpoint of its bounding box. Every
  instance has one, and the tile of that chunk computes its statistics.
- **Tile** of a chunk: the box of pixels its tasks take from the mask and from the image, the
  smallest box that holds the bounding boxes of the instances the chunk owns. A tile can be smaller
  than its chunk, reach into neighbouring chunks, and overlap other tiles. Its tasks stitch it from
  its pieces, the parts of the chunks it overlaps. A tile is named after its chunk: tile (0, 1) is
  the tile of chunk (0, 1). Every chunk that owns instances has one tile, and a chunk that owns
  none has none. In the code it is `TilePlan.tile`, in coordinates of the whole mask, and the code
  numbers the tiles by their position in the plans of `_layout.plan_tiles` instead: 0, 1, 2, and
  so on.
- **Piece** of a tile: the part of one chunk that lies inside the tile. A tile has one piece per
  chunk it overlaps, and a tile inside one chunk has one piece. In the code it is `_layout.Piece`,
  given by `_layout.tile_pieces`.
- **Cut** of a chunk: a small task that copies out of the chunk the pieces that other tiles need,
  so that only the tile with the largest piece of the chunk receives it whole. A chunk that one
  tile needs has no cut. In the code it is `_aggregator._cut`, planned by `_layout.plan_cuts`.

The code is in `src/harpy/aggregation/distribution/`: `_layout.py` computes the bounding boxes,
owner chunks and tiles of (b) and (c), and the pieces and cuts of (d) and (e); `_aggregator.py`
builds the Dask graph and its tasks; `_instance_sort.py` finds the pixels of every instance and sorts
their values, and `_order_statistics.py` reads the statistics from them (f). The last
section follows one small mask through these functions.

## Tiles or histograms

With `method="auto"`, the default, `_histogram_plan.choose_path` chooses between the two when
statistics are requested, before the image is read. The choice changes the time and the memory, not
the results:

| Image          | `depth` | Instances        | Largest tile  | Taken      |
| -------------- | ------- | ---------------- | ------------- | ---------- |
| any            | set     | any number       | any size      | tiles      |
| 64 bits        | `None`  | any number       | any size      | tiles      |
| 16 and 32 bits | `None`  | any number       | up to 256 MiB | tiles      |
| 16 and 32 bits | `None`  | up to 341        | over 256 MiB  | histograms |
| 16 and 32 bits | `None`  | 342 or more      | over 256 MiB  | tiles      |
| 8 bits         | `None`  | up to 87,381     | any size      | histograms |
| 8 bits         | `None`  | 87,382 or more   | any size      | tiles      |
| bool           | `None`  | up to 11,184,810 | any size      | histograms |
| bool           | `None`  | more than that   | any size      | tiles      |

- **Image**: histograms of 8 bits have 256 bins, and were faster than the tiles in our
  measurements. Those of 16 and 32 bits have 65,536 bins per instance, and were slower than the
  tiles for most masks whose tiles fit in a task. Images of 64 bits have no histograms.
- **`depth`** bounds the tiles, and the histograms have none.
- **Instances**: the number of instances requested. Up to the number in the table, the histograms of
  one channel fit in one task. The numbers halve when an instance has 2³² pixels or more, as its
  counts then need 8 bytes instead of 4.
- **Largest tile**: an estimate of the memory that its tasks need for one channel, without the chunks
  they receive: at most 24 bytes per pixel of the tile, and 8 bytes per pixel of the instances its
  chunk owns. A tile of about 2,900 × 2,900 pixels reaches 256 MiB when instances cover all of it, and
  one of about 3,300 × 3,300 when they cover little of it. For images of 64 bits, it is 8 bytes per pixel
  of the tile and 32 per pixel of the instances if that is more.

An info message gives the path and the reason. When the tiles are taken although the largest is over
256 MiB, a warning says what to do about it. `method="tiles"` and `method="histogram"` choose the path
yourself; `"histogram"` also takes more instances than the table, in several batches, and raises an
error for images of 64 bits or with `depth`.

## From chunks to tasks

<!-- docs/development/aggregation_figures.py draws the figures of (a) to (e) on a synthetic mask, with
Harpy's own layout functions: run it again after a change to the layout. The figure of (f) shows the
same mask, but no script for it is in the repository. -->

![Three panels on a small labels mask in six chunks. (a) The chunks and the instances, some of which cross a chunk border. (b) Each instance colored by its owner chunk, the chunk that holds the midpoint of its bounding box, for two chunks. (c) The tiles of those two chunks, boxes around the bounding boxes of the instances they own, one stretched by a long instance.](../_static/img/distribution_aggregator_tiles.svg)

From chunks to tiles, on a synthetic mask of 96 × 144 pixels in chunks of 48 × 48.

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

![Two panels on the mask of (a) to (c). (d) The six chunks drawn apart, with each piece of tiles (0, 1) and (1, 1) as a box in its chunk: six pieces for tile (0, 1), which reaches into every other chunk, and three for tile (1, 1). (e) A graph from the six chunks, through their cuts, drawn as diamonds, to the six tiles: every chunk goes whole to its own tile, and the cut of every chunk but (0, 1), which no other tile needs, copies the pieces that other tiles need; tile (0, 1) receives copies from five cuts.](../_static/img/distribution_aggregator_pieces.svg)

From tiles to pieces and cuts, on the same mask.

**Pieces (d) and cuts (e).** A tile that reaches into neighbouring chunks needs a piece of each:
the part of the chunk inside the tile. Tile (0, 1) reaches into all five other chunks, so it has
six pieces. Dask hands a task the whole output of every task it depends on, so if each tile took
its pieces out of the chunks itself, every chunk would go whole to every tile that reaches into
it, and stay in memory until the last of those tiles had run. Instead, per chunk, the tile with
the largest piece receives the chunk whole, usually the chunk's own tile, and one small task, the
cut of the chunk, copies out the pieces of the other tiles as soon as the chunk is read. A chunk
is then held only until its cut and one tile have run, and the other tiles receive the copies of
the cut instead of the whole chunk: each receives them all and takes its own. In (e), tile (0, 1)
receives chunk (0, 1) whole and, from the cuts of the five other chunks, copies of 576 pixels in
all, instead of five more chunks of 2,304 pixels. In a row of three chunks, with each tile drawn
over the pixels it covers:

```text
            chunk 0        chunk 1        chunk 2
          +----------+   +----------+   +----------+
  tile 0  | ######   |   |          |   |          |
  tile 1  |       AAA|   |BBBBBBBBBB|   |CC        |
  tile 2  |          |   |          |   |   ###### |
          +----------+   +----------+   +----------+

  chunk 0: whole to tile 0, which has the largest piece of it; its cut copies A for tile 1
  chunk 1: whole to tile 1, the only tile that needs it; no cut
  chunk 2: whole to tile 2; its cut copies C for tile 1
  tile 1 stitches A, B and C: two copies, and chunk 1 whole
```

When the pieces of the other tiles together hold as many pixels as the chunk or more, as when the
instances are large for the chunks, a cut would copy more than the chunk itself, and every tile
that uses the cut would receive all of it. Then every tile that needs the chunk receives it whole,
and the chunk has no cut. The image is cut as the mask, along its own chunks, once per chunk of
channels. The module docstring of `_layout.py` draws the guard, and the docstring of
`_layout.ChunkPlan` the row of three chunks with its cut plans.

The tile that receives a chunk whole could instead receive a copy of its piece of it, so that every
chunk is freed as soon as its cut has run. But that piece, the largest, is usually most of the
chunk, as the other tiles reach only a little way into it. Cutting it too would copy nearly every
chunk once more, and hold that copy, almost as large as the chunk, until its tile has run; it would
free only the pixels of the chunk that no tile needs. A chunk that one tile needs has no cut at
all, and a tile that lies inside one chunk receives that chunk whole, without a cut.

![The sorted pixel values of the five instances of tile (0, 1) in one channel, side by side, with the positions of q0.25, the median and q0.75; below, the deviations of each instance from its median, drawn in ascending order, whose median is the MAD.](../_static/img/distribution_aggregator_task.svg)

One task of tile (0, 1), in one channel, on synthetic pixel values.

**One task (f).** One task per tile groups the mask in the tile: it finds the pixels of each owned
instance, once for all channels. Then one task per tile and chunk of channels goes through the
channels one by one, and in each channel through the instances one by one: it copies the pixel values of
the instance into a small buffer and sorts them there, with a radix sort in numba. The buffer of one instance
usually fits in the cache of one core, so that many threads can sort at the same time without
slowing each other down. The median and the quantiles are read at their positions in the sorted values, with
linear interpolation as {func}`numpy.quantile`; the IQR is `q0.75 - q0.25` from the same sort. The
MAD, the median of the absolute deviations from the median, needs no second sort: in the sorted
values of an instance, the deviations ascend from the median outwards, to the left and to the
right, and a walk from the median along both sides reaches the middle one. NaN pixels sort after
the valid values of their instance, and are counted, so that `nan_policy` can be applied.

When the statistics need a single quantile, as the median alone does, the task does not sort all values.
`select_ranks` divides the range of the values of an instance into at most 256 buckets of equal width,
counts the values in each, and sorts only the bucket that holds the middle values.

> [!NOTE]
> <details>
> <summary><b>Why short steps are slow with many threads: the GIL</b></summary>
>
> Python has one lock per process, the GIL. A thread needs it to run Python code, and only one thread can
> hold it at a time. Numba functions with `nogil=True`, and NumPy on larger arrays, do not need it while they
> calculate:
>
> ```text
> 1. ask for the GIL            (wait if another thread has it)
> 2. run Python code            holds the GIL     prepare, call the numba or NumPy function
> 3. give the GIL back
> 4. calculate                  WITHOUT the GIL   sort the values, copy an array, ...
> 5. ask for the GIL again      (wait if another thread has it)
> 6. run Python code            holds the GIL     receive the result, call the next function
>    ... and so on
> ```
>
> So the threads can calculate at the same time, but their Python parts always go one after another:
>
> ```text
> time ->
> thread A   | Python| calculate ............| wait  | Python| calculate ....
> thread B   | wait  | Python| calculate ................................
> thread C   | calculate ..................| Python  | calculate ........
>                    ^                       ^
>                    1                       2
>
> 1. A gives the GIL back before it calculates, so B can take it.
> 2. A is done calculating, but C has the GIL, so A waits until C gives it back.
> ```
>
> A thread may have to wait after every calculation, however short it was. For a long calculation, that hardly
> matters. With many short ones, the threads mostly wait for each other, and more threads make it
> worse. That is why `compute_instance_stats` does the short NumPy steps once for all channels, and
> `_channels_of_tile` stitches several channels of a small tile at a time.
>
> </details>

The peak memory of each task is in the Notes of
{class}`~harpy.aggregation.DistributionAggregator`. The chunking of the image along `c` sets how
many channels one task loads.

## Collecting the results

Each statistics task returns one chunk of an array of instances × channels × statistics: the task
of tile t and chunk of channels c returns chunk (t, c, 0), with the owned instances of the tile,
the channels of the chunk and every statistic. `_aggregator._array_from_layer` declares the tasks
to be the chunks of that array; no task stacks or joins them.

{meth}`~harpy.aggregation.DistributionAggregator.aggregate_stats` computes that array, which joins
its chunks in memory, sorts its rows by instance id, applies `nan_policy` and returns one DataFrame
per statistic. {meth}`~harpy.aggregation.DistributionAggregator.aggregate_stats_lazy` is for
results too large to hold in memory: it returns the array without computing it, so that it can be
written to disk chunk by chunk, for example with {func}`dask.array.to_zarr`. The steps before the
Dask graph still run when it is called, as the graph needs the tiles. The rows stay in tile order,
as sorting them by instance id would need the whole array; the method returns the instance id of
every row, and the name of every statistic along the last axis. Each task applies `nan_policy`
when the array is computed.

```mermaid
flowchart TD
    call(["aggregate_stats or<br/>aggregate_stats_lazy"]) --> spec["List the quantiles to read:<br/>q0.5 for the median,<br/>q0.25 and q0.75 for the IQR"]
    spec --> boxes["1. Find the bounding<br/>box of every instance:<br/>one pass over the mask,<br/>run right away"]
    boxes --> owners["2. Give every instance<br/>to its owner chunk:<br/>the chunk with its<br/>box's midpoint"]
    owners --> plans["3. Per chunk that owns<br/>instances: find its<br/>tile (the box around<br/>their bounding boxes)"]
    plans --> cutplan["4. Per chunk that tiles<br/>reach into: the tile that<br/>receives it whole, and<br/>the pieces its cut<br/>copies for the others"]
    cutplan --> tasks
    subgraph tasks ["Dask graph (lazy)"]
        direction LR
        cut["5. Per chunk with a cut,<br/>of the mask and of the<br/>image: copy the pieces<br/>of the other tiles"] --> group["6. Per tile: find the<br/>pixels of each owned<br/>instance in the mask"]
        group --> stats["7. Per tile and channel<br/>chunk: sort per instance,<br/>read the quantiles and<br/>the MAD into one chunk<br/>of the result"]
        cut --> stats
    end
    tasks --> array["8. The statistics tasks<br/>are the chunks of one<br/>array of instances ×<br/>channels × statistics;<br/>no task joins them"]
    array -- "aggregate_stats" --> compute["Compute, which joins<br/>the chunks, and sort<br/>the rows by instance id"]
    array -- "aggregate_stats_lazy" --> lazy(["Return the array<br/>uncomputed, to write<br/>to disk: rows in tile<br/>order, with their ids.<br/>Each task applies<br/>nan_policy"])
    compute --> policy{"nan_policy, for<br/>instances with NaN<br/>pixels in a channel"}
    policy -- "propagate (default)" --> propagate["Set NaN in that channel,<br/>and warn"]
    policy -- "omit" --> omit["Use the other pixels,<br/>and log an info message"]
    policy -- "raise" --> error[/"Raise a ValueError"/]
    propagate --> frames(["One DataFrame<br/>per statistic: a row<br/>per instance, a column<br/>per channel"])
    omit --> frames
```

The numbered steps are the rows of the table in
[The steps in the code](#the-steps-in-the-code-on-one-small-mask), which names the function of each.

## The steps in the code, on one small mask

This section follows a mask of 4 × 8 pixels in two chunks of 4 × 4 through the functions of
`src/harpy/aggregation/distribution/`, with the values they return.

| Step                                                                                                              | Function                                                        | Runs                                                                             | Reads               |
| ----------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------- | -------------------------------------------------------------------------------- | ------------------- |
| 1. The bounding box of every instance                                                                             | `_layout.compute_instance_boxes`                                | once, one pass over the mask                                                     | the mask            |
| 2. The owner chunk of every instance: the chunk with the midpoint of its box (b)                                  | `_layout.assign_owner_chunks`                                   | once                                                                             |                     |
| 3. Per chunk that owns instances: those instances and its tile (c)                                                | `_layout.plan_tiles`                                            | once                                                                             |                     |
| 4. Per chunk that tiles reach into: the tile that receives it whole, and the pieces its cut copies for the others | `_layout.plan_cuts`                                             | once for the mask, once for the image                                            |                     |
| 5. Copy those pieces out of the chunk (e)                                                                         | `_aggregator._cut`, its tasks from `_cut_tasks`                 | a task per chunk with a cut: of the mask, and of the image per chunk of channels | the mask, the image |
| 6. Which pixels of the tile belong to which owned instance (f)                                                    | `_aggregator._group_tile`, its inputs from `_piece_inputs`      | a task per tile                                                                  | the mask            |
| 7. Gather the values of those pixels, sort them per instance, read the statistics (f)                             | `_aggregator._tile_statistics`, its inputs from `_piece_inputs` | a task per tile and chunk of channels                                            | the image           |
| 8. Make the statistics tasks the chunks of one array                                                              | `_aggregator._array_from_layer`                                 | once; adds no task                                                               |                     |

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
tile (0, 0): rows 0–2, columns 0–4, made of pieces a and c          blank: outside the tile

            chunk (0, 0)   │  chunk (0, 1)
  column    0  1  2  3     │  4  5  6  7
  row 0     4  4  0  0     │  9
  row 1     4  4  7  7     │  7
  row 2     0  0  7  7     │  7
  row 3                    │
  piece     a              │  c

tile (0, 1): rows 0–1, columns 4–6, made of one piece, b

            chunk (0, 0)   │  chunk (0, 1)
  column    0  1  2  3     │  4  5  6  7
  row 0                    │  9  9  9
  row 1                    │  7  9  9
  row 2                    │
  row 3                    │
  piece                    │  b
```

Tile (0, 0) leaves out row 3, which none of its instances reaches, and takes column 4 from chunk
(0, 1), so that instance 7 is complete. Tile (0, 1) holds a pixel of instance 7, at row 1, column
4, which its chunk does not own. The two tiles overlap in rows 0–1 of column 4. `plan_tiles` sorts
the instances of each tile by id, so `owned_ids` is `[4, 7]` for tile (0, 0).

**Steps 4 and 5: the cut of chunk (0, 1).** The pieces of a tile are its parts on either side of
a chunk border, named in the drawings of steps 1 to 3: a and c of tile (0, 0), b of tile (0, 1).

```text
  piece   chunk    pixels
  a       (0, 0)   12       the only piece of chunk (0, 0)
  b       (0, 1)    6       the largest piece of chunk (0, 1)
  c       (0, 1)    3       a smaller piece of chunk (0, 1): copied by its cut
```

Chunk (0, 0) is needed by tile (0, 0) alone, so it goes whole to tile (0, 0) and has no cut. Chunk
(0, 1) is needed by both tiles. Tile (0, 1) has its largest piece, b, so it receives the chunk
whole, and the cut of chunk (0, 1) copies c out of it for tile (0, 0). In the drawing below, `═══`
is a chunk sent whole and `───` a copy. A box is a task, with what it does; the arrow out of it is
what it returns. Chunk (0, 1) is read once and goes to two tasks.

```text
  read                  step 5: cut                step 6: group

  mask (0, 0) ═══ whole chunk ═══════════════════> ┌──────────────────────┐
                                                   │ group of tile (0, 0) │
                        ┌──────────────────┐       │ takes a out of the   │
  mask (0, 1) ══╦══════>│ cut of (0, 1)    │── c ─>│ chunk, stitches a    │──> positions, index,
                ║ whole │ copies c         │ copy  │ and c                │    counts of 4 and 7
                ║       └──────────────────┘       └──────────────────────┘
                ║                                  ┌──────────────────────┐
                ╚══════════ whole chunk ═════════> │ group of tile (0, 1) │──> positions, index,
                                                   │ takes b out of the   │    counts of 9
                                                   │ chunk                │
                                                   └──────────────────────┘
```

`plan_cuts` writes these as `ChunkPlan(whole=(0,), cut={})` and
`ChunkPlan(whole=(1,), cut={0: (slice(0, 3), slice(0, 1))})`. It numbers the tiles by position, 0
for tile (0, 0) and 1 for tile (0, 1), and gives the slices within the chunk. The image is chunked
as the mask here, so it is cut the same way, once per chunk of channels, and its chunks and copy
go to the statistics tasks of step 7.

`_piece_inputs` gives the group and statistics tasks of a tile one input per piece, in the order
of `_layout.tile_pieces`: the chunk, if the tile receives it whole, or else the cut of the chunk.
The group task of tile (0, 0) thus receives chunk (0, 0) for a, and the cut of chunk (0, 1) for c.
In the task, `_pieces_from_inputs` takes from a cut the copy keyed by the position of the tile,
here 0, and replaces the slice of the piece within the chunk with `slice(None)`, as the copy is
the piece itself. `_layout.assemble_tile` then stitches the tile from the pieces.

**Step 6: `_group_tile` for tile (0, 0).** Step 6 is the only step after step 1 that looks at the
labels: the cuts of step 5 copy pixels without looking at them. It stitches the mask of the tile
from a, taken from chunk (0, 0), which it receives whole, and the copy c, which becomes column 4
of the tile (the module docstring of `_layout.py` draws how pieces are stitched). The mask in the tile
is flattened row by row, and `find_runs` of `_instance_sort.py` finds the runs of the owned instances:
series of neighbouring pixels with the same label. Step 7 uses their positions on the image stitched to
the same tile. The label of each run is looked up once, in a table with an entry for every id from the
smallest to the largest of `owned_ids`, here 4 to 7: the position of the id in `owned_ids`, or -1. The runs are
then ordered by instance:

```text
the mask in tile (0, 0):

  4  4  0  0  9      ← instance 9 is owned by chunk (0, 1)
  4  4  7  7  7
  0  0  7  7  7

  position          0  1  2  3  4    5  6  7  8  9    10 11 12 13 14
  label             4  4  0  0  9    4  4  7  7  7     0  0  7  7  7

  run               4 4   0 0    9   4 4    7 7 7      0 0    7 7 7
  start             0     2      4   5      7          10     12
  length            2     2      1   2      3          2      3
  owned?            ✓     ✗      ✗   ✓      ✓          ✗      ✓

  id                4  5  6  7       the lookup table
  position          0 -1 -1  1

  starts            = [0, 5, 7, 12]     the runs of instance 4, then those of instance 7
  lengths           = [2, 2, 3,  3]
  runs_per_instance = [2, 2]
  counts            = [4, 6]            pixels per instance
```

- This drops the two kinds of pixels a tile holds that are not its own: the background, and instances
  owned by another chunk. Labels 0 and 9 are outside the table; a label inside it that is not owned has
  position -1. So every instance is counted once, by one tile.
- The table needs 4 bytes per id. When the owned ids span more ids than the tile has pixels, a binary
  search in `owned_ids` replaces it.
- `_group_tile` runs once per tile. `_build_graph` gives its result to the `_tile_statistics` task of
  every chunk of channels, so a tile with 40 channels in 4 chunks has one `_group_tile` task and four
  `_tile_statistics` tasks.

**Step 7: `_tile_statistics` for tile (0, 0), in one channel.** The image is stitched to the same
tile, from a, taken from image chunk (0, 0), which it receives whole, and the copy c from the cut
of image chunk (0, 1), and flattened in the same order, so the runs hold for it too. With more channels in the
chunk, `_channels_of_tile` stitches as many at a time as fit in 8 MiB.
`compute_instance_stats` computes the statistics, in the steps of the module docstring of
`_order_statistics.py`. `sort_instances` gathers the values of the runs of one instance and sorts them, then
those of the next, and the statistics are read from the sorted values:

```text
the image in tile (0, 0):       flattened in the same order:

  10 12  1  2 99                10 12 1 2 99 | 11 13 20 25 21 | 3 4 22 30 24
  11 13 20 25 21
   3  4 22 30 24

                      runs                       gathered                   sorted
  instance 4          0 to 1, 5 to 6             10, 12, 11, 13             10, 11, 12, 13
  instance 7          7 to 9, 12 to 14           20, 25, 21, 22, 30, 24     20, 21, 22, 24, 25, 30

  median 11.5 (instance 4), 23 (instance 7)
```

The value 99, at position 4, belongs to instance 9 and is not gathered. For the median alone,
`select_ranks` gathers the same values, and finds the two middle ones, 11 and 12, and 22 and 24, without
sorting the others.

**Steps 6 and 7 for tile (0, 1).** The same two tasks for the other tile. It receives chunk (0, 1)
whole and lies inside it, so its one piece, b, needs no cut: the tasks take b straight from the
chunk, and copy it only when they flatten the tile. Its mask holds a pixel of instance 7, at row 1,
column 4, which chunk (0, 0) owns. The lookup drops that pixel, so its value 21 is used only by
tile (0, 0), for the median of instance 7.

```text
the mask in tile (0, 1):

  9  9  9
  7  9  9      ← instance 7 is owned by chunk (0, 0)

  position          0  1  2    3  4  5
  label             9  9  9    7  9  9

  run               9 9 9      7  9 9
  owned?            ✓          ✗  ✓

  starts            = [0, 4]
  lengths           = [3, 2]
  runs_per_instance = [2]     instance 9
  counts            = [5]
```

`owned_ids` is `[9]` here, so the table holds id 9 only. Label 7 is outside it, and position 3 is in no
run.

```text
the image in tile (0, 1):       flattened in the same order:

  99 98 97                      99 98 97 | 21 96 95
  21 96 95

                      runs                       gathered                   sorted
  instance 9          0 to 2, 4 to 5             99, 98, 97, 96, 95         95, 96, 97, 98, 99

  median 97 (instance 9)
```

**Step 8: collecting the results.** The two statistics tasks are the two chunks of the array along
the instances: rows 0 and 1, instances 4 and 7, from tile (0, 0), and row 2, instance 9, from tile
(0, 1). `aggregate_stats(stats_funcs="median")` computes the array, which joins the two chunks,
and sorts the rows by instance id: instances 4, 7 and 9 get the medians 11.5, 23 and 97.

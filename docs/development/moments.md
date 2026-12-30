# How `MomentAggregator` works

{class}`~harpy.aggregation.MomentAggregator` computes the pixel count and the center of mass of
every label in a labels mask, and the sum, mean, variance, skewness, kurtosis, minimum and maximum
of its pixel intensities in each channel, out of core, with Dask, in one pass over the mask and the
image. Each of these statistics can be merged from partial results: the count of an instance that
crosses chunk borders is the sum of its counts in those chunks, and its mean, variance, skewness
and kurtosis follow from the count, the mean and the centered sums of each part. The aggregator
therefore computes every chunk on its own, from its own pixels only, and merges the partial results
afterwards. A median or a quantile cannot be merged this way:
{class}`~harpy.aggregation.DistributionAggregator` computes those, from tiles, as
[How `DistributionAggregator` works](aggregation.md) describes, or from
[histograms](histograms.md), which can be merged.

The page uses four terms:

- **Chunk**: a block of the mask, as Dask stores and loads it. The image must have the same chunks
  along `z`, `y` and `x`; along `c` it keeps its own.
- **Label**: a value in the mask. Label 0, the background, is computed like any other label, but is
  in the result only if `index` contains it.
- **Batch**: consecutive channel chunks of one chunk, together at most `max_task_bytes` of image
  data. One task handles one chunk and one batch, and groups the labels of its chunk itself.
- **Partial result** (`_Partial` in the code): for each label present in one chunk, or in a group
  of chunks once merged, its pixel count and, per channel, its mean, its centered sums `M2`, `M3`
  and `M4`, its minimum and its maximum, plus the sum of its pixel coordinates. `M2` is the sum of
  the squared deviations from the mean, `M3` of the cubed and `M4` of the fourth powers. With NaN
  pixels, it also holds the number of values that are not NaN, per channel. One row per label,
  sorted by label, with only the fields that the requested statistics need (`_Request`).

The code is in `src/harpy/aggregation/moments/_aggregator.py`. Its module docstring gives the
formulas that merge the centered sums and the design choices behind the tasks. `_group_labels` and
`_tree_reduce` are in `src/harpy/aggregation/_partials.py`; `DistributionAggregator` uses
`_group_labels` too, to find the bounding boxes of the instances and for its histograms. The last
section follows one small mask through these functions.

## From chunks to partial results

<!-- docs/development/aggregation_figures.py draws this figure on the synthetic mask of
aggregation.md, with the parts and their merge from Harpy's own functions: run it again after a
change to them. -->

![Three panels on a small labels mask in six chunks. (a) The chunks and the instances, some of which cross a chunk border. (b) The same mask with a gap along every chunk border: each chunk sees only its own part of an instance, and the three parts of a long instance are colored by their chunk. (c) The pixel values of those three parts as dots, one row per part with its mean, and below them all pixels of the long instance with the merged mean.](../_static/img/moment_aggregator_chunks.svg)

From chunks to parts and their merge, on the mask of the `DistributionAggregator` figure. An
instance that crosses a chunk border falls apart into parts (b). Each chunk computes the count and
the mean of its part; the merge adds the counts and weights the means by them, which gives the mean
of all pixels of the instance (c).

One task per chunk and batch, `_chunk_partial`:

1. Groups the pixels of the mask chunk by label, with `_group_labels`: the labels present, their
   pixel counts, and the instance index of every pixel, the position of its label among the labels
   present. A lookup table over the label range of the chunk does this in two passes over the
   pixels; `pd.factorize` takes over when that range is too large for the chunk, or the mask is
   uint64 (see `_use_lookup_table`).
2. Computes the partial result of every label, per channel chunk of the batch, with
   `_chunk_image_stats`. The image chunk is flattened in the same order as the mask chunk, so the
   instance index of pixel `i` is that of value `i`, and no values need to be gathered. With the
   numba engine, one compiled loop sums the values of each channel per label, and a second sums the
   powers of their deviations from the label's mean. NaN values are left out, and counted.
3. Sums the pixel coordinates per label, in the first batch only, when `"center_of_mass"` is
   requested.

The batches of a chunk are joined along the channels right away, by `_join_channels`, so every
chunk gives one partial result. A smaller `max_task_bytes` makes more batches, which lowers the
memory per task, but every batch groups the labels of its chunk again.

The Dask graph for a mask of four chunks, an image whose channel chunks form two batches, and
`split_every=2`:

```mermaid
flowchart LR
    b00["_chunk_partial<br/>chunk 0, batch 0"] --> j0["_join_channels<br/>chunk 0"]
    b01["_chunk_partial<br/>chunk 0, batch 1"] --> j0
    b10["_chunk_partial<br/>chunk 1, batch 0"] --> j1["_join_channels<br/>chunk 1"]
    b11["_chunk_partial<br/>chunk 1, batch 1"] --> j1
    b20["_chunk_partial<br/>chunk 2, batch 0"] --> j2["_join_channels<br/>chunk 2"]
    b21["_chunk_partial<br/>chunk 2, batch 1"] --> j2
    b30["_chunk_partial<br/>chunk 3, batch 0"] --> j3["_join_channels<br/>chunk 3"]
    b31["_chunk_partial<br/>chunk 3, batch 1"] --> j3
    j0 --> m01["merge"]
    j1 --> m01
    j2 --> m23["merge"]
    j3 --> m23
    m01 --> m["merge"]
    m23 --> m
    m --> result(["aggregate_stats:<br/>the statistics of index"])
```

## Merging the partial results

`_tree_reduce` merges the partial results `split_every` at a time (8 by default), in tasks of
`_merge_numba`, or of `_merge` with `engine="numpy"`, until one is left. That one has a row for
every label in the mask. For a label present in several partial results:

- the pixel counts, the counts of values that are not NaN, and the coordinate sums add up;
- the minimum is the smallest of the minima, and the maximum the largest of the maxima;
- the mean is the mean of the partial means, weighted by their numbers of values that are not NaN;
- the centered sums are combined around the merged mean: with `n_i` the count of partial result
  `i` and `delta_i` its mean minus the merged mean, `M2 = sum(M2_i + n_i * delta_i**2)`, and
  likewise for `M3` and `M4`, as the module docstring gives them.

The merge is exact: the merged count, mean and centered sums are those of all pixels of the label,
as if one chunk had held them.

{meth}`~harpy.aggregation.MomentAggregator.aggregate_stats` computes the graph, and then turns the
merged result into statistics. It looks up the labels of `index`, every label in the mask except 0
if `index` is `None`, and divides, with `n` the number of values that are not NaN: the variance is
`M2 / n`, the skewness `M3 / n / var**1.5`, the kurtosis `M4 / n / var**2 - 3`, and the sum
`mean * n`. The center of mass is the sum of the coordinates divided by the pixel count. Then it
applies `nan_policy` and returns one DataFrame per statistic.

```mermaid
flowchart TD
    call(["aggregate_stats"]) --> request["Decide what every chunk<br/>computes: the highest<br/>moment, min, max,<br/>coordinate sums"]
    request --> batches["Split the channel chunks<br/>into batches of at most<br/>max_task_bytes"]
    batches --> tasks
    subgraph tasks ["Dask graph"]
        direction LR
        group["1. Per chunk and batch:<br/>group the pixels of<br/>the mask chunk by label"] --> sums["2. Per channel chunk:<br/>compute the count, mean,<br/>centered sums, min and<br/>max of every label"]
        sums --> join["Per chunk:<br/>join the batches<br/>along the channels"]
        join --> merge["3. Merge split_every<br/>partial results at a<br/>time, until one is left"]
    end
    tasks --> compute["Compute the graph into<br/>one partial result, a row<br/>per label in the mask"]
    compute --> select["4. Take the rows of the<br/>labels in index; if None,<br/>of every label except 0"]
    select --> finish["4. Derive the variance,<br/>skewness, kurtosis,<br/>sum and center of<br/>mass from the counts,<br/>means and sums"]
    finish --> policy{"nan_policy, for<br/>labels with NaN<br/>pixels in a channel"}
    policy -- "propagate (default)" --> propagate["Set NaN in that channel,<br/>and warn"]
    policy -- "omit" --> omit["Use the other pixels,<br/>and log an info message"]
    policy -- "raise" --> error[/"Raise a ValueError"/]
    propagate --> frames(["One DataFrame<br/>per statistic: a row<br/>per label of index"])
    omit --> frames
```

The numbered steps are the rows of the table in
[The steps in the code](#the-steps-in-the-code-on-one-small-mask), which names the function of each.

## The steps in the code, on one small mask

This section follows the mask and the image of the walkthrough in
[How `DistributionAggregator` works](aggregation.md), with one `z` plane, through the functions of
`src/harpy/aggregation/moments/_aggregator.py`, for `aggregate_stats(("count", "mean", "var"))`.

| Step                                                                | Function                                                              | Runs                                | Reads     |
| ------------------------------------------------------------------- | --------------------------------------------------------------------- | ----------------------------------- | --------- |
| 1. Group the pixels of a chunk by label                             | `_group_labels`                                                       | a task per chunk and batch          | the mask  |
| 2. The count, mean and centered sums of every label in the chunk    | `_chunk_image_stats`                                                  | in the same task, per channel chunk | the image |
| 3. Merge the partial results of all chunks, `split_every` at a time | `_merge_numba`, or `_merge`, from `_tree_reduce`                      | a task per merge                    |           |
| 4. The statistics of the labels in `index`                          | the end of `MomentAggregator.aggregate_stats`, which calls `find_ids` | once, after the graph is computed   |           |

`_chunk_partial` runs steps 1 and 2 in one task. The whole mask and the image: 4 × 8 pixels, stored
as two chunks of 4 × 4, one channel. Instance 7 crosses the border between the chunks.

```text
the mask:

            chunk (0, 0)   │  chunk (0, 1)
  column    0  1  2  3     │  4  5  6  7
  row 0     4  4  0  0     │  9  9  9  0          0 = background
  row 1     4  4  7  7     │  7  9  9  0
  row 2     0  0  7  7     │  7  0  0  0
  row 3     0  0  0  0     │  0  0  0  0

the image:

            chunk (0, 0)   │  chunk (0, 1)
  column    0  1  2  3     │  4  5  6  7
  row 0    10 12  1  2     │ 99 98 97  5
  row 1    11 13 20 25     │ 21 96 95  6
  row 2     3  4 22 30     │ 24  7  8  9
  row 3     0  0  0  0     │  0  0  0  0
```

The image has one channel chunk, so every chunk has one batch, and `"count"`, `"mean"` and `"var"`
need centered sums up to `M2`: no `M3`, `M4`, minimum, maximum or coordinate sums.

**Step 1: `_group_labels` for chunk (0, 0).** The task reads the chunk of the mask, and nothing
beyond it. It does not know in advance which labels the chunk holds. It first flattens the chunk
row by row into `flat`, the labels of its 16 pixels, so that pixel `i` is `flat[i]`. It returns
three arrays: `labels`, the labels present, and `counts`, their pixel counts, with one entry per
label present, 3 here; and `instance_index`, with one entry per pixel, 16 here: the position of the
pixel's label in `labels`. The labels of chunk (0, 0) run from 0 to 7, so it uses a lookup table
with one entry per id in that range, 8 here, in three loops: over the pixels, it counts the pixels
of every id; over the ids, it numbers those present; and over the pixels again, it reads the
instance index of every pixel. The comment in `_lookup_group_kernel` gives the details, such as why
it counts in four copies:

```text
the mask in chunk (0, 0):

  4  4  0  0
  4  4  7  7
  0  0  7  7
  0  0  0  0

  flat = [4, 4, 0, 0, 4, 4, 7, 7, 0, 0, 7, 7, 0, 0, 0, 0]    row by row

  over the 16 pixels: count the pixels of every id from 0 to 7

  id               0  1  2  3  4  5  6  7
  count per id     8  0  0  0  4  0  0  4

  over the 8 ids: number those with a count above 0, the labels present

  lookup           0  ?  ?  ?  1  ?  ?  2      ? = never read

  count per id and lookup: the lookup table, 16 bytes per id, 8 ids here

  returned, one entry per label present:

  labels = [0, 4, 7]       counts = [8, 4, 4]

  over the 16 pixels again: instance_index[i] = lookup[flat[i]]

  flat             4  4  0  0   4  4  7  7   0  0  7  7   0  0  0  0
  instance_index   1  1  0  0   1  1  2  2   0  0  2  2   0  0  0  0
```

> [!NOTE]
> <details>
> <summary><b>When a chunk holds a large label: <code>pd.factorize</code> instead of the table</b></summary>
>
> The table has an entry for every id from the smallest to the largest label of the chunk, so it
> grows with the largest label, not with the number of labels. If chunk (0, 0) held label
> 5,000,000 instead of 7, the table would have 5,000,001 entries of 16 bytes, 76 MiB, to group 16
> pixels.
>
> `_use_lookup_table` decides before the table is made. It allows the table when it takes at most
> 8 bytes per pixel of the chunk, or at most 8 MiB, with two exceptions in its docstring.
> Otherwise `_group_labels` calls `pd.factorize(flat, sort=True)`, a hash table of the labels
> present, whose memory does not depend on their values: about 16 to 20 bytes per pixel. It
> returns the same three arrays, with the labels in the same order, so the steps after step 1 do
> not see which method ran:
>
> ```text
>   labels = [0, 4, 5000000]       counts = [8, 4, 4]
>
>   instance_index   1  1  0  0   1  1  2  2   0  0  2  2   0  0  0  0
> ```
>
> Within that limit, the table is faster and needs no more memory than `pd.factorize`; the
> docstring of `_use_lookup_table` gives the figures, the reasoning and more examples.
>
> </details>

**Step 1 for chunk (0, 1).** The same, in the other task:

```text
the mask in chunk (0, 1):

  9  9  9  0
  7  9  9  0      ← instance 7 continues in chunk (0, 0)
  7  0  0  0
  0  0  0  0

  labels = [0, 7, 9]       counts = [9, 2, 5]

  flat             9  9  9  0   7  9  9  0   7  0  0  0   0  0  0  0
  instance_index   2  2  2  0   1  2  2  0   1  0  0  0   0  0  0  0
```

No pixel is dropped: the background and the two pixels of instance 7 get an instance index too, and
instance 7 is in the labels of both chunks. This is where `_group_labels` differs from `_group_tile`
of `DistributionAggregator`:

|              | `_group_labels`                     | `_group_tile`                                              |
| ------------ | ----------------------------------- | ---------------------------------------------------------- |
| Runs on      | one chunk of the mask, as stored    | the mask in one tile, stitched from the chunks it overlaps |
| Which labels | not known in advance: those present | known in advance: the instances the chunk owns             |
| Pixels       | all, each with an instance index    | only those of the owned instances                          |
| How          | a lookup table, or `pd.factorize`   | `np.searchsorted` and an equality check                    |

Tiles overlap, so `_group_tile` drops the pixels that another tile computes; chunks do not overlap,
so `_group_labels` keeps every pixel, and step 3 joins the parts of an instance.

**Step 2: `_chunk_image_stats` for each chunk.** The image chunk is flattened in the same order as
the mask chunk, so the instance index of every value is already known. For chunk (0, 0):

```text
  instance_index    1  1  0  0    1  1  2  2    0  0  2  2    0  0  0  0
  value            10 12  1  2   11 13 20 25    3  4 22 30    0  0  0  0
```

One pass sums the values per label, which gives the means; a second sums the squared deviations
from them, `M2`. For instance 7 in chunk (0, 0): the values 20, 25, 22 and 30 have mean 24.25, and
`M2 = 4.25² + 0.75² + 2.25² + 5.75² = 56.75`.

```text
partial result of chunk (0, 0)      partial result of chunk (0, 1)

  label  count  mean        M2        label  count  mean        M2
  0          8     1.25     17.5      0          9     3.89    118.89
  4          4    11.5       5        7          2    22.5       4.5
  7          4    24.25     56.75     9          5    97        10
```

The first two columns of each partial result are `labels` and `counts` from step 1; step 3 uses them
to line up and weight the rows of the two chunks. The image holds no NaN, so the counts of values that are not NaN equal the pixel counts, and the
partial results do not store them.

**Step 3: `_merge_numba`, once.** `_tree_reduce` merges `split_every` partial results per task, 8
by default, so the two chunks need one merge. The merged labels are those of both partial results,
`[0, 4, 7, 9]`. Labels 4 and 9 are in one partial result and keep its row. Labels 0 and 7 are in
both, and are merged with the formulas of the previous section:

```text
  instance 7    count  mean        M2

  chunk (0, 0)      4    24.25     56.75
  chunk (0, 1)      2    22.5       4.5
  merged            6    23.667    65.333

  mean = (4 × 24.25 + 2 × 22.5) / 6                   = 23.667
  M2   = 56.75 + 4 × (24.25 − 23.667)²
       + 4.5   + 2 × (22.5  − 23.667)²                = 65.333
```

These are the mean and `M2` of the six values 20, 25, 22, 30, 21 and 24 of instance 7, computed
without any task holding them all. A median cannot be merged like this: instance 7 has median 23.5
in chunk (0, 0), 22.5 in chunk (0, 1), and 23 over its six values. The merged partial result:

```text
  label  count  mean        M2
  0         17     2.647   165.882
  4          4    11.5       5
  7          6    23.667    65.333
  9          5    97        10
```

**Step 4: the end of `aggregate_stats`.** With `index=[4, 7, 9, 12]`, for each label of `index`, it
finds the row of that label in the merged result: `np.searchsorted` gives the row where the label
would be, and a check that the row holds that label finds the labels that are not in the mask.
`find_ids` searches in the dtype of the mask: `np.searchsorted` compares uint64 with int64 as
float64, which cannot tell labels above 2**53 apart, so `index` is cast first, and a value the cast
changes is not in the mask either. Label 12 is not:

```text
  merged labels = [0, 4, 7, 9]

  index              4  7  9  12
  position           1  2  3   3     searchsorted, clipped to 3, the last row
  labels[position]   4  7  9   9
  found              ✓  ✓  ✓   ✗

  label  count  mean       var
  4          4    11.5       1.25
  7          6    23.667    10.889
  9          5    97         2
  12         0   NaN       NaN
```

The variance is `M2` divided by the count: 65.333 / 6 = 10.889 for instance 7, the variance of its
six values as {func}`numpy.var` gives it. A label that is not in the mask gets count 0, and NaN for
the mean and the variance. `aggregate_stats` returns these as three DataFrames, count, mean and
variance, with a row per label of `index`. Without `index`, they have a row for every label in the
mask except 0, here 4, 7 and 9. An `index` that contains 0 also gives the background.

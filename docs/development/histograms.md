# How `DistributionAggregator` uses histograms

{class}`~harpy.aggregation.DistributionAggregator` computes the median, quantiles, interquartile
range (IQR) and median absolute deviation (MAD) of every instance in one of two ways. The tiles, which
[How `DistributionAggregator` works](aggregation.md) describes, bring all pixels of an instance
together in one task and sort them. The histograms of this page count them instead. Both give the
same results, to the bit.

A quantile cannot be merged from the quantiles of parts of an instance, but a histogram can: the
counts of the parts add up to the counts of the whole instance. So every chunk is counted on its
own, and no task needs all pixels of an instance. That matters for instances that are spread over the
image, such as pixel clusters, whose tile can be the whole image: the memory of a histogram depends on
the number of instances and bins, not on where the pixels are. The `method` parameter of the class
chooses between the two, and [Tiles or histograms](aggregation.md#tiles-or-histograms) says when
`"auto"`, the default, takes the histograms. Images of 64 bits always use the tiles.

The page uses six terms:

- **Chunk**: a block of the image along `z`, `y` and `x`. The mask is rechunked to the same blocks, as
  a task needs the labels and the values of the same pixels. Along `c`, the image has **chunks of
  channels**.
- **Code** of a value: an unsigned integer of the same width, in the order of the values. A higher
  value has a higher code, so the value at a rank is found by searching the codes.
- **Pass**: one round of counting over the mask and the image. Images of 16 bits or less take one
  pass, and images of 32 bits several, which each read 16 bits of the codes.
- **Bin**: one counter of a histogram. It counts the pixels with one code, or, for images of 32 bits,
  the pixels whose codes have the same value in the 16 bits that the pass reads.
- **Batch**: the histograms of some instances and channels, within one chunk of channels, that fit in a
  task together.
- **Bundle**: consecutive batches that fit in a task together, and share their tasks.

The code is in `src/harpy/aggregation/distribution/`: `_histogram.py` counts, merges and reads the
histograms, without Dask; `_histogram_plan.py` chooses between tiles and histograms, and makes the
batches and bundles; `_aggregator.py` writes the tasks and runs the passes.

## One pass: images of 16 bits or less

An image of 8 bits has at most 256 values and one of 16 bits at most 65,536, so every value gets a bin
of its own, and nothing is rounded. This section follows the mask of
[the tiles page](aggregation.md#the-steps-in-the-code-on-one-small-mask), of 4 × 8 pixels in two chunks
of 4 × 4, with a uint8 image. Instance 7 crosses the border between the chunks.

```text
         the mask                      the image

chunk    (0, 0)      │ (0, 1)          (0, 0)      │ (0, 1)
row 0     4  4  0  0 │  9  9  9  0     10 12  1  2 │ 99 98 97  5
row 1     4  4  7  7 │  7  9  9  0     11 13 20 25 │ 21 96 95  6
row 2     0  0  7  7 │  7  0  0  0      3  4 22 30 │ 24  7  8  9
row 3     0  0  0  0 │  0  0  0  0      0  0  0  0 │  0  0  0  0
```

**Count.** One task per chunk groups the pixels of the mask by label, with `_group_labels`, and
`count_chunk` counts the codes of every instance. The code of a uint8 value is the value itself. The
background is skipped, and so are the instances that `index` leaves out. For instance 7, whose other
bins hold 0:

```text
bin                 20  21  22  24  25  30
chunk (0, 0)         1   .   1   .   1   1
chunk (0, 1)         .   1   .   1   .   .
```

**Merge.** `merge_histograms` adds the counts of the two chunks, bin by bin.

**Read.** `histogram_stats` reads the statistics from the merged counts. The value at rank r, the r-th
smallest from 0, is in the first bin whose cumulative count exceeds r. The median of 6 pixels lies
halfway between ranks 2 and 3:

```text
bin                 20  21  22  24  25  30
merged               1   1   1   1   1   1
cumulative count     1   2   3   4   5   6

rank 2              the first count above 2 is 3: bin 22
rank 3              the first count above 3 is 4: bin 24
median              halfway between 22 and 24: 23
```

The other quantiles are read the same way, and interpolated with the same function as on the tiles.
The MAD is the median of the distances to the median, and needs no second count: from the median
outwards, the distances ascend on either side, so a walk that takes the nearest bin each time meets
them in order.

```text
to the left         bins 22, 21, 20     distances 1, 2, 3
to the right        bins 24, 25, 30     distances 1, 2, 7
the walk            distances 1, 1, 2, 2, 3, 7
MAD                 halfway between ranks 2 and 3, 2 and 2: 2
```

**Codes of the other dtypes.** Signed integers and floats have negative values, whose bits are not in
the order of the values when read as an unsigned integer. `encode` changes the bits so that they are.
NaN gets the largest code, which no other value has, so the last bin counts the NaN pixels, for
`nan_policy`:

```text
int8        value    -128      -1       0     127
            code        0     127     128     255

float16     value    -2.5    -0.0     0.0     2.5     NaN
            code    16127   32767   32768   49408   65535
```

## Several passes: images of 32 bits

A code of 32 bits has over four billion values, too many for a bin each. The search therefore reads the
codes 16 bits at a time, the highest first, as one looks up a word by its first letter and then by
its second. Pass 1 counts the high 16 bits, and tells for every rank which bin holds it. Pass 2 counts
the low 16 bits, but only of the codes in those bins.

For an instance with the uint32 values 3, 65541, 65543 and 131072, where a value is its high bits ×
65,536 + its low bits:

```text
value               3        65541    65543    131072
high bits           0        1        1        2
low bits            3        5        7        0

pass 1              the high bits of all values
                    bin 0: 1     bin 1: 2     bin 2: 1
ranks 1 and 2       both in bin 1, as ranks 0 and 1 within it

pass 2              the low bits of the values in bin 1
                    bin 5: 1     bin 7: 1
ranks 0 and 1       in bins 5 and 7: 65541 and 65543

median              halfway between them: 65542
```

**The MAD.** It needs the median first, so its passes come after those of the quantiles. They search the
distances to the median, as float64. The bits of a float64 that is not negative are in the order of its
values, so a distance is a code of 64 bits, read in at most four passes of 16. Most searches end
sooner, as each pass also keeps the smallest and the largest distance of every histogram: a rank that
is the first or the last of its histogram is then known, and so is every rank when the two are equal.
For the values above, whose median is 65542, two passes find ranks 1 and 2 of the distances:

```text
value               3        65541    65543    131072
distance            65539    1        1        65530

pass 1              1 and 1 share a bin
                    65530 and 65539 each have a bin of their own
pass 2              rank 1: its bin holds only 1 and 1, so 1
                    rank 2: its bin holds only 65530, so 65530

MAD                 halfway between 1 and 65530: 32765.5
```

`RankSearch` holds the ranks that are searched, and the bits found so far. The passes over the mask and
the image, after the one that finds the bounding boxes, which reads the mask only:

| Image                                     | Median, quantiles, IQR | MAD             |
| ----------------------------------------- | ---------------------- | --------------- |
| bool, int8, uint8, int16, uint16, float16 | 1                      | no further pass |
| int32, uint32, float32                    | 2                      | 1 to 4 more     |

Each pass is a computation of its own, as what it counts depends on what the pass before it found. The
chunks of the image are therefore read again in every pass, and not kept in memory in between.
{meth}`~harpy.aggregation.DistributionAggregator.aggregate_stats_lazy` runs every pass but the last when
it is called, and returns the last as a Dask array. With the MAD of an image of 32 bits it runs all of
them, as it is only known afterwards which pass was the last.

## The tasks of a pass

One task per chunk counts, a tree of tasks adds the counts up, two at a time, and one task per batch
reads from them the statistics, or the ranks for the next pass. For three chunks and two batches that
fit in a task together, so that each task counts and merges both:

```text
mask, image       mask, image       mask, image
     │                 │                 │
     v                 v                 v
┌─────────┐       ┌─────────┐       ┌─────────┐
│  count  │       │  count  │       │  count  │
└────┬────┘       └────┬────┘       └────┬────┘
     └────────┬────────┘                 │
              v                          │
         ┌─────────┐                     │
         │  merge  │                     │
         └────┬────┘                     │
              └────────────┬─────────────┘
                           v
                      ┌─────────┐
                      │  merge  │
                      └────┬────┘
                   ┌───────┴───────┐
                   v               v
              ┌─────────┐     ┌─────────┐
              │  read   │     │  read   │
              │ batch 1 │     │ batch 2 │
              └─────────┘     └─────────┘
```

A chunk that the bounding boxes of the instances do not reach has no task and is not read.

**Batches and bundles.** A task may hold 256 MiB of counts. A merge holds three sets of them, the two it
adds and their sum, so the counts of one set may take a third of that. With 65,536 bins of 4 bytes, that
is 341 histograms; with 256 bins, 87,381. In the first pass, every instance has one histogram per
channel, and a batch takes every instance and as many channels of a chunk of channels as fit. If
one channel does not fit, a batch takes one channel and as many instances as fit. In the later passes, a
batch takes as many of the histograms that are searched as fit.

A batch never spans two chunks of channels. If the image has a chunk per channel, each batch has one
channel, and a task for each would group the same mask again and again. Bundles prevent that. For
100 instances and 7 channels of a uint16 image:

```text
one chunk of 7 channels: no two batches fit together
  channel      0   1   2   3   4   5   6
  batch        [    1    ] [    2    ] [3]
  histograms       300         300     100
  bundle       [    1    ] [    2    ] [3]

7 chunks of one channel: three batches fit together
  channel      0   1   2   3   4   5   6
  batch       [1] [2] [3] [4] [5] [6] [7]
  histograms  100 100 100 100 100 100 100
  bundle       [    1    ] [    2    ] [3]
```

The chunks of the image that a counting task receives for its bundle stay within 256 MiB too, unless one
alone is larger.

**Every bundle reads for itself.** If the bundles shared the tasks that read the mask and the image, Dask
would work on all bundles at once, as each chunk it has read serves all of them. A tree of merges ends
only when its last chunk is counted, so the counts of all bundles would be in memory until the end. Each
bundle therefore gets its own copies of those tasks (`_copy_tasks`), and Dask finishes one bundle before
the next:

```text
shared reads                   own reads

chunk 0 ──┬──> bundle 1        chunk 0 ───> bundle 1
          └──> bundle 2        chunk 1 ───> bundle 1, now done
chunk 1 ──┬──> bundle 1        chunk 0 ───> bundle 2, read again
          └──> bundle 2        chunk 1 ───> bundle 2, now done

both in memory to the end      one in memory at a time
```

In a test with 8 channels and room for one per task, this held about 80 MiB instead of 390. The price is
reading the mask, and the chunks of the image that several bundles need, once per bundle. A pass with one
bundle reads everything once.

The peak memory of each task is in the Notes of {class}`~harpy.aggregation.DistributionAggregator`.

## The steps in the code

| Step                                                | Function                                    | Runs                         |
| --------------------------------------------------- | ------------------------------------------- | ---------------------------- |
| 1. The bounding box and area of every instance      | `compute_instance_boxes`                    | once, one pass over the mask |
| 2. Choose between tiles and histograms              | `choose_path`                               | once                         |
| 3. Split the pass into batches                      | `first_pass_batches`, `search_batches`      | once per pass                |
| 4. Bundle the batches, and write the tasks          | `bundle_batches`, `_pass_tasks`             | once per pass                |
| 5. Group the mask by label, and count               | `_count_bundle`                             | a task per bundle and chunk  |
| 6. Add up the counts                                | `_merge_bundle`                             | a task per two results       |
| 7. Read the statistics, or the ranks for a new pass | `_read_batch`                               | a task per batch             |
| 8. Make a chunk of the result from the batches      | `_finish_first_pass`, `_finish_second_pass` | a task per chunk of channels |

The tasks call the functions of `_histogram.py`:

- **Step 5:** `count_chunk` in pass 1, and `count_search` in later passes.
- **Step 6:** `merge_histograms`.
- **Step 7:** `histogram_stats` for images of 16 bits or less. For 32 bits, `start_quantile_search` in
  pass 1, and `next_search` in later passes.
- **Step 8:** `finish_quantiles`, for images of 32 bits.

`_run_histograms` runs steps 3 to 7 for every pass. After the passes of the MAD of an image of 32 bits,
it makes the result itself, with `finish_mad`, instead of step 8. The result is an array of instances ×
channels × statistics, as from the tiles, with one chunk per chunk of channels and the instances sorted
by id. `nan_policy` is applied as [on the tiles](aggregation.md#collecting-the-results).

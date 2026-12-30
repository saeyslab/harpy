# Faster per-cell statistics: roadmap

Date: 2026-12-30. Status: goals agreed. Implemented: change 2, and the background part of change 5.

This document covers the speed and memory of `harpy.aggregation.MomentAggregator` and
`DistributionAggregator`: what limits them, what we change in Harpy, and what we leave to other libraries.
Links to the code are permalinks at 31caa21, the version that was measured.

## Goals and scope

1. **In memory: as fast as Polars, or faster**, with less memory.
2. **From disk: use the reader well.** Real images are read from Zarr, and reading is the main limit there.

The speed of Zarr itself is out of scope: that belongs in zarr-python or another Zarr reader. In scope is how
Harpy asks for the data: in how many tasks, and how many channels per task.

## Summary

| Change                                                     | Gain in memory                          | Gain from disk                    |
| ---------------------------------------------------------- | --------------------------------------- | --------------------------------- |
| 1. Fewer, larger tasks when chunks hold one channel        | median 1.2×, mean and variance 2× to 3× | **1.9× to 2.6×**                  |
| 2. Order the values per cell, not per tile                 | **median 2× to 3×**                     | 7–13%, or 2× with a faster reader |
| 3. Find the pixels of each cell faster                     | needed to match Polars for the median   | expected to be small              |
| 4. 8-bit images: tiles instead of histograms by default    | not measured                            | 1.2× to 10× on this image         |
| 5. Mean and variance in one pass, no background by default | up to 2×                                | 5–8%                              |

The gains of changes 2 and 5 come from prototypes. Those of change 1 come from reading the image with 4 channels
per chunk instead of 1. Change 3 has no prototype yet.

Order: 1 and 2 first, as separate pull requests that can go in parallel. Then 3, 4 and 5. Change 1 serves mainly
real data from disk; changes 2 and 3 serve the comparison in memory.

## Decisions

- [x] `MomentAggregator` no longer returns the background by default. No backward compatibility.
- [x] Change 1 may use at most the memory that 4 channels per chunk need now: about 1.5 GB extra for the median on
      the 8192 × 8192 crop in memory.
- [x] The speed of the Zarr reader is out of scope.
- [ ] When to run the final benchmark: decided together, once we see how the refactor goes.

## Where Harpy stands

One image: uint16, 19 channels, 35592 × 69367 pixels, 1.4 million cells. 32 threads unless given. "1 channel" is
one channel per Dask chunk, as the image is stored and as `da.from_zarr` gives it. Memory is the extra peak
memory of the first run.

### The full image, from disk

One run each, with the standard Zarr reader:

| Version                            | Median          | Mean, variance  | Median, IQR, MAD |
| ---------------------------------- | --------------- | --------------- | ---------------- |
| Harpy, 1 channel                   | 216.8 s, 6.0 GB | 165.9 s, 2.6 GB | not measured     |
| Harpy, 4 channels                  | not measured    | 85.7 s, 3.2 GB  | not measured     |
| Harpy, 19 channels                 | 66.1 s, 8.9 GB  | 70.6 s, 3.9 GB  | 70.5 s, 9.1 GB   |
| Prototype of change 2, 4 channels  | 63.0 s, 6.1 GB  | –               | not measured     |
| Prototype of change 2, 19 channels | 61.3 s, 7.4 GB  | –               | 65.1 s, 7.6 GB   |
| Prototype of change 5, 19 channels | –               | 66.2 s, 3.8 GB  | –                |

### In memory, against Polars

8192 × 8192 pixels, 19 channels per chunk, three runs each in one job. The times leave out the copy that Dask makes of a
NumPy array, see [Outside these changes](#outside-these-changes):

| Statistics       | Threads | Harpy now   | Best prototype  | Polars          |
| ---------------- | ------- | ----------- | --------------- | --------------- |
| median           | 1       | 16.0–16.3 s | **6.9–7.7 s**   | 7.6–7.7 s       |
|                  | 8       | 3.7 s       | **1.14–1.16 s** | 1.25–1.28 s     |
|                  | 32      | 2.0 s       | 0.72–1.02 s     | **0.56–0.60 s** |
| median, IQR, MAD | 1       | 19.2–20.1 s | **16.0–16.2 s** | 37.2–37.8 s     |
|                  | 8       | 4.1–4.3 s   | **2.4 s**       | 5.7–6.0 s       |
|                  | 32      | 2.1–2.2 s   | **1.1–1.3 s**   | 2.6–3.0 s       |
| mean, variance   | 8       | 1.14–1.18 s | **0.60–0.66 s** | 1.38–1.45 s     |
|                  | 32      | 0.61–0.62 s | **0.50–0.59 s** | 0.57–0.61 s     |

The prototypes used up to 1.2 GB extra. Polars needed about 3 GB for its table of pixels, and up to 16.6 GB for
the median, IQR and MAD.

One gap is left: the median on 32 threads. The median calculation itself takes only 0.16 s there. Most of the
rest is finding the pixels of each cell (change 3) and Dask.

## The GIL

Python lets only one thread run Python code at a time: the one that holds the GIL. Compiled code can release it.

**There is little left to release in Harpy.** All its numba functions already do (`nogil=True`). So do the heavy
NumPy calls of the tiled path, such as `searchsorted` and copying or selecting pixels; `bincount` only does in
part. What still holds the GIL is the Python code between them: Dask starting each task, Zarr handling each
chunk, and short steps in Harpy. The cost therefore grows with the number of tasks and threads.

Ways around it, from disk, 16384 × 16384 pixels. One run for 8 and 16 threads, two for the others:

| Setup                              | Mean, variance: 1 channel | 19 channels | Median: 1 channel | 19 channels |
| ---------------------------------- | ------------------------- | ----------- | ----------------- | ----------- |
| 32 threads                         | 19.0 s                    | 8.3 s       | 33.8–34.1 s       | 10.2–10.4 s |
| 16 threads                         | 13.6 s                    | 6.8 s       | 13.4 s            | 9.5 s       |
| 8 threads                          | 10.8 s                    | 7.8 s       | 17.8 s            | 13.6 s      |
| 4 processes of 8 threads           | 12.6–13.0 s               | 3.8–4.3 s   | 25.6–26.3 s       | 9.1 s       |
| 32 threads, `zarrs` reader         | 14.6 s                    | 2.5 s       | 26.0–26.2 s       | 6.5–6.6 s   |
| 32 threads, Python without the GIL | 5.5–5.8 s                 | 5.4–5.5 s   | 8.8–9.0 s         | 7.5 s       |

With 4 channels per chunk, 32 threads take 10.1–10.4 s for mean and variance, and 13.0–13.2 s for the median.

Recommendations:

1. **In Harpy: fewer, larger tasks** (change 1). With one channel per chunk, more processes or a faster reader do not
   make up for the many tasks.
2. **In the documentation**, as advice for users:
   - Read the image with about 4 channels per chunk, or more if there is enough memory.
   - With one channel per chunk, use 8 to 16 threads, not 32.
   - Try the `zarrs` reader. It needs one Zarr setting and no change to Harpy, and gains most with larger chunks.
   - Several worker processes help mean and variance with larger chunks, and the median less.
3. **Later: Python without the GIL.** It largely removes the problem, but every dependency of Harpy must support it.
4. **For new code:** keep `nogil=True`, and do the work of a tile in a few compiled calls, not in many short
   NumPy steps.

## Change 1: fewer, larger tasks

`MomentAggregator` already handles all channels of a tile in one task, up to [`max_task_bytes`][max_task_bytes], and is
still slow with one channel per chunk. **So the tasks that read the image must become fewer too, not only those that
compute.** `DistributionAggregator` has a statistics task [per tile and channel chunk][stats_tasks], so it has both
problems.

Measured from disk, on 16384 × 16384 pixels:

- **Reading each channel inside the statistics task** depends on the aggregator:
  - `MomentAggregator`: 9.9 s and 1.6 GB, against 19.0 s now. About as fast as 4 channels per chunk.
  - `DistributionAggregator`: 42–43 s, slower than the 34 s now. Neighbouring tiles need parts of the same chunks,
    which are then read more than once. Not an option in this form.
- **Four channels per chunk** give most of the gain: 13.0–13.2 s and 2.1 GB for the median, against 10.2–10.4 s and
  5.2 GB with 19.

Tasks:

- [ ] `DistributionAggregator`: prototype one task that reads a group of about 4 channels of an image chunk, once,
      and gives it to all tiles that need it. Give the statistics tasks the same groups.
- [ ] `MomentAggregator`: compare that with reading inside the statistics task.
- [ ] Handle images that are themselves computed: shared steps before the reading must not run twice.
- [ ] Choose the size of the group from a memory budget, as `max_task_bytes` does.
- [ ] Apply it to the histogram path too.
- [ ] Check it with the distributed scheduler as well as with threads.

Done when, with one channel per chunk: 32 threads are not slower than 16; the time is within 25% of 4 channels per
chunk; and the extra memory stays within the limit under [Decisions](#decisions).

## Change 2: order the values per cell

Now, [`sort_by_instance`][sort_by_instance] sorts all pixel values of a tile together, for every channel. That
orders more than is needed, and it slows down on many threads: 5.6 ms per call on 1 thread, 19.6 ms on 32. The
likely reason is that the threads share the processor's cache; this was not measured directly.

The new design: [`_group_tile`][_group_tile] orders the pixels by cell, once per tile, as runs of neighbouring
pixels. Then one compiled call per channel gathers the values of each cell into a small buffer and orders only those.
Two versions, both with buckets scaled to the range of values in the cell:

- **Sort the whole cell.** Serves the median, quantiles, IQR and MAD, with the existing
  [`compute_instance_stats`][compute_instance_stats]. Start with this one.
- **Find only the middle values.** For the median alone: 3.6 ms per call against 8.5 ms, on 32 threads. This is the
  version that gets close to Polars, so add it as a second step.

From disk, on 16384 × 16384 pixels with 19 channels per chunk, simpler prototypes took 8.9 s instead of 10.2–10.4 s for
the median, and 9.8 s instead of 10.9–11.0 s for median, IQR and MAD. With the `zarrs` reader, the median went from
6.5–6.6 s to 3.2–3.4 s: the calculation counts from disk too, once reading is fast.

Tasks:

- [x] Implement the sort per cell for every dtype, with NaN and infinite values as now. The prototypes only handle
      unsigned integers of up to 16 bits.
- [x] Add the version for the median alone.
- [x] [Assemble the tile][_tile_statistics] a few channels at a time, up to 8 MiB. More at a time took more memory, and
      was faster only for a sparse mask in chunks of 1024 × 1024 on 32 threads.
- [x] Measure masks with a few very large cells. The new sort is faster there too, so the old one is gone.
- [x] Update [the memory estimate of a task][tile_bytes], which decides when `method="auto"` takes the histograms, and
      the memory given in the docstrings.
- [x] Update `docs/development/aggregation.md`. Its figure still holds.

Done when: the values equal the current ones exactly; with 19 channels per chunk in memory, the median takes at most
1.2 s on 8 threads, and median, IQR and MAD at most 1.3 s on 32; and nothing gets slower on 1, 8 or 32 threads.

Result: met, except for one channel per chunk on 32 threads in memory (below). "Old" is the version before this change.

In memory, 8192 × 8192 pixels, 3 runs each (Polars on 1 thread: 2):

| Statistics       | Channels per chunk | Threads | Old         | New         | Polars      |
| ---------------- | ------------------ | ------- | ----------- | ----------- | ----------- |
| Median           | 19                 | 1       | 16.5–16.7 s | 5.3–5.7 s   | 7.6–7.7 s   |
|                  |                    | 8       | 3.7–3.8 s   | 0.98–1.03 s | 1.25–1.27 s |
|                  |                    | 32      | 2.1–2.2 s   | 0.63–0.74 s | 0.58–0.62 s |
|                  | 1                  | 8       | 4.0–4.2 s   | 1.6–1.7 s   | –           |
|                  |                    | 32      | 2.8–3.0 s   | 2.9–3.0 s   | –           |
| Median, IQR, MAD | 19                 | 1       | 19.2–19.4 s | 10.9–11.2 s | 37.1–37.3 s |
|                  |                    | 8       | 4.1–4.2 s   | 1.8–1.9 s   | 5.7–6.0 s   |
|                  |                    | 32      | 2.2–2.3 s   | 0.86–0.99 s | 2.6–2.9 s   |
|                  | 1                  | 8       | 4.4–4.6 s   | 2.3–2.4 s   | –           |
|                  |                    | 32      | 2.9–3.1 s   | 2.9–3.1 s   | –           |

- **One channel per chunk on 32 threads has no gain.** In a second test of the median, with four processes per
  version, a nearly final version was about 20% slower than the old one (2.7–3.0 s against 2.4 s). The tasks have
  become so short that the threads wait for the GIL most of the time. That is for change 1.
- **Extra memory**, median, 19 channels per chunk, 32 threads: from 2.4 GB to 1.0 GB.
- **Other data** (float32, large cells, a sparse mask, a noisy mask), 19 channels per chunk: 1.4× to 4.1× faster on
  1, 8 and 32 threads.

From disk, with the standard Zarr reader:

| Image         | Statistics       | Channels per chunk | Threads | Old         | New         |
| ------------- | ---------------- | ------------------ | ------- | ----------- | ----------- |
| 16384 × 16384 | Median           | 19                 | 8       | 13.5–13.6 s | 7.4–7.5 s   |
|               |                  | 19                 | 32      | 10.3–10.7 s | 9.3–9.8 s   |
|               |                  | 4                  | 32      | 13.3–13.9 s | 12.6–12.8 s |
|               |                  | 1                  | 32      | 33.9–34.2 s | 27.6–27.8 s |
|               | Median, IQR, MAD | 19                 | 8       | 14.7–14.8 s | 8.5–8.7 s   |
|               |                  | 19                 | 32      | 10.8–11.0 s | 9.4–9.8 s   |
|               |                  | 4                  | 32      | 16.9–17.0 s | 13.5 s      |
|               |                  | 1                  | 32      | 39.6–39.7 s | 28.4–28.8 s |
| Full image    | Median           | 19                 | 32      | 67.4 s      | 62.8 s      |
|               | Median, IQR, MAD | 19                 | 32      | 71.2 s      | 65.9 s      |

The full image has one run each. Its extra memory went from 8.8–8.9 GB to 6.7–6.8 GB. On the crop, 8 threads are now
faster than 32; the full image was not measured on 8.

## Change 3: find the pixels of each cell faster

After change 2, this is the largest part of the median that is left besides the calculation itself: up to a third of the
time on 1 thread. [`_group_tile`][_group_tile] does a binary search for every pixel of the tile, background included.

Change 2 did most of this, as it needs the runs: the step went from 19.9 ms to 2.9 ms per tile on 1 thread. The
median on 32 threads is now close to Polars: 0.63–0.74 s against 0.58–0.62 s. Decide whether the rest is worth it.

- [ ] Measure the parts of this step on 1, 8 and 32 threads.
- [x] One compiled pass that looks up the cell once per run of equal labels, not once per pixel, and returns
      the runs that change 2 needs. A run is about 15 pixels long in this image.
- [ ] Compare it with the lookup table that [`_group_labels`][_group_labels] uses for the moments.

Done when: the median in memory on 32 threads is not slower than Polars in the same job. If Dask's own overhead
prevents that, report how close we get.

## Change 4: the default for 8-bit images

All results above come from the **tiled** path, which Harpy takes for this uint16 image. For images of 8 bits,
`method="auto"` [takes the histograms][choose_path] up to 87,381 cells, as they were faster in earlier
measurements. On an 8-bit version of our image, they were slower in every setting we tried. Median, IQR and MAD, from
disk, 6144 × 6144 pixels, 79,777 cells:

| Channels per chunk | Threads | Histograms (default) | Tiles     |
| ------------------ | ------- | -------------------- | --------- |
| 1                  | 1       | 16.8 s               | 13.7 s    |
|                    | 8       | 4.6–5.1 s            | 2.8–3.0 s |
|                    | 32      | 10.4–10.5 s          | 3.8–4.3 s |
| 4                  | 8       | 5.4–5.6 s            | 2.6 s     |
|                    | 32      | 11.7–11.8 s          | 1.8–1.9 s |
| 19                 | 8       | 9.5–9.6 s            | 2.5–2.6 s |
|                    | 32      | 20.1–21.2 s          | 1.9–2.0 s |

On a smaller crop with 32,954 cells, the histograms took 1.3 to 4.2 times as long. Both paths gave the same summed values.
The histograms suffer more from the GIL: without it, they take 2.2–2.5 s instead of 10.4–10.5 s with one channel per
chunk, against 1.4–1.5 s for the tiles.

- [ ] Repeat this on another 8-bit image and mask, with few large cells, where the histograms may win.
- [ ] If the result holds, let `method="auto"` treat 8-bit images as it treats 16-bit ones: tiles, unless the largest
      tile needs too much memory. Update the message, the table in the docstring and `docs/development/histograms.md`.
- [ ] Find out why more channels per chunk make the histograms slower.

The histograms stay: they need no tiles, so they are the way out when a tile is too large for memory.

## Change 5: mean and variance in one pass, without the background

**Background.** Without an `index`, `MomentAggregator` [returns a row for label 0][background]. From now on, it returns that
row only if `index` contains 0. `DistributionAggregator` already leaves it out by default. This part is small and does not
depend on the other changes.

- [x] Change the default, the docstrings and `docs/development/moments.md`.
- [x] `get_instance_size` uses this default, and documented that it includes the background. Change its docstring and
      tests. Its callers either drop the background, join on existing cells, or pass an `index`.
- [x] Remove the code that drops the row: `_without_background` in `_add_feature_matrix.py`, and the drops in
      `_allocation_intensity.py` and `hp.qc.segmentation_histogram`.
- [x] A mask without cells then gives tables without rows. Add a test.

**One pass.** [`_image_kernel`][_image_kernel] reads every pixel twice, background included. For integers of up to 16
bits, one pass over the runs of pixels of each cell can add up the values and their squares. On 32 threads in memory
with 19 channels per chunk, two jobs gave 0.40–0.43 s and 0.50–0.59 s, against 0.57–0.65 s now. With 4 channels per
chunk there was no gain on 32 threads (0.95–1.00 s against 0.71–0.93 s), so measure again after change 1.

- [ ] Measure how much comes from the single pass, and how much from leaving out the background.
- [ ] Use sums that cannot overflow: the prototype's do after 65,537 neighbouring pixels of the highest value.
- [ ] Keep the variance of a constant cell exactly 0, as the skewness and kurtosis depend on it, and test a small variance
      around a high mean.
- [ ] Skewness, kurtosis, floats and larger integers keep two passes. Leave out the background there too.

Done when: `test_reference.py` passes with its current tolerances, and mean and variance in memory are not slower than now
in any setting, and faster on 1 and 8 threads.

## Outside these changes

- **The speed of the Zarr reader.** Reading all chunks of the 8192 × 8192 crop on 32 threads takes 1.4–2.3 s with
  zarr-python, about 1.25 s with `zarrs`, and 0.17 s when the same files are opened and decompressed directly. We
  can report this to zarr-python.
- **The copy of an image in memory.** `da.from_array` copies a NumPy array first, in one thread: about 0.7 s and 3 GB on
  the 8192 × 8192 crop. That is as long as the fastest median above. It happens before Harpy gets the array, but it
  counts for the user, and against Polars. Document how to avoid it, and check whether Harpy makes such arrays itself.
- **Python settings.** A shorter thread switch interval gave a small gain, and memory allocator settings none.

## Checking each change

- **Values.** `test_reference.py` compares every statistic with SciPy for all dtypes, 2D and 3D masks, NaN and infinite
  values. It must pass without looser tolerances. Its test of the moments expects the background, so change 5 adapts that.
- **Speed and memory.** Measure from disk first, then in memory. Compare the old version, the new version and Polars in the
  same job, on a node with nothing else running, on 1, 8 and 32 threads, with at least three runs each. Finish with the
  full image. Report results that get worse as well.
- **Fairness.** In the earlier tests from disk, Polars used the standard Zarr reader. If Harpy is shown with `zarrs`,
  Polars must be too.
- **Other data.** Everything here comes from one image and one processor type. Before merging, also measure a float32
  image, a mask with large cells and a sparse mask.

## Source of the numbers

The scripts and raw results are in the benchmark folder `benchmark_harpy_aggregation`, outside this repository:

| Results                                             | Content                                              |
| --------------------------------------------------- | ---------------------------------------------------- |
| `results/why_1573905.jsonl`, `_1573923`, `_1573928` | first diagnosis, in memory; sort times; reading only |
| `results/why_1574037.jsonl`                         | from disk: prototypes and the ways around the GIL    |
| `results/why_1574048.jsonl`                         | the full image                                       |
| `results/why_1574066.jsonl`                         | in memory, against Polars                            |
| `results/why_1574097.jsonl`                         | histograms against tiles, 8-bit                      |

The scripts are `why.py`, `why_sort.py`, `why_disk.py` and `why_select.py` in `scripts/`. Ranges cover all runs of a setting.

"From disk" is Zarr on the local disk of the node, with the files already in the system's file cache. The network drive
gave about the same time: 3.5–3.6 s for the median on the 8192 × 8192 crop with 19 channels per chunk. The node's file
cache was emptied before each of those runs, but the file server may still have had the files in its own cache.

[sort_by_instance]: https://github.com/saeyslab/harpy/blob/31caa21/src/harpy/aggregation/distribution/_order_statistics.py#L150
[compute_instance_stats]: https://github.com/saeyslab/harpy/blob/31caa21/src/harpy/aggregation/distribution/_order_statistics.py#L456
[_group_tile]: https://github.com/saeyslab/harpy/blob/31caa21/src/harpy/aggregation/distribution/_aggregator.py#L1083
[_tile_statistics]: https://github.com/saeyslab/harpy/blob/31caa21/src/harpy/aggregation/distribution/_aggregator.py#L1171
[stats_tasks]: https://github.com/saeyslab/harpy/blob/31caa21/src/harpy/aggregation/distribution/_aggregator.py#L566
[tile_bytes]: https://github.com/saeyslab/harpy/blob/31caa21/src/harpy/aggregation/distribution/_histogram_plan.py#L53
[choose_path]: https://github.com/saeyslab/harpy/blob/31caa21/src/harpy/aggregation/distribution/_histogram_plan.py#L92
[_group_labels]: https://github.com/saeyslab/harpy/blob/31caa21/src/harpy/aggregation/_partials.py#L77
[max_task_bytes]: https://github.com/saeyslab/harpy/blob/31caa21/src/harpy/aggregation/moments/_aggregator.py#L290
[_image_kernel]: https://github.com/saeyslab/harpy/blob/31caa21/src/harpy/aggregation/moments/_aggregator.py#L494
[background]: https://github.com/saeyslab/harpy/blob/31caa21/src/harpy/aggregation/moments/_aggregator.py#L230

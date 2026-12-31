# Faster per-cell statistics: roadmap

Date: 2026-12-31. Status: goals agreed. Implemented: change 2, and the background part of change 5. Next: change 1,
whose [design](#design) is agreed.

This document covers the speed and memory of `harpy.aggregation.MomentAggregator` and
`DistributionAggregator`: what limits them, what we change in Harpy, and what we leave to other libraries.
Links to the code are permalinks at 31caa21, the version that was measured.

## Goals and scope

1. **In memory: as fast as Polars, or faster**, with less memory.
2. **From disk: use the reader well.** Real images are read from Zarr, and reading is the main limit there.

The speed of Zarr itself is out of scope: that belongs in zarr-python or another Zarr reader. In scope is how
Harpy asks for the data: in how many tasks, and how many channels per task.

## Summary

| Change                                                     | Gain in memory                        | Gain from disk                    |
| ---------------------------------------------------------- | ------------------------------------- | --------------------------------- |
| 1. Fewer, larger tasks when chunks hold one channel        | 1.1× to 2×, most on 16 and 32 threads | **1.5× to 2.6×**                  |
| 2. Order the values per cell, not per tile                 | **median 2× to 3×**                   | 7–13%, or 2× with a faster reader |
| 3. Find the pixels of each cell faster                     | needed to match Polars for the median | expected to be small              |
| 4. 8-bit images: tiles instead of histograms by default    | not measured                          | 1.2× to 10× on this image         |
| 5. Mean and variance in one pass, no background by default | up to 2×                              | 5–8%                              |

The gains of changes 1, 2 and 5 come from prototypes. Those of change 1 are for groups of 8 channels, compared with
the code after change 2. Change 3 has no prototype yet.

Order: 1 and 2 first, as separate pull requests that can go in parallel. Then 3, 4 and 5. Change 1 serves mainly
real data from disk; changes 2 and 3 serve the comparison in memory.

## Decisions

- [x] `MomentAggregator` no longer returns the background by default. No backward compatibility.
- [x] Change 1 may use at most the memory that 4 channels per chunk need now: about 1.5 GB extra for the median on
      the 8192 × 8192 crop in memory. (Agreed before change 2, which lowered what 4 channels need to 1.1 GB.)
- [x] Change 1 gets a parameter, `max_read_bytes`, with a default of 16 MiB.
- [x] In change 1, `MomentAggregator` reads the image inside the statistics task, where groups are used.
- [x] The two speed targets of change 1 may be met only partly. See [Against the targets](#against-the-targets).
- [x] The histograms get no groups.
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

These numbers are from before change 2. Everything below was measured after it.

### Design

Status: agreed. A prototype outside this repository has been measured, nothing is implemented in Harpy yet.

**One task reads a group of channels of an image chunk, and the statistics tasks work on the same groups.** For one
image chunk with one channel per chunk, and groups of 8:

```text
now        read c0 ──> statistics c0          19 tasks that read, and 19 per tile that compute
           read c1 ──> statistics c1
           ...

proposed   read c0–c7   ──> statistics c0–c7     3 tasks that read, and 3 per tile that compute
           read c8–c15  ──> statistics c8–c15
           read c16–c18 ──> statistics c16–c18
```

1. **One call to Zarr per group.** Fewer tasks alone are not enough: with groups of 4 that still call Zarr once per
   channel, the median takes 18.9–19.2 s on 32 threads, and with one call per group 15.9 s. Channels that nobody asked
   for must not be read, for example when the image is a selection of channels; the prototype does not take care of that
   yet. If the channels are not read from a Zarr array, the task makes them one after another.
2. **No copies.** The task returns its channels as separate arrays, not as one new array. For an image in memory these
   are the arrays that are already there. The prototype that did copy needed 1.9 GB instead of 1.1 GB for the median.
3. **A parameter `max_read_bytes`, by default `"16MiB"`, in both classes.** A group takes as many channel chunks as fit in
   it: 8 channels of 1024 × 1024 pixels in 16 bits, 4 in 32 bits, or 2 of 2048 × 2048 in 16 bits. If fewer than two fit,
   there are no groups, and Harpy works as it does now. So a small value turns the groups off. The parameter limits what
   is read in one go, not the memory of the whole calculation. [Why 16 MiB](#why-16-mib) has the measurements.
4. **Shared steps stay tasks of their own.** If several channels, or the mask, need the same earlier step, that step is
   not moved into the group tasks, so it runs once.
5. **Only the tiles and `MomentAggregator`.** The histograms stay as they are: groups make them slower (below).

**`MomentAggregator` reads inside the statistics task.** Its spatial chunks do not overlap, so no other task needs the
same image chunk. The statistics task therefore reads the image itself: it reads a group, computes, releases it, and reads
the next. `DistributionAggregator` cannot do this, because neighbouring tiles need parts of the same chunks.

```text
one task   read c0–c7 ──> compute ──> read c8–c15 ──> compute ──> read c16–c18 ──> compute
```

`max_task_bytes` stays, and still limits how much image data one task handles in total; `max_read_bytes` is how much of
that it reads at a time. As above, this applies only where at least two channel chunks fit in a group. Otherwise the
image is read in tasks of its own, as now. With large chunks, reading inside costs too much memory
([numbers](#reading-inside-the-statistics-task)).

**What users will notice.** The array of `DistributionAggregator.aggregate_stats_lazy` gets larger chunks along the
channels: 8, 8 and 3 instead of 19 times 1 in the example. Its values and its shape stay the same, and so do the tables of
`aggregate_stats`.

### What the prototype gives

One channel per chunk, three runs each in memory and two from disk, except one from disk for "now" with 32 Zarr threads.
The summed values were the same in every run. The column "4 channels" is the target: an image with 4 channels per chunk,
without groups.

In memory, 8192 × 8192 pixels, without copies:

| Statistics     | Threads | Now       | Groups of 4 | Groups of 8 | All 19 in one group | 4 channels  |
| -------------- | ------- | --------- | ----------- | ----------- | ------------------- | ----------- |
| Median         | 8       | 1.6–1.7 s | 1.2–1.3 s   | 1.3 s       | 1.2–1.3 s           | 1.0–1.1 s   |
|                | 16      | 2.0 s     | 1.0–1.1 s   | 1.0–1.1 s   | 1.0 s               | 0.74–0.77 s |
|                | 32      | 2.7–3.0 s | 1.6–1.7 s   | 1.6–1.7 s   | 1.3 s               | 1.2–1.3 s   |
| Mean, variance | 8       | 1.4–1.5 s | 1.3–1.4 s   | 1.3 s       | 1.3 s               | 1.2–1.3 s   |
|                | 16      | 2.0–2.2 s | 1.0 s       | 1.0 s       | 0.9–1.0 s           | 0.82–0.83 s |
|                | 32      | 2.3 s     | 1.3–1.4 s   | 1.2–1.3 s   | 1.1–1.2 s           | 0.78–0.91 s |

"Now" on 16 threads varies: in another job it took 1.3–1.8 s for the median, and 1.2–2.1 s for mean and variance.

From disk, 16384 × 16384 pixels, with the standard Zarr reader. Zarr has threads of its own, besides those of Dask:

| Statistics     | Dask threads | Zarr threads | Now         | Groups of 8 | 4 channels  |
| -------------- | ------------ | ------------ | ----------- | ----------- | ----------- |
| Median         | 16           | 32           | 20.9 s      | 7.9–8.1 s   | 6.9 s       |
|                | 32           | 32           | 27.6 s      | 14.0–14.5 s | 12.9–13.0 s |
|                | 32           | 4            | 25.7–26.3 s | 10.4–11.1 s | 8.8–9.3 s   |
| Mean, variance | 16           | 32           | 12.8 s      | 7.4 s       | 6.3–6.6 s   |
|                | 32           | 32           | 19.1 s      | 12.9 s      | 10.4 s      |
|                | 32           | 4            | 16.1–16.2 s | 9.5 s       | 6.0–6.5 s   |

In both tables, mean and variance use groups in a task of their own, not read inside the statistics task. In the rows with
32 Zarr threads the groups still made the copies. Without them, a later job gave 13.7 s for the median on 32 threads and
8.3–8.4 s on 16, and 11.3–11.6 s and 7.9–8.0 s for mean and variance.

- **Extra memory** on 32 threads. In memory, the median needs 1.1 GB, as now and as with 4 channels per chunk. From disk with
  4 Zarr threads, groups of 8 need 3.0 GB for the median (2.7 GB now, 2.8 GB with 4 channels per chunk), and 2.2 GB for mean
  and variance (1.7 GB and 2.0 GB).
- **Fewer Zarr threads help on 32 Dask threads**, also with 4 channels per chunk. How much differs per job: the
  median with 4 channels per chunk took 6.6–7.1 s in one job and 8.8–9.3 s in another, against 12.9–13.0 s with 32 Zarr
  threads. This is a Zarr setting (`threading.max_workers`; the tests set `async.concurrency` to the same number), so it
  goes in the documentation, not in Harpy. Zarr makes its threads once, so it must be set before the first read.
- **Limiting how many tasks read at the same time** made little or no difference. Not needed.
- **With the `zarrs` reader**, groups of 4 take 10.4–10.5 s for the median on 32 threads, against 22.7 s now and
  6.5–6.9 s with 4 channels per chunk.
- **The histograms get slower.** Median from disk, on an 8-bit version of the 8192 × 8192 crop, three runs each. The
  first run on 32 threads was sometimes slower and is left out here:

  | Path       | Threads | Now         | Groups of 4 | Groups of 8 | 4 channels  |
  | ---------- | ------- | ----------- | ----------- | ----------- | ----------- |
  | Histograms | 8       | 8.5–8.6 s   | 10.7–11.0 s | 14.9–15.3 s | 10.3–10.5 s |
  |            | 32      | 21.0–21.1 s | 27.4–27.6 s | 34.6–35.2 s | 24.4 s      |
  | Tiles      | 8       | 2.9–3.0 s   | 2.2 s       | 2.1 s       | 1.9–2.0 s   |
  |            | 32      | 6.0 s       | 4.0 s       | 3.6 s       | 3.2 s       |

  Real chunks of 4 channels are slower there too. Finding out why is a task of [change 4](#change-4-the-default-for-8-bit-images).

### Why 16 MiB

The median from disk, one channel per chunk, two runs each. In brackets: the channels per group. "Same" means that only
one channel fits in a group, so nothing changes:

| Image   | Chunk | Threads | No groups   | 16 MiB          | 32 MiB           | 64 MiB               |
| ------- | ----- | ------- | ----------- | --------------- | ---------------- | -------------------- |
| 16-bit  | 1024  | 16      | 21.8–22.1 s | 8.3–8.4 s (8)   | 9.2–9.7 s (16)   | 9.4–9.8 s (all 19)   |
|         |       | 32      | 28.1–28.2 s | 13.7 s (8)      | 13.2–13.5 s (16) | 12.6–12.7 s (all 19) |
|         | 2048  | 16      | 7.3–7.4 s   | 7.3–7.6 s (2)   | 7.9–8.1 s (4)    | 7.9 s (8)            |
|         |       | 32      | 10.1–11.0 s | 9.2–9.3 s (2)   | 8.9–9.3 s (4)    | 9.1 s (8)            |
|         | 4096  | 16      | 16.0–16.1 s | same            | same             | 15.3–15.6 s (2)      |
|         |       | 32      | 16.8–17.0 s | same            | same             | 17.3–17.8 s (2)      |
| float32 | 1024  | 16      | 14.8 s      | 9.8–9.9 s (4)   | 11.4 s (8)       | 11.8–11.9 s (16)     |
|         |       | 32      | 20.4–26.2 s | 14.2–14.4 s (4) | 14.5–14.6 s (8)  | 14.0–14.3 s (16)     |
|         | 2048  | 16      | 8.7–8.8 s   | same            | 10.5–10.7 s (2)  | 10.7–10.8 s (4)      |
|         |       | 32      | 10.4–10.8 s | same            | 11.3–11.6 s (2)  | 11.3–11.4 s (4)      |

The area is 16384 × 16384 pixels, and twice that for chunks of 4096, which would otherwise be fewer than the threads. On
disk, the image is always stored in chunks of 1024 × 1024. An image stored in larger chunks may behave differently.

- **Groups matter for small chunks**, and hardly for large ones, where the tasks are long already.
- **More than 16 MiB gains little**, at most about 7% for the median on 32 threads. For float32 in chunks of 2048 it is
  slower. We do not know why.
- **More takes more memory.** For the median on 32 threads with 16-bit chunks of 2048: 3.4 GB without groups, 4.1 GB with
  16 MiB, 5.1 GB with 64 MiB and 6.0 GB with 128 MiB.
- **Mean and variance** show the same pattern.

### Reading inside the statistics task

Mean and variance from disk, with groups of 16 MiB, two runs each. The memory is for 32 threads:

| Image   | Chunk | Threads | As now              | Groups in their own task | Read inside          |
| ------- | ----- | ------- | ------------------- | ------------------------ | -------------------- |
| 16-bit  | 1024  | 16      | 13.2–13.4 s         | 7.9–8.0 s                | 7.2–7.3 s            |
|         |       | 32      | 19.0–19.5 s, 1.4 GB | 11.3–11.6 s, 2.5 GB      | 9.7–10.0 s, 2.9 GB   |
|         | 2048  | 16      | 7.8–7.9 s           | 7.8 s                    | 6.6 s                |
|         |       | 32      | 9.4–10.0 s, 2.4 GB  | 8.6–8.8 s, 3.0 GB        | 6.8–6.9 s, 4.0 GB    |
|         | 4096  | 16      | 15.2–15.5 s         | same as now              | 15.2–15.3 s          |
|         |       | 32      | 16.6–16.7 s, 4.5 GB | same as now              | 14.6–14.7 s, 10.1 GB |
| float32 | 1024  | 16      | 9.8–9.9 s           | 9.6–9.8 s                | 8.3–8.6 s            |
|         |       | 32      | 17.1–17.8 s, 1.8 GB | 12.5–13.0 s, 3.1 GB      | 9.6–9.8 s, 2.7 GB    |

In memory, with 16-bit chunks of 1024 and groups of 8, reading inside takes 1.1 s on 32 threads, 0.8 s on 16 and 1.2–1.3 s
on 8. In a task of their own the groups take 1.2–1.3 s, 1.0 s and 1.3 s. Both need 1.2 GB on 32 threads.

**So read inside where groups are used, and nowhere else.** With 16-bit chunks of 4096 it needs more than twice the memory,
for 12% less time on 32 threads and none on 16. Float32 in chunks of 2048 and 4096 was not measured, but stays as it is
now too.

### Against the targets

The targets agreed for change 1, with one channel per chunk, and what groups of 8 reach in the prototype. Mean and
variance are read inside the statistics task:

- **Within 25% of 4 channels per chunk: partly.**
  - From disk, with 32 Zarr threads: yes. With 4 Zarr threads, yes for the median. For mean and variance that was only
    measured with groups in their own task, which were about 50% slower.
  - In memory: yes on 8 threads, and for mean and variance on 16. The median on 16 threads, and both on 32, are about
    30–40% slower.
- **32 threads not slower than 16: no.** With 4 channels per chunk they are slower too, except for mean and variance in
  memory, where they are about equal.
- **Extra memory at most 1.5 GB for the median in memory: yes**, 1.1 GB.

We accept that the first two are met only partly. Larger groups would come closer in memory, but from disk they take more
memory. A user can choose them with `max_read_bytes`.

### Tasks

Before building:

- [x] Prototype one task that reads a group of channels, and choose the size of the group.
- [x] `MomentAggregator`: compare groups in a task of their own with reading inside the statistics task, from disk and
      in memory, and choose one.
- [x] Compare budgets of 16 to 128 MiB for chunks of 1024, 2048 and 4096, in 16 and 32 bits, and choose the default.

Build:

- [ ] The parameter `max_read_bytes` in both classes, checked as `max_task_bytes` is, with an error for a size that is not
      positive.
- [ ] A function that turns the image into groups of at most `max_read_bytes`: one call to Zarr per group, no copies, and
      shared steps once.
- [ ] `DistributionAggregator`: the tiles, that is the cut tasks and the statistics tasks, take groups. The histograms
      keep the image as it is.
- [ ] `MomentAggregator`: the statistics task reads its groups one after another, and releases each before the next.
- [ ] Tests:
  - the values equal those without groups exactly;
  - images that are lazy, in memory, sliced, cast to another dtype, rechunked, or a selection of channels;
  - a step that several channels share, or the image and the mask, runs once;
  - Zarr is called once per group, and only for channels that are needed;
  - a small `max_read_bytes`, or large chunks, give the same tasks as now;
  - the chunks of the result of `aggregate_stats_lazy`, and an error about NaN pixels names the right channels.
- [ ] The docstrings, `docs/development/aggregation.md` and `docs/development/moments.md`, and the advice on Zarr's
      threads.

Check:

- [ ] The distributed scheduler as well as threads. The channels of an image in memory may be on different workers there,
      and groups bring them together on one.
- [ ] The time to build the graph for the full image: it has about 45,000 image chunks with one channel per chunk.
- [ ] Everything under [Checking each change](#checking-each-change), with one channel per chunk as well as with larger
      chunks, which must not get slower.

Done when: the values equal the current ones exactly; with one channel per chunk, the times are at least as good as those
of the prototype; the extra memory stays within the limit under [Decisions](#decisions); and nothing gets slower with
larger chunks. The first targets were that 32 threads are not slower than 16, and that the time is within 25% of 4
channels per chunk. We report how close we get to those.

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
- [ ] Find out why more channels per chunk make the histograms slower. The groups of change 1 do the same
      ([numbers](#what-the-prototype-gives)).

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
| `results/change1_1574752.jsonl`, `_1574754`         | change 1, from disk: groups, one call to Zarr        |
| `results/change1_1574771.jsonl`                     | change 1, from disk: Zarr's own threads              |
| `results/change1_1574755.jsonl`                     | change 1, in memory, with copies                     |
| `results/change1_1574775.jsonl`                     | change 1, histograms and tiles, 8-bit                |
| `results/change1_1574796.jsonl`                     | change 1, without copies, in memory and from disk    |
| `results/change1_1575785.jsonl`, `_1575786`         | change 1, budgets, chunk sizes, reading inside       |

The scripts are `why.py`, `why_sort.py`, `why_disk.py` and `why_select.py` in `scripts/`, and for change 1 `change1.py` and
`group_channels.py`. Ranges cover all runs of a setting.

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

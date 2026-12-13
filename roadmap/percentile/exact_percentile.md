# Exact percentiles without crick

Spec for [#269](https://github.com/saeyslab/harpy/issues/269), started 2026-12-13.

This is a working document. It tracks the implementation with the checkboxes below; update it when a
decision is taken or a task is done. Delete it in the last commit of the PR that removes `crick`; the
docstrings then describe the result. That PR references #269 without closing it: #269 stays open
until the CI runs on Python 3.14, in a separate PR.

Sources, all on #269:

- [the issue](https://github.com/saeyslab/harpy/issues/269): the motivation, the alternatives to crick,
  and the histogram for integer images;
- [the radix comment](https://github.com/saeyslab/harpy/issues/269#issuecomment-6519948954): the exact
  percentile for every dtype;
- [the implementation notes](https://github.com/saeyslab/harpy/issues/269#issuecomment-7350097810): the
  call sites, no `ravel`, shared passes, removing the parameters;
- [the independent review](https://github.com/saeyslab/harpy/issues/269#issuecomment-7350699229):
  separate computes per pass, numpy's interpolation, behaviour changes, test gaps;
- [the measurement](https://github.com/saeyslab/harpy/issues/269#issuecomment-7668121514): separate
  computes per pass in the pixel-clustering preprocessing.

Links to code are relative paths without line numbers, as the code moves while it changes.

## Goal

Remove the `crick` dependency, so that Harpy installs on Python 3.14 without a C compiler. Harpy needs
`crick` only for dask's `da.percentile(..., internal_method="tdigest")`; replace those percentiles
with an exact percentile of Harpy's own.

The move to Python 3.14 follows in a separate PR, once this one is merged: the CI from 3.12 and 3.13 to
3.12 and 3.14, and the local environment recreated on 3.14. Until then the CI stays at 3.12 and 3.13,
which have wheels of `crick`, so that old and new results can be compared in the same environments.

## Decisions

- [x] **An exact radix percentile, without a dependency.** Each value maps to an unsigned integer key
      that sorts like the values. Passes count the keys with a bincount, one digit of 16 bits per pass
      (8 for 8-bit types), from the most significant digit. Each pass narrows down the bucket that holds
      each order statistic needed.
- [x] **numpy's semantics, the linear method**, as `np.percentile(values, q)` with `q` a sequence:
  - the virtual index is `(q / 100) * (n - 1)` in float64;
  - `previous` is its floor, and `next` is `previous + 1`;
  - when the virtual index is at least `n - 1`, both are the last value, and gamma is the virtual index
    plus 1, as in numpy's `_get_indexes`;
  - the interpolation is numpy's `_lerp`: `previous + diff * gamma`, or `next - diff * (1 - gamma)`
    when gamma is at least 0.5;
  - for floats, `diff = next - previous` is computed in the input dtype, as numpy does; the result is
    float64. Callers cast it to the dtype they need.
- [x] **Integers: the interpolation in float64.** numpy computes `next - previous` in the input integer
      dtype, which overflows when the range of a signed type exceeds it: `np.percentile` of int16
      `[-30000, 30000]` at 50 is 32768.0 instead of 0. In float64, the result equals numpy's wherever
      numpy does not overflow and the values are below 2^53 in magnitude; that covers every unsigned
      type, which raw images are.
- [x] **±inf: follow numpy.** An interpolation endpoint that is infinite gives NaN:
      `np.percentile([1, 2, inf], 50)`, `np.percentile([1, 2, inf], 100)` and
      `np.percentile([-inf, 1, 2], 0)` are all NaN.
- [x] **NaN is always excluded**, with `isnan`, never by key range: a NaN with its sign bit set has a
      key below −inf. On x86, `0/0` gives such a NaN; on ARM it does not, so tests build it explicitly.
- [x] **Zeros are excluded by default** (`exclude_zeros=True`); −0.0 counts as a zero. The QC histogram
      passes its own `exclude_zeros`.
- [x] **No value left gives NaN.** numpy raises an `IndexError` on an empty array; a channel without
      signal should not stop `hp.im.normalize`.
- [x] **Invalid input:** `q` outside [0, 100] raises numpy's `ValueError`, "Percentiles must be in the
      range [0, 100]"; bool and complex arrays raise a `TypeError`, as in numpy.
- [x] **One `dask.compute` per pass, not one lazy graph.** All arrays and all `q` of a call share each
      pass. The percentiles come back as NumPy values, and the graphs downstream are built from plain
      numbers. In one lazy graph, the output's chunks wait for the percentiles, so the whole image
      stays in memory: on the measurement's 4 × 12288² image, 8.9 GB held for the t-digest against
      0.95 GB for separate computes.
- [x] **The pixel-clustering preprocessing reruns its upstream work for each pass**, rather than
      storing each derived array first. For float32, the blur then runs 3 times instead of once, and
      the whole is still a third faster than today. Storing saves another 20 % of the time, at the cost
      of a temporary store the size of each derived array.
- [x] **Counting per block**, then summing the counts: no `ravel`, which rechunks square tiles, and no
      `da.compress`, which gives chunks of unknown size.
- [x] **Small counts:**
  - in the first pass, dense counts: 256 bins for 8-bit types and 65,536 otherwise;
  - in passes after the first, sparse counts of one combined index, `slot * bins + digit`, for all the
    buckets of an array: the indexes that occur, with their counts. Dense counts would take a row of
    65,536 counters per bucket, two buckets per percentile: with 601 percentiles of a float64 array,
    a test took 5.6 s instead of 0.23 s. The values left in the buckets are few, so the sparse counts
    stay small;
  - all arrays of a call counted in the same pass.
- [x] **Remove the parameters directly**, without a deprecation period: `internal_method` of
      `hp.im.normalize` and `percentile_internal_method` of `hp.qc.image_histogram`. The results change
      anyway, from t-digest estimates to exact values; a deprecated parameter would only be ignored,
      while a removed one fails with a `TypeError` that names it.
- [x] **The guide lines of `hp.qc.image_histogram` always skip NaN**, as the t-digest does today, also
      with `exclude_nan=False`. Zeros follow `exclude_zeros`.
- [x] **Fix the cast in the pixel-clustering preprocessing.** It casts each percentile to the image's
      dtype, so for a uint16 image an exact 10.5 becomes 10. Use `np.result_type(dtype, np.float32)`
      instead: float32 for 8- and 16-bit integers and float32 images, float64 for wider types. The
      derived arrays of a uint16 image then stay float32, with 2 passes per percentile instead of 4.
      Superseded by the next decision: the images are always float32, and so are their percentiles.
- [x] **Remove `cast_dtype` from the pixel-clustering preprocessing, in this PR.** The images are always
      cast to float32 at the start, the default until now. The parameter's only other use, keeping
      another dtype, does not serve pixel clustering: an integer image left uncast is blurred in its own
      dtype, which rounds the blurred values; without `p`, the normalization by the channel sum turns it
      into float64 anyway; and float64 images take twice the memory. Removed without a deprecation
      period, as `internal_method`.
- [x] **`_quantile_background` in `utils/_aggregate.py` stays as it is:** it sits in a commented-out
      block.
- [x] **Dependencies:** remove `crick` from `pyproject.toml`, and relock `uv.lock` (done by the agent).
      The CI stays at 3.12 and 3.13; the move to 3.14 is a separate PR.
- [x] **A public `hp.im.percentile(sdata, image_name, q, ...)`, in this PR**, around a private core,
      `_percentile(arrays, q, ...)` on dask arrays, which the preprocessing needs for derived arrays
      that are not elements of `sdata`.
  - **`percentile` with `q`, as numpy, dask, pandas and xarray:** `q` in [0, 100], the scale of every
    percentile in Harpy (`p_min`, `p_max`, `p`, `p_sum`, `p_post`, `percentile_lines`). The contract,
    "as `np.percentile(values, q)`", reads directly. Singular, as numpy's, also for several `q`.
  - **Per channel:** one row per channel, one column per `q`, as a `pandas.DataFrame`.
  - **Computed at once**, unlike most `hp.im` functions, which return `sdata` with a lazy element; the
    docstring says so, with the number of passes per dtype.

## Open

None.

## Background

### crick

- `crick` 0.0.8, of December 2024, is still the latest release, with wheels for CPython 3.10 to 3.13
  only. On 3.14 it builds from source, which needs a C compiler.
- Of the 392 packages in `uv.lock`, it is the only one without a wheel usable on 3.14. `flowio` and
  `pims` ship only an sdist, but are pure Python.
- dask 2026.8.0 needs `crick` only for `internal_method="tdigest"`. Harpy never imports it.

### Where Harpy uses the t-digest

- `_nonzero_nonnan_percentile` and `_nonzero_nonnan_percentile_axis_0` in
  [`image/_normalize.py`](../../src/harpy/image/_normalize.py), for `hp.im.normalize`. With
  per-channel lists, `normalize` goes through `map_image`, which calls `_normalize` per channel and
  z-slice; with scalars, the percentiles are global.
- The same helpers in
  [`image/pixel_clustering/_preprocess.py`](../../src/harpy/image/pixel_clustering/_preprocess.py),
  for `p`, `p_sum` and `p_post`. The percentiles feed divisions, sums, a blur and thresholds, persisted
  or written once at the end.
- The percentile guide lines of `hp.qc.image_histogram`, in
  [`qc/_qc_image_histogram.py`](../../src/harpy/qc/_qc_image_histogram.py).
- Tests: `test_image_histogram_percentile_guides_are_independent_of_other_percentiles` compares against
  `"tdigest"`. The normalize tests compare against `np.percentile` of all values, zeros included, with
  `atol=0.1`, 10 % of the output range. The pixel-clustering test checks only the element names.

## Design

### Keys

- Unsigned integers: the value itself.
- Signed integers: the bits, with the sign bit flipped.
- Floats: the bits; all of them flipped for a negative value (sign bit set), only the sign bit for the
  others.

`float16` takes one pass, like the other 16-bit types.

### Passes

- The number of passes is the key's width over the digit's: 1 for 8- and 16-bit types, 2 for 32-bit
  types, 4 for 64-bit types.
- The first pass counts all kept values by their top digit. Its total is `n`, which gives the order
  statistics needed: `previous` and `next` of each `q`.
- Each later pass counts, per order statistic, the kept values whose higher digits match its bucket, by
  their next digit. After the last pass, the bucket is the key of the order statistic, which maps back
  to its value.
- Arrays of different dtypes can share a call: each takes its own number of passes.

### Computes

A pass builds one count per array, from per-block counts summed by dask, and computes all of them in
one `dask.compute`. The buckets of the next pass are plain Python integers. A call therefore triggers
as many computes as its widest array has passes, and none while a graph is being built.

### The core

A new module, `src/harpy/image/_percentile.py`, with the private core:

```python
def _percentile(
    arrays: Sequence[da.Array], q: Sequence[float], *, exclude_zeros: bool = True
) -> np.ndarray:
    """Exact percentiles of each array's non-NaN (and, by default, non-zero) values.

    As ``np.percentile(values, q)``, linear method; shape ``(len(arrays), len(q))``, float64,
    NaN for an array without values. One ``dask.compute`` per pass: 1 for 8- and 16-bit types,
    2 for 32-bit, 4 for 64-bit. Every pass covers all arrays and all q.
    """
```

It replaces `_nonzero_nonnan_percentile` and `_nonzero_nonnan_percentile_axis_0`, which are removed.

### The public function

In the same module, exported as `hp.im.percentile`:

```python
def percentile(
    sdata: SpatialData,
    image_name: str,
    q: float | Sequence[float],
    *,
    channel: int | str | Sequence[int | str] | None = None,
    scale: str | None = None,
    exclude_zeros: bool = True,
) -> pd.DataFrame:
    """Exact percentiles of the intensities of an image element, per channel."""
```

- `channel` selects channels by name or index; `None` gives all channels, in the element's order. It
  uses the resolver of the table's feature matrix (`_resolve_channels` in
  `table/_add_feature_matrix.py`), not the one of `hp.qc.image_histogram`: it takes `None`, checks
  the range of an index, drops duplicates, and its errors name the element and list the available
  channels. It moves to `image/_image.py`, next to `get_dataarray`, so that `harpy.image` does not
  import from `harpy.table`; the table module imports it from there. `hp.qc.image_histogram` keeps its
  own.
- `scale` selects a pyramid level of a multiscale image, as in `hp.qc.image_histogram`; `None` gives the
  full resolution.
- The result has one row per channel, and one column per `q`, in the order given; a scalar `q` gives
  one column. The index, named `channel`, holds the channel names; the columns, named `q`, hold the
  `q` values as floats. A duplicate `q` gives a duplicate column, as numpy keeps duplicates.
- NaN is always excluded; zeros are excluded unless `exclude_zeros=False`. A channel without values
  gives NaN.
- All selected channels share each pass. The docstring says that the function computes at once, how
  many passes each dtype takes, and that a lower `scale` is faster but approximate.

## Tasks

### 1. The core and the public function

- [x] `_percentile` in `src/harpy/image/_percentile.py`, with the keys, the passes and the
      interpolation as designed. Each block is counted by a delayed task, and the counts are summed in
      a tree of delayed tasks, 16 at a time; the arrays' graphs are taken unoptimized, so that arrays
      that share upstream work share its tasks in the compute of a pass.
- [x] Move `_resolve_channels` from `table/_add_feature_matrix.py` to `image/_image.py`; the table
      module imports it from there. With `_format_channel_name`, and an `element_name` for the errors,
      since a multiscale element's array is named after its pyramid level. The error for an empty
      selection no longer speaks of intensity-derived features.
- [x] `percentile` in the same module, around `_percentile`, with its docstring and an example.
- [x] Export it as `hp.im.percentile`: `src/harpy/image/__init__.pyi`, and `im.percentile` in the
      Image section of `docs/api.md`.
- [x] The unit tests in `src/harpy/_tests/test_image/test_percentile.py`; see [Tests](#tests).

### 2. `hp.im.normalize`

- [x] Remove `internal_method` from `normalize`, its docstring and the `fn_kwargs` of the per-channel
      path. `hp.pl.calculate_mean_norm` forwards its keyword arguments to `normalize`; no caller passes
      `internal_method` through it.
- [x] `_normalize(arr, p_min, p_max, eps, dtype)` computes both percentiles in one call,
      `_percentile([arr], [p_min, p_max])`, casts them to `dtype`, and builds the normalization from
      them.
- [x] The docstring says that the percentiles are exact, and exclude zeros and NaN; that they are
      computed when `normalize` is called, while the normalized image stays lazy; and that with lists,
      they are computed per channel and z-slice.
- [x] `_nonzero_nonnan_percentile` and `_nonzero_nonnan_percentile_axis_0` stay in `_normalize.py`,
      still on the t-digest, until task 3: only the pixel-clustering preprocessing uses them, and
      removing them here would break it in between.

Checked: with lists, `normalize` goes through `map_image` with `blockwise=False`, and spatialdata's
`map_raster` then calls `_normalize` directly while the graph is built, not inside a dask task; its
computes are ordinary computes.

A behaviour change: on a `SpatialData` object that is not backed by a store, `normalize` used to stay
lazy. It now computes the percentiles when called, 1 to 4 passes by dtype; the normalized image stays
lazy. On a backed store, `add_image` writes the image anyway.

### 3. The pixel-clustering preprocessing

- [x] `p`, `p_sum` and `p_post` from `_percentile`, the channels of all images in one call per
      percentile: a stage then takes the passes of its dtype, whatever the number of images and
      channels. The mean over the images becomes `np.mean` on NumPy values: the mean of the exact
      float64 percentiles, cast once, where the t-digest percentiles were cast to the image's dtype
      before their mean. In `_mean_percentiles` of `_preprocess.py`; `p_post` is now computed after the
      loop over the images, for all of them at once.
- [x] Remove `_nonzero_nonnan_percentile` and `_nonzero_nonnan_percentile_axis_0` from `_normalize.py`.
- [x] Percentiles in `np.result_type(dtype, np.float32)` instead of the image's dtype. Then, with
      `cast_dtype` removed: float32, as the images.
- [x] The docstring: `p`, `p_sum` and `p_post` are exact percentiles of the non-zero, non-NaN values,
      computed when the function is called. First `cast_dtype=None` was described precisely: an 8- or
      16-bit integer image became float32 when divided by its `p` percentiles, while without `p` the
      normalization by the sum still gave float64, as the sum of unsigned integers is uint64. That led
      to removing the parameter.
- [x] Remove `cast_dtype`: the images are cast to float32 at the start, which the docstring says;
      `_mean_percentiles` casts the percentiles to float32.

### 4. `hp.qc.image_histogram`

- [x] Remove `percentile_internal_method` from `image_histogram`, `_plot_histogram_for_channel`, their
      docstrings and both call sites.
- [x] The guide lines from `_percentile` on the channel, with `exclude_zeros`; NaN always skipped. The
      docstring of `percentile_lines` says so. The percentiles take the channel's array before the
      filtering of the histogram, so without `ravel` and `da.compress`; the histogram and the ECDF keep
      their filtered array.
- [x] A guide line whose value is NaN, for a channel without values left, is not drawn: `axvline(nan)`
      draws nothing, but its label would still be placed.

### 5. The dependencies

- [x] Remove `crick` from the dependencies in `pyproject.toml`.
- [x] Relock `uv.lock`, without upgrading other packages: `uv lock` removed only `crick` 0.0.8, 24
      lines.
- [x] Update `.venv`, at the maintainer's request: harpy's editable install reinstalled without its
      dependencies, so that its metadata no longer requires `crick`, and `crick` uninstalled; no other
      package changed. `uv pip check` reports one incompatibility from before: `xarray-spatial` requires
      `numpy<2.5`, with 2.5.4 installed.

## Tests

The core, against `np.percentile(values, q)` on the kept values, with `q` a list, and exact equality:

- [x] dtypes: uint8, uint16, uint32, uint64, int8, int16 with negative values, int32, int64, float16,
      float32, float64; 64-bit integers beyond 2^53, at whole virtual indexes, where the percentile is
      an order statistic;
- [x] a signed range that overflows numpy's interpolation, such as int16 `[-30000, 30000]`: the
      correct value, here 0, not numpy's;
- [x] numpy's interpolation: two values for which the naive `a + t * (b - a)` differs from numpy;
      random data does not show it, as adjacent order statistics lie too close;
- [x] values: zeros, NaN, NaN with the sign bit set (built from bits), −0.0, ±inf, ties, hot pixels, a
      single kept value;
- [x] `exclude_zeros=False`, with −0.0 counted as a zero;
- [x] `q`: 0 and 100, unsorted and duplicate values, several at once;
- [x] chunks: regular and irregular, 2-D and 3-D; the same result for every chunking;
- [x] NaN when no value is left;
- [x] errors: `q` outside [0, 100], bool and complex arrays;
- [x] computes: one per pass, shared by several arrays, counted with a dask callback.

The public function:

- [x] the table: indexed by channel name, one column per `q` in the order given; a scalar `q` gives one
      column; the values equal the core's on each channel;
- [x] `channel` by name, by index, as a sequence, and `None` for all channels;
- [x] `scale` on a multiscale image, and the full resolution by default;
- [x] `exclude_zeros=False`; NaN for a channel without values;
- [x] errors: an unknown image element or channel, and `q` outside [0, 100].

Callers:

- [x] `test_normalize` and `test_normalize_channels`: compare against the percentiles of the non-zero,
      non-NaN values, cast to float32 as `normalize` does, with exact equality instead of `atol=0.1`;
      every channel, not only the first. The blobs image has no zeros and no NaN, so a new test, with
      30 % zeros and some NaN, shows that both are excluded.
- [x] The per-channel path of `normalize` with a z-stack: percentiles per channel and z-slice.
- [x] `normalize` with `internal_method` raises a `TypeError` that names it.
- [x] `test_image_histogram_percentile_guides_are_independent_of_other_percentiles`: the expected value
      from `np.percentile` instead of `"tdigest"`, with `q` as a list: a scalar `q` on float32 values
      makes numpy compute in float32, while the guide lines are float64.
- [x] The guide lines with `exclude_zeros=False`, and with NaN in the image and `exclude_nan=False`.
- [x] No guide lines for a channel without values left.
- [x] `image_histogram` with `percentile_internal_method` raises a `TypeError` that names it.
- [x] The pixel-clustering preprocessing on a uint16 image: float32 output, and percentiles that are not
      truncated to integers. First with `cast_dtype=None`; without the parameter, the image is cast to
      float32 at the start.
- [x] The pixel-clustering preprocessing with `cast_dtype` raises a `TypeError` that names it.
- [x] The pixel-clustering preprocessing's values, which the existing test does not check: with
      `sigma=None`, against the same steps in NumPy (division by `p`, the threshold at `p_sum` on the
      channel sum, the normalization by the sum, the division by `p_post`), with two images, so that the
      mean over the images is covered. Equal up to the last digit of float32 (`rtol=1e-6`): dask and
      NumPy order some float32 operations differently, by at most one unit in the last place; the NaN of
      the threshold and the normalization match exactly.

## Implementation order

1. [x] The core, the public function, its export and docs entry, and their tests (task 1).
2. [x] `hp.im.normalize` (task 2).
3. [x] The pixel-clustering preprocessing (task 3).
4. [x] `hp.qc.image_histogram` (task 4).
5. [x] The dependencies (task 5).
6. [ ] The focused tests of each step, then pre-commit on the changed files.
7. [ ] Delete this document in the last commit of the PR, which references #269 without closing it.

## Limitations

- Each pass reads its input again: 2 reads for float32, 4 for 64-bit types, against 1 for the
  t-digest. Still faster than the t-digest in the measurement.
- In the pixel-clustering preprocessing, each pass reruns the work upstream of its percentile.
- The per-channel path of `hp.im.normalize` computes the percentiles per channel and z-slice, one call
  each.

## Out of scope

- The move to Python 3.14, in a separate PR once this one is merged:
  - in `.github/workflows/run_tests.yml`, the 3.13 jobs, locked and stable, to 3.14, without the comment
    that points to #269; other places that pin 3.13 for the CI or the docs;
  - the local environment recreated on 3.14, by the maintainer;
  - that PR closes #269.
- Merging the channels of a tile into one chunk in the pixel-clustering preprocessing. With one channel
  per chunk, a sum over the channels holds a large part of the image, with or without the t-digest; see
  the measurement.
- A one-pass approximate percentile, binned by the top 16 bits of the key: within 0.61 % on the
  review's float32 images. It is kept in reserve, for example for the guide lines.
- The commented-out `_quantile_background` in `utils/_aggregate.py`.

## Log

- 2026-12-13: plan created from #269, its review and the measurement. Decisions taken: follow numpy for
  ±inf, always skip NaN in the guide lines, fix the cast in the preprocessing, remove the parameters
  without a deprecation period, the agent relocks `uv.lock`. Open: the integer interpolation. Probed on
  numpy 2.5.4: the result dtype depends on whether `q` is a scalar (float32 for float32 input) or a
  sequence (float64); numpy's integer interpolation overflows; it raises on bool and empty arrays.
- 2026-12-13: closed the last open item: integers are interpolated in float64, not in their own dtype
  as numpy does, which overflows for signed types.
- 2026-12-13: the move to Python 3.14, in the CI and the local environment, is a separate PR after
  this one is merged. This PR removes `crick` and references #269, which stays open until then.
- 2026-12-13: a public `hp.im.percentile(sdata, image_name, q, ...)` in this PR, per channel, as a
  `pandas.DataFrame` of channels × `q`, around the private core, renamed `_percentile`: `percentile`
  with `q` as numpy, in percent as everywhere in Harpy.
- 2026-12-13: channels resolved as in the table's feature matrix, moved to `image/_image.py`; the
  table's index named `channel`, its columns named `q`. Task 1 done: `_percentile` and
  `hp.im.percentile`, exported and in the API docs, with 55 tests; the 93 feature-matrix tests pass
  after the move. On 4 × 8192² images, `_percentile` took 0.6 s (uint16) and 1.3 s (float32) in 1,024
  chunks, 4.4 s (float32) in 4,096, against 7.9 to 10.4 s for the t-digest helper.
- 2026-12-13: the docstring of `_percentile` explains why each pass is computed on its own, not in one
  lazy graph, and shows the algorithm: an overview of the passes, and a worked example on nine uint32
  values, which `test_percentile_docstring_example` reproduces.
- 2026-12-13: a test on 200,000 values and 601 percentiles, for uint16, float32 and float64, equal to
  numpy; it showed that dense counts in the later passes grow with the number of percentiles (5.6 s for
  float64). The later passes now count sparsely (0.23 s). Checked again outside the tests: 9 dtypes,
  about 950,000 values, 601 percentiles, no result differs from numpy; the timings with two percentiles
  are unchanged.
- 2026-12-13: task 2 done. `hp.im.normalize` without `internal_method`; `_normalize` takes both
  percentiles from one call of `_percentile`. The normalize tests now compare exactly, every channel,
  and cover zeros and NaN, a z-stack with lists, and the removed parameter: 5 tests pass. The two
  t-digest helpers stay for the preprocessing until task 3.
- 2026-12-13: the docstring of `hp.im.normalize` follows Harpy's layout, with examples in code blocks
  instead of doctest prompts. Fixed in passing: a reversed error message when only `p_min` is a list;
  an `assert`, with the image's repr in its message, where the docstring promised a `ValueError` for
  lists of the wrong length; and `p_max` as a list with a single `p_min`, which failed in the
  percentile. Both cases now raise a `ValueError` naming the image element and its number of channels;
  8 tests pass.
- 2026-12-13: task 3 done. The pixel-clustering preprocessing takes `p`, `p_sum` and `p_post` from one
  call of `_percentile` per stage, for the channels of all images, averaged in float64 and cast once to
  `np.result_type(dtype, np.float32)`. The two t-digest helpers are gone; no code uses the t-digest
  but the QC histogram, task 4. Two new tests: the values of two images against the same steps in
  NumPy, and a uint16 image whose percentile 10.5 stays 10.5, with float32 output.
- 2026-12-13: removed `cast_dtype` from the pixel-clustering preprocessing: the images are always cast
  to float32, the default until now. Keeping another dtype did not serve pixel clustering: an uncast
  integer image is blurred in its own dtype, and without `p` the normalization by the sum gives
  float64 anyway. 4 tests pass, one of them for the removed parameter.
- 2026-12-13: checked the preprocessing against the committed one, in 6 scenarios (blur, two images,
  uint16, a z-stack, the single-FOV setting): with exact percentiles in the committed code, the output
  is bit-identical, but for 2 to 3 units in the last float32 digit with two images, from the mean in
  float64; against the t-digest, it differs by up to 2 %, 8.8 % in the single-FOV setting, and 220 of
  2.9 million pixels change sides of the `p_sum` threshold.
- 2026-12-13: task 4 done. `hp.qc.image_histogram` without `percentile_internal_method`; its guide
  lines from `_percentile` on the channel, NaN always skipped, zeros per `exclude_zeros`, and no line
  for a channel without values. 8 tests pass. No code uses the t-digest any more; `crick` is left in
  `pyproject.toml`, task 5.
- 2026-12-13: task 5 done. `crick` removed from `pyproject.toml`; `uv lock` removed only `crick`; in
  `.venv`, harpy's editable install refreshed and `crick` uninstalled, at the maintainer's request.
  `crick` can no longer be imported, and dask's t-digest fails. Without it, the image, QC and
  feature-matrix tests pass, in parallel: 639 passed, 1 skipped, in 2 min 18 s.

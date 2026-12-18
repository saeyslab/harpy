# Distribution statistics in `hp.tb.add_feature_matrix` and `hp.tb.aggregate_image`

Spec for branch `feature/statistics`, started 2026-12-18.

This is a working document: it is the spec while the change is implemented, and tracks progress with
the checkboxes below. Update it when a decision is taken or a task is done. Delete it in the last
commit of the PR; the docstrings and [`docs/development/metadata.md`](../../docs/development/metadata.md)
then describe the result.

Links to the code as it was before the change are permalinks at 5759046. Links in the tasks are
relative paths without line numbers, as the code moves while it changes.

## Goal

Users get the per-instance median, quantiles, interquartile range (IQR) and median absolute deviation
(MAD) of image intensities from `hp.tb.add_feature_matrix` and `hp.tb.aggregate_image`. They are
computed exactly and out of core by `DistributionAggregator`, which becomes public as
`hp.utils.DistributionAggregator`. With it, `MomentAggregator` ignores NaN pixels, so that every
intensity statistic of a table treats NaN pixels the same way.

## Decisions

- [x] `DistributionAggregator` moves from `harpy.experimental` to `harpy.utils`, next to
      `MomentAggregator`, and becomes public API.
- [x] Users request distribution statistics by name, in `features` and `obs_stats`: `"median"`,
      `"iqr"`, `"mad"`, and `"q<value>"` for the quantile at a value in `[0, 1]`, for example
      `"q0.1"`. The `hp.tb` functions get no separate `q` parameter.
- [x] `hp.tb.aggregate_image` accepts `mode="median"`.
- [x] The `hp.tb` functions do not expose `depth`. They call `DistributionAggregator` with
      `depth=None`, so every result is exact.
- [x] `MomentAggregator` ignores NaN pixels, as `DistributionAggregator` and NumPy's `nan*` functions
      do. The pixel count (`"count"`, the area) still counts every pixel of an instance.
- [x] The feature-matrix `schema_version` stays 2. The quantile values are recorded through the
      canonical names in `features` and `feature_columns`; no metadata field is added.
- [x] An instance whose pixels in a channel are all NaN gets the values of NumPy's `nan*` functions
      for that channel: `count` is its number of pixels, `sum` is 0, and every other statistic is
      NaN: mean, var, skew, kurtosis, min, max, median, quantiles, IQR and MAD.
      `DistributionAggregator` already gives NaN. Skew and kurtosis are 0 only for zero variance over
      at least one valid value. Labels absent from the mask, which only an explicit `index` can
      request, keep their documented fills.
- [x] `harpy.experimental` is removed, without a shim or deprecation period. It is in the released
      v0.5.4 and v0.6.0, but experimental API carries no stability promise, it was never in the API
      documentation, and `DistributionAggregator` is its only content.
- [x] `DistributionAggregator.aggregate_stats` keeps its API: `stats_funcs` with `"quantiles"` and
      `q`, as `MomentAggregator` also takes `stats_funcs`. The `hp.tb` functions translate the
      `"q<value>"` names.

## Open

None. Add questions that come up during implementation here.

## Background

### What exists

- [`MomentAggregator`](https://github.com/saeyslab/harpy/blob/5759046d8edecf1813c06a9512380940ca1f8e02/src/harpy/utils/_moments.py#L89)
  computes count, sum, mean, var, skew, kurtosis, min, max and center of mass in one pass, by merging
  per-chunk partial results. It needs the labels and the image to share spatial chunks.
- [`DistributionAggregator`](https://github.com/saeyslab/harpy/blob/5759046d8edecf1813c06a9512380940ca1f8e02/src/harpy/experimental/_distribution.py#L28)
  computes median, quantiles, IQR and MAD. Quantiles cannot be merged from per-chunk partial results,
  so each instance is owned by one tile of the labels, and that tile reads the bounding boxes of the
  instances it owns. It runs one eager pass over the labels for the bounding boxes, then one pass over
  labels and image. Image chunks may differ from the labels' chunks. It returns a dict of DataFrames
  keyed by statistic name, with no row for the background and rows sorted by instance id.
- Both `hp.tb` functions send every intensity statistic to `MomentAggregator`:
  [`_INTENSITY_FEATURES`](https://github.com/saeyslab/harpy/blob/5759046d8edecf1813c06a9512380940ca1f8e02/src/harpy/table/_add_feature_matrix.py#L42)
  and
  [`_AGGREGATED_FEATURES`](https://github.com/saeyslab/harpy/blob/5759046d8edecf1813c06a9512380940ca1f8e02/src/harpy/table/_add_feature_matrix.py#L61)
  in `add_feature_matrix`, and the
  [`mode` check](https://github.com/saeyslab/harpy/blob/5759046d8edecf1813c06a9512380940ca1f8e02/src/harpy/table/_allocation_intensity.py#L189)
  in `aggregate_image`.

### NaN pixels today

`DistributionAggregator` ignores NaN pixels: it sorts them after the valid values of each instance
and
[gives NaN when an instance has no valid value](https://github.com/saeyslab/harpy/blob/5759046d8edecf1813c06a9512380940ca1f8e02/src/harpy/experimental/_order_statistics.py#L82).
`MomentAggregator`
[lets NaN through](https://github.com/saeyslab/harpy/blob/5759046d8edecf1813c06a9512380940ca1f8e02/src/harpy/utils/_moments.py#L457),
and a
[test](https://github.com/saeyslab/harpy/blob/5759046d8edecf1813c06a9512380940ca1f8e02/src/harpy/_tests/test_utils/test_moments.py#L110)
asserts that for min and max. One NaN pixel in an instance gives:

| Statistic         | Today                                                                                                                                                                                   |
| ----------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| sum, mean, var    | NaN                                                                                                                                                                                     |
| skew, kurtosis    | 0, with a warning: the NaN is [replaced as if the variance were zero](https://github.com/saeyslab/harpy/blob/5759046d8edecf1813c06a9512380940ca1f8e02/src/harpy/utils/_moments.py#L308) |
| min, max          | NaN                                                                                                                                                                                     |
| median, quantiles | the value over the other pixels                                                                                                                                                         |

One table could therefore hold a NaN `mean`, a 0 `skew` and a finite `median` for the same instance
and channel.

## 1. Move `DistributionAggregator` to `harpy.utils`

Files: [`harpy/experimental/`](../../src/harpy/experimental/),
[`harpy/utils/__init__.pyi`](../../src/harpy/utils/__init__.pyi), [`docs/api.md`](../../docs/api.md),
[`test_experimental/test_distribution.py`](../../src/harpy/_tests/test_experimental/test_distribution.py).

- [ ] `git mv` `_distribution.py`, `_order_statistics.py` and `_layout.py` to `src/harpy/utils/`, and
      update their imports. No module of these names exists there yet.
- [ ] Export `DistributionAggregator` in `harpy/utils/__init__.pyi` and its `__all__`.
- [ ] Add `utils.DistributionAggregator` after `utils.MomentAggregator` in `docs/api.md`.
- [ ] Docstring: the example imports it as `hp.utils.DistributionAggregator`; add a See Also between
      the two aggregators.
- [ ] Move the test module to `src/harpy/_tests/test_utils/test_distribution.py`.
- [ ] Remove `src/harpy/experimental/` and `src/harpy/_tests/test_experimental/`, with no shim.

## 2. `MomentAggregator` ignores NaN pixels

Files: [`harpy/utils/_moments.py`](../../src/harpy/utils/_moments.py),
[`test_utils/test_moments.py`](../../src/harpy/_tests/test_utils/test_moments.py).

Behaviour, per instance and channel, over the pixels whose value is not NaN:

| Statistic      | After                                                                               |
| -------------- | ----------------------------------------------------------------------------------- |
| count          | unchanged: every pixel of the instance, NaN or not; it is the area                  |
| sum            | `np.nansum`                                                                         |
| mean, var      | `np.nanmean`, `np.nanvar` (`ddof=0`)                                                |
| skew, kurtosis | the current formulas over the valid values; 0 with a warning only for zero variance |
| min, max       | `np.nanmin`, `np.nanmax`                                                            |
| center of mass | unchanged: computed from the labels alone                                           |

Without valid values in a channel, as [decided](#decisions): `sum` is 0 and every other statistic of
that channel is NaN, min and max included; `count` and the center of mass are unchanged.

Design:

- [ ] `_Partial` gets `valid`, shape `(k, c)`: the number of non-NaN values per label and channel.
      It is `None` for images whose dtype cannot hold NaN (integer and bool), where it equals
      `counts`. Those images keep the current code paths: they must not get slower or use more memory.
- [ ] `_image_kernel` (numba): skip NaN values in the sums, the extremes and the centered sums, count
      the valid values per run of equal labels, and divide by that count. Start each run's extremes
      from the dtype's extremes, not from its first value, which may be NaN.
- [ ] NumPy engine in `_chunk_image_stats`: `np.fmin.at` and `np.fmax.at` for the extremes; NaN
      weights set to 0, and the valid count from `np.bincount` of the non-NaN pixels.
- [ ] `_join_channels`: `valid` is a channel field, concatenated with the others.
- [ ] `_merge` and `_merge_numba`: weight each channel by its valid count instead of the pixel count,
      in the mean and in the binomial combination of the centered sums. Without `valid`, use `counts`
      as today. Extremes no longer propagate NaN.
- [ ] `aggregate_stats`: divide by the valid counts; where no value is valid, `sum` is 0 and min and
      max are NaN, not the dtype's extremes; `_replace_nan` replaces only the NaN of zero variance.
- [ ] Docstrings: module docstring, class, and the Returns of `aggregate_stats`.
- [ ] Time a `float32` and a `uint16` image before and after, with both engines. Report the slowdown
      for `float32`; `uint16` must not regress.

Tests:

- [ ] Replace `test_min_max_propagate_nan` with a test that NaN pixels are ignored: both engines,
      labels split across chunks, every statistic against NumPy's `nan*` functions, count unchanged.
- [ ] An instance whose pixels are all NaN in one channel and valid in another.

## 3. `hp.tb.add_feature_matrix`

Files: [`harpy/table/_add_feature_matrix.py`](../../src/harpy/table/_add_feature_matrix.py),
[`docs/development/metadata.md`](../../docs/development/metadata.md).

Feature names:

- [ ] Distribution features: `"median"`, `"iqr"` (`q0.75 - q0.25`), `"mad"` (unscaled median
      absolute deviation from the median) and `"q<value>"`. They are intensity features: they need
      `image_name`, follow `channels`, and count towards `source_channels`.
- [ ] A `"q<value>"` name is `q` followed by a number that `float` parses, in `[0, 1]`. It is
      stored under its canonical name `f"q{value:g}"`, the name `DistributionAggregator` gives it:
      `"q0.10"` becomes `"q0.1"`, `"q.5"` becomes `"q0.5"`. Names equal after canonicalization are
      duplicates and dropped, as other duplicates are. `"median"` and `"q0.5"` may both be requested;
      their columns are equal.
- [ ] Other names starting with `q` (`"q"`, `"q1.5"`, `"qfoo"`) raise a `ValueError` that names them
      and gives the accepted form, next to the list of supported features.
- [ ] Columns are `f"{feature}__{channel}"`, as for the moment features: `median__CD3`,
      `q0.1__CD3`, `iqr__CD3`, `mad__CD3`, in the order of `features`.

Computation:

- [ ] `_compute_pair_feature_frame` builds a third frame, next to the `MomentAggregator` frame and the
      regionprops frame, with a new `_compute_distribution_feature_frame`, only when distribution
      features are requested.
- [ ] It runs `DistributionAggregator` on the labels and the selected channels as
      `_prepare_raster_arrays` returns them, with `depth=None` and `index=None`. It translates the
      names: `"median"`, `"iqr"` and `"mad"` as they are, and all `"q<value>"` names as
      `"quantiles"` with `q` their values.
- [ ] Its rows are the instances without background, sorted; instance ids are cast to `int`, as
      `_without_background` does. It is outer-merged on `instance_key` with the other frames, as
      today.
- [ ] The `MomentAggregator` pass runs only for moment features or `"area"`. Requesting both kinds
      reads the image twice.

Metadata:

- [ ] `features` holds the canonical names, for example `["mean", "median", "q0.1", "q0.9", "area"]`.
- [ ] Regional updates need no change: `_merge_feature_matrix_metadata` compares `feature_columns`,
      which hold the quantile values, so an update with other quantiles is rejected.
- [ ] `docs/development/metadata.md`: an example with a quantile name.

Docstring:

- [ ] The supported features, the `"q<value>"` rule, and the column names.
- [ ] Notes: NaN pixels are ignored by every intensity feature. Distribution features read the
      image a second time. A task reads the bounding boxes of the instances it owns, so labels whose
      instances cover large parts of the image, such as tissue regions, make one task read those
      parts whole.

Tests, in [`test_add_feature_matrix.py`](../../src/harpy/_tests/test_table/test_add_feature_matrix.py)
and [`test_add_feature_matrix_storage.py`](../../src/harpy/_tests/test_table/test_add_feature_matrix_storage.py):

- [ ] Distribution features against a NumPy reference, 2D and 3D, several channels, instances
      across chunk borders.
- [ ] Mixed with moment and morphology features: column order, `features` and `source_channels`.
- [ ] Canonical `"q<value>"` names, duplicates, and invalid names.
- [ ] Updating an existing table: the same quantiles succeed, other quantiles are rejected.
- [ ] A backed update with distribution features.

## 4. `hp.tb.aggregate_image`

Files: [`harpy/table/_allocation_intensity.py`](../../src/harpy/table/_allocation_intensity.py).

- [ ] `mode` accepts `"sum"`, `"mean"` and `"median"`. The `assert` becomes a `ValueError` that names
      the accepted modes.
- [ ] `obs_stats` accepts `"median"`, `"iqr"`, `"mad"` and `"q<value>"`, with the rule of section 3.
      They are stored per channel as `f"{stat}_{channel}"`: `median_CD3`, `q0.1_CD3`. Validate
      `obs_stats` before any computation, with an error that lists every accepted name. Today an
      unknown name fails inside `MomentAggregator`, whose message lists only the moment statistics.
- [ ] Order in `.obs`: the moment statistics as today, with max and min last, then the distribution
      statistics in the order requested. The statistic given as `mode` is not added to `.obs`, as
      today.
- [ ] With `mode="median"`, `.X` comes from `DistributionAggregator`. The `MomentAggregator` pass runs
      only if `obs_stats` holds moment statistics or `calculate_center_of_mass` is `True`.
- [ ] Join `.X`, the `.obs` statistics and the center of mass on `instance_key`, not by row position.
      Today the center of mass is
      [aligned by position](https://github.com/saeyslab/harpy/blob/5759046d8edecf1813c06a9512380940ca1f8e02/src/harpy/table/_allocation_intensity.py#L341)
      with `.X`, which only holds because both come from one `MomentAggregator` call.
- [ ] Docstring: `mode`, `obs_stats`, the **Writes** block, NaN pixels, and the memory note of
      section 3.
- [ ] The pixel-clustering caller (`mode="sum"`) is unchanged.

Tests, in [`test_allocation_intensity.py`](../../src/harpy/_tests/test_table/test_allocation_intensity.py):

- [ ] `mode="median"` against a NumPy reference, 2D and 3D, together with the center of mass and
      moment statistics in `obs_stats`.
- [ ] Distribution statistics in `obs_stats`: names, values and order.
- [ ] `append=True` with distribution statistics.
- [ ] Write and read back a Zarr-backed table with a `q0.1_<channel>` column, whose name holds a dot.
- [ ] Error messages for an invalid `mode` and invalid `obs_stats`.

## Implementation order

In this order, running the focused tests of each step:

1. [ ] Section 1: the move.
2. [ ] Section 2: NaN pixels in `MomentAggregator`, with the timing.
3. [ ] Section 3: `add_feature_matrix`.
4. [ ] Section 4: `aggregate_image`.
5. [ ] A broader run of `src/harpy/_tests/test_table/` and `src/harpy/_tests/test_utils/` at the end,
       as section 2 changes results of every caller of `MomentAggregator`; ask before running it.

## Limitations

- Distribution statistics read the image a second time, and the labels twice more: quantiles
  cannot be merged from per-chunk partial results.
- `DistributionAggregator` has no per-task byte budget, unlike `max_task_bytes` of
  `MomentAggregator`. A task holds the region it reads for every channel of one image chunk, so the
  channel chunking of the image sets its memory.
- With `depth` not exposed, an instance with a large bounding box is read whole by one task. For
  labels whose instances are scattered over the image, such as pixel-cluster labels, that is the
  whole image. This applies only when distribution statistics are requested; pixel clustering uses
  `mode="sum"`.

## Out of scope

- Exposing `depth` in the `hp.tb` functions.
- Restricting the computation to the instances of an existing table when updating it, with
  `index`. Today every instance of the labels is computed and those without a row are dropped.
- A per-task byte budget for `DistributionAggregator`.
- Pointing the deprecation of `RasterAggregator.aggregate_quantiles` to `DistributionAggregator`, and
  the overlap with `Featurizer.quantiles`.

## Log

- 2026-12-18: spec written, with the decisions above. Three items open.
- 2026-12-18: the three open items decided as recommended: NumPy's `nan*` values for instances
  without valid values, `harpy.experimental` removed without a shim, and the API of
  `DistributionAggregator.aggregate_stats` kept. No open items left.

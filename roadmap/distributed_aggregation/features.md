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
`hp.utils.DistributionAggregator`. With it, both aggregators and both `hp.tb` functions take a
`nan_policy`, so that users choose what NaN pixels do, and every intensity statistic of a table
follows the same policy.

## Decisions

Statistics and their names:

- [x] `DistributionAggregator` moves from `harpy.experimental` to `harpy.utils`, next to
      `MomentAggregator`, and becomes public API.
- [x] `harpy.experimental` is removed, without a shim or deprecation period. It is in the released
      v0.5.4 and v0.6.0, but experimental API carries no stability promise, it was never in the API
      documentation, and `DistributionAggregator` is its only content.
- [x] Users request distribution statistics by name, in `features` and `obs_stats`: `"median"`,
      `"iqr"`, `"mad"`, and `"q<value>"` for the quantile at a value in `[0, 1]`, for example
      `"q0.1"`. The `hp.tb` functions get no separate `q` parameter.
- [x] `DistributionAggregator.aggregate_stats` keeps its API: `stats_funcs` with `"quantiles"` and
      `q`, as `MomentAggregator` also takes `stats_funcs`. The `hp.tb` functions translate the
      `"q<value>"` names.
- [x] `hp.tb.aggregate_image` accepts `mode="median"`.
- [x] The `hp.tb` functions do not expose `depth`. They call `DistributionAggregator` with
      `depth=None`, so every result is exact.

NaN pixels:

- [x] A `nan_policy` parameter, as in `scipy.stats`, on `MomentAggregator.aggregate_stats`,
      `DistributionAggregator.aggregate_stats` and `aggregate_stats_lazy`, `hp.tb.aggregate_image` and
      `hp.tb.add_feature_matrix`. It decides, per instance and channel, the intensity statistics of an
      instance with NaN pixels in that channel:
  - `"propagate"`: NaN for every statistic of that channel.
  - `"omit"`: the statistics over the pixels that are not NaN, as NumPy's `nan*` functions.
  - `"raise"`: a `ValueError`.
- [x] The default is `"propagate"`. It never gives values computed over part of an instance without
      showing it, it is the default of NumPy (`np.mean`, `np.median`) and of `scipy.stats`, and it is
      closest to what `MomentAggregator` does today. Under it, a warning counts the affected instances
      per channel and names `nan_policy="omit"`.
- [x] `count` (the area) and the center of mass come from the labels alone, under every policy: they
      count every pixel of an instance, NaN or not.
- [x] One code path: the kernels always leave NaN pixels out and count the valid pixels per instance
      and channel; the policy is applied to the results. Images whose dtype cannot hold NaN (integer
      and bool) give the same results under every policy and keep the current code paths.
- [x] `"raise"` raises after the pass over the image, as NaN pixels are found only while computing.
      The docstrings say so.
- [x] Under `"omit"`, an instance whose pixels in a channel are all NaN gets NaN for every statistic
      of that channel: sum, mean, var, skew, kurtosis, min, max, median, quantiles, IQR and MAD. For
      `sum`, this departs from `np.nansum`, which gives 0, and follows `min_count=1` of pandas and
      xarray: a channel without a valid value has no measurement, and a 0 would pass for an instance
      without signal. The docstrings say that under `"omit"`, `sum` covers only the valid pixels, so
      an instance with some NaN pixels gets a smaller sum than without them; `mean` does not.
- [x] Under every policy, skew and kurtosis are 0 only for zero variance over at least one valid value.
      Today a NaN pixel also gives them 0. Labels absent from the mask, which only an explicit `index`
      can request, keep their documented fills, with `sum` 0.

Stored results:

- [x] The feature-matrix metadata gains a field `nan_policy`: the policy of the intensity features,
      `None` without intensity features, as `source_channels`. The quantile values are recorded
      through the canonical names in `features` and `feature_columns`. `schema_version` stays 2.
- [x] A regional update of a feature matrix needs the `nan_policy` it was computed with. Metadata
      without the field, written before this change, is rejected for updates: compute the matrix
      again. `hp.tb.concat` needs no change: it already rejects tables whose feature-matrix metadata
      differs in a field other than `regions`, and names the field.
- [x] `hp.tb.aggregate_image` records no `nan_policy`, as it records no metadata; `append=True` can
      therefore join rows computed under different policies. This is a [limitation](#limitations).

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

### Where NaN pixels come from

Integer images, which most raw images are, cannot hold NaN. In Harpy, the preprocessing of pixel
clustering sets pixels to NaN on purpose: those whose sum over the channels is
[below a percentile](https://github.com/saeyslab/harpy/blob/5759046d8edecf1813c06a9512380940ca1f8e02/src/harpy/image/pixel_clustering/_preprocess.py#L194)
or
[zero](https://github.com/saeyslab/harpy/blob/5759046d8edecf1813c06a9512380940ca1f8e02/src/harpy/image/pixel_clustering/_preprocess.py#L199).
FlowSOM
[leaves out the pixels with a NaN channel](https://github.com/saeyslab/harpy/blob/5759046d8edecf1813c06a9512380940ca1f8e02/src/harpy/image/pixel_clustering/_clustering.py#L309)
and
[gives them label 0](https://github.com/saeyslab/harpy/blob/5759046d8edecf1813c06a9512380940ca1f8e02/src/harpy/image/pixel_clustering/_clustering.py#L341),
so the cluster instances that `cluster_intensity_SOM` aggregates hold no NaN pixels. Other NaN pixels
come from float images that users bring, for example NaN padding after registration, or a division
by zero during normalization.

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

## 2. `nan_policy` in `MomentAggregator` and `DistributionAggregator`

Files: [`harpy/utils/_moments.py`](../../src/harpy/utils/_moments.py),
[`harpy/utils/_distribution.py`](../../src/harpy/utils/_distribution.py) (after section 1),
[`test_utils/test_moments.py`](../../src/harpy/_tests/test_utils/test_moments.py),
[`test_utils/test_distribution.py`](../../src/harpy/_tests/test_utils/test_distribution.py).

Behaviour, per instance and channel, for an instance with NaN pixels in that channel:

| `nan_policy`            | Intensity statistics of that channel                                                                                           |
| ----------------------- | ------------------------------------------------------------------------------------------------------------------------------ |
| `"propagate"` (default) | NaN, every one; a warning counts the affected instances per channel and names `nan_policy="omit"`                              |
| `"omit"`                | over the valid pixels, see the table below; an info message counts the affected instances per channel                          |
| `"raise"`               | a `ValueError` after the pass, naming the channels, the number of instances, examples of their ids, and the other two policies |

Under `"omit"`, per instance and channel, over the pixels whose value is not NaN:

| Statistic                   | Under `"omit"`                                                                      |
| --------------------------- | ----------------------------------------------------------------------------------- |
| sum                         | `np.nansum`, but NaN without valid values (`min_count=1` of pandas)                 |
| mean, var                   | `np.nanmean`, `np.nanvar` (`ddof=0`)                                                |
| skew, kurtosis              | the current formulas over the valid values; 0 with a warning only for zero variance |
| min, max                    | `np.nanmin`, `np.nanmax`                                                            |
| median, quantiles, IQR, MAD | `np.nanquantile` (`method="linear"`), as `DistributionAggregator` computes today    |

Under every policy, `count` and the center of mass are unchanged, and `nan_policy` is validated
before any computation, with a `ValueError` that names the three policies.

`MomentAggregator`:

- [ ] `aggregate_stats(..., nan_policy="propagate")`.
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
- [ ] `aggregate_stats` computes the `"omit"` values: divide by the valid counts; where a label has
      pixels but no valid value, `sum`, min and max are NaN, not 0 and the dtype's extremes;
      `_replace_nan` replaces only the NaN of zero variance.
- [ ] Then it applies the policy where a label has fewer valid values than pixels: `"propagate"` sets
      every intensity statistic of that channel to NaN, `"raise"` raises. Labels absent from the mask
      have neither, and keep their fills.
- [ ] Docstrings: module docstring, class, and `aggregate_stats`: `nan_policy`, its default, that
      `"raise"` raises after the pass, and that under `"omit"` `sum` covers only the valid pixels.
- [ ] Time a `float32` and a `uint16` image before and after, with both engines. Report the slowdown
      for `float32`; `uint16` must not regress.

`DistributionAggregator`:

- [ ] `aggregate_stats(..., nan_policy="propagate")` and `aggregate_stats_lazy(..., nan_policy=...)`.
- [ ] `_tile_statistics` already knows the pixel count (`counts`) and the valid count (`n_valid`) of
      each instance and channel. It returns the number of NaN pixels per instance and channel next to
      the statistics, for the policy, the warning and the message of `"raise"`.
- [ ] `aggregate_stats` computes the `"omit"` values, then applies the policy over all instances at
      the end, with the same messages as `MomentAggregator`.
- [ ] `aggregate_stats_lazy` applies the policy per tile, without logging: `"propagate"` sets NaN in
      the tile's task, and `"raise"` raises from it, naming the instances of that tile.
- [ ] Docstrings: class, `aggregate_stats` and `aggregate_stats_lazy`. The class docstring says today
      that NaN pixel values are ignored; that becomes the `"omit"` policy.

Tests:

- [ ] `MomentAggregator`, both engines, labels split across chunks, NaN pixels in some instances of
      some channels:
  - `"omit"`: every statistic against NumPy's `nan*` functions, count unchanged.
  - `"propagate"`, also as the default: NaN for every statistic of exactly the affected instances and
    channels, skew and kurtosis included; the others unchanged. `test_min_max_propagate_nan` already
    checks min and max; extend it.
  - `"raise"`: the message names the channel, the count and an id.
  - An instance whose pixels are all NaN in one channel and valid in another, under `"omit"`: NaN
    for every statistic of that channel, `sum` included, unlike `np.nansum`; its count and the other
    channel unaffected.
  - An integer image: the same results under every policy.
- [ ] `DistributionAggregator`: the tests that compare with `np.nanquantile` pass
      `nan_policy="omit"`; add `"propagate"` (the default) and `"raise"`, eager and lazy.
- [ ] An invalid `nan_policy`, for both aggregators.

## 3. `hp.tb.add_feature_matrix`

Files: [`harpy/table/_add_feature_matrix.py`](../../src/harpy/table/_add_feature_matrix.py),
[`harpy/table/_metadata.py`](../../src/harpy/table/_metadata.py),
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

- [ ] A keyword-only parameter `nan_policy="propagate"`, passed to both aggregators.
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
- [ ] A new field `nan_policy`, named in `_metadata.py` as `_NAN_POLICY_FIELD`: the policy, or `None`
      without intensity features.
- [ ] `_merge_feature_matrix_metadata` also compares `nan_policy`. Its message names the field that
      differs, with the stored and the requested value, and the fix: pass the stored policy, or remove
      the matrix and compute it again for every region. Metadata without the field gives `None`, so
      a matrix with intensity features written before this change is rejected, with the same message.
- [ ] Quantiles need no change there: `feature_columns` holds their values, so an update with other
      quantiles is rejected already.
- [ ] `docs/development/metadata.md`: the field in the layout, and an example with a quantile name.

Docstring:

- [ ] The supported features, the `"q<value>"` rule, the column names, and `nan_policy`.
- [ ] Notes: what each policy gives, and that under `"omit"` `sum` covers only the valid pixels.
      Distribution features read the image a second time. A task reads the bounding boxes of the
      instances it owns, so labels whose instances cover large parts of the image, such as tissue
      regions, make one task read those parts whole.

Tests, in [`test_add_feature_matrix.py`](../../src/harpy/_tests/test_table/test_add_feature_matrix.py)
and [`test_add_feature_matrix_storage.py`](../../src/harpy/_tests/test_table/test_add_feature_matrix_storage.py):

- [ ] Distribution features against a NumPy reference, 2D and 3D, several channels, instances
      across chunk borders.
- [ ] Mixed with moment and morphology features: column order, `features`, `source_channels` and
      `nan_policy`.
- [ ] Moment and distribution features of an image with NaN pixels under each policy.
- [ ] Canonical `"q<value>"` names, duplicates, and invalid names.
- [ ] Updating an existing table: the same quantiles and policy succeed; other quantiles, another
      policy, and metadata without `nan_policy` are rejected.
- [ ] A backed update with distribution features.
- [ ] `hp.tb.concat` of two tables whose feature matrices differ in `nan_policy` is rejected, naming
      the field.

## 4. `hp.tb.aggregate_image`

Files: [`harpy/table/_allocation_intensity.py`](../../src/harpy/table/_allocation_intensity.py).

- [ ] `mode` accepts `"sum"`, `"mean"` and `"median"`. The `assert` becomes a `ValueError` that names
      the accepted modes.
- [ ] `obs_stats` accepts `"median"`, `"iqr"`, `"mad"` and `"q<value>"`, with the rule of section 3.
      They are stored per channel as `f"{stat}_{channel}"`: `median_CD3`, `q0.1_CD3`. Validate
      `obs_stats` before any computation, with an error that lists every accepted name. Today an
      unknown name fails inside `MomentAggregator`, whose message lists only the moment statistics.
- [ ] A parameter `nan_policy="propagate"`, passed to both aggregators.
- [ ] Order in `.obs`: the moment statistics as today, with max and min last, then the distribution
      statistics in the order requested. The statistic given as `mode` is not added to `.obs`, as
      today.
- [ ] With `mode="median"`, `.X` comes from `DistributionAggregator`. The `MomentAggregator` pass runs
      only if `obs_stats` holds moment statistics or `calculate_center_of_mass` is `True`.
- [ ] Join `.X`, the `.obs` statistics and the center of mass on `instance_key`, not by row position.
      Today the center of mass is
      [aligned by position](https://github.com/saeyslab/harpy/blob/5759046d8edecf1813c06a9512380940ca1f8e02/src/harpy/table/_allocation_intensity.py#L341)
      with `.X`, which only holds because both come from one `MomentAggregator` call.
- [ ] Docstring: `mode`, `obs_stats`, `nan_policy`, the **Writes** block, and the notes of section 3.
      `nan_policy` is not recorded, so `append=True` can join rows computed under different policies.
- [ ] The pixel-clustering caller (`mode="sum"`) keeps the default `"propagate"`. Its cluster
      instances hold no NaN pixels (see [Background](#where-nan-pixels-come-from)), so its results do
      not change.

Tests, in [`test_allocation_intensity.py`](../../src/harpy/_tests/test_table/test_allocation_intensity.py):

- [ ] `mode="median"` against a NumPy reference, 2D and 3D, together with the center of mass and
      moment statistics in `obs_stats`.
- [ ] Distribution statistics in `obs_stats`: names, values and order.
- [ ] An image with NaN pixels under each policy, for `.X` and `.obs`.
- [ ] `append=True` with distribution statistics.
- [ ] Write and read back a Zarr-backed table with a `q0.1_<channel>` column, whose name holds a dot.
- [ ] Error messages for an invalid `mode`, invalid `obs_stats` and an invalid `nan_policy`.

## Implementation order

In this order, running the focused tests of each step:

1. [ ] Section 1: the move.
2. [ ] Section 2: `nan_policy` in both aggregators, with the timing.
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
- `nan_policy="raise"` raises only after the pass over the image.
- `hp.tb.aggregate_image` records no `nan_policy`, so `append=True` can join rows computed under
  different policies in one table.

## Out of scope

- Exposing `depth` in the `hp.tb` functions.
- Restricting the computation to the instances of an existing table when updating it, with
  `index`. Today every instance of the labels is computed and those without a row are dropped.
- A per-task byte budget for `DistributionAggregator`.
- Pointing the deprecation of `RasterAggregator.aggregate_quantiles` to `DistributionAggregator`, and
  the overlap with `Featurizer.quantiles`.
- The number of valid pixels as a statistic of its own (`valid_count`), and a policy with a threshold
  on the fraction of valid pixels. Both can be added later on the valid counts that section 2 adds.

## Log

- 2026-12-18: spec written, with the decisions above. Three items open.
- 2026-12-18: the three open items decided as recommended: NumPy's `nan*` values for instances
  without valid values, `harpy.experimental` removed without a shim, and the API of
  `DistributionAggregator.aggregate_stats` kept. No open items left.
- 2026-12-18: `sum` of a channel without valid values changed from 0 to NaN, as `min_count=1` of
  pandas; decisions and section 2 updated.
- 2026-12-20: NaN pixels are no longer always left out: a `nan_policy` parameter (`"propagate"`,
  `"omit"`, `"raise"`), default `"propagate"`, on both aggregators and both `hp.tb` functions,
  recorded in the feature-matrix metadata. Decisions regrouped; Background on where NaN pixels come
  from added; section 2 rewritten; sections 3 and 4, the tests and the limitations updated.

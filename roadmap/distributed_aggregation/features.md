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
`hp.aggregation.DistributionAggregator`, next to `hp.aggregation.MomentAggregator` in a new
subpackage. With it, both aggregators and both `hp.tb` functions take a
`nan_policy`, so that users choose what NaN pixels do, and every intensity statistic of a table
follows the same policy.

## Decisions

Statistics and their names:

- [x] `DistributionAggregator` moves from `harpy.experimental` to `harpy.utils`, next to
      `MomentAggregator`, and becomes public API. Both then move on to `harpy.aggregation`; see Code
      layout below.
- [x] `harpy.experimental` is removed, without a shim or deprecation period. It is in the released
      v0.5.4 and v0.6.0, but experimental API carries no stability promise, it was never in the API
      documentation, and `DistributionAggregator` is its only content.
- [x] Users request distribution statistics by name, in `features` and `obs_stats`: `"median"`,
      `"iqr"`, `"mad"`, and `"q<value>"` for the quantile at a value in `[0, 1]`, for example
      `"q0.1"`. The `hp.tb` functions get no separate `q` parameter.
- [x] The value of a `"q<value>"` name is a plain decimal: digits with at most one decimal point,
      without sign, exponent or underscore. Its canonical name is `"q"` followed by the shortest
      decimal that gives the value back, `np.format_float_positional(value, trim="-")`: `"q0.10"`
      becomes `"q0.1"`, `"q.5"` becomes `"q0.5"`, and `"q0.9999999"` stays. `DistributionAggregator`
      names its quantiles the same way, instead of `f"q{value:g}"`, which keeps 6 significant digits,
      so that `"q0.9999999"` became `"q1"`, and writes `1e-05` as `"q1e-05"`.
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
- [x] Label 0 is background, in both aggregators, as `DistributionAggregator` already treats it. In
      `MomentAggregator`, which returns a row for label 0 when `index` is `None`, its values follow
      the policy (under `"raise"`, those of `"propagate"`), but it is left out of every message, and
      `"raise"` does not raise for it. NaN padding and the NaN pixels of pixel clustering are
      background, so they give no warning and no error. No new parameter.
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
- [x] Infinite pixel values are not NaN, so `nan_policy` does not concern them. An instance with an
      infinite value gets an infinite mean and a NaN variance, skew and kurtosis. Today its skew and
      kurtosis are 0, with a warning. The docstrings say so.

Stored results:

- [x] The feature-matrix metadata gains a field `nan_policy`: the policy of the intensity features,
      `None` without intensity features, as `source_channels`. It holds the requested policy also when
      the image cannot hold NaN, where every policy gives the same values: updates then need the same
      policy whatever the image. The quantile values are recorded through the canonical names in
      `features` and `feature_columns`. `schema_version` stays 2.
- [x] A regional update of a feature matrix needs the `nan_policy` it was computed with. Metadata
      without the field, written before this change, is rejected for updates whatever its features,
      and `hp.tb.concat` rejects it next to metadata with the field: a missing field differs from
      `None`, as `_differing_fields` already compares. Such a matrix must be computed again.
      `hp.tb.concat` needs no change: it already rejects tables whose feature-matrix metadata differs
      in a field other than `regions`, and names the field.
- [x] `hp.tb.aggregate_image` records no `nan_policy`, as it records no metadata; `append=True` can
      therefore join rows computed under different policies. This is a [limitation](#limitations).

Code layout:

- [x] Both aggregators move from `harpy.utils` to a new public subpackage `harpy.aggregation`, with a
      folder per aggregator, `moments/` and `distribution/`. They are a core part of Harpy, and
      `utils` holds helpers. `aggregation` rather than `core`, which names no content and, as
      `pandas.core`, reads as internal. No short alias, as `io`, `qc` and `utils` have none. Users
      write `hp.aggregation.MomentAggregator` and `hp.aggregation.DistributionAggregator`.
- [x] No backward compatibility: `hp.utils.MomentAggregator`, released in v0.6.0, is removed without
      an alias or deprecation period. It is a recent feature, and an alias adds overhead.
      `hp.utils.DistributionAggregator` was never released.
- [x] Terms of `DistributionAggregator`: a chunk is a block of the mask, and owns the instances whose
      bounding box has its midpoint in it (their owner chunk). The tile of a chunk is the box of
      pixels its tasks cut out of the mask and out of the image: the smallest box that holds the
      bounding boxes of the instances the chunk owns. "Tile" used to name the chunk as well, and the
      box was the "read region", so one word named two things. `instance_table` names the owner
      chunk `chunk_y` and `chunk_x`, formerly `tile_y` and `tile_x`, without an alias, as
      `DistributionAggregator` was never released.
- [x] Grouping the pixels of a mask by instance. `DistributionAggregator` (`_group_tile`) always
      searches the sorted owned ids with `np.searchsorted`: a lookup table over the id range was at
      most 1.6 times as fast, and its size grows with that range. `MomentAggregator`
      (`_group_labels`) keeps its lookup table, 3 to 4 times as fast as a hash table with the numba
      engine, unless the mask is uint64 or the table would take more than 32 bytes per pixel of the
      block and more than 8 MiB; then it uses `pd.factorize`, about 11 times as fast as the
      `np.unique` it replaces. The limit of 32 bytes per pixel was checked against the memory of
      `pd.factorize` and kept. With `instance_index` (8 bytes per pixel), the grouping needs at most
      40 bytes per pixel with the table, about twice the 16 to 20 bytes per pixel that
      `pd.factorize` needs (measured with the numba engine on chunks of 1024² and 4096² pixels). A
      limit of 8 bytes per pixel would never need more memory than `pd.factorize`, but makes the
      grouping 1.5 to 2.7 times slower in the chunks whose largest label is between half and twice
      their number of pixels. In practice the table holds at most 16 bytes times the largest label
      in the mask, 76 MiB for 5 million cells; only large chunks with large ids come near the
      limit, up to 640 MiB for a chunk of 4096² pixels.

Docs:

- [x] How `DistributionAggregator` works is shown on a docs page, `docs/development/aggregation.md`,
      with two figures, one of the chunks, owner chunks and tiles and one of one task, and a
      mermaid flowchart of the tasks and how their results are collected. Not in the docstring: an
      image shows only as a path in the IDE and in `help()`, and image paths from the pages
      autosummary generates are awkward. The class docstring links to the page.
- [x] The page is developer documentation: it is listed under Development
      (`docs/contributing.md`), not in the top-level menu next to the API. The canonical-center page
      moves there with it, to `docs/development/canonical_centers.md`; its old URL,
      `/canonical_centers.html`, published since v0.5.0, no longer exists in the latest docs, as no
      redirect extension is installed.
- [x] The figure is committed as an SVG, without the script that draws it: the script imports
      private functions and nothing would run it, so it would break unnoticed. A comment in the page
      source names the commit the figure was drawn from; when the ownership of instances or the
      tiles change, the figure is redrawn by hand.
- [x] The page defines its three terms, chunk, owner chunk and tile, before it uses them, and ends
      with a walkthrough: a mask of 4 × 8 pixels in two chunks through every step, with the function,
      how often it runs, what it reads and the values it returns. Its numbers come from running the
      functions; a comment in the page source says so, and when.
- [x] Figures are drawn at the width of the page column, 7.9 inches or about 760 px, with text of at
      least 9 pt, which shows at 12 px. A figure drawn wider is shrunk to the column, and its text
      with it: the first draft, 13 inches wide, showed its text at 5 to 7 px.
- [x] Mermaid diagrams take their own height (`mermaid_height = "auto"` in `docs/conf.py`). The
      default of `sphinxcontrib-mermaid`, `"500px"`, shrinks a tall diagram until it fits: the
      flowchart's labels showed at 4 px, those of `docs/development/storage.md` at 2 and 3 px.

Tests:

- [x] Only the reference tests of [Tests against scipy](#tests-against-scipy) compare the values of
      the statistics with another implementation: scipy, for both aggregators, in one module whose
      parameters show every dtype, policy, engine and mask they cover. Other tests compare an
      aggregator with itself, check messages, errors and metadata, or test a component. scipy
      rather than scikit-image, whose `regionprops` has no skew, kurtosis, quantiles, IQR, MAD or
      `nan_policy`.

## Open

1. **float16 images.** The default numba engine of `MomentAggregator` probably fails on them today:
   a standalone `njit` function on a float16 array raises `NotImplementedError: float16` under numba
   0.68.1. This predates the change; distribution features would work on them. Settle it with one
   `MomentAggregator` call on a float16 image during section 2. If it fails, decide between casting
   float16 to float32 for the kernels and leaving it out of scope.

   Checked during section 2: `MomentAggregator(..., engine="numba")` raises
   `NotImplementedError: float16` on a float16 image, before the change (HEAD 4aca0b5a) and after it.
   `engine="numpy"` and `DistributionAggregator` work on it, NaN pixels included.

   Decided 2026-12-21: the numba engine converts float16 image blocks to float32 per task, in
   `_chunk_image_stats`. float32 holds every float16 value exactly, so the statistics equal those of
   the numpy engine; `aggregate_stats` casts min and max back to float16. The copy needs twice the
   size of the blocks in extra memory, which the `engine` docstring says.

2. **Quantiles at or next to an infinite pixel value.** `_lerp` in `_order_statistics.py` copies
   NumPy's interpolation, so that the quantiles equal `np.quantile`. That formula gives NaN for a
   quantile at or next to an infinite value: for the values `[-inf, 1, 8, inf]`, `q0`, `q0.1`,
   `q0.9` and `q1` are NaN, where they are `-inf`, `-inf`, `inf` and `inf`, as the min and max of
   `MomentAggregator` give. scipy gives these, except NaN for `q1`. This predates the change; found
   while choosing scipy as the reference for [Tests against scipy](#tests-against-scipy). Options:

   - Keep NumPy's values and say so in the docstrings. The reference test of
     `DistributionAggregator` leaves out the instance with the infinite value, and a component test
     compares `instance_quantiles` with `np.quantile` on infinite values.
   - Give the infinite values, `q1` included. The reference then needs a second convention, for
     `q1`, where scipy gives NaN.

   Recommended: the first. Infinite pixel values are rare, the docstrings say that the results
   match `np.nanquantile`, and the reference stays scipy's apart from one convention.

   Decided 2026-12-21: NumPy's values are kept. The class docstring of `DistributionAggregator`
   says that infinite values are not NaN, and that a quantile that falls on or next to one can be
   NaN, as with `numpy.quantile`; `test_quantiles_of_infinite_values_follow_numpy` checks it, and
   the comment of `_lerp` works through an example.

3. **Splitting the module of `MomentAggregator`.** `utils/_moments.py` (919 lines) holds the class,
   the per-chunk kernels of both engines and the merge of partial results.
   [The move to `harpy.aggregation`](#move-the-aggregators-to-harpyaggregation) keeps it whole, as
   `moments/_aggregator.py`. It could then be split into the class, `_chunk.py` (grouping and the
   per-chunk kernels, with `_Partial`) and `_merge.py` (the merge and the tree reduction).

   Recommended: decide after the move. A split goes in a commit after the one that moves the files,
   so that git records the move as renames and `git log --follow` and blame keep working.

Add questions that come up during implementation here.

## Background

### What exists

- [`MomentAggregator`](https://github.com/saeyslab/harpy/blob/5759046d8edecf1813c06a9512380940ca1f8e02/src/harpy/utils/_moments.py#L89)
  computes count, sum, mean, var, skew, kurtosis, min, max and center of mass in one pass, by merging
  per-chunk partial results. It needs the labels and the image to share spatial chunks. Without
  `index`, its rows are
  [every label in the mask, including background](https://github.com/saeyslab/harpy/blob/5759046d8edecf1813c06a9512380940ca1f8e02/src/harpy/utils/_moments.py#L198);
  both `hp.tb` functions call it so and drop label 0 afterwards.
- [`DistributionAggregator`](https://github.com/saeyslab/harpy/blob/5759046d8edecf1813c06a9512380940ca1f8e02/src/harpy/experimental/_distribution.py#L28)
  computes median, quantiles, IQR and MAD. Quantiles cannot be merged from per-chunk partial results,
  so each instance is owned by one tile of the labels, and that tile reads the bounding boxes of the
  instances it owns. It runs one eager pass over the labels for the bounding boxes, then one pass over
  labels and image. Image chunks may differ from the labels' chunks. It returns a dict of DataFrames
  keyed by statistic name, with no row for the background and rows sorted by instance id. Its
  `aggregate_stats` computes the graph that `aggregate_stats_lazy` builds, which returns one float32
  array.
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
so the cluster instances that `cluster_intensity_SOM` aggregates hold no NaN pixels; the background
does. Other NaN pixels come from float images that users bring, for example NaN padding after
registration, which is background too, or a division by zero during normalization.

## 1. Move `DistributionAggregator` to `harpy.utils`

Files: [`harpy/experimental/`](../../src/harpy/experimental/),
[`harpy/utils/__init__.pyi`](../../src/harpy/utils/__init__.pyi), [`docs/api.md`](../../docs/api.md),
[`test_experimental/test_distribution.py`](../../src/harpy/_tests/test_experimental/test_distribution.py).

- [x] `git mv` `_distribution.py`, `_order_statistics.py` and `_layout.py` to `src/harpy/utils/`, and
      update their imports. No module of these names exists there yet.
- [x] Export `DistributionAggregator` in `harpy/utils/__init__.pyi` and its `__all__`.
- [x] Add `utils.DistributionAggregator` after `utils.MomentAggregator` in `docs/api.md`.
- [x] Docstring: the example imports it as `hp.utils.DistributionAggregator`; add a See Also between
      the two aggregators.
- [x] Move the test module to `src/harpy/_tests/test_utils/test_distribution.py`.
- [x] Remove `src/harpy/experimental/` and `src/harpy/_tests/test_experimental/`, with no shim.

## 2. `nan_policy` in `MomentAggregator` and `DistributionAggregator`

Files: [`harpy/utils/_moments.py`](../../src/harpy/utils/_moments.py),
[`harpy/utils/_distribution.py`](../../src/harpy/utils/_distribution.py) and
[`harpy/utils/_order_statistics.py`](../../src/harpy/utils/_order_statistics.py) (after section 1),
[`test_utils/test_moments.py`](../../src/harpy/_tests/test_utils/test_moments.py),
[`test_utils/test_distribution.py`](../../src/harpy/_tests/test_utils/test_distribution.py).

Behaviour, per instance and channel, for an instance other than label 0 with NaN pixels in that
channel:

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
before any computation, with a `ValueError` that names the three policies. Each message names the
statistics it concerns, moment or distribution statistics, as an `hp.tb` call that runs both
aggregators logs one message per aggregator.

`MomentAggregator`:

- [x] `aggregate_stats(..., nan_policy="propagate")`.
- [x] `_Partial` gets `valid`, shape `(k, c)`, int64: the number of non-NaN values per label and
      channel. int32 is not enough: the background of an image of more than 2^31 pixels, about
      46,000 × 46,000, has more. `valid` is `None` wherever it would equal `counts`: for images whose
      dtype cannot hold NaN (integer and bool), and for a partial whose chunk has no NaN pixel in its
      channels. Integer images, and float images without NaN pixels, keep the current code paths and
      memory.
- [x] `_image_kernel` (numba): skip NaN values in the sums, the extremes and the centered sums, and
      count the valid values per run of equal labels. Divide by the valid count only where it is above
      0; where it is 0, store mean and centered sums as 0. Numba's default error model raises
      `ZeroDivisionError` on a float division by zero, so a label whose pixels in a chunk are all NaN,
      such as the background of a NaN-padded chunk, would otherwise crash the kernel. Start each run's
      extremes from the dtype's extremes, not from its first value, which may be NaN.
- [x] NumPy engine in `_chunk_image_stats`: `np.fmin.at` and `np.fmax.at` for the extremes; NaN
      weights set to 0; the valid count from `np.bincount` of the non-NaN pixels; the same division
      rule as the numba kernel.
- [x] `_join_channels`: `valid` is a channel field, concatenated with the others; a batch without
      `valid` contributes its `counts` for its channels.
- [x] `_merge` and `_merge_numba`: weight each channel by its valid count instead of the pixel count,
      in the mean and in the binomial combination of the centered sums; a partial without `valid` uses
      its `counts`. A partial whose valid count is 0 contributes nothing: its weight is 0, and its mean
      and centered sums are 0, not NaN, so `0 * NaN` never arises. Divide the merged mean only where
      the merged valid count is above 0. The merged `valid` is `None` only if every partial's is.
      Extremes no longer propagate NaN.
- [x] `aggregate_stats` computes the `"omit"` values. Where a label has pixels but no valid value,
      every intensity statistic is NaN, `sum`, min and max included, not 0 and the dtype's extremes.
      `_replace_nan` sets skew and kurtosis to 0 where the variance is 0 over at least one valid
      value, selected by that condition rather than by `isnan`, so that it never replaces a NaN that
      the policy sets. Done in `aggregate_stats` itself; `_replace_nan` became `_warn_zero_variance`,
      which only warns.
- [x] Then it applies the policy where a label has fewer valid values than pixels: `"propagate"` sets
      every intensity statistic of that channel to NaN, `"raise"` raises. Label 0 as
      [decided](#decisions): its values follow the policy, `"propagate"`'s under `"raise"`, and it is
      in no message. Labels absent from the mask have neither, and keep their fills. The zero-variance
      warning counts only the instances whose values the policy keeps.
- [x] Docstrings: module docstring, class, and `aggregate_stats`: `nan_policy`, its default, label 0,
      that `"raise"` raises after the pass, that under `"omit"` `sum` covers only the valid pixels, and
      infinite values.
- [x] Time and peak memory, both engines, before and after: a `uint16` image, a `float32` image
      without NaN pixels, and a `float32` image with NaN pixels. The first two may not be more than 5%
      slower than today, nor use more peak memory; report the third. Results below.

Timings of `MomentAggregator.aggregate_stats`, all statistics but the center of mass, on a mask of
4096 × 4096 with about 60,000 labels, 8 channels, chunks of 1024 × 1024. Best of 5 single-threaded
runs, two runs per version, before (HEAD 4aca0b5a) → after; peak RSS of the process, which holds the
mask and the image:

| Image                    | numba                 | numpy               | Peak RSS, numba      | Peak RSS, numpy           |
| ------------------------ | --------------------- | ------------------- | -------------------- | ------------------------- |
| `uint16`                 | 0.476 → 0.486 s (+2%) | 3.40 → 3.41 s (0%)  | 1078–1084 → 1083 MiB | 1130–1132 → 1119–1141 MiB |
| `float32`, no NaN        | 0.714 → 0.686 s (−4%) | 3.86 → 3.81 s (−1%) | 1619–1621 → 1621 MiB | 1665–1666 → 1674–1675 MiB |
| `float32`, 1% NaN pixels | 0.724 → 0.705 s (−3%) | 3.86 → 3.95 s (+2%) | 1603–1625 → 1640 MiB | 1664–1668 → 1711–1712 MiB |

Peak RSS varies by about ±10 MiB between runs of the same code. The numpy engine on `float32`
without NaN pixels measured about 9 MiB more in both runs, under 1% of the process; its kernels add
one boolean array per channel of a chunk, 1 MiB here. With threads (16 chunks, best of 15), numba on
`uint16` took 0.090 → 0.093–0.095 s. Counting NaN values instead of valid values per pixel in the
numba kernel made `float32` 3% slower than before, and `uint16` no faster, so the kernel counts valid
values.

`DistributionAggregator`:

- [x] `aggregate_stats(..., nan_policy="propagate")` and `aggregate_stats_lazy(..., nan_policy="propagate")`.
- [x] One private graph builder for both methods. Each `_tile_statistics` task returns, after the
      statistics, one trailing slot: the number of NaN pixels per instance and channel, as float32. It
      is exact up to 2^24 pixels; the policy only tests whether it is above 0.
- [x] `aggregate_stats` builds the graph with the `"omit"` values and the slot, computes it, then
      applies the policy over all instances, with the messages of `MomentAggregator`. It never returns
      label 0, so it has no background to leave out.
- [x] `aggregate_stats_lazy` applies the policy inside each task and strips the slot, so it returns
      what it returns today. It logs nothing, as nothing is computed when it returns. `"raise"` raises
      from the task, naming the instances of that tile, and can leave a partial result behind when the
      array is written with `dask.array.to_zarr`. Its docstring says both.
- [x] A helper `_quantile_name(value)` in `_order_statistics.py` gives the canonical name of the
      [decision](#decisions), for `build_stat_spec` and for section 3. Names now collide only for equal
      values.
- [x] Docstrings: class, `aggregate_stats` and `aggregate_stats_lazy`. The class docstring says today
      that NaN pixel values are ignored; that becomes the `"omit"` policy.
- [x] Time graph construction and the run on an image with more than 1,000 tiles. The graph holds one
      `delayed` and one `from_delayed` per tile and channel chunk, and the `hp.tb` functions now run it
      whenever distribution statistics are requested. On the mask above in tiles of 100 × 100 (1,681
      tiles), 4 `float32` channels with NaN pixels in chunks of 2 (3,362 tasks), median, two quantiles,
      IQR and MAD, best of 3 with threads, before → after: building the graph 2.12–2.20 → 2.14–2.15 s,
      `aggregate_stats` with the graph 8.56–8.70 → 8.57–8.60 s, peak RSS 1370 → 1370 MiB. Building
      the graph is a quarter of the run.

Tests (their value checks move to [Tests against scipy](#tests-against-scipy)):

- [x] `MomentAggregator`, both engines, labels split across chunks, NaN pixels in some instances of
      some channels:
  - `"omit"`: every statistic against NumPy's `nan*` functions, count unchanged.
  - `"propagate"`, also as the default: NaN for every statistic of exactly the affected instances and
    channels, skew and kurtosis included; the others unchanged. `test_min_max_propagate_nan` already
    checks min and max; extend it. Extended and renamed `test_nan_propagates_by_default`.
  - `"raise"`: the message names the channel, the count and an id.
  - An instance whose pixels are all NaN in one channel and valid in another, under `"omit"`: NaN
    for every statistic of that channel, `sum` included, unlike `np.nansum`; its count and the other
    channel unaffected.
  - An instance across two chunks whose pixels are all NaN in one of them, under `"omit"`: equal to
    the `nan*` reference over its pixels in the other chunk.
  - NaN pixels only in label 0: `"raise"` succeeds and `"propagate"` logs nothing; label 0's values
    follow the policy.
  - An integer image: the same results under every policy. A float image without NaN pixels: the
    merged partial has no `valid`. Tested on the partial of a chunk, and through equal results under
    every policy.
  - Infinite pixel values: infinite mean, NaN variance, skew and kurtosis, under every policy.
- [x] `_merge` and `_merge_numba` agree on partials with rows whose valid count is 0, and on a mix of
      partials with and without `valid`. `test_merge_engines_agree` puts NaN in the extremes of
      partials and asserts that the merge keeps it; change it to the new rule.
- [x] `DistributionAggregator`: the tests that compare with `np.nanquantile` pass
      `nan_policy="omit"`; add `"propagate"` (the default) and `"raise"`, eager and lazy. A quantile
      name for `q=1e-5` (`"q0.00001"`) and for two values that `:g` would merge.
- [x] An invalid `nan_policy`, for both aggregators.

## Tests against scipy

Files: [`test_utils/test_reference.py`](../../src/harpy/_tests/test_utils/test_reference.py) (new),
[`test_utils/test_moments.py`](../../src/harpy/_tests/test_utils/test_moments.py),
[`test_utils/test_distribution.py`](../../src/harpy/_tests/test_utils/test_distribution.py).

After section 2, many tests check the values of the statistics, each against its own reference and
under its own mix of dtypes, policies, engines and masks:

- `test_moments.py`: two hand-written NumPy references, one of which applies the policies itself,
  `RasterAggregator`, and the other engine.
- `test_distribution.py`: `np.nanquantile` and `np.quantile`; its `"propagate"` values are the
  `"omit"` values that the test sets to NaN.
- The `hp.tb` tests: `scipy.ndimage`; sections 3 and 4 planned NumPy references of their own.

No place shows what is covered, and some cases are not: `DistributionAggregator` on float16 images,
and `MomentAggregator` on float64 images with NaN pixels or on 3D masks with NaN pixels. The two
modules use different masks, so the bar and the ring of `test_distribution.py` never reach
`MomentAggregator`.

Each kind of test compares with one thing:

| Tests     | Module                                    | Compared with                                                                                                                                                                                                                                                                                                 |
| --------- | ----------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Reference | `test_reference.py`                       | scipy, and nothing else                                                                                                                                                                                                                                                                                       |
| Contract  | `test_moments.py`, `test_distribution.py` | the aggregator itself: a subset of statistics against all of them, an `index` against all rows, `max_task_bytes` against the default, lazy against eager, the default policy against `"propagate"`, without an image against with one, a `depth` against none. Also messages, errors, dtypes and fill values. |
| Component | `test_moments.py`, `test_distribution.py` | NumPy primitives (`np.unique`, `np.lexsort`), or another implementation of the component (`_merge` against `_merge_numba`)                                                                                                                                                                                    |
| `hp.tb`   | `test_table/`                             | the output of the aggregators for the same arguments: columns, names, order, metadata, and the policy that reaches the aggregators                                                                                                                                                                            |

Only reference tests compare values with another implementation. The `hp.tb` tests that compare
with `scipy.ndimage` today stay: they check where a few statistics land.

Reference values, per instance and channel, from the values of the instance along `axis=1`, under
the `nan_policy` of the test case:

| Statistic             | scipy                                                                                                                                                  |
| --------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------ |
| sum                   | `stats.tmean` times the number of non-NaN values, as `scipy.stats` has no sum. NaN for a channel without valid values under both policies, as in Harpy |
| mean                  | `stats.tmean`                                                                                                                                          |
| var                   | `stats.moment(order=2)`; `stats.tvar(ddof=0)` gives `inf` for an infinite value, where Harpy and `np.var` give NaN                                     |
| skew, kurtosis        | `stats.skew(bias=True)`, `stats.kurtosis(fisher=True, bias=True)`                                                                                      |
| min, max              | `stats.tmin`, `stats.tmax` on the values in the image dtype, which they keep; compared exactly, dtype included                                         |
| median, `q<value>`    | `stats.quantile`, whose default `method="linear"` is NumPy's                                                                                           |
| IQR, MAD              | `stats.iqr`, `stats.median_abs_deviation`, whose default `scale=1.0` is Harpy's MAD                                                                    |
| count, center of mass | `ndimage.sum_labels` and `ndimage.center_of_mass` of an image of ones over the mask                                                                    |

Harpy differs from scipy in one convention, which one function of the module applies to the scipy
values: skew and kurtosis are 0 where the variance is 0 over at least one valid value; scipy gives
NaN. `"raise"` is left out of the grid, as scipy raises for any NaN value, while Harpy leaves label
0 out and raises after the pass; contract tests cover it. Quantiles at or next to an infinite value:
see [Open](#open) 2. Checked with scipy 1.18.1, the version in `uv.lock`.

Dataset, one for both aggregators:

- A mask in 2D and in 3D, chunked so that instances cross chunk borders, along z too in 3D. It holds
  cells, a bar across many chunks along x, a ring whose bounding-box midpoint lies outside it, an
  instance of one pixel, a region where the label changes at every pixel (runs of one pixel in the
  numba kernel), and a region of stripes (runs across rows). In 3D, `DistributionAggregator` gets
  image chunks other than those of the mask, which `MomentAggregator` does not accept.
- Images of 3 channels: uint8, uint16, int16, int32, float16, float32, float32 offset by 1e5 (the
  numerical stability of the moments) and float64, with negative values where the dtype allows them.
- Float images also hold: NaN pixels in some instances of a channel; a channel whose pixels are all
  NaN in one instance; a constant channel with one NaN pixel, whose variance is 0 only under
  `"omit"`; NaN pixels in one chunk only of an instance across a chunk border; an infinite pixel
  value; and NaN pixels in the background.

Two tests, whose parameters are the grid:

| Test                                         | Parameters                                                                 |
| -------------------------------------------- | -------------------------------------------------------------------------- |
| `test_moment_aggregator_matches_scipy`       | mask (2D, 3D) × image × `engine` (`"numba"`, `"numpy"`)                    |
| `test_distribution_aggregator_matches_scipy` | mask (2D, 3D) × image × method (`aggregate_stats`, `aggregate_stats_lazy`) |

The integer images run under `"propagate"` only, as every policy gives them the same values, which a
contract test checks; the float images under `"propagate"` and `"omit"`: 12 images, 48 cases per
test. Each case requests every statistic of its aggregator, with quantiles at 0, 0.1, 0.25, 0.9 and
1, and compares every row: for `MomentAggregator` with `index=None`, label 0 included, whose values
follow the policy. Tolerances are set in one place, per statistic and aggregator: count, min and max
exact. The scipy values take about 0.3 s per mask, image and policy (150 instances, 9 functions), so
they are computed once and shared by both tests.

- [x] `test_reference.py`: the scipy functions of the table, the convention, the dataset and the two
      tests.
- [x] `test_moments.py`: remove `_reference` and `_nan_reference`, and the tests that only compare
      values: `test_matches_numpy`, `test_min_max_center_of_mass_match_numpy`,
      `test_infinite_values`, `test_engines_agree_on_short_and_long_runs` and
      `test_matches_raster_aggregator`. Contract tests:
  - `test_nan_policy_matches_numpy` and `test_nan_propagates_by_default` become one test of the NaN
    report: its level per policy, the instance counts per channel, label 0 left out, no report for an
    infinite value, the zero-variance warning only where the policy keeps the values, and the
    default equal to `"propagate"`. Named `test_nan_report`.
  - `test_lower_orders_match_numpy`, renamed `test_subset_of_statistics`: each subset of statistics
    equals the same frames of a request for all of them.
  - `test_index_subset_order_and_missing_labels`: its rows equal those of the result without
    `index`; absent labels get the documented fills, which `test_matches_raster_aggregator` compared
    with `RasterAggregator`.
  - `test_mask_statistics_skip_image_and_validation` and `test_mask_only`: count and center of mass
    without an image equal those with one.
  - Unchanged: `test_nan_policy_raise`, `test_nan_policy_without_nan`, `test_channel_batches`,
    `test_channel_batches_follow_max_task_bytes`, `test_merge_engines_agree` and
    `test_group_labels_matches_unique`. `test_nan_policy_raise` gains that an infinite value does not
    raise, which `test_infinite_values` checked.
- [x] `test_distribution.py`: remove `_reference`, and `test_matches_numpy_across_chunk_borders`,
      `test_3d_chunked_in_z_and_image_chunks_differ_from_mask` and `test_2d_mask`. Contract tests:
  - `test_nan_policy`: the messages and their levels, the default equal to `"propagate"`, and
    `"raise"` eager and lazy; no values.
  - `test_depth_cap_truncates_only_large_instances`: the complete instances equal the result without
    a cap, and without a cap no instance is truncated, which
    `test_matches_numpy_across_chunk_borders` checked.
  - `test_index_subset_and_lazy_output`: its rows equal those of the eager result without `index`.
  - Unchanged: `test_quantile_names`, `test_invalid_arguments`, `test_empty_mask`,
    `test_packed_sort_is_exact` and `test_packed_sort_float32_special_values`.
  - New, for [Open](#open) 2: `test_quantiles_of_infinite_values_follow_numpy`.
- [x] Every item of the tests of section 2 is still covered, by the grid or by a contract test.
- [x] The three modules pass; report their number of tests and their run time, before and after.

Results, each module run alone, single process:

| Module                 | Before            | After             |
| ---------------------- | ----------------- | ----------------- |
| `test_moments.py`      | 77 tests, 2.46 s  | 39 tests, 0.87 s  |
| `test_distribution.py` | 24 tests, 2.08 s  | 17 tests, 0.67 s  |
| `test_reference.py`    | –                 | 96 tests, 8.00 s  |
| Total                  | 101 tests, 4.54 s | 152 tests, 9.54 s |

The three together with `-n auto` take 12.7 s, as each worker computes the scipy values again.
The reference was also checked against mistakes of its own: without the convention the grid fails on
skew, and with `stats.tvar(ddof=1)` as the variance it fails on var.

## Move the aggregators to `harpy.aggregation`

Before section 3, which imports both aggregators in `hp.tb`: moving them first writes those imports
once. See the decisions on the code layout.

Files: [`harpy/utils/`](../../src/harpy/utils/) (`_moments.py`, `_distribution.py`, `_layout.py`,
`_order_statistics.py`, `_nan_policy.py`, `__init__.pyi`), [`harpy/__init__.py`](../../src/harpy/__init__.py),
[`docs/api.md`](../../docs/api.md), [`_tests/conftest.py`](../../src/harpy/_tests/conftest.py),
[`_tests/test_utils/`](../../src/harpy/_tests/test_utils/) (`test_moments.py`,
`test_distribution.py`, `test_reference.py`), and the callers listed below.

Layout:

```text
src/harpy/aggregation/
├── __init__.py              lazy.attach_stub, as the other subpackages
├── __init__.pyi             MomentAggregator, DistributionAggregator
├── _nan_policy.py           ← utils/_nan_policy.py, used by both
├── moments/
│   ├── __init__.py          empty
│   └── _aggregator.py       ← utils/_moments.py
└── distribution/
    ├── __init__.py          empty
    ├── _aggregator.py       ← utils/_distribution.py
    ├── _layout.py           ← utils/_layout.py, used only here
    └── _order_statistics.py ← utils/_order_statistics.py

src/harpy/_tests/test_aggregation/
    test_moments.py, test_distribution.py, test_reference.py   ← test_utils/
```

The public path stays flat, `hp.aggregation.MomentAggregator`; the folders hold private modules, as
`table/canonical_centers/`. `_keys.py` stays in `utils`: all of Harpy uses `_INSTANCE_KEY`.
`get_instance_size` and `RasterAggregator` stay in `utils/_aggregate.py`.

- [x] `git mv` the five modules and the three test modules as in the layout, and change only their
      imports, so that git records renames. Commit the move apart from any later change to these
      files.
- [x] `harpy/aggregation/__init__.py` with `lazy.attach_stub`, and `__init__.pyi` exporting both
      aggregators in its `__all__`. Empty `__init__.py` in `moments/` and `distribution/`.
- [x] `harpy/__init__.py` imports `aggregation` after `utils` and adds it to `__all__`. `aggregation`
      imports `utils._keys`, and `utils` (`Featurizer`, `get_instance_size`) imports `aggregation`:
      check that `import harpy` and the lazy imports raise no circular import.
- [x] Remove both aggregators from `harpy/utils/__init__.pyi` and its `__all__`, without an alias.
- [x] Imports of the callers: `utils/_aggregate.py`, `utils/_featurize.py`,
      `table/_add_feature_matrix.py`, `table/_allocation_intensity.py`,
      `table/canonical_centers/_calculation.py`, `table/pixel_clustering/_neighbors.py`, and
      `_tests/conftest.py`, which imports `_image_kernel` for its numba cache check.
- [x] In the moved tests, the string paths `"harpy.utils._moments._chunk_partial"` (`monkeypatch`)
      and `"harpy.utils._nan_policy"` (loguru filter). Also the loguru filter of `test_moments.py`,
      which kept the records whose logger name starts with `"harpy.utils"`; its helper `_utils_logs`
      is now `_aggregation_logs`.
- [x] Docstrings: `harpy.utils.MomentAggregator` and `harpy.utils.DistributionAggregator` become
      `harpy.aggregation.…`, in the See Also and examples of both classes, in `get_instance_size`,
      and in `_allocation_intensity.py`. The comment of `_lerp` names `moments/_aggregator.py`.
- [x] `docs/api.md`: a section `## Aggregation` with `.. module:: harpy.aggregation`, before
      `## Utils`, listing `aggregation.MomentAggregator` and `aggregation.DistributionAggregator`;
      remove both from `## Utils`.
- [x] numba: the module path of the kernels changes, so they compile once more, and their cache
      files of `utils/_moments.py` in `utils/__pycache__` are no longer used. They are git-ignored;
      delete them.
- [x] No `harpy.utils._moments`, `harpy.utils._distribution`, `harpy.utils._layout`,
      `harpy.utils._order_statistics`, `harpy.utils._nan_policy`, `utils.MomentAggregator` or
      `utils.DistributionAggregator` left in `src/` and `docs/`, apart from this spec and its
      permalinks.

Tests:

- [x] The three moved modules pass, alone and together with `-n auto`, which runs the numba cache
      check of `conftest.py`.
- [x] A fresh `python -c "import harpy"` succeeds, and `hp.aggregation.MomentAggregator` and
      `hp.aggregation.DistributionAggregator` resolve.
- [x] The tests of the callers whose imports change: `test_utils/test_aggregate.py`,
      `test_utils/test_featurize.py`, `test_table/test_add_feature_matrix.py`,
      `test_table/test_allocation_intensity.py`, `test_table/test_canonical_centers.py`,
      `test_table/test_pixel_clustering/test_neighbors.py` and
      `test_image/test_segmentation/test_filter_masks.py`. These are several modules: ask before
      running them, with `-n auto`. 99 pass; `test_spatial_pixel_neighbors` is skipped, as squidpy
      is not installed in `.venv`, so `_neighbors.py` is checked only by importing it.

## Docs page: how `DistributionAggregator` works

After the move, as the page names `hp.aggregation`; independent of sections 3 and 4. See the
decisions on the docs.

Files: [`docs/development/aggregation.md`](../../docs/development/aggregation.md) (new),
`docs/_static/img/distribution_aggregator_tiles.svg` and
`docs/_static/img/distribution_aggregator_task.svg` (new),
[`docs/contributing.md`](../../docs/contributing.md), [`docs/index.md`](../../docs/index.md),
[`docs/conf.py`](../../docs/conf.py), and for the canonical-center page
[`docs/development/canonical_centers.md`](../../docs/development/canonical_centers.md) (moved),
[`docs/api.md`](../../docs/api.md) and
[`docs/development/metadata.md`](../../docs/development/metadata.md),
[`harpy/aggregation/distribution/_aggregator.py`](../../src/harpy/aggregation/distribution/_aggregator.py).

The figure and the flowchart were drafted and reviewed on 2026-12-22, and the figure was redrawn the
same day at the width of the page as two figures. The first was redrawn on 2026-12-23 with the
terms owner chunk and tile:

- The figures: a synthetic mask of 96 × 144 pixels in chunks of 48 × 48, with synthetic pixel
  values; the owner chunks, tiles, grouping, sorts and quantiles come from
  `compute_instance_boxes`, `assign_owner_chunks`, `plan_tiles`, `_group_tile`,
  `sort_by_instance` and `instance_quantiles`. The first figure, under "From chunks to tasks",
  has three panels in a row: (a) chunks and instances, those that cross a chunk border in dark
  gray; (b) owner chunks, with the midpoint of each bounding box, colored for chunks (0, 1) and
  (1, 1); (c) the tiles of those two chunks, with the bounding boxes of their instances and a long
  instance that stretches one tile into both neighbouring chunks. The second, before the paragraph
  on one task, is (d): one task of tile (0, 1), with the sorted values per instance with q0.25,
  median and q0.75, and the second sort of the MAD. Each panel has a title and a short key of its
  marks; the page text explains them.
- The flowchart: the eager steps (quantiles to read, bounding boxes, owner chunks, tiles),
  the Dask graph (grouping per tile, statistics per tile and channel chunk, blocks stacked along
  the instances, channel chunks joined), then `aggregate_stats` (compute, sort by instance id,
  `nan_policy`, one DataFrame per statistic) and `aggregate_stats_lazy` (ids in tile order, the lazy
  array, the policy applied per task).

Tasks:

- [x] `docs/development/aggregation.md`: a title and a short text per step, the figures, and the
      flowchart in a ` ```mermaid ` block, as in `docs/development/storage.md`. The text also says
      what `index` and `depth` change, which the flowchart leaves out, and links to the API entries
      of both aggregators. A comment in the page source (`%` in MyST) names the commit the figures were
      drawn from, and that they were drawn with Harpy's layout and statistics functions on a
      synthetic mask.
- [x] `docs/_static/img/distribution_aggregator_tiles.svg` (a to c, 26 KB) and
      `docs/_static/img/distribution_aggregator_task.svg` (d, 46 KB), which replace the first draft,
      `distribution_aggregator.svg`. Text is kept as text (`svg.fonttype = "none"`), which makes the
      files smaller than text drawn as paths. Each has a line saying that the mask or the values
      are synthetic. The `trailing-whitespace` hook strips spaces at line ends inside their path
      data, which leaves the paths as they are.
- [x] `docs/conf.py`: `mermaid_height = "auto"`.
- [x] `docs/contributing.md`: the page in the Development toctree, after `development/deprecations`
      and before `development/canonical_centers`, each with a "See …" section; both pages out of the
      top-level toctree of `docs/index.md`. The figure paths are absolute (`/_static/img/…`), and
      the links of and to the canonical-center page follow its move: `docs/api.md`,
      `docs/development/metadata.md` (twice) and its own two links to `api.md`.
- [x] The Notes of `DistributionAggregator`: one line that links the page, with `:doc:`.
- [x] Render the flowchart with `mmdc` to check its syntax.
- [x] Build the docs once to check the page, the figure and the link from the docstring; ask before
      building, as it takes long. The first build showed the figure and the flowchart too small to
      read, which led to the redraw and to `mermaid_height`.
- [x] The title of the flowchart's subgraph, "Dask graph, run when the array is computed", wrapped
      and its second line ran into the first box. Now "Dask graph (lazy)", on one line.
- [x] A list of the three terms before the code paragraph, and a last section, "The steps in the code,
      on one small mask": a table of the six steps (function, how often it runs, what it reads, the
      panel), then a mask of 4 × 8 pixels in two chunks through steps 1 to 6, with the search of
      `_group_tile` row by row and the medians 11.5, 23 and 97 that `aggregate_stats` returns. Its
      code blocks fit the page column (78 characters).
- [x] The terms renamed on the page, in its mermaid labels and in the first figure: (b) "Owner
      chunks", (c) "Tiles".

## Histograms instead of tiles, for images of 32 bits or less

Added 2026-12-23 after an independent review (see [Out of scope](#out-of-scope)), for images of 16
bits or less, and rewritten the same day for images of 32 bits or less: Harpy's pixel clustering
preprocesses its images to float32, and its FlowSOM tutorial aggregates the pixel clusters over
those.

The tiles fail on labels whose instances are spread over the image, such as pixel clusters. The
bounding box of each cluster is about the whole image, so every box has its midpoint near the
centre, one chunk owns every cluster, and one task sorts every foreground pixel, in a tile the size
of the image. On a 20,000 × 20,000 float32 image, that task holds 1.6 GB of image per channel plus
about 25 bytes per owned pixel, up to 10 GB, with no parallelism.

Instead, `DistributionAggregator` can find the values at the ranks the statistics need by counting.
Per spatial chunk and channel, each instance gets a histogram of an order-preserving code of its
values; histograms of the same instance merge exactly by adding their counts, in a tree, as the
partial results of `MomentAggregator`. The memory depends on the instances and the bins, not on the
image size, and the chunks are counted in parallel. A 32-bit code has too many values for one
histogram, so the search reads it 16 bits per pass, as a radix sort does, but only in the bins that
hold the ranks it needs. Independent of sections 3 and 4: the `hp.tb` functions call
`DistributionAggregator` as before, and get the histograms where they apply.

Files: [`harpy/aggregation/distribution/_aggregator.py`](../../src/harpy/aggregation/distribution/_aggregator.py),
`harpy/aggregation/distribution/_histogram.py` (new), `harpy/aggregation/_partials.py` (new),
[`harpy/aggregation/moments/_aggregator.py`](../../src/harpy/aggregation/moments/_aggregator.py),
[`_tests/test_aggregation/`](../../src/harpy/_tests/test_aggregation/) (`test_distribution.py`,
`test_reference.py`, `test_moments.py`),
[`docs/development/aggregation.md`](../../docs/development/aggregation.md).

How a value at a rank is found. The code of a value has 8, 16 or 32 bits and is in the order of the
values, as `_to_sortable_uint32` encodes them for the sort:

```text
pass 1   per instance, a histogram of the high 16 bits of the codes (of the whole code for
         8 and 16 bits). Its cumulative counts give, for every rank, the bin that holds it
         and the rank within that bin.
pass 2   32-bit codes only: per instance and bin found in pass 1, a histogram of the low
         16 bits of the codes whose high 16 bits are that bin.
```

For example, the median of an instance with the uint8 values `5 9 3 5`, in one pass:

```text
histogram              bin 3: 1    bin 5: 2    bin 9: 1
cumulative count       bin 3: 1    bin 5: 3    bin 9: 4
rank 1                 the first bin whose cumulative count exceeds 1: bin 5, the value 5
rank 2                 the first bin whose cumulative count exceeds 2: bin 5, the value 5
median                 position 1.5, between ranks 1 and 2: lerp(5, 5, 0.5) = 5
```

The values found at the ranks are those the sort puts there, and both paths interpolate them with the
same `_lerp`, so they give the same results, to the bit.

The MAD needs the median first:

- Images of 16 bits or less: the histogram of pass 1 holds every value, so the MAD walks it outwards
  from the median, as `_middle_deviations` walks the sorted values. No further pass.
- 32-bit images: the deviations from the median, `|value - median|` in float64 as
  `_middle_deviations` computes them, are searched the same way. Read as unsigned integers, the bits
  of a non-negative float64 are in the order of its values, so the search takes at most 4 passes of
  16 bits. Each pass also keeps the smallest and the largest deviation per row; when the bin that
  holds a rank holds one distinct deviation, the search for that rank ends. Instances without a
  valid value or with a non-finite median get NaN without a pass, as on the tile path.

Passes over the mask and the image, after the bounding-box pass:

| Image dtype                               | Median, quantiles, IQR | MAD             |
| ----------------------------------------- | ---------------------- | --------------- |
| bool, int8, uint8, int16, uint16, float16 | 1                      | no further pass |
| int32, uint32, float32                    | 2                      | 1 to 4 more     |
| int64, uint64, float64                    | tiles                  | tiles           |

Each pass is a `dask.compute` of its own, which reads the mask and the image again: in one graph,
Dask would keep every image block in memory from one pass to the next, as the next pass reads the
same blocks.

Decisions, taken 2026-12-23:

- [x] The path is chosen automatically. `DistributionAggregator` gets a parameter
      `method: Literal["auto", "tiles", "histogram"] = "auto"`. Under `"auto"`, with `depth` `None`
      and when pass 1 of one channel fits in the budget below:
  - images of 16 bits or less use the histograms: one pass, as the tiles;
  - 32-bit images use the histograms only when the largest tile of the plan needs more than the
    budget for one channel, as the histograms read the image 2 to 6 times and the tiles once.

  The estimate of a tile counts what the tiles add, for one channel: 25 bytes per pixel of the
  tile (the 21 of the task that groups the mask, and the stitched tile of a 4-byte image) plus 30
  per owned pixel (the most the statistics task needs). It leaves out the blocks a task receives:
  every path holds the blocks of its chunk, the counting tasks of the histograms too, so counting
  them would choose by the chunk size, not by the tile. With the blocks, a few small instances
  bunched across a corner of chunks of 4096² pixels would take the histograms, as 4 float32 blocks
  are 268 MB; without, their tile of 1,000² pixels needs 25 MB and stays on the tiles. The plan
  gives every tile and its owned instances before the image is read, as `_log_plans` finds the
  largest tile today.

  The tiles otherwise, and always for 64-bit images. The choice changes only time and memory, as the
  results are equal. `"tiles"` and `"histogram"` force a path, for tests and comparisons;
  `"histogram"` forces it whatever the budget, and raises a `ValueError` for a 64-bit image or with
  `depth`, naming which. The `hp.tb` functions do not expose `method`, as they do not expose `depth`.

- [x] The budget is a fixed 256 MiB per task, the default `max_task_bytes` of `MomentAggregator`; not
      a parameter, as a per-task byte budget for `DistributionAggregator` is
      [out of scope](#out-of-scope). A merge task holds two partial results and their sum, so a
      batch is as large as fits three times in the budget, and the tree merges two partial results
      per task (`split_every=2`), not the 8 of `MomentAggregator`. Pass 1 has one row of bins per
      instance: with 4-byte counts, one channel fits for up to 341 instances with 65,536 bins (16-
      and 32-bit codes), 87,381 with 256 bins (8-bit codes), and about 11 million with 2 (bool).
      Later passes have one row per instance and bin found: at most two per quantile in pass 2 (the
      median, q0.25 and q0.75 for the IQR, and those of `q`), and two in the passes of the MAD. A
      task takes as many channels as fit; when one channel of all rows does not fit, the rows are
      split into batches, each with a tree of its own, and a counting task reads its block once per
      batch.
- [x] Counts are `uint32` when the largest instance area, known from step 1, is below 2³² pixels,
      and `uint64` otherwise, which halves the rows that fit.
- [x] The codes have the width of the dtype: 1 bit for bool, 8 for int8 and uint8, 16 for int16,
      uint16 and float16, and 32 for int32, uint32 and float32. Signed integers flip their sign bit,
      and floats are encoded as `_to_sortable_uint32` encodes float32, at their own width. NaN
      pixels are counted per instance and channel apart from the bins, for `nan_policy`, as on the
      tile path; infinite values have codes of their own, at both ends.
- [x] With `depth` set, the tiles are always used: `depth` exists to bound the tiles, and the
      `truncated` column of `instance_table`, which comes from the tiles, stays right.
- [x] On the histogram path, `aggregate_stats_lazy` computes every pass but the last when it is
      called, as it computes the bounding-box pass, and returns the graph of the last pass, with the
      instance ids sorted, not in tile order. Under `"raise"`, NaN pixels found by a pass computed
      then raise when it is called. Its docstring says so.
- [x] `_group_labels` (with `_use_lookup_table` and `_lookup_group_kernel`) and `_tree_reduce` move
      from `moments/_aggregator.py` to a new module, `harpy/aggregation/_partials.py`, which both
      aggregators import. Only their imports change, in a commit of its own. This decides part of
      [Open](#open) 3.

How it runs:

1. Step 1 as today: the pass over the mask gives the instance ids and areas, `index` is checked
   against them, and the largest area sets the count dtype. Then the path is chosen, and an info
   message names it, its passes and its size, e.g. "Histograms: 20 instances, float32, 2 passes,
   65,536 bins × 4 bytes = 5 MiB per channel and pass".
2. Per pass and spatial chunk, one task groups the mask block with `_group_labels`, once for all
   channels. The mask is rechunked to the spatial chunks of the image when they differ, as each task
   needs the mask and the image of the same pixels.
3. Per pass, spatial chunk and batch, one task counts the codes of the requested instances present
   in the chunk: a partial result with their ids, their counts of shape `(rows, channels, bins)`,
   their NaN counts in pass 1, and the smallest and largest deviation per row in the passes of the
   MAD. Background, instances outside `index`, and in later passes the codes outside the bins
   found, are skipped.
4. Per pass and batch, `_tree_reduce` merges the partial results: the counts add up, and the
   smallest and largest deviations take their minimum and maximum.
5. After each pass, numba kernels walk the merged counts, without storing their cumulative sums,
   and find for every rank the bin that holds it and the rank within it, for the next pass. After
   the last, they read the values at the ranks and interpolate them with `_lerp`, as
   `instance_quantiles` does; for images of 16 bits or less, they also walk the MAD. The result has
   the layout of the tile path, `(instances, channels, statistics + 1)`, the last entry holding the
   NaN counts, so `aggregate_stats` applies `nan_policy` as today.

Not now:

- Bins only over the range of values present, which would shrink the histograms of images that use
  part of their dtype, such as 12-bit data stored as uint16.
- Rows of later passes as lists of the codes in their bin, whose number pass 1 gives, instead of
  65,536 bins each: fewer batches when many quantiles are requested.
- 64-bit images: 4 passes for the quantiles and up to 4 for the MAD.

Tasks:

- [ ] Move `_group_labels`, `_use_lookup_table`, `_lookup_group_kernel` and `_tree_reduce` to
      `harpy/aggregation/_partials.py`; the imports of `moments/_aggregator.py` and `test_moments.py`.
- [ ] `distribution/_histogram.py`: the codes of every dtype of 32 bits or less and their inverses,
      the counting kernels, the merge, the kernels that find the bin and the rank within it and read
      the values, and the MAD: the walk over the histogram of images of 16 bits or less, and the
      search over the deviations of 32-bit images. A module docstring with the drawings above.
- [ ] `DistributionAggregator`: `method`, the choice and its estimate of the largest tile task, the
      passes next to `_build_graph`, the info message, the class Notes and the docstring of
      `aggregate_stats_lazy`.
- [ ] Peak memory of the counting, merge and reading tasks, measured with the numba allocations
      counted, in the class Notes.
- [ ] Timings and peak memory of both paths, logged here, with several channels: cells (10,000
      instances, uint8) and a float32 cell mask, which stays on the tiles, and for the 32-bit rule,
      in float32, with the estimate `"auto"` computes and the path it takes:

      | Case                                                             | Estimate | `"auto"`   |
      | ---------------------------------------------------------------- | -------- | ---------- |
      | 20 pixel clusters over a 20,000² image, chunks of 2048²          | 22 GB    | histograms |
      | 5 tissue regions of 8,000², chunks of 2048²                      | 3.5 GB   | histograms |
      | 50 nuclei bunched in 1,000² across a chunk corner, chunks 4096² | 25 MB    | tiles      |
      | 300 instances of 300², chunks of 256²                            | 14 MB    | tiles      |

      The images may be smaller, with the chunks in proportion. If `"auto"` takes the histograms
      where the tiles were faster and within the budget, or the tiles where they went past it, the
      threshold changes, and the rule and the measurements are logged here. If the histograms are
      slower for the uint8 cells, `"auto"` gets a rule for it.

- [ ] Docs: a section on the histogram path on `docs/development/aggregation.md`, with the drawings.
      In [Limitations](#limitations), the bullets that concern only the tiles say so; the notes of
      section 3 on labels whose instances cover large parts of the image name the exception.

Tests:

- [ ] Both paths give equal results, with `assert_array_equal`, for bool, int8, uint8, int16, uint16,
      float16, int32, uint32 and float32, in 2D and 3D, with several spatial and channel chunks,
      instances that cross chunk borders, negative and repeated values, `index`, and each
      `nan_policy`; float16 and float32 also with NaN and infinite pixels.
- [ ] The search over several passes: values that share their high 16 bits, ranks in the same and
      in different bins, and an instance whose values are all equal, whose MAD search ends after one
      pass.
- [ ] A mask like a pixel clustering: a few labels spread over every chunk.
- [ ] `test_reference.py` runs its `DistributionAggregator` cases on both paths.
- [ ] The choice: `"auto"` takes the histograms for a 16-bit image with few instances, and for a
      float32 image with a few instances spread over the image; the tiles for a float32 image with
      small instances, for too many instances, for a float64 image, and with `depth`.
      `"histogram"` raises for a float64 image and with `depth`. The count dtype, the batches and
      the estimate of the largest tile task, tested on the functions that compute them, as 2³²
      pixels cannot be tested by size.
- [ ] The number of passes per dtype and statistics, as in the table above.
- [ ] `aggregate_stats_lazy` on the histogram path, for a 16-bit and a float32 image: ids sorted,
      values equal to `aggregate_stats`.
- [ ] `test_moments.py` after the move of the shared functions.

## 3. `hp.tb.add_feature_matrix`

Files: [`harpy/table/_add_feature_matrix.py`](../../src/harpy/table/_add_feature_matrix.py),
[`harpy/table/_metadata.py`](../../src/harpy/table/_metadata.py),
[`docs/development/metadata.md`](../../docs/development/metadata.md).

Feature names:

- [ ] Distribution features: `"median"`, `"iqr"` (`q0.75 - q0.25`), `"mad"` (unscaled median
      absolute deviation from the median) and `"q<value>"`. They are intensity features: they need
      `image_name`, follow `channels`, and count towards `source_channels`.
- [ ] A `"q<value>"` name matches `^q(\d+\.?\d*|\.\d+)$`, with a value in `[0, 1]`, and is stored
      under its canonical name from `_quantile_name`. Names equal after canonicalization are
      duplicates and dropped, as other duplicates are. `"median"` and `"q0.5"` may both be requested;
      their columns are equal.
- [ ] Other names starting with `q` (`"q"`, `"q1.5"`, `"qfoo"`, `"q-0.1"`, `"q1e-5"`, `"q0.2_5"`)
      raise a `ValueError` that names them and gives the accepted form, next to the list of supported
      features.
- [ ] Columns are `f"{feature}__{channel}"`, as for the moment features: `median__CD3`,
      `q0.1__CD3`, `iqr__CD3`, `mad__CD3`. As today, the intensity columns come first, in the order
      of `features`, then the morphology columns.

Computation:

- [ ] A keyword-only parameter `nan_policy="propagate"`, passed to both aggregators.
- [ ] When updating an existing table, compare `nan_policy` with the stored metadata right after
      `_existing_feature_matrix` reads it, before any computation.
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
- [ ] `"area"` comes from the `MomentAggregator` pass if it runs for moment features, and otherwise,
      when `DistributionAggregator` runs, from its `instance_table`, which reuses its bounding-box
      pass. `MomentAggregator` thus runs only for moment features, or for `"area"` without
      distribution features. Requesting moment and distribution features reads the image twice.

Metadata:

- [ ] `features` holds the canonical names, for example `["mean", "median", "q0.1", "q0.9", "area"]`.
- [ ] A new field `nan_policy`, named in `_metadata.py` as `_NAN_POLICY_FIELD`: the requested policy,
      or `None` without intensity features.
- [ ] `_merge_feature_matrix_metadata` also compares `nan_policy`, reading a missing field as missing,
      not as `None`. Its message keeps the phrase "compatible schema", which existing storage tests
      match, and names the field that differs, with the stored and the requested value. Its fix: pass
      the stored policy; for metadata without the field, written before this change, remove the
      matrix and compute it again for every region.
- [ ] Quantiles need no change there: `feature_columns` holds their values, so an update with other
      quantiles is rejected already.
- [ ] `docs/development/metadata.md`: the field in the layout, and an example with a quantile name.

Docstring:

- [ ] The supported features, the `"q<value>"` rule, the column names, and `nan_policy`.
- [ ] Notes: what each policy gives, that label 0 is background, and that under `"omit"` `sum` covers
      only the valid pixels. Distribution features read the image a second time. A task reads the
      bounding boxes of the instances it owns, so labels whose instances cover large parts of the
      image, such as tissue regions, make one task read those parts whole.

Tests, in [`test_add_feature_matrix.py`](../../src/harpy/_tests/test_table/test_add_feature_matrix.py)
and [`test_add_feature_matrix_storage.py`](../../src/harpy/_tests/test_table/test_add_feature_matrix_storage.py):

- [ ] Distribution features, 2D and 3D, several channels: the columns equal the output of
      `DistributionAggregator` for the same labels, channels and statistics.
      [Tests against scipy](#tests-against-scipy) checks the values.
- [ ] Mixed with moment and morphology features: column order, `features`, `source_channels` and
      `nan_policy`. The test that asserts the exact set of metadata fields gets `nan_policy`.
- [ ] An image with NaN pixels, also in the background, under each policy: moment and distribution
      features equal the output of both aggregators under that policy.
- [ ] `"area"` with only distribution features equals `"area"` from `MomentAggregator`.
- [ ] Canonical `"q<value>"` names, duplicates, and invalid names.
- [ ] Updating an existing table: the same quantiles and policy succeed; other quantiles and another
      policy are rejected, the policy before any computation. Metadata without `nan_policy` is
      rejected, with and without intensity features.
- [ ] A backed update with distribution features.
- [ ] `hp.tb.concat` rejects two tables whose feature matrices differ in `nan_policy`, and a table
      whose metadata lacks the field next to one that has it, naming the field.

## 4. `hp.tb.aggregate_image`

Files: [`harpy/table/_allocation_intensity.py`](../../src/harpy/table/_allocation_intensity.py).

- [ ] `mode` accepts `"sum"`, `"mean"` and `"median"`, typed `Literal["sum", "mean", "median"]`. The
      `assert` becomes a `ValueError` that names the accepted modes.
- [ ] `obs_stats` accepts `"median"`, `"iqr"`, `"mad"` and `"q<value>"`, with the rule of section 3.
      They are stored per channel as `f"{stat}_{channel}"`: `median_CD3`, `q0.1_CD3`. Validate
      `obs_stats` before any computation, with an error that lists every accepted name. Today an
      unknown name fails inside `MomentAggregator`, whose message lists only the moment statistics.
- [ ] A keyword-only parameter `nan_policy="propagate"`, after `overwrite`, as the other parameters
      can be given by position; passed to both aggregators.
- [ ] Order in `.obs`: the moment statistics as today, with max and min last, then the distribution
      statistics in the order requested. The statistic given as `mode` is not added to `.obs`, as
      today.
- [ ] With `mode="median"`, `.X` comes from `DistributionAggregator`. `"count"` comes from the
      `MomentAggregator` pass if it runs for other statistics, and otherwise from
      `DistributionAggregator.instance_table`. `MomentAggregator` thus runs only for `mode="sum"` or
      `"mean"`, for moment statistics in `obs_stats`, or for the center of mass.
- [ ] Join `.X`, the `.obs` statistics and the center of mass on `instance_key`, not by row position.
      Today the center of mass is
      [aligned by position](https://github.com/saeyslab/harpy/blob/5759046d8edecf1813c06a9512380940ca1f8e02/src/harpy/table/_allocation_intensity.py#L341)
      with `.X`, which only holds because both come from one `MomentAggregator` call.
- [ ] Docstring: `mode`, `obs_stats`, `nan_policy`, the **Writes** block, and the notes of section 3.
      The introduction says today that every statistic comes from one pass with `MomentAggregator`;
      describe the two aggregators. `nan_policy` is not recorded, so `append=True` can join rows
      computed under different policies.
- [ ] The pixel-clustering caller (`mode="sum"`) keeps the default `"propagate"`. Its NaN pixels are
      background (see [Background](#where-nan-pixels-come-from)), so neither its results nor its log
      change.

Tests, in [`test_allocation_intensity.py`](../../src/harpy/_tests/test_table/test_allocation_intensity.py):

- [ ] `mode="median"`, 2D and 3D, with the center of mass and moment statistics in `obs_stats`:
      `.X`, `.obs` and the center of mass equal the output of the aggregators, per instance.
      [Tests against scipy](#tests-against-scipy) checks the values.
- [ ] Distribution statistics in `obs_stats`: names and order, and values equal to the output of
      `DistributionAggregator`.
- [ ] `mode="median"` with `obs_stats="count"` only: `count` equals that of `MomentAggregator`, and no
      `MomentAggregator` pass runs.
- [ ] An image with NaN pixels, also in the background, under each policy: `.X` and `.obs` equal the
      output of both aggregators under that policy.
- [ ] `append=True` with distribution statistics.
- [ ] Write and read back a Zarr-backed table with a `q0.1_<channel>` column, whose name holds a dot.
- [ ] Error messages for an invalid `mode`, invalid `obs_stats` and an invalid `nan_policy`.

## Implementation order

In this order, running the focused tests of each step:

1. [x] Section 1: the move.
2. [x] Section 2: `nan_policy` in both aggregators, with the timings, and the float16 check of
       [Open](#open).
3. [x] [Tests against scipy](#tests-against-scipy), before section 3, whose tests rely on it.
4. [x] [Move the aggregators to `harpy.aggregation`](#move-the-aggregators-to-harpyaggregation),
       before section 3, which imports them.
5. [x] [Docs page: how `DistributionAggregator` works](#docs-page-how-distributionaggregator-works).
6. [ ] [Histograms instead of tiles](#histograms-instead-of-tiles-for-images-of-32-bits-or-less),
       before section 3, so that the notes of sections 3 and 4 describe both paths once, and their
       tests, which compare with `DistributionAggregator`, run on both.
7. [ ] Section 3: `add_feature_matrix`.
8. [ ] Section 4: `aggregate_image`.
9. [ ] A broader run of `src/harpy/_tests/test_table/`, `src/harpy/_tests/test_utils/` and
       `src/harpy/_tests/test_aggregation/` at the end, as section 2 changes results of every caller
       of `MomentAggregator`; ask before running it.

## Limitations

- Distribution statistics read the image a second time, and the labels twice more: quantiles
  cannot be merged from per-chunk partial results.
- `DistributionAggregator` has no per-task byte budget, unlike `max_task_bytes` of
  `MomentAggregator`. A task holds its tile for every channel of one image chunk, so the
  channel chunking of the image sets its memory.
- A task receives every chunk its tile overlaps, whole, and cuts its pieces out of them inside the
  task, so its peak memory is those chunks, not the tile alone: up to 3 chunks per axis (9 in 2D,
  27 in 3D) when the instances are smaller than the chunks, more when they are larger. The class
  docstring counts them since 2026-12-23; before, it gave the tile alone.
- With `depth` not exposed, an instance with a large bounding box is read whole by one task. For
  labels whose instances are scattered over the image, such as pixel-cluster labels, that is the
  whole image. This applies only when distribution statistics are requested; pixel clustering uses
  `mode="sum"`.
- `nan_policy="raise"` raises only after the pass over the image. `aggregate_stats_lazy` raises from
  a task, naming the instances of one tile only, and logs nothing.
- An `hp.tb` call that runs both aggregators on an image with NaN pixels logs one message per
  aggregator.
- `hp.tb.aggregate_image` records no `nan_policy`, so `append=True` can join rows computed under
  different policies in one table.
- Feature matrices written before this change must be computed again before a regional update or
  `hp.tb.concat` with a matrix written after it.

## Out of scope

- Exposing `depth` in the `hp.tb` functions.
- Restricting the computation to the instances of an existing table when updating it, with
  `index`. Today every instance of the labels is computed and those without a row are dropped.
- A per-task byte budget for `DistributionAggregator`.
- Pointing the deprecation of `RasterAggregator.aggregate_quantiles` to `DistributionAggregator`, and
  the overlap with `Featurizer.quantiles`.
- The number of valid pixels as a statistic of its own (`valid_count`), and a policy with a threshold
  on the fraction of valid pixels. Both can be added later on the valid counts that section 2 adds.
- Moving `get_instance_size` and `RasterAggregator` out of `utils/_aggregate.py`.
- `MomentAggregator` on the docs page `docs/development/aggregation.md`: its per-chunk partial
  results and their
  merge in a tree.
- Other ways to bound the memory of a task, suggested by an independent review on 2026-12-23, to
  benchmark against the tiles first:
  - Splitting the instances of a chunk over several tiles when the box around their bounding boxes
    is much larger than the boxes themselves, as spatial indexes split their buckets. It cannot
    shrink the box of a single instance, which is what grows for a long diagonal instance or a
    scattered pixel cluster. For instances smaller than the chunks, a tile spans at most 3 chunks
    per axis, so the gain is at most 9 times in 2D.
  - Passing each task its pieces instead of whole chunks: small tasks that cut each piece out of
    its block, as `map_overlap` does, and copy it, as a view keeps the whole block in memory.
    Neighbours would send border strips. The gain depends on the scheduler: the threaded
    scheduler shares the blocks between tasks without copying them.
  - Computing the instances that lie inside one chunk in that chunk, and gathering only the pixel
    values of the instances that cross a border, instead of a box around them. Exact; the memory
    is bounded by pixels instead of box areas, which helps the long instance, at the cost of
    gathering from many chunks into one task. A scattered instance still needs all its pixels in
    one task.

  The fourth suggestion, histograms per instance for images of 16 bits or less, which merge
  exactly by adding counts, is not out of scope: see
  [Histograms instead of tiles](#histograms-instead-of-tiles-for-images-of-32-bits-or-less), which
  extends it to images of 32 bits.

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
- 2026-12-20: independent review of the spec against the code. Fixed: label 0 is background under
  the policy; partials without valid values divide by nothing and weigh nothing; a NaN-count slot in
  `DistributionAggregator`'s tasks; quantile names as shortest plain decimals, also in
  `DistributionAggregator`; metadata without `nan_policy` rejected by updates and `hp.tb.concat`
  alike; existing tests that change listed; `valid` int64 and `None` without NaN pixels, with timing
  and memory criteria. Also: area and count from `instance_table`, the policy checked before
  computing, the order of `_replace_nan` and the policy, infinite values, and smaller fixes in
  sections 3 and 4. float16 images left open.
- 2026-12-20: sections 1 and 2 implemented, uncommitted for review. `test_utils/test_moments.py`
  (69), `test_utils/test_distribution.py` (24), and `test_add_feature_matrix.py`,
  `test_allocation_intensity.py` and `test_cluster_intensity.py` (36) pass. Timings in section 2:
  within the criteria except about 9 MiB more peak RSS for the numpy engine on `float32` without NaN
  pixels, under 1% and near the noise. float16 checked: the numba engine fails before and after;
  decision open.
- 2026-12-21: the extra 9 MiB peak RSS of the numpy engine on `float32` accepted. float16 decided:
  the numba engine converts float16 blocks to float32 (see [Open](#open)); float16 added to
  `test_matches_numpy`, `test_min_max_center_of_mass_match_numpy` and
  `test_nan_policy_matches_numpy`. No open items left.
- 2026-12-21: test plan added in [Tests against scipy](#tests-against-scipy): the values of both
  aggregators against scipy in one module, with engines and eager and lazy in its grid; other tests
  compare an aggregator with itself. The tests of sections 3 and 4 compare with the aggregators.
  Open 2 added: quantiles at or next to an infinite value, where Harpy gives NumPy's NaN.
- 2026-12-21: Open 2 decided: NumPy's values kept, and documented. Tests against scipy implemented,
  uncommitted for review: `test_reference.py` (96), `test_moments.py` (39) and
  `test_distribution.py` (17) pass. No open items left.
- 2026-12-21: the `RuntimeWarning`s of NumPy for `inf - inf` and `inf * 0` silenced with
  `np.errstate(invalid="ignore")` in the numpy engine of `MomentAggregator` (per chunk and merge)
  and in `_lerp`; the NaN values they come with are intended. `test_nan_report` and
  `test_quantiles_of_infinite_values_follow_numpy` turn them into errors.
- 2026-12-22: `conftest.py` sets the numba cache directory of each pytest-xdist worker before it
  imports Harpy. numba fixes where a function caches when it is decorated, so Harpy's kernels had
  cached in the shared `__pycache__`, where parallel workers corrupted an entry (a `TypeError` from
  numba for float64 images). `pytest_configure` now checks the kernels' cache directory.
- 2026-12-22: step added before section 3: both aggregators move from `harpy.utils` to a new public
  subpackage `harpy.aggregation`, with `moments/` and `distribution/`, and their tests to
  `test_aggregation/`. `hp.utils.MomentAggregator` is removed without an alias. Open 3 added:
  splitting the module of `MomentAggregator` after the move.
- 2026-12-22: the move to `harpy.aggregation` implemented, uncommitted for review; git records every
  moved file as a rename. `test_reference.py` (96), `test_moments.py` (39) and
  `test_distribution.py` (17) pass, alone and with `-n auto`, with `RuntimeWarning` as an error;
  `import harpy` and the six calling modules import. The tests of the callers are not yet run.
- 2026-12-22: docstrings of `DistributionAggregator`: the read region defined, the MAD's second sort,
  and peak memory per task measured with `tracemalloc` (40 to 45 bytes per owned pixel, up to 70 with
  `"mad"`; the grouping task 35 bytes per pixel of the read region), replacing an unmeasured 24.
  Step added: a docs page with a figure and a mermaid flowchart, drafted and reviewed; the figure is
  committed without its script.
- 2026-12-22: the tests of the callers of the move pass (99, one skipped without squidpy); the move
  is done. Docs page implemented, uncommitted for review: `docs/aggregation.md`, the SVG figure, the
  toctree entry and the link from the Notes of `DistributionAggregator`. Its flowchart renders with
  `mmdc`; the docs are not yet built.
- 2026-12-22: docs built (40 warnings, none from the page or `harpy.aggregation`; most from stale
  files in the git-ignored `docs/generated`). On the page the figure showed at 61 % of its size,
  its text at 5 to 7 px, and the flowchart at 27 %, its labels at 4 px, as `sphinxcontrib-mermaid`
  fixes diagrams at 500 px high. The figure is redrawn at the page width as two figures, and
  `mermaid_height = "auto"`. Rebuilt: both figures show at their own size, their text at 12 px or
  more, and the flowchart's labels at 10.7 px. The subgraph title is shortened to one line; the docs
  page step is done.
- 2026-12-22: the docs page and the canonical-center page moved to `docs/development/`, listed under
  Development rather than in the top-level menu; their links follow.
- 2026-12-22: the module docstring of `_order_statistics.py` is the map of one task: the steps in
  order (spec, sort, statistics), which function does what and does not, and the layout of the
  sorted values (`offsets`, `counts`, `n_valid`) with an example. The docstrings of its functions
  and of `_tile_statistics` refer to it; the docs page names the three modules.
- 2026-12-22: "segment" renamed to "instance" in both aggregators: it clashed with segmentation, and
  named both the per-pixel index and the runs after the sort. `sort_within_segments`,
  `segment_quantiles`, `segment_mad` and `compute_segment_stats` are now `sort_by_instance`,
  `instance_quantiles`, `instance_mad` and `compute_instance_stats`; the per-pixel `segments` of
  both aggregators is `instance_index`. The module docstring of `_order_statistics.py` defines the
  instance id (the label in the mask) and the instance index (its position among the instances of
  the tile or block).
- 2026-12-22: in `_group_tile`, `pixels`, `position` and `candidates` renamed to `pixel_positions`,
  `candidate_index` and `candidate_positions`. Its docstring shows where the mask enters the
  statistics, with an example; comments in `_build_graph` and `_tile_statistics` say why the flat
  positions also index the image. `test_group_tile_finds_the_owned_pixels` added.
- 2026-12-23: grouping by instance simplified (see the decision under Code layout). `_group_tile`
  always uses `np.searchsorted`; its lookup-table branch, at 0.8 to 1.6 times the speed of the
  search on regions of 1024 × 1024 pixels with 50 to 20,000 owned ids, is removed. `_group_labels`
  falls back to `pd.factorize` instead of `np.unique`, which also handles uint64 ids of 2**63 and
  more; `_use_lookup_table` decides, at 32 bytes per pixel or 8 MiB (formerly 2 entries per pixel or
  2**16 entries, 1 MiB). Both are explained in comments and docstrings with a worked example. Tests
  added: `test_group_labels_without_lookup_table_matches_unique`, `test_use_lookup_table_limits`,
  `test_use_lookup_table_never_for_uint64`; `test_group_tile_finds_the_owned_pixels` covers uint64
  ids above 2**63. `test_moments.py`, `test_distribution.py` and `test_reference.py` (161) pass.
- 2026-12-23: the docs page ends with a walkthrough of one small mask through every step.
- 2026-12-23: terms of `DistributionAggregator` renamed (see the decision under Code layout): "owner
  tile" is now "owner chunk", and "read region" is now "tile". `assign_owner_tiles` is now
  `assign_owner_chunks`, `TilePlan.tile` is `TilePlan.chunk`, and the `instance_table` columns
  `tile_y` and `tile_x` are `chunk_y` and `chunk_x`; docstrings, comments, the log message, the docs
  page, with a list of the three terms, and the first figure follow. `test_distribution.py` and
  `test_reference.py` (116) pass; the docs build with the same 39 warnings, none from the page.
- 2026-12-23: the limit of the lookup table in `_group_labels` checked against the memory of
  `pd.factorize` and kept at 32 bytes per pixel (see the decision under Code layout). The
  `_use_lookup_table` docstring says what the limit costs next to `pd.factorize`.
- 2026-12-23: docs page `docs/development/moments.md`, how `MomentAggregator` works, linked from
  the Aggregation section of `docs/contributing.md`. It defines chunk, label, batch and partial
  result; shows the Dask graph and the whole path in two mermaid diagrams; and follows the mask and
  image of the `DistributionAggregator` walkthrough through `_group_labels` (the lookup table and
  its loops), `_chunk_image_stats`, the merge of instance 7 over its two chunks, and the lookup of
  `index`, with numbers the functions returned. A table compares `_group_labels` with
  `_group_tile`; a folded note explains the fallback to `pd.factorize`. The note uses GitHub's
  `> [!NOTE]` with `<details>`, so it folds on GitHub, in the editor and in Sphinx; the MyST
  extension `alert` is enabled in `docs/conf.py` for it. In `_lookup_group_kernel`, `present` is
  renamed to `label_counts`. `test_moments.py` (45) passes; the docs build with the same 39
  warnings, none from the page (40 on a full rebuild, the extra one from the tutorials).
- 2026-12-23: the main mermaid diagrams of `aggregation.md` and `moments.md` rewritten so that
  every step is an action that starts with a verb ("Find the bounding box of every instance", "Give
  every instance to its owner chunk"); the call and its outputs stay rounded, and `nan_policy` stays
  a diamond. In `aggregation.md`, the diagram now says what a tile is ("find its tile (the box
  around their bounding boxes)"), and the diagram and row 3 of the step table say "per chunk that
  owns instances" instead of "per owner chunk", as the page defines an owner chunk only for an
  instance. The `TilePlan` docstring no longer calls the plan itself the tile. Label lines are at
  most about 22 characters: Mermaid wraps wider lines and leaves single words on a line of their
  own. The docs build with the same 39 warnings.
- 2026-12-23: the code of `DistributionAggregator` uses the page's terms. The last uses of "region",
  from the old "read region", are renamed: `TilePlan.region` is `TilePlan.tile`, `region_pieces`
  is `tile_pieces`, `assemble_region` is `assemble_tile`, and the `instance_table` docstring and
  the truncation warning say "inside their tile". Block (the NumPy array of one chunk, Dask's word)
  and piece (the part of one chunk inside a tile) are defined in the module docstring of
  `_layout.py`, with a `Piece` type. The tasks receive the pieces as they are, instead of the
  `placements` rebuilt from them; `*mask_blocks` of `_group_tile` and `*image_blocks` of
  `_tile_statistics` are `*blocks`, described in their docstrings, so `mask_blocks` and
  `image_blocks` now only name all the blocks in `_build_graph`. `test_distribution.py` and
  `test_reference.py` (116) pass; the docs build with the same 39 warnings.
- 2026-12-23: the module docstring of `_layout.py` draws how a tile is stitched from its pieces: the
  tile of chunk (0, 0) in a mask of 8 × 8 pixels in chunks of 4 × 4, stretched by its one instance
  into the three other chunks, with its four pieces, a table of their slices within the chunk and
  within the tile, and the stitched tile. The slices are those `tile_pieces` returns, and the owner
  chunk and the tile those of `assign_owner_chunks` and `plan_tiles`. The docstrings of
  `tile_pieces` and `assemble_tile` point to the drawing. The module docstring also states the two
  relations between tiles and chunks: ownership is one to one (every chunk that owns instances has
  exactly one tile, which its index names; a chunk that owns none has none), and a tile overlaps
  its own chunk and possibly others, the chunks of its pieces. On the docs page, the Tile term
  says the same of ownership, and step 4 of the walkthrough names the two pieces of tile (0, 0).
  Docstrings and text only; the docs build with the same 39 warnings.
- 2026-12-23: the MAD needs no second sort. In the sorted values of an instance, the deviations
  from the median ascend from the median outwards, to the left and to the right; a numba kernel,
  `_middle_deviations` in `_order_statistics.py`, walks both sides from the median to the two
  middle ranks, and `instance_mad` interpolates between them with `_lerp`, as
  `instance_quantiles` would. The `counts` argument of `instance_mad` is gone. Profiled first on a
  tile of 2048 × 2048 pixels with 10,404 instances (3.37 million owned pixels), one channel:
  the sort per instance takes nearly all the time (about 100 ms; gathering 2 ms, reading the
  quantiles under 1 ms), and the MAD's second sort as much again. One sort over 8 channels at
  once (897 ms against 823 per channel), or a numba sort per instance (86 to 110 ms), is no faster,
  so the per-channel loop and the packed sort stay. A partial sort per instance gives the median
  alone in 37 to 46 ms, but each further quantile and the MAD would need a selection of their own;
  not done. After the change, median, IQR and MAD take 117 ms instead of 209 (uint16) and 123
  instead of 219 (float32); the MAD itself 12 ms instead of 108. Results against HEAD, 3,000
  instances per dtype, with and without NaN and infinite values: identical for integers, bool and
  float16, NaN in the same places for every dtype, and float32 and float64 within 6e-8 relative,
  as the deviations are no longer rounded to float32. Peak memory per task, measured with
  `tracemalloc`: 21 to 30 bytes per owned pixel for every request, against 34 to 54 with `"mad"`
  at HEAD; the class docstring, still at the 40 to 45 (70 with `"mad"`) and 35 bytes of
  2026-12-22, now gives these and the 21 bytes per tile pixel of the grouping task. Docstrings,
  the page paragraph and step 5 of its diagram no longer mention a second sort. New test
  `test_mad_of_infinite_values_follows_numpy`, as `test_reference.py` leaves out the instance with
  an infinite value. `test_distribution.py` and `test_reference.py` (117) pass; the docs build
  with the same 39 warnings.
- 2026-12-23: `sort_by_instance` sorts its packed keys with a radix sort in numba instead of
  `keys.sort()`. On arm64, `numpy.sort` of 3.37 million `uint64` keys takes about 95 ms whether or
  not they are already sorted, and was nearly all of the sort per instance. `_radix_sort` in
  `_order_statistics.py` runs one stable counting pass (`_counting_pass`) per 16 bits of the value,
  lowest first, then one by instance index, with a bucket per instance; a pass whose digit is the
  same for every key is skipped. Unsigned values and bool of up to 16 bits take one pass by value,
  others two. The keys and one buffer of the same size alternate as source and target. Wider dtypes
  still use `numpy.lexsort`. Prototyped first on the tile of the previous entry, against the packed
  sort: uint8 17 ms instead of 102, uint16 18 (20 over its full range) instead of 101, float32 31
  instead of 107, 500,000 instances 25 instead of 98, 4 instances of 840,000 pixels each 21 instead
  of 90; tiles of 50,000 pixels 0.28 ms instead of 1.1, of 2,000 pixels 0.06 instead of 0.04.
  Packing into `uint32` keys instead takes about 47 ms, and fits neither float32 nor 65,536 or more
  instances. In the code, per channel: the sort 17.3 ms instead of 101 (uint16) and 31.0 instead of
  107 (float32); median, IQR and MAD 30.7 ms instead of 117 and 45.2 instead of 123; the median of
  8 uint16 channels 155 ms instead of 823. Peak memory per task stays at 21 to 30 bytes per owned
  pixel: building the keys holds more at once than the sort's second buffer. `tracemalloc` does not
  see what numba allocates, so this was measured with a Python copy of `_radix_sort` that allocates
  its buffer with NumPy. The class docstring and paragraph (d) of the page name the radix sort.
  `_sort_labels_with_positions` in `_layout.py` keeps its `keys.sort()`: it runs once per mask
  chunk, in step 1, not once per channel. `test_distribution.py` and `test_reference.py` (117)
  pass. The docs build with 40 warnings, none from the page or the aggregator: all of them came up
  in earlier builds too (stale pages in `docs/generated`, imports of optional dependencies,
  `references.md` and the tutorials), and some of them come and go between builds.
- 2026-12-23: the docstring of `sort_by_instance` says what the sort is for and how it works,
  in numpydoc sections, the first in `harpy.aggregation` outside the public classes. The summary
  and the opening paragraph give the purpose: every statistic is read at positions in the sorted
  values of an instance, and one sort orders every instance at once, without a Python loop. A
  drawing takes ten values of three instances, in pixel order, to the returned order, with the
  instance and the offsets under it; it is the example of the module docstring, and the code
  returns it. Parameters and Returns give the contract; Notes draw the `uint64` key (instance index
  in bits 63..32, the encoded value in bits 31..0, with one key written out) and list the four
  steps: encode with `_to_sortable_uint32`, pack, sort with `_radix_sort`, unpack with
  `_from_sortable_uint32`. They also say why the result is exact and that 64-bit dtypes fall back
  to `numpy.lexsort`. The last paragraph of the module docstring, which described the key, now
  points to these Notes. Docstrings only; pre-commit and the sort tests pass.
- 2026-12-23: an independent review of `DistributionAggregator` made four points. Tiles can grow
  far larger than the pixels they hold; it suggested splitting the instances of a chunk over several
  tiles. A task receives every chunk its tile overlaps, whole. And two exact alternatives to
  benchmark: computing the instances inside one chunk locally and gathering only those that cross a
  border, and histograms per instance for images of 16 bits or less. The second point showed that
  the peak memory in the class Notes counted the tile alone: it now counts the blocks a task
  receives, and the stitched copy when the tile crosses a chunk border, up to 3 chunks per axis for
  instances smaller than the chunks; [Limitations](#limitations) has a bullet for it. The splitting
  of tiles, passing pieces instead of whole chunks, and the local computation with a gather are
  listed under [Out of scope](#out-of-scope), with why: splitting cannot shrink the box of a single
  instance, which is what grows for a long instance or a pixel cluster, and gains at most 9 times
  in 2D for instances smaller than the chunks; the gain of passing pieces depends on the scheduler.
  The histograms became the spec section Histograms for images of 16 bits or less, now
  [Histograms instead of tiles](#histograms-instead-of-tiles-for-images-of-32-bits-or-less), step 6
  of the [Implementation order](#implementation-order), before section 3. Its decisions: the path is
  chosen automatically, with `method` on `DistributionAggregator` only; a fixed budget of 256 MiB
  per task; bool, 8- and 16-bit integers and float16; tiles whenever `depth` is set; and
  `_group_labels` and `_tree_reduce` shared by both aggregators in `harpy/aggregation/_partials.py`.
  A merge task holds two partial results and their sum, so the tree merges two at a time and a
  batch of channels fits three times in the budget: one channel fits for up to 341 instances in
  16-bit images and 87,381 in 8-bit images, with 4-byte counts. Pixel clusters, usually tens to
  about a hundred labels, fit. Spec and docstrings only.

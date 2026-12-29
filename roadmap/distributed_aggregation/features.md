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
      (`_group_labels`) keeps its lookup table, 2.3 times as fast as a hash table with the numba
      engine on chunks of 1024² to 4096² pixels for a small label range; both count in four copies
      (log, 2026-12-24). It uses the table unless the mask is uint64, the block has `2**31` pixels
      or more, or the table would take more than 8 bytes per pixel of the block and more than 8 MiB;
      then it uses `pd.factorize`, about 11 times as fast as the `np.unique` it replaces. The limit
      was 32 bytes per pixel until the `pd.factorize` path counted in four copies too: at that limit
      the table was then as fast on one thread, 1.5 times slower on 8 threads, and needed 40 bytes
      per pixel with `instance_index` (8 bytes per pixel), about twice the 16 to 20 bytes per pixel
      that `pd.factorize` needs (measured with the numba engine on chunks of 1024² and 4096²
      pixels). At 8 bytes per pixel, the grouping never needs more memory than with `pd.factorize`,
      and the table is still 1.8 times as fast on one thread and 1.2 to 1.5 times on 8. In practice
      the table holds at most 16 bytes times the largest label in the mask, 76 MiB for 5 million
      cells; only large chunks with large ids come near the limit, up to 128 MiB for a chunk of
      4096² pixels.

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
`docs/_static/img/distribution_aggregator_tiles.svg`,
`docs/_static/img/distribution_aggregator_pieces.svg` and
`docs/_static/img/distribution_aggregator_task.svg` (new),
[`docs/development/aggregation_figures.py`](../../docs/development/aggregation_figures.py) (new),
[`docs/contributing.md`](../../docs/contributing.md), [`docs/index.md`](../../docs/index.md),
[`docs/conf.py`](../../docs/conf.py), and for the canonical-center page
[`docs/development/canonical_centers.md`](../../docs/development/canonical_centers.md) (moved),
[`docs/api.md`](../../docs/api.md) and
[`docs/development/metadata.md`](../../docs/development/metadata.md),
[`harpy/aggregation/distribution/_aggregator.py`](../../src/harpy/aggregation/distribution/_aggregator.py).

The figure and the flowchart were drafted and reviewed on 2026-12-22, and the figure was redrawn the
same day at the width of the page as two figures. The first was redrawn on 2026-12-23 with the
terms owner chunk and tile, and on 2026-12-29 by `docs/development/aggregation_figures.py`, on the
same mask, together with a new figure for pieces and cuts:

- The figures: a synthetic mask of 96 × 144 pixels in chunks of 48 × 48, with synthetic pixel
  values; the owner chunks, tiles, pieces, cuts, grouping, sorts and quantiles come from
  `compute_instance_boxes`, `assign_owner_chunks`, `plan_tiles`, `tile_pieces`, `plan_cuts`,
  `_group_tile`, `sort_by_instance` and `instance_quantiles`. The first figure, under "From chunks
  to tasks", has three panels in a row: (a) chunks and instances, those that cross a chunk border
  in dark gray; (b) owner chunks, with the midpoint of each bounding box, colored for chunks (0, 1)
  and (1, 1); (c) the tiles of those two chunks, with the bounding boxes of their instances and a
  long instance that stretches one tile into both neighbouring chunks. The second, before the
  paragraph on pieces and cuts, has two: (d) the pieces of those two tiles, on the mask with a gap
  at every chunk border; (e) the cuts, a graph from the six chunks, through their cuts, drawn as
  diamonds, to the six tiles, with a key that also says what "no cut" means: no other tile needs a
  piece of the chunk. The third, before the paragraph on one task, is (f): one task of tile (0, 1),
  with the sorted values per instance with q0.25, median and q0.75, and the second sort of the
  MAD. Each panel has a title and a short key of its marks; the page text explains them.
- The flowchart: the eager steps (quantiles to read, bounding boxes, owner chunks, tiles),
  the Dask graph (grouping per tile, statistics per tile and channel chunk, blocks stacked along
  the instances, channel chunks joined), then `aggregate_stats` (compute, sort by instance id,
  `nan_policy`, one DataFrame per statistic) and `aggregate_stats_lazy` (ids in tile order, the lazy
  array, the policy applied per task).

Tasks:

- [x] `docs/development/aggregation.md`: a title and a short text per step, the figures, and the
      flowchart in a ` ```mermaid ` block, as in `docs/development/storage.md`. The text also says
      what `index` and `depth` change, which the flowchart leaves out, and links to the API entries
      of both aggregators. An HTML comment in the page source (`<!-- … -->`, hidden in Sphinx,
      VS Code's preview and on GitHub, unlike a MyST `%` comment) names the script that draws (a)
      to (e) on the synthetic mask with Harpy's layout functions, and says that no script for (f) is
      in the repository.
- [x] `docs/_static/img/distribution_aggregator_tiles.svg` (a to c, 33 KB),
      `docs/_static/img/distribution_aggregator_pieces.svg` (d and e, 35 KB) and
      `docs/_static/img/distribution_aggregator_task.svg` (f, 45 KB), which replace the first draft,
      `distribution_aggregator.svg`. Text is kept as text (`svg.fonttype = "none"`), which makes the
      files smaller than text drawn as paths. Each has a line saying that the mask or the values
      are synthetic. The `trailing-whitespace` hook strips spaces at line ends inside their path
      data, which leaves the paths as they are.
- [x] `docs/development/aggregation_figures.py` draws the first two from the mask, recovered pixel for
      pixel from the first drawing of (a), whose script was lost: discs and one bar, with the ids of
      tile (0, 1) 4 to 8, as in (f). It also draws `docs/_static/img/moment_aggregator_chunks.svg`,
      the figure of `docs/development/moments.md` on the same mask, whose script and pixel values
      were lost too: the parts of the long instance get synthetic values around the means of the
      first drawing (24.8, 37.0 and 50.9), and `_chunk_partial` and `_merge` compute the parts and
      their merge (38.2). An HTML comment above each page's first figure names the script. Its output
      is the same on every run (no date, fixed SVG ids), and it strips trailing spaces itself, so the
      hook leaves its files as they are. The script of the task figure was lost too, so its title was
      changed from (d) to (f) by hand.
- [x] `docs/conf.py`: `mermaid_height = "auto"`.
- [x] `docs/contributing.md`: the page in the Development toctree, after `development/deprecations`
      and before `development/canonical_centers`, each with a "See …" section; both pages out of the
      top-level toctree of `docs/index.md`. The figures are Markdown images with paths relative to
      the page (`../_static/img/…`), not `{figure}` directives with absolute paths, so that VS
      Code's preview and GitHub show them too; and the links of and to the canonical-center page
      follow its move: `docs/api.md`, `docs/development/metadata.md` (twice) and its own two links
      to `api.md`.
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

## Tiles as one graph layer, with pieces

Added 2026-12-24 as "Tiles in bands of chunk rows"; rewritten 2026-12-26 after measuring on a
cluster of worker processes and an independent review against Dask's best practices (see the
[Log](#log)). Measured on a Xenium region of 37,631 × 54,089 pixels with 407,124 cells, 4 uint16
channels and chunks of 1024²: 22.7 GiB of mask and image, 1,677 tiles, the median of the 4
channels.

Four changes, all prototyped on the dataset, with medians equal to those of today. For each: what
the code does today, what changes, and what that fixes.
The tasks `_group_tile` and `_tile_statistics` keep their work; change 4 only changes the dtype of
what `_group_tile` returns.

**Change 1: one graph layer.**

- Today: `_build_graph` calls `dask.delayed` once per task, a `_group_tile` per tile and a
  `_tile_statistics` per tile and channel chunk, wraps each statistics task in `da.from_delayed`,
  and joins them with `da.concatenate`. Each call adds a layer to the graph: thousands of layers.
  Building the graph takes 3.5 s, and Dask's optimization of it in `compute` about 9.5 s, of a run
  of 29 to 30 s with 12 threads.
- Proposed: the same tasks, written straight into one layer of a `HighLevelGraph`, whose tasks
  refer to the keys of the mask and image chunks, and wrapped in one dask array with one chunk per
  tile and channel chunk, as today.
- Fixes: the graph is built in 0.1 to 0.3 s, and its optimization takes no measurable time. A run
  takes 15 to 17 s instead of 26 to 30 s with threads, and 24 to 27 s instead of 38 to 46 s on the
  cluster. No task does other work, so the results do not change.

```text
today: a graph layer per call                       proposed: one layer for all the tasks

  dask.delayed(_group_tile)(...)       1,677 calls    one layer:
  dask.delayed(_tile_statistics)(...)  6,708 calls      (group, t)        _group_tile of tile t
  da.from_delayed(...)                 6,708 calls      (stats, t, c, 0)  _tile_statistics of
  da.concatenate(...)                                                     tile t, channel chunk c
  -> thousands of layers, optimized in compute        -> one dask array, a chunk per (stats, ...)
```

**Change 2: cut tasks, so that a tile receives pieces instead of whole chunks.**

A cut task is a new, small task per chunk: it runs after the chunk is read, and copies out the
pieces of the chunk that the tiles of other chunks need, returned keyed by tile. The cutting
itself is not new: today each tile's task cuts its pieces out of whole chunks, in `assemble_tile`.
With cut tasks it happens before the pieces are handed to the tiles.

- Today: a task receives every chunk its tile overlaps, whole: up to 9 in 2D, and 65% of the tiles
  of the dataset overlap 9. A chunk stays in memory until the last tile that needs it has run, and
  Dask's order runs neighbouring tiles far apart, so at the peak 28% of the chunks are held: 6.3 to
  7.2 GiB with threads. Threads share the chunks; on a cluster, each task on another worker
  receives a copy of every whole chunk it needs: 46 GiB sent between 4 workers, twice the dataset.
- Proposed: the tile with the largest piece of a chunk receives the chunk whole; every other tile
  that reaches into the chunk receives a copy of its piece, from the chunk's cut task. Copies, as a
  NumPy view keeps the whole chunk in memory. When the pieces of the other tiles together hold
  as many pixels as the chunk or more, every tile receives the chunk whole, as today (the guard).
- Fixes: a chunk is held until its cut task and one tile have run, not until every tile that needs
  it has; the copies, 9% of a chunk in the median and 19% at most, until their tiles have run. For
  the mask and per channel, the tasks receive 2.9 G pixels in all instead of 13.0 G, counting the
  whole cut for every tile that uses it. Measured, with one graph layer: 3.5 GiB instead of 6.2 to
  6.7 GiB with threads, and 17.5 GiB sent between the workers of the cluster instead of 45 GiB. The
  guard never applies on the dataset; on chunks small for their cells, it keeps every chunk from
  sending more as a cut than whole (see its decision).

For example, in a row of three chunks, tile 1 holds the instances that chunk 1 owns; some cross
the borders, so the tile reaches into chunks 0 and 2:

```text
     chunk 0          chunk 1          chunk 2
  +-----------+    +-----------+    +-----------+
  |        |A |    |     B     |    | C|        |
  +-----------+    +-----------+    +-----------+

tile 1 = A + B + C: A is a strip of chunk 0, B most of chunk 1, C a strip of chunk 2
tile 0 holds the instances that chunk 0 owns, and tile 2 those of chunk 2 (not drawn)
```

What the tasks of tile 1 receive:

| Task                                                  | Today, it receives                                                                           | With the cuts, it receives                                                                                                                                                                       |
| ----------------------------------------------------- | -------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `_group_tile` of tile 1, once for all channel chunks  | mask chunks 0, 1 and 2, whole                                                                | the cut of mask chunk 0, and takes strip A from it; mask chunk 1 whole; and the cut of mask chunk 2, and takes strip C from it                                                                   |
| `_tile_statistics` of tile 1, one per channel chunk c | the result of `_group_tile` of tile 1, and image chunks 0, 1 and 2 of channel chunk c, whole | the result of `_group_tile` of tile 1, and of channel chunk c: the cut of image chunk 0, and takes strip A from it; image chunk 1 whole; and the cut of image chunk 2, and takes strip C from it |

Who receives mask chunk 0:

| Task                                                        | Today, it receives | With the cuts, it receives                                                                                         |
| ----------------------------------------------------------- | ------------------ | ------------------------------------------------------------------------------------------------------------------ |
| `_cut` of mask chunk 0 (new)                                |                    | the chunk whole; it returns copies of the strips that the other tiles need, keyed by tile, here strip A for tile 1 |
| `_group_tile` of tile 0                                     | the chunk whole    | the chunk whole: tile 0 has the largest piece of it                                                                |
| `_group_tile` of tile 1                                     | the chunk whole    | the cut, and takes strip A from it                                                                                 |
| `_group_tile` of every other tile that reaches into chunk 0 | the chunk whole    | the cut, and takes its own strip from it                                                                           |

Image chunk 0 goes the same way, once per channel chunk: to its own cut task, whole to
`_tile_statistics` of tile 0, and as the cut to `_tile_statistics` of tile 1 and of the other tiles
that reach into chunk 0.

Likewise, tile 1 has the largest piece of chunk 1 and receives it whole, and tile 2 that of
chunk 2.

**Change 3: `aggregate_stats` computes the chunks of the array, not the array.**

- Today: `aggregate_stats` calls `stats.compute()`. Dask then adds one final task that gathers
  every chunk into one NumPy array. That task depends on every other task, and with it more memory
  is held, with threads and on a cluster; the independent review traced this to the order in which
  the tasks run.
- Proposed: `stats.persist().compute()`. `persist` computes the chunks, without the final task,
  and keeps them; `compute` then joins the computed chunks in one NumPy array.
- Fixes: with the cuts, 2.2 GiB instead of 3.5 GiB with threads, and 4.5 GiB instead of 6.2 GiB on
  the cluster. `aggregate_stats_lazy` returns the array, so how it is computed stays the caller's
  (see Open). Measured first with `dask.compute(*stats.to_delayed().ravel())`, which also leaves
  out the final task, but whose time grows with the square of the number of chunks: `dask.compute`
  repacks its many results with a check per result over all of them. On trivial chunks, found by
  the second independent review: 29.2 s for 53,664 chunks, against 3.0 s with `persist`, which
  grows linearly. With 40 channels in chunks of 1, the dataset has about 67,000 chunks. On the
  dataset with the four changes, in the same session, `persist` against `dask.compute` of the
  chunks: 17.4 s and 1.9 to 2.1 GiB, against 18.7 to 19.3 s and 2.1 to 2.2 GiB, with threads;
  25.2 to 26.1 s, 3.8 to 3.9 GiB and 16.8 to 16.9 GiB sent, against 25.4 to 25.9 s, 3.9 to 4.0
  GiB and 16.9 to 17.0 GiB, on the cluster. Medians equal.

```text
today:     _tile_statistics (0, 0) --+
           _tile_statistics (0, 1) --+--> final task: one array --> aggregate_stats
           ...                     --+

proposed:  _tile_statistics (0, 0) --> kept by persist --+
           _tile_statistics (0, 1) --> kept by persist --+--> compute: one array --> aggregate_stats
           ...                                         --+
```

**Change 4: the grouping results in int32.**

- Today: `_group_tile` returns, per owned pixel, its position in the tile and the index of its
  instance, as two int64 arrays: 16 bytes per owned pixel, 9.2 GiB in all on the dataset, more
  than the 7.6 GiB of the mask, and up to 15 MiB per tile. Every `_tile_statistics` task of the
  tile receives them; on a cluster, each one on another worker receives a copy.
- Proposed: int32 for tiles of fewer than 2³¹ pixels, int64 otherwise.
- Fixes: on the cluster, 7 to 8% less sent between workers, 16.9 to 17.1 GiB instead of 18.2 to
  18.6 GiB, and 0.1 to 0.4 GiB less memory of the workers; with threads nothing, as only a few
  grouping results wait at any time. Not the halving it seemed: the grouping results still send
  4.8 to 4.9 GiB, as more of them travel, 2,238 instead of 1,546. The scheduler runs a task where
  most of its input bytes are: in int64 the grouping result was often the largest input of a
  statistics task and drew the task to it; in int32 the whole image chunk draws more, so fewer
  image chunks travel and more grouping results do.

```text
_group_tile of tile t --> positions, instance indices --+--> _tile_statistics, channel chunk 0
                          today int64: 16 B per pixel    +--> _tile_statistics, channel chunk 1
                          proposed int32: 8 B per pixel  +--> ...
```

Not taken: the bands of the first version, one `dask.compute` per band of rows of chunks. They
bounded the memory with threads, but Dask's best practices advise against calling `compute` again
and again: each call waits for the slowest task of its band, so the workers of a cluster idle at
the end of every band. On a cluster the bands were slower than one compute and sent the most, 50
to 51 GiB, as each band reads and sends the chunks at its border again. Their byte budget was
counted on the client, not per worker, and only `aggregate_stats` could use them.

The changes one after the other, against today and the bands, on the dataset: the bounding-box
pass included, two to four runs each. The rows up to changes 1 to 3 gave a chunk whole to its own
tile, the last two to the tile with the largest piece, as proposed, with the guard,
which does not apply on the dataset. The cluster is a `LocalCluster` of 4 worker processes × 3
threads, 7 GiB each, on the same machine. That is a favourable case, as the second independent
review pointed out: its transfers cost little time, with more workers a larger share of the inputs
travels, and its memory is that of all workers together, sampled every 0.5 s, not the peak of one
worker. Time differences within the spread of the runs count as none. The rows up to the int32 row
computed the chunks with `dask.compute(*stats.to_delayed().ravel())`; the last row, as proposed,
with `persist().compute()`, in a later session in which the row above gave 18.7–19.3 s,
2.1–2.2 GiB, 25.4–25.9 s, 3.9–4.0 GiB and 16.9–17.0 GiB:

| Variant                                     | Threads: time | Threads: peak RSS | Cluster: time | Cluster: memory of the workers | Cluster: sent between workers |
| ------------------------------------------- | ------------- | ----------------- | ------------- | ------------------------------ | ----------------------------- |
| today                                       | 26.4–30.0 s   | 5.9–7.2 GiB       | 38.1–45.9 s   | 8.2–8.9 GiB                    | 46 GiB                        |
| bands of 4 rows                             | 21.0–21.9 s   | 1.6–1.7 GiB       | 35.4–40.7 s   | 3.5–3.6 GiB                    | 50–51 GiB                     |
| one layer                                   | 15.4–17.4 s   | 6.2–6.7 GiB       | 24.1–26.9 s   | 8.1–11.8 GiB                   | 45 GiB                        |
| one layer, pieces                           | 16.0–16.1 s   | 3.5–3.6 GiB       | 23.8–25.4 s   | 6.1–6.2 GiB                    | 17.5–17.9 GiB                 |
| one layer, pieces, chunks computed          | 15.9–18.2 s   | 2.2 GiB           | 25.4–26.3 s   | 4.5–4.6 GiB                    | 17.5–18.2 GiB                 |
| the same, largest piece whole, guard        | 16.2–17.1 s   | 2.0–2.2 GiB       | 25.4–29.0 s   | 4.8–4.9 GiB                    | 18.2–18.6 GiB                 |
| and int32 grouping results (changes 1 to 4) | 16.2–16.4 s   | 2.1–2.3 GiB       | 25.5–28.2 s   | 4.5–4.7 GiB                    | 16.9–17.1 GiB                 |
| the same, with `persist().compute()`        | 17.4 s        | 1.9–2.1 GiB       | 25.2–26.1 s   | 3.8–3.9 GiB                    | 16.8–16.9 GiB                 |

What the code builds:

```text
EAGER, on the client, in NumPy: as today, plus the cut plan
  mask --one pass--> boxes --> owner chunks --> plans: per tile t, its owner chunk, its slices
                                                and its owned ids
  plans --> cut plan, for the chunks of the mask and for the spatial chunks of the image:
            per chunk b, a ChunkPlan
              whole       the tiles that receive b whole: the one with the largest piece of b,
                          the first on ties; or every tile that needs b, if one tile needs it or
                          if the pieces of the others hold as many pixels as b or more (the guard)
              cut         per other tile t, the slices of its piece of b; empty: no cut task

LAZY, one graph layer of these tasks, wrapped in one dask array
  (mask, *b)          read mask chunk b                     da.from_zarr; not in the layer
  (image, c, *b)      read image chunk b, channel chunk c   da.from_zarr; not in the layer
  (cut-mask, *b)      cut of mask chunk b, if its cut is not empty -> {t: copy of the piece of t}
  (cut-image, c, *b)  cut of image chunk b, channel chunk c, if its cut is not empty
  (group, t)          group of tile t: its mask pieces, from whole chunks and cuts
                      -> pixel positions, instance index, counts
  (stats, t, c, 0)    statistics of tile t, channel chunk c: group t, and the image pieces of
                      channel chunk c, from whole chunks and cuts -> owned × channels of c × n_out
  the array: name "stats", chunks (owned per tile, channel chunks, (n_out,)); its chunk (t, c, 0)
  is task (stats, t, c, 0); every name ends in one uuid4 per call

COMPUTE
  aggregate_stats        stats.persist().compute(): one array; the rows sorted by id, one
                         DataFrame per statistic
  aggregate_stats_lazy   returns (ids in tile order, stats, names), as today
```

In pseudo code, where `Task(...)` stands for `Task(key, ...)` with the key it is stored under:

```python
# eager, NumPy only (new, in _layout.py); called for the mask and for the image
def plan_cuts(tiles, chunks):
    users = defaultdict(list)                   # chunk -> [(t, in_chunk)], in tile order
    for t, tile in enumerate(tiles):
        for chunk, in_chunk, _ in tile_pieces(chunks, tile):
            users[chunk].append((t, in_chunk))
    chunk_plans = {}
    for chunk, chunk_users in users.items():
        sizes = [size(in_chunk) for _, in_chunk in chunk_users]
        k = sizes.index(max(sizes))                                     # the first on ties
        others = chunk_users[:k] + chunk_users[k + 1 :]
        if not others or sum(sizes) - sizes[k] >= chunk_size(chunk):    # one tile, or the guard
            chunk_plans[chunk] = ChunkPlan(whole=tuple(t for t, _ in chunk_users), cut={})
        else:
            chunk_plans[chunk] = ChunkPlan(whole=(chunk_users[k][0],), cut=dict(others))
    return chunk_plans

# lazy, in _build_graph
token = uuid.uuid4().hex                         # names unique per call (see Decisions)
cut_mask, cut_image = f"cut-mask-{token}", f"cut-image-{token}"
group, stats = f"group-{token}", f"stats-{token}"
tiles = [plan.tile for plan in plans]
mask_plans, image_plans = plan_cuts(tiles, mask.chunks), plan_cuts(tiles, image.chunks[1:])
layer = {}
for b, chunk_plan in mask_plans.items():
    if chunk_plan.cut:
        layer[(cut_mask, *b)] = Task(_cut, TaskRef((mask.name, *b)), chunk_plan.cut)
for c in range(n_channel_chunks):
    for b, chunk_plan in image_plans.items():
        if chunk_plan.cut:
            layer[(cut_image, c, *b)] = Task(_cut, TaskRef((image.name, c, *b)), chunk_plan.cut)
for t, tile in enumerate(tiles):
    mask_pieces, image_pieces = tile_pieces(mask.chunks, tile), tile_pieces(image.chunks[1:], tile)
    layer[(group, t)] = Task(
        _group_tile, t, shape[t], owned_ids[t], mask_pieces,
        *refs(t, mask_pieces, mask_plans, whole=(mask.name,), cut=(cut_mask,)),
    )
    for c in range(n_channel_chunks):
        layer[(stats, t, c, 0)] = Task(
            _tile_statistics, t, TaskRef((group, t)), ..., image_pieces,
            *refs(t, image_pieces, image_plans, whole=(image.name, c), cut=(cut_image, c)),
        )
graph = HighLevelGraph.from_collections(stats, layer, dependencies=[mask, image])
array = da.Array(graph, stats, chunks=(owned_per_tile, image.chunks[0], (n_out,)), dtype=np.float32)


def refs(t, pieces, chunk_plans, whole, cut):
    """One TaskRef per piece of tile t: to the whole chunk, or to the cut of the chunk."""
    return [TaskRef((*whole, *b) if t in chunk_plans[b].whole else (*cut, *b)) for b, _, _ in pieces]


# the tasks
def _cut(chunk, cut):
    return {t: np.array(chunk[(..., *s)]) for t, s in cut.items()}  # copies: a view keeps the chunk


def pieces_of(t, pieces, inputs):  # in _group_tile and _tile_statistics, before assemble_tile
    for (b, in_chunk, in_tile), x in zip(pieces, inputs):  # x: a chunk, or the copies of a cut
        yield (x[t] if isinstance(x, dict) else x[(..., *in_chunk)]), in_tile


# compute, in aggregate_stats
values = array.persist().compute()   # the chunks without a final task, then joined in one array
# the rows are then sorted by id
```

Files: [`harpy/aggregation/distribution/_aggregator.py`](../../src/harpy/aggregation/distribution/_aggregator.py),
[`_layout.py`](../../src/harpy/aggregation/distribution/_layout.py),
[`_tests/test_aggregation/`](../../src/harpy/_tests/test_aggregation/) (`test_distribution.py`),
[`docs/development/aggregation.md`](../../docs/development/aggregation.md).

Decisions, proposed 2026-12-26, all confirmed by 2026-12-27:

- [x] `_build_graph` writes every task of the tiles, the cut, group and statistics tasks, with
      `Task` and `TaskRef` of the public module `dask.task_spec`, in one layer of a
      `HighLevelGraph` that depends on the mask and the image. It wraps the layer in one dask array
      of shape (instances in tile order, channels, statistics), with one chunk per tile and channel
      chunk, as today. Both methods build it. Not taken: tasks written as tuples, the older form,
      which Dask converts to `Task`. Confirmed 2026-12-27.
- [x] The names of the tasks of the layer, cut, group and statistics, end in one `uuid4` per call
      of `_build_graph`, as `dask.delayed` names the tasks of today. Two arrays whose tasks share
      names compute each other's results, without an error: one graph keeps one layer per name,
      and a distributed scheduler reuses a key that is still in memory. The prototype named them
      from a `tokenize` of the mask, the image, the statistics and the number of tiles; the second
      independent review computed two `index` subsets with as many tiles together, and the second
      array got the values of the first. Not taken: a `tokenize` of every input (the tiles, their
      owned ids, `nan_policy`, `depth` and the rest), as an input left out fails silently.
      Confirmed 2026-12-27.
- [x] Per chunk of the mask, and per chunk of the image in each channel chunk, the tile with the
      largest piece of the chunk receives it whole, the first in plan order on ties. If other tiles
      reach into the chunk, one cut task copies their pieces (`np.array`, as a view keeps the whole
      chunk in memory) and returns them keyed by tile; each of those tiles receives all the copies
      and takes its own. A chunk that one tile needs has no cut task. Planned per chunk, as a
      `ChunkPlan` of the tiles that receive it whole and, per other tile, the slices of its piece;
      first planned per tile, with the position of each piece in a tuple that the cut returned,
      which was harder to follow (changed 2026-12-27), and named `BlockPlan` until chunk became the
      one term for both the place and the data (2026-12-28). The image follows its own chunks, as
      `tile_pieces` does today, so it may still be chunked differently from the mask. On the
      dataset this gives 1,657 cut tasks for the mask and as many per channel chunk, and the tile
      with the largest piece is the chunk's own tile for all but 4 chunks. The prototype gave every
      chunk whole to its own tile, and cut the 37 chunks that own no instance. Confirmed
      2026-12-27.
- [x] A guard: when the pieces of the other tiles together hold as many pixels as the chunk or
      more, every tile receives the chunk whole, as today, and the chunk has no cut task. Every
      tile that uses a cut receives all its copies, so a cut larger than its chunk would send each
      of them more than the chunk itself: with instances larger than the chunks, a chunk reached
      by k tiles with large pieces could send up to (k − 1)² chunks' worth, against k whole chunks
      today. With the guard, no tile receives more from a chunk than today. On the dataset it does
      not apply: a cut holds 19% of its chunk at most. Prototyped on a crop of 2048² pixels
      rechunked to 64² and to 32² pixels, where the cells are large for the chunks: without the
      guard, 190 of 1,024 and 468 of 4,096 chunks would send more as a cut than whole, up to 1.6
      and 1.8 times; with it none, and the medians equal those of today. Confirmed 2026-12-26.
      "As many or more", not "more", since the second independent review: a cut exactly as large
      as its chunk would copy the chunk and send as much as the chunk whole.

  For example, chunk 1 in the row of three chunks of change 2: tiles 0 and 2 reach into it, as
  tile 1 reaches into chunks 0 and 2. With cells small for the chunks, as on the dataset, their
  pieces are strips, and the cut is kept:

  ```text
                       chunk 1
              +-------------------------+
              | a |                 | c |
              +-------------------------+
    tile 1:   |=========================|   the largest piece: receives the chunk whole
    tile 0:   |===|                         needs a, 5% of the chunk
    tile 2:                         |===|   needs c, 5% of the chunk

    cut of chunk 1 = {tile 0: a, tile 2: c}: 10% of the chunk, less than 100%: the cut is kept
    tiles 0 and 2 each receive the whole cut, and take a and c from it
    received: 1 + 0.1 + 0.1 = 1.2 chunks, against 3 today
  ```

  With cells large for the chunks, the pieces are large and overlap, and the cut copies the
  overlap twice, once in each piece:

  ```text
                       chunk 1
              +-------------------------+
              |                         |
              +-------------------------+
    tile 1:   |=========================|   the largest piece: receives the chunk whole
    tile 0:   |=================|           needs a, 70% of the chunk
    tile 2:           |=================|   needs c, 70% of the chunk
                      \_______/
                      in both a and c

    cut of chunk 1 = {tile 0: a, tile 2: c}: 140% of the chunk, 100% or more: no cut
    without the guard, received: 1 + 1.4 + 1.4 = 3.8 chunks, against 3 today
    with the guard, every tile receives the chunk whole: 3 chunks, as today
  ```

- [x] `_group_tile` returns `pixel_positions` and `instance_index` as int32 when the tile has fewer
      than 2³¹ pixels, as int64 otherwise. The grouping results take 16 bytes per owned pixel in
      int64, 9.2 GiB in all on the dataset, more than the 7.6 GiB of the mask, and up to 15 MiB per
      tile; int32 halves that. Measured on the cluster: 7 to 8% less sent between workers and 0.1
      to 0.4 GiB less memory; nothing with threads. The grouping results themselves still send 4.8
      to 4.9 GiB, a quarter of all, as more of them travel (see change 4, and Open). A small gain
      for a cast, so taken. Confirmed 2026-12-26.
- [x] Not taken for the pieces: one task per piece, which sends a tile only its own piece but adds
      a task per piece; and `da.overlap` with one depth for every chunk, as one large instance
      would widen every chunk. Confirmed 2026-12-27.
- [x] `aggregate_stats` computes the array with `stats.persist().compute()`: the chunks without a
      final task, then joined in one NumPy array; sorting, the NaN report and the DataFrames stay
      as today. Not taken: `dask.compute(*stats.to_delayed().ravel())` and putting the chunks in
      place by hand, the first form, which held as much on the dataset but grows with the square
      of the number of chunks (see change 3); and `stats.compute()`, the plain form, which held
      1.4 to 1.6 times as much. Confirmed 2026-12-27, as the gain depends on Dask's order, not on
      its API, but never costs correctness: should Dask's order change, `persist().compute()`
      falls back to the results and the memory of `stats.compute()`. A code comment says so, and
      a test checks the shape of the graph (see Tests). The comment, in `aggregate_stats`:

  ```python
  # Persist, then compute, instead of stats.compute(). compute() adds one task that gathers every
  # chunk into one array, and Dask then orders the whole graph around that task: with it, the peak
  # memory was 1.4 to 1.6 times as high in our measurements. persist() computes the chunks as
  # separate outputs, without that task, and the compute() after it only joins the chunks it kept.
  # dask.compute(*stats.to_delayed().ravel()) also leaves the task out, but its time grows with the
  # square of the number of chunks (tiles x channel chunks). The gain comes from Dask's ordering,
  # not from its API: if it goes, this still gives the results and the memory of stats.compute().
  # test_aggregate_stats_without_final_task fails when the task comes back.
  ```

- [x] `aggregate_stats_lazy` returns the array, as today; how it is computed is the caller's.
      Confirmed 2026-12-27.
- [x] With `depth`, nothing else changes: the pieces follow the tiles. Confirmed 2026-12-27.

Open:

- [x] Memory on larger images, and whether an order is needed. Proposed at first as a decision:
      no bands, priorities or other ordering hints, as none was needed on the dataset. The second
      independent review found that, in Dask's order, the memory held grows with the area of the
      image. On synthetic grids of chunks of 64² pixels, 1 channel, the image chunks held at the
      peak:

  | Grid of chunks         | Order of the threaded scheduler | `dask.order`, followed strictly | Row by row, each chunk read when first needed |
  | ---------------------- | ------------------------------- | ------------------------------- | --------------------------------------------- |
  | 32 × 32                | 127                             | 733                             | 219                                           |
  | 64 × 32, twice as tall | 230                             | 1,298                           | 215                                           |
  | 64 × 64                |                                 | 2,464, 20% of all               | 443                                           |

  Only the order row by row is bounded, by the width of a row. The threaded scheduler runs the
  tasks that became ready last first, and a distributed scheduler follows the priorities of
  `dask.order` strictly, which may be why the cluster held 4.5 GiB against 2.2 GiB with threads.
  On the dataset, the top half held 1.63 GiB with threads, against 2.18 GiB for the whole. The
  timing task measures an image twice as wide and one twice as tall. If memory grows in proportion
  there, an order comes next: chaining the rows of tiles, which held the fewest chunks of the
  single-graph shapes in the small copy of the first review, or `dask.annotate(priority=...)`,
  which a distributed scheduler follows and the threaded one does not. The second review expects
  priorities on our layer not to help on a cluster, as the reads are in the layers of the caller
  and a distributed scheduler queues them by their own priority (not checked). Bands come last,
  and on a cluster as futures with a few bands in flight. No reason to hold back the four changes:
  on the dataset, today's tile path holds more.

  Decided 2026-12-28: no order for now. Twice as wide or twice as tall, the memory grew far less
  than the image: 2.78 to 2.96 GiB with threads instead of 2.04 to 2.20, and 5.0 to 5.4 GiB on the
  cluster instead of 4.3 to 4.6, 1.26 to 1.39 GiB per worker instead of 1.07 to 1.20, wide and
  tall alike (see the [Log](#log), 2026-12-28). An order stays the next step should a larger
  image hold much more.

- [x] The memory of `aggregate_stats_lazy`. Computed with `compute()`, the array held 3.5 GiB,
      against 2.2 GiB for its chunks, with threads. `dask.array.to_zarr` also computes arrays, one
      per write (`dask.compute` in `da.store`), each with a final task over its chunks, so it may
      hold as much. The second independent review measured it on synthetic grids, in the order of
      the threaded scheduler: `da.store` held 1.4 to 1.6 times as much as the chunks computed (179
      against 127 chunks, and 344 against 221). The timing task measures it on the dataset, and
      the docstring says what it finds; also open: whether the docstring suggests `persist()`
      first, as the statistics of every instance fit in memory where the image does not. Decided
      2026-12-28: it does, with an example that persists, rechunks and writes with `to_zarr`. On
      the dataset with threads, `compute()` held 3.40 to 3.52 GiB and `to_zarr` 3.95 to 4.34 GiB,
      against 2.11 to 2.16 GiB with `persist()` first, in the same time; on the cluster 6.56
      against 4.24 GiB (see the [Log](#log), 2026-12-28).
- [x] When a chunk is freed. A chunk that a tile receives whole stays in memory until its cut task
      and that tile have both run, and Dask's order may run that tile late: probably most of what
      remains of the memory, 2.2 GiB with threads. Not prototyped: cutting every piece, the largest
      too, so that a chunk is freed right after its cut, at the cost of one more copy of nearly
      every chunk. Decided with the images twice as wide and twice as tall, together with the
      first item. Decided 2026-12-28, with the first item: not for now, the tile with the largest
      piece keeps receiving the chunk whole, as the memory grew far less than the image.
- [x] Dask arrays as expressions. `da.Array(graph, name, chunks, dtype)` builds an array from a
      `HighLevelGraph`, the old way. In the locked dask 2026.11.0 the expression mode of dask
      arrays, the setting `array.query-planning`, is off by default, and `dask/array/__init__.py`
      says: "Eventually, this default will flip to True". Then `da.Array` takes an expression, and
      a graph of our own needs `from_graph` of the private module `dask.array._array_expr`.
      `da.from_delayed` per chunk works in both modes, but brings back a graph layer per chunk.
      Today's code already needs the old mode: in the expression mode dask arrays have no
      `to_delayed`, which gives the mask chunks of the bounding-box pass
      ([`_layout.py`](../../src/harpy/aggregation/distribution/_layout.py)) and the chunks of both
      arrays in `_build_graph` (checked by the second independent review). There, `from_graph`
      worked when given the keys of the chunks as one flat list of tuples. Decided 2026-12-27: one
      helper builds the array, so that the switch touches one function, and the layer takes the
      keys of the chunks from `__dask_keys__()`. Deferred: a test with the setting on, in a
      process of its own as Dask reads the setting once per process, as it needs the bounding-box
      pass changed too, outside this section. Decided 2026-12-28: no support for the mode while it
      is unfinished, but a clear error. Support for both modes would add code for little gain: it
      needs the private `from_graph`, and in dask 2026.11 arrays in the mode also lack `.blocks`,
      and one with unknown chunk sizes fails to compute. `DistributionAggregator.__init__` raises a
      `NotImplementedError` when `dask.array.array_expr_enabled()` is true, and says how to turn the
      setting off; `test_dask_arrays_as_expressions_raise_a_clear_error` checks it in a process of
      its own (see the [Log](#log), 2026-12-28). Later the same day, the bounding-box pass moved
      from `to_delayed` to `map_blocks`, which works in both modes, so `_array_from_layer` is now
      the one function that needs the old mode. The decision stands: `__init__` still raises.
- [ ] The number of tasks with many channel chunks. One cut task per chunk and channel chunk: with
      40 channels in chunks of 1 channel on the dataset, about 66,000 cut tasks next to 67,000
      statistics tasks and 1,677 group tasks, twice the 69,000 tasks of today. Dask's best
      practices put the overhead of a task at 200 µs to 1 ms on the scheduler. Channel chunks of
      several channels lower both counts; whether `DistributionAggregator` recommends them, or
      warns about chunks of 1 channel, is open. Also open, from the second independent review:
      whether to skip the image cuts when the chunks of a channel chunk are small, as with threads
      a cut only lowers the memory held, or to prefer one task per tile over every channel chunk
      (see the next item). Also the size of the graph, measured 2026-12-28: the layer takes 5.6
      MiB pickled on the dataset, 11.3 MiB twice as wide and 12.2 MiB with 16 channels, above the
      10 MB at which a distributed scheduler warns of a large graph and advises to load the data
      with Dask, which the layer already does. Its size is the pieces, cut slices and owned ids
      written into the tasks; whether to shrink it, or to say in the docstring that the warning is
      expected, is open.
- [ ] Where the traffic between workers goes. Of the 18.2 GiB sent on the cluster with changes 1 to
      3, from the transfer log of the workers: whole image chunks 7.4 GiB (40%), grouping results
      4.5 to 4.9 GiB (25%), image cuts 2.9 GiB (16%), whole mask chunks 1.8 to 2.0 GiB (10%) and
      mask cuts 1.45 GiB (8%). The cuts are a quarter; the rest are whole chunks and grouping results
      that travel because the reads land on any worker, and nothing keeps a chunk of the mask, the
      chunks of the image at the same place and the tasks of its tile on one worker. Not
      prototyped: one task per tile that groups the mask and computes every channel chunk, so that
      no grouping result travels, at the cost of the image chunks of every channel in one task; and
      placing the tasks of a tile together, which `MomentAggregator` would gain from too (13.6 GiB
      sent, see the [Log](#log)).

Code:

- [x] `_layout.py`: a function that, from the plans and the chunks of an array, gives per chunk
      the tile that receives it whole and the pieces its cut copies for the others, and the
      guard. NumPy only; called for the mask and for the image. Done as
      `plan_cuts(tiles, chunks)`, which takes the tiles of the plans, so that tests can give tiles
      by hand, and returns a `ChunkPlan` per chunk that a tile overlaps: `whole`, the tiles that
      receive the chunk whole, and `cut`, per other tile the slices of its piece, which the cut
      task copies and returns keyed by tile. The pieces of each tile still come from
      `tile_pieces`. The module docstring says why chunks are cut and draws the guard, with the
      drawing of large cells under its decision; the docstring of `ChunkPlan` works through the
      row of three chunks of change 2.
- [x] `_aggregator.py`: `_build_graph` builds the layer from the `ChunkPlan`s; a function for the
      cut tasks, which returns the copies keyed by tile; `_group_tile` and `_tile_statistics` take
      their tile's index and receive per piece a whole chunk, from which `assemble_tile` takes the
      piece, or the copies of a cut, from which they take their own; `aggregate_stats` computes
      with `persist().compute()`. The comment in `_build_graph` on the chunks as separate arguments
      goes. Done with `_cut` for the cut task, `_cut_tasks` for the cut tasks of an array,
      `_piece_inputs` for the `TaskRef` of each piece of a tile, and `_pieces_from_inputs`, which
      turns what a task received into the pieces and arrays of `assemble_tile`, unchanged: the
      copy of a cut is the piece itself, so its slice within the chunk becomes the whole copy.
      `_chunk_key` takes the key of a chunk from `__dask_keys__()`, and `_array_from_layer` builds
      the array, the one function that a switch to dask arrays as expressions changes (see Open).
- [x] `_group_tile` returns int32 positions and index for tiles of fewer than 2³¹ pixels, with the
      dtype from a small helper. `_tile_statistics` and `sort_by_instance` take int32 as they are:
      the image is indexed with the positions in NumPy, and `sort_by_instance` converts the index
      to uint64 before its numba sort, so nothing compiles again. Done as `_index_dtype(n_pixels)`
      in `_aggregator.py`; `_group_tile` casts both after `np.flatnonzero`, and the counts stay
      `np.intp`. The instance index fits as the positions do, as each owned instance has a pixel
      in the tile.
- [x] The statistics tasks receive `owned_ids` only under `nan_policy="raise"`, the one place
      `_tile_statistics` reads them. Each statistics task is stored in the graph with its
      arguments: on synthetic tiles of 27 ids about 1 KB, so with the 243 ids per tile of the
      dataset likely about 2 KB, and about 13 MB at 4 channel chunks, above the 10 MB at which a
      distributed scheduler warns of a large graph (130 MB at 40). As large today. Done: under
      the other policies the tasks receive `None`; the size of the graph is not measured yet.
- [x] Check that the oldest Dask that Harpy's dependencies allow has `dask.task_spec`. It does:
      2025.12.0, required by spatialdata 0.7.3 and ome-zarr 0.14.0 (checked by the second
      independent review). `pyproject.toml` now requires `dask>=2025.12.0` itself, as the code
      imports `dask.task_spec`.
- [x] Class Notes: the peak-memory paragraph. A task receives whole the chunks of which its tile
      has the largest piece, and copies of its pieces of the others; a cut task holds its chunk and
      the copies. Done 2026-12-28: a paragraph on the pieces, the cuts and the guard, then the peak
      memory per kind of task, with the figures of the timing task: the statistics task 21 to 30
      bytes per owned pixel by the dtype of the image, and 8 per owned pixel of grouping results;
      the group task 21 bytes per pixel of the tile, and its result, 8 bytes per owned pixel, held
      until the last chunk of channels of the tile has run; the cut task its chunk and the copies.
      Later the same day, the Notes were shortened to the tile and the sort, with a link to
      `docs/development/aggregation.md` for the steps and the cuts, which it already describes;
      the peak memory per kind of task stays, as the page refers to the Notes for it.
- [x] Timing task, logged here: on the dataset, with threads and on a `LocalCluster` of 4 processes
      × 3 threads, the time, the peak memory and the bytes sent between workers, with the share of
      the grouping results from the transfer log of the workers, against the prototype;
      `aggregate_stats_lazy` written with `to_zarr`; an image twice as wide and one twice as tall,
      made of the dataset and a copy of it with its labels shifted past the largest id; the 4
      channels repeated to 16; and the image chunked differently from the mask. On the cluster, as
      the second independent review advised: the bytes sent as a share of the bytes the tasks
      receive, with 2 and with 4 workers, as with W workers and the reads placed on any worker,
      about (W − 1)/W of the inputs of a task travel; the peak memory of each worker, not only of
      all together; and
      time differences within the spread of the runs count as none. `ru_maxrss` is in bytes on
      macOS and in KiB on Linux. Done 2026-12-28, see the [Log](#log); also the size of the graph
      and the memory per task for the class Notes.

Tests:

- [x] The function of the cut plan, in 2D and 3D: every tile that needs a chunk receives it whole
      or its piece from the cut, not both; every chunk goes whole to at most one tile, unless the
      guard applies; a chunk whose cut would hold more pixels than the chunk, or exactly as many,
      goes whole to every tile and has no cut; a chunk that one tile needs has no cut; ties go to
      the first tile; a chunk that owns no instance but that the tiles of its neighbours reach
      into. In `test_distribution.py`: the row of three chunks of change 2, with a cut and with
      the guard at exactly as many pixels; a tie in a chunk that owns no instance; and every piece
      of every tile on synthetic masks, in 2D and 3D and with chunks of 8 × 8 pixels, where the
      guard applies in each case.
- [x] The pixels the tasks receive per chunk, from the plan alone: the problem of the module
      docstring, every tile that needs a chunk receiving it whole, against the plan, where every
      tile that uses a cut receives all of it. A chunk with a cut sends fewer pixels, one without
      as many; over the mask, fewer. This also checks the guard decision's claim that no tile
      receives more from a chunk than today. In `test_distribution.py`: chunk 1 of the row of
      three chunks, 40 pixels against 48 with the cut and 48 against 48 under the guard; and every
      chunk of the synthetic masks of the test above.
- [x] What the cuts solve, in the graph of `aggregate_stats_lazy` on a small mask: the only tasks
      that depend on the read task of a chunk are its cut task and the tiles in `whole`; every
      other tile that needs the chunk depends on its cut; and the cut returns, per tile, a copy of
      the shape of its piece that shares no memory with the chunk (`np.shares_memory`). As Dask
      releases a result once all its dependents have run, this also shows that a chunk is held
      only until its cut and one tile have run. Not tested: the release at run time, as a callback
      on the synchronous scheduler would test Dask's own counting, through `state["cache"]`, an
      internal of the local scheduler. In `test_distribution.py`:
      `test_cuts_in_the_graph_of_aggregate_stats_lazy`, for the mask and for the image in each of
      its two channel chunks, with the image chunked differently from the mask.
- [x] The helper of the index dtype: int32 below 2³¹ pixels, int64 from 2³¹ on. In
      `test_distribution.py`: `test_index_dtype_switches_to_int64_at_2_31_pixels`, at 1, 2³¹ − 1,
      2³¹ and 2⁴⁰ pixels; and `test_group_tile_finds_the_owned_pixels` checks that a small tile
      returns int32.
- [x] `test_distribution.py` and `test_reference.py` as they are: they compare with scipy in 2D
      and 3D, with the image chunked as the mask and differently, a bar across many chunks,
      `index`, `depth` and each `nan_policy`. Except the test that calls `_group_tile` with its
      arguments of today, which follows its new arguments.
- [x] The graph of `aggregate_stats_lazy` has one layer besides those of the mask and the image,
      so that a layer per tile does not come back. In `test_distribution.py`:
      `test_aggregate_stats_lazy_adds_one_graph_layer`.
- [x] Two arrays of `aggregate_stats_lazy` computed together, in one `dask.compute`, each give
      their own values: from the same mask and image with two values of `nan_policy`, and with
      two `index` subsets that give as many tiles. In `test_distribution.py`:
      `test_two_arrays_computed_together_keep_their_own_values`; the two subsets take the first
      and the second instance of each chunk that owns two or more.
- [x] `test_aggregate_stats_without_final_task`: `aggregate_stats` runs the statistics tasks with
      their chunks as the outputs, and no task over all of them. A scheduler set with
      `dask.config.set(scheduler=...)` records each call and runs it with `dask.get`; it receives
      an expression, whose graph `__dask_graph__()` gives. The call in which the statistics tasks
      run, those with dependencies, asks for every chunk of the array, and no task of its graph
      depends on all of them. It fails if the code goes back to `stats.compute()`, or if a Dask
      release adds such a task to `persist`. Checked in a scratch script, on a toy array of 12
      chunks in dask 2026.11.0: `compute()` made one call, asking for 1 key, of a task over all 12
      chunks; `persist().compute()` made one call asking for the 12 chunks, without such a task,
      then one that joins the kept chunks.

Docs:

- [x] `docs/development/aggregation.md`: the Tile term, which says that a task receives every
      chunk its tile overlaps, whole; the cut tasks in the flowchart and in the table of steps; and
      the drawing above. Done 2026-12-28: the Tile term says its tasks stitch it from its pieces,
      and a fourth term, Cut; a paragraph "Pieces and cuts" after the tiles (c), with the row of
      three chunks of change 2, drawn as in the docstring of `ChunkPlan`, and the guard in words;
      `plan_cuts` and `_cut` as steps 4 and 5 of the flowchart and of the table of steps, so that
      the group, statistics and stacking steps are now 6 to 8; and in the walkthrough of the small
      mask, the cut of chunk (0, 1), which copies rows 0–2 of column 4 for tile (0, 0), checked
      with `plan_cuts` on that mask.
- [x] [Limitations](#limitations): the bullet on whole chunks. Done 2026-12-28: a task receives
      whole the chunks of which its tile has the largest piece, and the cuts of the others.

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
  16 bits. Each pass also keeps the smallest and the largest deviation per row; when a rank is that
  of the smallest or of the largest deviation of its row, or all of them are equal, the search for
  that rank ends. Instances without a valid value or with a non-finite median get NaN without a
  pass, as on the tile path.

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
  - images of 8 bits or less use the histograms, which were up to 8 times as fast for them;
  - images of 16 and 32 bits use the histograms only when the largest tile of the plan needs more
    than the budget for one channel. Changed 2026-12-29 for 16 bits, which first followed the rule
    for 8 bits, as they too take one pass: with 65,536 bins per instance instead of 256, the tiles
    were faster for the masks they fit, and needed less memory (see the measurements in the tasks
    below).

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

- [x] Decided 2026-12-29: the path is not chosen silently. For both paths, an info message names the path
      and the reason, with the dtype, the number of instances, the estimate of the largest tile, `depth`
      and `method`. When `"auto"` takes the tiles although the largest is over the budget, a warning
      says why the histograms are not used and what to do: cast a 64-bit image to 32 bits, pass
      `depth=None`, or pass `method="histogram"` for too many instances. When no instance is over the
      budget by itself, large chunks of the mask make the tile large, and the warning offers smaller
      chunks first, as the tiles stay the faster path: 5,041 float32 cells in chunks of 4096² took
      1.0 s on the tiles and 14.9 s with `method="histogram"`. A path forced by `method` gives no
      warning. The estimate takes the item size of the image instead of 4 bytes: 21 bytes plus one
      value per pixel of the tile.
- [x] Decided 2026-12-29: the warning gives advice that users of the `hp.tb` functions can follow, who
      cannot pass `method` or `depth`. For smaller tiles it also names the `chunks` parameter of those
      functions: they rechunk the labels to the chunks of the image, so smaller chunks of the labels
      alone change nothing there. Casting the image to 32 bits they can do themselves. `method` is
      named as a parameter of `harpy.aggregation.DistributionAggregator`, which they can call
      directly. One text for every caller, without a parameter that says who calls. `depth=None` needs
      no such care, as the `hp.tb` functions always pass it.
- [x] Decided 2026-12-29: a table of the path per case (dtype, number of instances, size of the largest
      tile, `depth`) goes into the class docstring and `aggregation.md`, with the docs
      below, after the measurements, as they may change the rule.
- [x] Decided 2026-12-29: no histograms for 64-bit images. float64 images are not expected in practice,
      and the warning above says to cast them to float32.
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
      split into batches. Batches that fit in a task together share their tasks, and the others get
      tasks and reads of their own (the bundles under "As built" below).
- [x] Counts are `uint32` when the largest instance area, known from step 1, is below 2³² pixels,
      and `uint64` otherwise, which halves the rows that fit.
- [x] The codes have the width of the dtype: 1 bit for bool, 8 for int8 and uint8, 16 for int16,
      uint16 and float16, and 32 for int32, uint32 and float32. Signed integers flip their sign bit,
      and floats are encoded as `_to_sortable_uint32` encodes float32, at their own width. NaN
      pixels are counted per instance and channel, for `nan_policy`, as on the tile path; infinite
      values have codes of their own, at both ends. Changed 2026-12-29: the last bin of pass 1
      counts the NaN pixels, not an array of its own, as NaN is encoded as the largest code, whose
      high 16 bits no other value has.
- [x] With `depth` set, the tiles are always used: `depth` exists to bound the tiles, and the
      `truncated` column of `instance_table`, which comes from the tiles, stays right.
- [x] On the histogram path, `aggregate_stats_lazy` computes every pass but the last when it is
      called, as it computes the bounding-box pass, and returns the graph of the last pass, with the
      instance ids sorted, not in tile order. Under `"raise"`, NaN pixels found by a pass computed
      then raise when it is called. Its docstring says so. Changed 2026-12-29, for the MAD of a 32-bit
      image: every pass is computed when it is called, and it returns a Dask array of the computed
      values. The number of passes the MAD takes, one to four, is only known once they have run: a pass
      is the last when it has found every deviation, which its counts tell. So which pass to leave as a
      graph is not known before that pass has run.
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
   the last bin of pass 1 holding their NaN pixels, and the smallest and largest deviation per row
   in the passes of the MAD. Background, instances outside `index`, and in later passes the codes
   outside the bins found, are skipped.
4. Per pass and batch, a tree of tasks merges the partial results, two at a time: the counts add up,
   and the smallest and largest deviations take their minimum and maximum.
5. After each pass, numba kernels walk the merged counts, without storing their cumulative sums,
   and find for every rank the bin that holds it and the rank within it, for the next pass. After
   the last, they read the values at the ranks and interpolate them with `_lerp`, as
   `instance_quantiles` does; for images of 16 bits or less, they also walk the MAD. The result has
   the layout of the tile path, `(instances, channels, statistics + 1)`, the last entry holding the
   NaN counts, so `aggregate_stats` applies `nan_policy` as today.

As built, 2026-12-29, where the text above left it open or the code differs:

- `distribution/_histogram_plan.py` (new) holds the choice of the path, the count dtype, the estimate
  of a tile and the batches, without Dask; `_aggregator.py` writes their tasks and runs the passes.
- The tasks of a pass are written into one graph layer, as those of the tiles, not with `_tree_reduce`,
  whose `dask.delayed` adds a layer per task. `_tree_reduce` is used by `MomentAggregator` only.
- A batch stays within one channel chunk of the image, so a counting task receives one image chunk. So
  "as many channels as fit" means as many of its channel chunk.
- A batch leaves out the spatial chunks that no bounding box of its instances overlaps. Without this,
  `index` with a few instances would read the whole image, where the tiles read a part of it.
- Batches run in bundles: consecutive batches, of one or several channel chunks, whose counts fit in a
  merge task together, and whose image chunks fit in the budget. One task per spatial chunk counts a
  bundle and groups the mask itself, one tree merges it, and one task per batch reads it. When a pass
  has several bundles, each gets its own copies of the tasks that read the mask and the image, so Dask
  finishes one before the next. With shared reads it held the counts of every batch of a channel chunk,
  or, with a chunk per channel, the grouped mask of the whole image. The cost is reading the mask, and
  the image chunks that several bundles need, once per bundle.
- The copies come from `_copy_tasks`, not from `dask.graph_manipulation.clone`, which in Dask 2026.11
  does not rename what a `Task` depends on, so that a copy of a rechunked mask fails.

Not now:

- Bins only over the range of values present, which would shrink the histograms of images that use
  part of their dtype, such as 12-bit data stored as uint16.
- Rows of later passes as lists of the codes in their bin, whose number pass 1 gives, instead of
  65,536 bins each: fewer batches when many quantiles are requested.

Not at all, decided 2026-12-29: 64-bit images, which would take 4 passes for the quantiles and up to 4
for the MAD.

Tasks:

- [x] Move `_group_labels`, `_use_lookup_table`, `_lookup_group_kernel` and `_tree_reduce` to
      `harpy/aggregation/_partials.py`; the imports of `moments/_aggregator.py` and `test_moments.py`.
- [x] `distribution/_histogram.py`: the codes of every dtype of 32 bits or less and their inverses,
      the counting kernels, the merge, the kernels that find the bin and the rank within it and read
      the values, and the MAD: the walk over the histogram of images of 16 bits or less, and the
      search over the deviations of 32-bit images. A module docstring with the drawings above.
- [x] `DistributionAggregator`: `method`, the choice and its estimate of the largest tile task, the
      passes next to `_build_graph`, the info message, the class Notes and the docstring of
      `aggregate_stats_lazy`.
- [x] Peak memory of the counting, merge and reading tasks, in the class Notes. The NumPy allocations
      measured with `tracemalloc`; the counting and merge kernels allocate nothing themselves, and the
      grouping is as measured for `MomentAggregator`. Counting takes, besides the counts and the grouped
      mask, 0 to 2 bytes per pixel of one channel for bool and integers of 16 bits or less, 7 for
      float16, 6 for uint32, 10 for int32 and 13 for float32; a merge takes its result, and reading
      almost nothing. The budget bounds a task, not all partial results held at once.
      Measured 2026-12-29 for 20 instances spread over 64 chunks, uint16, 8 threads, with room for one
      channel per batch: 18 batches of counts held at once with 1 channel, and with 8 channels in
      chunks of 1; but 33 with 4 channels in one chunk, and 61 with 8. The batches of a channel chunk
      count the same image chunk, so Dask advances their trees together, and each holds its partial
      results. At the full 85 MB per batch, 61 are 5 GB. Decided 2026-12-29: the bundles above, each
      with its own reads. Bytes held at once, for 8 channels of 72 MiB of counts each and room for one
      channel per task: 390 MiB before and 85 after with chunks of one channel (0.8 s both), 387 to 411
      and 77 with one chunk of 8 channels (0.6 s before, 1.2 s after).
- [x] Timings and peak memory of both paths, logged here, with several channels: cells (10,000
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

      Measured 2026-12-29 on images of 8192² in compressed Zarr, 4 channels in chunks of one, 8
      threads (clusters: 2 channels, 4 threads); median and MAD, unless noted; time, and peak memory
      above that at the start. The results of both paths are equal in every run. The last column is
      the path of `"auto"` after the change of the 16-bit rule:

      | Case                                  | Image   | Tiles            | Histograms       | `"auto"`   |
      | ------------------------------------- | ------- | ---------------- | ---------------- | ---------- |
      | 20 pixel clusters                     | float32 | 2.2 s, 7.25 GiB  | 2.5 s, 0.12 GiB  | histograms |
      | 20 pixel clusters, median and IQR     | float32 | 2.3 s, 7.25 GiB  | 1.0 s, 0.29 GiB  | histograms |
      | 4 regions of 4,000²                   | float32 | 1.2 s, 4.43 GiB  | 2.1 s, 0.03 GiB  | histograms |
      | 49 nuclei across a corner, 4096²      | float32 | 0.2 s, 0.96 GiB  | 1.7 s, 2.63 GiB  | tiles      |
      | 300 instances of 300², chunks 256²    | float32 | 2.5 s, 0.04 GiB  | 19.6 s, 0.52 GiB | tiles      |
      | 10,000 cells, chunks 2048²            | float32 | 0.8 s, 0.27 GiB  | 19.9 s, 0.59 GiB | tiles      |
      | 20 pixel clusters                     | uint16  | 1.7 s, 5.00 GiB  | 0.3 s, 0.05 GiB  | histograms |
      | 300 pixel clusters                    | uint16  | 1.8 s, 5.23 GiB  | 1.3 s, 1.19 GiB  | histograms |
      | 4 regions of 4,000²                   | uint16  | 0.8 s, 3.6 GiB   | 0.3 s, 0.08 GiB  | histograms |
      | 300 instances of 300², chunks 256²    | uint16  | 1.0 s, 0.08 GiB  | 1.5 s, 0.29 GiB  | tiles      |
      | 300 instances of 300², chunks 256²    | float16 | 1.2 s, 0.11 GiB  | 1.6 s, 0.32 GiB  | tiles      |
      | 250 cells                             | uint16  | 0.2 s, 0.04 GiB  | 0.3 s, 0.28 GiB  | tiles      |
      | 10,000 cells                          | uint8   | 0.5 s, 0.12 GiB  | 0.2 s, 0.12 GiB  | histograms |
      | 300 instances of 300², chunks 256²    | uint8   | 0.8 s            | 0.4 s            | histograms |

      In memory, 6144² pixels, 4 channels, cells and 300 pixel wide squares: bool 0.36 to 0.37 s on
      the tiles and 0.06 to 0.07 s with histograms, uint8 and int8 0.31 to 0.38 s and 0.04 to 0.08 s.
      So only the rule for 16 bits changed.

- [x] Docs, after the measurements. Changed 2026-12-29: the histograms get a small page of their own in
      `docs/development/`, with the drawings, not a section of `aggregation.md`, which stays the page
      of the tiles; each links to the other. `aggregation.md` and the class docstring get the table of
      the path per case. In [Limitations](#limitations), the bullets that concern only the tiles say
      so; the notes of section 3 on labels whose instances cover large parts of the image name the
      exception. Done 2026-12-29: the page, `docs/development/histograms.md`, on the small mask of
      `aggregation.md`, and the links; the table, in the class Notes and in the section "Tiles or
      histograms" of `aggregation.md`; Limitations and the notes of section 3.

Tests:

- [x] Both paths give equal results, with `assert_array_equal`, for bool, int8, uint8, int16, uint16,
      float16, int32, uint32 and float32, in 2D and 3D, with several spatial and channel chunks,
      instances that cross chunk borders, negative and repeated values, `index`, and each
      `nan_policy`; float16 and float32 also with NaN and infinite pixels.
- [x] The search over several passes: values that share their high 16 bits, ranks in the same and
      in different bins, and an instance whose values are all equal, whose MAD search ends after one
      pass.
- [x] A mask like a pixel clustering: a few labels spread over every chunk.
- [x] `test_reference.py` runs its `DistributionAggregator` cases on both paths.
- [x] The choice: `"auto"` takes the histograms for a bool image, and for a float16 and a float32 image
      with an instance spread over the image; the tiles for a float16 and a float32 image with small
      instances, for too many instances, for a float64 image, and with `depth`.
      `"histogram"` raises for a float64 image and with `depth`. The count dtype, the batches and
      the estimate of the largest tile task, tested on the functions that compute them, as 2³²
      pixels cannot be tested by size.
- [x] The bundles: which batches go together, and that no read feeds two of them.
- [x] The number of passes per dtype and statistics, as in the table above.
- [x] `aggregate_stats_lazy` on the histogram path, for a 16-bit and a float32 image: ids sorted,
      values equal to `aggregate_stats`. For the MAD of a 32-bit image, every pass runs when it is
      called and none when the array is computed; otherwise only the last runs then.
- [x] `test_moments.py` after the move of the shared functions: with `test_reference.py`, 141 pass.

## 3. `hp.tb.add_feature_matrix`

Files: [`harpy/table/_add_feature_matrix.py`](../../src/harpy/table/_add_feature_matrix.py),
[`harpy/table/_metadata.py`](../../src/harpy/table/_metadata.py),
[`docs/development/metadata.md`](../../docs/development/metadata.md).

Feature names:

- [x] Distribution features: `"median"`, `"iqr"` (`q0.75 - q0.25`), `"mad"` (unscaled median
      absolute deviation from the median) and `"q<value>"`. They are intensity features: they need
      `image_name`, follow `channels`, and count towards `source_channels`.
- [x] A `"q<value>"` name matches `^q(\d+\.?\d*|\.\d+)$`, with a value in `[0, 1]`, and is stored
      under its canonical name from `_quantile_name`. Names equal after canonicalization are
      duplicates and dropped, as other duplicates are. `"median"` and `"q0.5"` may both be requested;
      their columns are equal.
- [x] Other names starting with `q` (`"q"`, `"q1.5"`, `"qfoo"`, `"q-0.1"`, `"q1e-5"`, `"q0.2_5"`)
      raise a `ValueError` that names them and gives the accepted form, next to the list of supported
      features.
- [x] The rule and the translation to the arguments of `DistributionAggregator` are in a new module,
      `harpy/table/_distribution_features.py`, as section 4 needs both too.
- [x] Columns are `f"{feature}__{channel}"`, as for the moment features: `median__CD3`,
      `q0.1__CD3`, `iqr__CD3`, `mad__CD3`. As today, the intensity columns come first, in the order
      of `features`, then the morphology columns.

Computation:

- [x] A keyword-only parameter `nan_policy="propagate"`, passed to both aggregators.
- [x] When updating an existing table, compare `nan_policy` with the stored metadata right after
      `_existing_feature_matrix` reads it, before any computation.
- [x] `_compute_pair_feature_frame` builds a third frame, next to the `MomentAggregator` frame and the
      regionprops frame, with a new `_compute_distribution_feature_frame`, only when distribution
      features are requested.
- [x] It runs `DistributionAggregator` on the labels and the selected channels as
      `_prepare_raster_arrays` returns them, with `depth=None` and `index=None`. It translates the
      names: `"median"`, `"iqr"` and `"mad"` as they are, and all `"q<value>"` names as
      `"quantiles"` with `q` their values.
- [x] Its rows are the instances without background, sorted; instance ids are cast to `int`, as
      `_without_background` does. It is outer-merged on `instance_key` with the other frames, as
      today.
- [x] `"area"` comes from the `MomentAggregator` pass if it runs for moment features, and otherwise,
      when `DistributionAggregator` runs, from its `instance_table`, which reuses its bounding-box
      pass. `MomentAggregator` thus runs only for moment features, or for `"area"` without
      distribution features. Requesting moment and distribution features reads the image twice.

Metadata:

- [x] `features` holds the canonical names, for example `["mean", "median", "q0.1", "q0.9", "area"]`.
- [x] A new field `nan_policy`, named in `_metadata.py` as `_NAN_POLICY_FIELD`: the requested policy,
      or `None` without intensity features.
- [x] `_check_existing_feature_metadata` compares `nan_policy`, before the calculation, reading a
      missing field as missing, not as `None`. Changed 2026-12-29: planned in
      `_merge_feature_matrix_metadata` as well, which would compare the same values again. The checks
      of the schema version, the source kind and `regions` moved with it, so they fail before the
      calculation too; `_merge_feature_matrix_metadata` keeps those of the columns and channels. Between
      a matrix with and one without intensity features, the message is that of differing columns, as
      passing the stored policy would not help. The message keeps the phrase "compatible schema",
      which existing storage tests match, and names the field that differs, with the stored and the
      requested value. Its fix: pass the stored policy; for metadata without the field, written
      before this change, remove the matrix and compute it again for every region.
- [x] Quantiles need no change there: `feature_columns` holds their values, so an update with other
      quantiles is rejected already.
- [x] `docs/development/metadata.md`: the field in the layout, and an example with a quantile name.

Docstring:

- [x] The supported features, the `"q<value>"` rule, the column names, and `nan_policy`.
- [x] Notes, and the parameter `nan_policy`: what each policy gives, that label 0 is background, and
      that under `"omit"` `sum` covers only the valid pixels. Distribution features read the image a
      second time, or, for images of 32 bits that take the histograms, two to six times more. On the
      tiles, a task reads the bounding boxes of the instances it owns, so labels whose instances cover large parts of the image, such as tissue
      regions, make one task read those parts whole. The exception: images of 32 bits or less take
      the histograms for such labels, chunk by chunk, up to 341 instances for images of 16 and 32
      bits. So the note holds for images of 64 bits, such as float64, and for more instances than
      that.

Tests, in [`test_add_feature_matrix.py`](../../src/harpy/_tests/test_table/test_add_feature_matrix.py)
and [`test_add_feature_matrix_storage.py`](../../src/harpy/_tests/test_table/test_add_feature_matrix_storage.py):

- [x] Distribution features, 2D and 3D, several channels: the columns equal the output of
      `DistributionAggregator` for the same labels, channels and statistics.
      [Tests against scipy](#tests-against-scipy) checks the values.
- [x] Mixed with moment and morphology features: column order, `features`, `source_channels` and
      `nan_policy`. The test that asserts the exact set of metadata fields gets `nan_policy`.
- [x] An image with NaN pixels, also in the background, under each policy: moment and distribution
      features equal the output of both aggregators under that policy.
- [x] `"area"` with only distribution features equals `"area"` from `MomentAggregator`.
- [x] Canonical `"q<value>"` names, duplicates, and invalid names.
- [x] Updating an existing table: the same quantiles and policy succeed; other quantiles and another
      policy are rejected, the policy before any computation. Metadata without `nan_policy` is
      rejected, with and without intensity features.
- [x] A backed update with distribution features.
- [x] `hp.tb.concat` rejects two tables whose feature matrices differ in `nan_policy`, and a table
      whose metadata lacks the field next to one that has it, naming the field.

## 4. `hp.tb.aggregate_image`

Files: [`harpy/table/_allocation_intensity.py`](../../src/harpy/table/_allocation_intensity.py).

- [x] `mode` accepts `"sum"`, `"mean"` and `"median"`, typed `Literal["sum", "mean", "median"]`. The
      `assert` becomes a `ValueError` that names the accepted modes.
- [x] `obs_stats` accepts `"median"`, `"iqr"`, `"mad"` and `"q<value>"`, with the rule of section 3.
      They are stored per channel as `f"{stat}_{channel}"`: `median_CD3`, `q0.1_CD3`. Validate
      `obs_stats` before any computation, with an error that lists every accepted name. Today an
      unknown name fails inside `MomentAggregator`, whose message lists only the moment statistics.
- [x] A keyword-only parameter `nan_policy="propagate"`, after `overwrite`, as the other parameters
      can be given by position; passed to both aggregators.
- [x] Order in `.obs`: the moment statistics as today, with max and min last, then the distribution
      statistics in the order requested. The statistic given as `mode` is not added to `.obs`, as
      today.
- [x] With `mode="median"`, `.X` comes from `DistributionAggregator`. `"count"` comes from the
      `MomentAggregator` pass if it runs for other statistics, and otherwise from
      `DistributionAggregator.instance_table`. `MomentAggregator` thus runs only for `mode="sum"` or
      `"mean"`, for moment statistics in `obs_stats`, or for the center of mass.
- [x] Join `.X`, the `.obs` statistics and the center of mass on `instance_key`, not by row position.
      Before, the center of mass was
      [aligned by position](https://github.com/saeyslab/harpy/blob/5759046d8edecf1813c06a9512380940ca1f8e02/src/harpy/table/_allocation_intensity.py#L341)
      with `.X`, which only held because both came from one `MomentAggregator` call.
- [x] Docstring: `mode`, `obs_stats`, `nan_policy`, the **Writes** block, and the notes of section 3.
      The introduction says today that every statistic comes from one pass with `MomentAggregator`;
      describe the two aggregators. `nan_policy` is not recorded, so `append=True` can join rows
      computed under different policies.
- [x] The pixel-clustering caller (`mode="sum"`) keeps the default `"propagate"`. Its NaN pixels are
      background (see [Background](#where-nan-pixels-come-from)), so neither its results nor its log
      change.

Tests, in [`test_allocation_intensity.py`](../../src/harpy/_tests/test_table/test_allocation_intensity.py):

- [x] `mode="median"`, 2D and 3D, with the center of mass and moment statistics in `obs_stats`:
      `.X`, `.obs` and the center of mass equal the output of the aggregators, per instance.
      [Tests against scipy](#tests-against-scipy) checks the values.
- [x] Distribution statistics in `obs_stats`: names and order, and values equal to the output of
      `DistributionAggregator`.
- [x] `mode="median"` with `obs_stats="count"` only: `count` equals that of `MomentAggregator`, and no
      `MomentAggregator` pass runs.
- [x] An image with NaN pixels, also in the background, under each policy: `.X` and `.obs` equal the
      output of both aggregators under that policy.
- [x] `append=True` with distribution statistics.
- [x] Write and read back a Zarr-backed table with a `q0.1_<channel>` column, whose name holds a dot.
- [x] Error messages for an invalid `mode`, invalid `obs_stats` and an invalid `nan_policy`.

## Implementation order

In this order, running the focused tests of each step:

1. [x] Section 1: the move.
2. [x] Section 2: `nan_policy` in both aggregators, with the timings, and the float16 check of
       [Open](#open).
3. [x] [Tests against scipy](#tests-against-scipy), before section 3, whose tests rely on it.
4. [x] [Move the aggregators to `harpy.aggregation`](#move-the-aggregators-to-harpyaggregation),
       before section 3, which imports them.
5. [x] [Docs page: how `DistributionAggregator` works](#docs-page-how-distributionaggregator-works).
6. [x] [Tiles as one graph layer, with pieces](#tiles-as-one-graph-layer-with-pieces), once its
       decisions are confirmed, before section 3: cells, the main use of sections 3 and 4, run on
       the tiles. Two of its Open items stay open: the number of tasks with many channel chunks,
       and where the traffic between workers goes.
7. [x] [Histograms instead of tiles](#histograms-instead-of-tiles-for-images-of-32-bits-or-less),
       before section 3, so that the notes of sections 3 and 4 describe both paths once, and their
       tests, which compare with `DistributionAggregator`, run on both.
8. [x] Section 3: `add_feature_matrix`.
9. [x] Section 4: `aggregate_image`.
10. [x] A broader run of `src/harpy/_tests/test_table/`, `src/harpy/_tests/test_utils/` and
        `src/harpy/_tests/test_aggregation/` at the end, as section 2 changes results of every caller
        of `MomentAggregator`; ask before running it.

## Limitations

- Distribution statistics read the image a second time, and the labels twice more, for the bounding
  boxes and for the statistics, as they do not come from the pass of `MomentAggregator`. With
  histograms, images of 32 bits are read once per pass, two to six times, and so are the labels. A
  pass split into several bundles reads the labels, and the image chunks that several bundles need,
  once per bundle.
- Tiles only: a task has no byte budget, unlike the tasks of `MomentAggregator`, which has
  `max_task_bytes`. A task holds its tile for every channel of one image chunk, so the channel
  chunking of the image sets its memory. With histograms, the counts of a task stay within 256 MiB,
  but the chunks it receives come on top.
- Tiles only: a task receives whole the chunks of which its tile has the largest piece, usually its
  own chunk only, and of the other chunks its tile overlaps the cut: the copies of the pieces of
  every tile that uses that cut, not only its own. Its peak memory is those, and a copy of the tile
  stitched from them, not the tile alone. When the instances are large for the chunks, the guard gives
  every tile that needs a chunk the chunk whole, as before the cuts. The class Notes count them
  since 2026-12-28; from 2026-12-23 they gave every chunk the tile overlaps, whole, and before
  that the tile alone.
- Tiles only: with `depth` not exposed, an instance with a large bounding box is read whole by one
  task. For labels whose instances are scattered over the image, such as pixel-cluster labels, that
  is the whole image. Since the histograms, this is left for images of 64 bits, and for more
  instances than fit in a task, 341 for images of 16 and 32 bits. It applies only when distribution
  statistics are requested; pixel clustering uses `mode="sum"`.
- Images of 16 and 32 bits with more than 341 instances and a tile over the budget take the tiles
  under `"auto"`, with a warning. The `hp.tb` functions expose neither `method` nor
  `depth`, so their users pass smaller `chunks`, as the warning says, or call
  `DistributionAggregator` with `method="histogram"` themselves.
- `nan_policy="raise"` raises only after the pass over the image, or, for images of 32 bits with
  histograms, after the first pass. `aggregate_stats_lazy` logs nothing. It raises from a task, which
  names the instances of one tile only, or with histograms those of one chunk of channels; for images
  of 32 bits with histograms it raises when it is called.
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
  - Computing the instances that lie inside one chunk in that chunk, and gathering only the pixel
    values of the instances that cross a border, instead of a box around them. Exact; the memory
    is bounded by pixels instead of box areas, which helps the long instance, at the cost of
    gathering from many chunks into one task. A scattered instance still needs all its pixels in
    one task.

  The fourth suggestion, histograms per instance for images of 16 bits or less, which merge
  exactly by adding counts, is not out of scope: see
  [Histograms instead of tiles](#histograms-instead-of-tiles-for-images-of-32-bits-or-less), which
  extends it to images of 32 bits. Passing each task its pieces instead of whole chunks, another
  suggestion of that review, is not out of scope either since 2026-12-26: see
  [Tiles as one graph layer, with pieces](#tiles-as-one-graph-layer-with-pieces).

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
- 2026-12-24: the histogram section is rewritten for images of 32 bits or less, as
  [Histograms instead of tiles](#histograms-instead-of-tiles-for-images-of-32-bits-or-less). Of
  16 bits or less, it missed the case it was added for: Harpy's pixel clustering preprocesses its
  images to float32, and its FlowSOM tutorial aggregates the pixel clusters over those. On the
  tiles, every scattered cluster has a bounding box of about the whole image, so the chunk at the
  centre owns them all and one task sorts every foreground pixel in a tile the size of the image,
  up to 10 GB for 20,000² pixels. The search now counts an order-preserving code 16 bits per pass,
  as a radix sort does, but only in the bins that hold the ranks it needs: one pass for images of
  16 bits or less, two for 32-bit images. The MAD walks the histogram of images of 16 bits or less,
  and searches the float64 deviations from the median of 32-bit images, in 1 to 4 more passes that
  end early when a bin holds one distinct deviation. Each pass is a `dask.compute` of its own, as
  one graph would keep every image block in memory between passes. New decisions: rows of later
  passes split into batches when they do not fit; `aggregate_stats_lazy` computes every pass but
  the last when called; codes at the width of the dtype, bool included. For 32-bit images, `"auto"`
  takes the histograms only when the largest tile of the plan needs more than the budget for one
  channel, as they read the image 2 to 6 times and the tiles once. The estimate counts 25 bytes per
  tile pixel and 30 per owned pixel, not the blocks a task receives: every path holds the blocks of
  its chunk, and counting them chose the histograms for a few nuclei across a corner of chunks of
  4096² pixels (268 MB of blocks, for a tile that needs 25 MB). The timing task checks the rule on
  four float32 cases, from 20 pixel clusters over 20,000² pixels to 300 instances in chunks of 256²,
  and records peak memory. The Implementation order, the Out of scope entry and the log entry above
  link the new heading. Spec only.
- 2026-12-24: `_lookup_group_kernel` counts pixel `i` into copy `i % 4` of four int32 count arrays
  and sums the copies. Neighbouring pixels mostly share a label, so counting every pixel into one
  array made each increment wait for the store of the previous one to the same counter: the count
  pass took 8 ms on a chunk of 2048² pixels of cells, and 2 ms on the same pixels shuffled. The
  whole kernel now takes 3.7 instead of 9.7 ms on that chunk (15.2 instead of 39.4 ms on 4096²),
  11.4 instead of 15.0 ms with ids near 8 million, near the limit of the table, and 3.5 instead of
  4.6 ms on 20 pixel clusters. Counting per run of equal labels was faster on cells (1.6 ms for the
  count pass) but 3 times slower on pixel-cluster-like masks (9.3 against 2.9 ms), whose runs
  average 1.2 to 1.7 pixels, from mispredicted branches; it was rejected. Eight copies gained little
  more, and int64 copies were as fast as int32. The second copy is reused as the lookup, so the
  table still takes 16 bytes per id and its limit in `_use_lookup_table` stays; the int32 counts add
  one condition: blocks of `2**31` pixels or more use `pd.factorize`. The grouping took 45% of a
  `MomentAggregator` chunk task for the mean and variance of one channel of 2048² pixels, and 9% for
  eight channels. The speed-up in the docstring of `_use_lookup_table` and in step 1 of
  `docs/development/moments.md`, 3 to 4 times `pd.factorize`, held for shuffled pixels only: in mask
  order, the old kernel was as fast as `pd.factorize` alone, and 2.1 times as fast as
  `pd.factorize` with the `np.bincount` of `_group_labels` (21 ms, of which `np.bincount` 11.6, as
  it counts runs into one array too). Both now give the new figures, through `_group_labels` on a
  chunk of 2048² pixels: with the numba engine 4 to 5 times as fast as `pd.factorize`, 1.8 times
  near the limit; with the numpy engine 1.3 times as fast, and 0.8 times near the limit. Step 1
  also says that the lookup entries of absent ids are never read, as the kernel now leaves zeros
  there. Two tests: runs of labels over a pixel count that 4 does not divide, with both engines, and
  the `2**31` limit. The grouping and limit tests pass.

  What the count loop costs depends on how often a pixel has the label of one of the few pixels just
  before it in row order, not on the number of labels or the size of the instances as such. The
  loop alone, on 2048² pixels of labels drawn at random and repeated in runs of fixed length, in a
  prototype with int64 copies (as fast as int32):

  | Labels | Run length | Same label as the previous pixel | One array | Four copies   |
  | ------ | ---------- | -------------------------------- | --------- | ------------- |
  | 20     | 1          | 5%                               | 2.4 ms    | 1.7 ms        |
  | 20     | 2          | 52%                              | 3.8 ms    | 1.7 ms        |
  | 20     | 4 or more  | 76 to 99%                        | 8.0 ms    | 1.7 to 2.1 ms |
  | 10,000 | 1          | 0%                               | 1.6 ms    | 2.8 ms        |
  | 10,000 | 4 or more  | 75 to 98%                        | 8.0 ms    | 2.2 to 2.8 ms |
  | 2      | 1          | 50%                              | 7.1 ms    | 1.9 ms        |

  Large instances and background give long runs and the ceiling of about 8 ms with one array; with
  20 labels, runs of 2 pixels already cost 3.8 instead of 2.4 ms. Two labels are slow even in
  random order, as the same counter comes back within a pixel or two. Four copies take 1.7 to 2.8 ms
  on every mask, and lose only where many labels change at every pixel. The comment of
  `_lookup_group_kernel` now lists its three loops, explains the copies with a drawing, and gives
  no timings; they are kept here. Step 1 of `docs/development/moments.md` no longer gives the
  figures above, nor the four copies, nor the exceptions of `_use_lookup_table`: it names the three
  loops and points to the comment of `_lookup_group_kernel` and the docstring of
  `_use_lookup_table`, so that the page gives the overview and the code the details.

- 2026-12-24: the `pd.factorize` path of `_group_labels` counts its instance indices with
  `_count_kernel`, four copies in numba, instead of `np.bincount`, which counted runs into one array
  too: 11.6 of the 21 ms of the path on a chunk of 2048² pixels of cells. The counts are the same,
  int64 as with `np.bincount`, as this path also takes blocks of `2**31` pixels or more; the copies
  take 32 bytes per label present. The numpy engine keeps `np.bincount`. The count takes 0.5, 2.0
  and 8.1 ms instead of 2.8, 11.7 and 46.1 on chunks of cells of 1024², 2048² and 4096² pixels, and
  the path 2.8, 11.4 and 45.4 ms instead of 5.1, 21.0 and 83.4; 12.5 instead of 17.5 ms for 20
  pixel clusters in a uint64 mask of 2048². `test_group_labels_counts_runs_and_a_remainder` also
  runs through `pd.factorize`, with sparse int64 and uint64 labels; the grouping tests pass.

  With the faster path, the limit of 32 bytes per pixel in `_use_lookup_table` was measured again,
  with the numba engine: chunks of cells, dense (cells of 20² pixels) or sparse (one cell in 100),
  their labels shifted so that the table takes 2 to 32 bytes per pixel, timed one chunk at a time
  and 8 chunks on 8 threads, as Dask runs tasks. Per chunk of 2048² pixels, dense cells (the other
  sizes and the sparse cells give the same ratios):

  | Table, bytes per pixel | 1 thread: table | `pd.factorize` | 8 threads: table | `pd.factorize` |
  | ---------------------- | --------------- | -------------- | ---------------- | -------------- |
  | 2                      | 5.1 ms          | 11.6 ms        | 1.2 ms           | 1.9 ms         |
  | 8                      | 6.7 ms          | 11.8 ms        | 1.5 ms           | 2.3 ms         |
  | 16                     | 8.9 ms          | 12.0 ms        | 2.0 ms           | 1.9 ms         |
  | 24                     | 11.4 ms         | 12.0 ms        | 2.5 ms           | 1.9 ms         |
  | 32                     | 12.7 ms         | 11.8 ms        | 3.0 ms           | 2.0 ms         |

  The table costs time in proportion to its size, `pd.factorize` does not, and `pd.factorize`
  releases the GIL too: on 8 threads it gains 6 times, the table 4 to 4.5 times. At the limit of 32
  bytes per pixel the table is as fast on one thread and 1.5 times slower on 8, while it needs 40
  bytes per pixel with `instance_index`, against 16 to 20. On 8 threads the two break even at 12 to
  16 bytes per pixel; at 8 the table is still 1.2 to 1.5 times as fast on 8 threads and 1.7 to 1.8
  times on one, and never needs more memory than `pd.factorize`. The 8 MiB floor costs at most
  0.5 ms per block: at 8 MiB, the table takes 0.5 ms on blocks of 24² to 256² pixels, where
  `pd.factorize` takes 0.01 to 0.19 ms. The limit is now 8 bytes per pixel, with the floor kept.
  With the numpy engine, the table is 1.1 to 1.2 times as fast as `pd.factorize` at 8 bytes per
  pixel and 1.3 times slower at 32, on chunks of 1024² and 2048² pixels, so the limit suits both
  engines. The `_use_lookup_table` docstring gives the new reasoning and examples, among them a
  chunk of 2048² pixels with labels up to 5 million, which now goes through `pd.factorize`;
  `test_use_lookup_table_limits`, the note in step 1 of `docs/development/moments.md` and the
  decision above say 8 bytes per pixel.

- 2026-12-24: the grouping changes of the entries above, checked on a real dataset: a Xenium
  region of 37,631 × 54,089 pixels (2 G pixels), a uint32 cell mask with 407,124 cells in 1,961
  chunks of 1024² pixels, and an image of 4 uint16 channels. The chunks are 81% background in the
  median and hold 166 labels in the median, 938 at most. With chunks of 1024² pixels, both limits
  come down to the 8 MiB floor, labels up to 524,288, so every chunk uses the table under the old
  limit and the new one; the limit matters for slides of about 524,288 to 2.1 million cells, which
  the old limit grouped with the table and the new one with `pd.factorize`. To time that case, the
  same chunks were also run with every cell label shifted up by 1.6 million, which takes the table
  to about 31 bytes per pixel. Per chunk, on one thread, over the 1,683 chunks with cells (median
  per chunk):

  | Method                                  | Labels as they are, table about 6 B/px | Shifted, table about 31 B/px |
  | --------------------------------------- | -------------------------------------- | ---------------------------- |
  | Table, one array (before)               | 2.85 ms                                | 3.93 ms                      |
  | Table, four copies (now)                | 1.42 ms                                | 2.90 ms                      |
  | `pd.factorize` + `np.bincount` (before) | 5.63 ms                                | 5.62 ms                      |
  | `pd.factorize` + `_count_kernel` (now)  | 3.16 ms                                | 3.14 ms                      |

  `MomentAggregator` end to end on the whole dataset, 12 threads, each configuration in a process
  of its own, two runs each: wall time and peak RSS. Before is the one-array kernel, `np.bincount`
  and 32 bytes per pixel; 32 B/px is the code of now with the old limit.

  | Statistics, labels                           | Before                   | 32 B/px                  | Now (8 B/px)             |
  | -------------------------------------------- | ------------------------ | ------------------------ | ------------------------ |
  | count and center of mass, as they are        | 2.6–2.7 s, 0.60–0.63 GiB | as now                   | 2.5–2.6 s, 0.62–0.65 GiB |
  | mean and variance of 4 channels, as they are | 8.1–8.2 s, 0.78–0.79 GiB | as now                   | 8.0 s, 0.77 GiB          |
  | count and center of mass, shifted            | 3.3–3.4 s, 0.87–1.01 GiB | 3.4 s, 1.31–1.40 GiB     | 3.4 s, 0.75–0.76 GiB     |
  | mean and variance of 4 channels, shifted     | 9.3–9.4 s, 0.88–0.92 GiB | 8.7–8.8 s, 0.97–1.14 GiB | 8.9–9.0 s, 0.79–0.82 GiB |

  End to end, reading and decompressing the data take most of the time, so the faster kernels save
  1 to 5%. The lower limit is about memory, not speed: for chunks that would need a large table, it
  lowers the peak by 20 to 45% and costs 0 to 2% of the time, less than the 1.5 times on 8 threads
  that the synthetic chunks above gave at 32 bytes per pixel. At the old limit, the one-array kernel
  peaked lower than the four copies: the entries it never wrote, of the `np.empty` lookup and of
  absent ids, stayed unallocated pages, while the four copies use all 16 bytes per id. At the new
  limit, a table takes at most 8 MiB per chunk of 1024² pixels.

- 2026-12-24: `DistributionAggregator` on the real dataset of the entry above, 4 channels, 12
  threads, each run in a process of its own. For a uint16 image with 407,124 cells, pass 1 of the
  histograms would need 107 GB per channel, so `"auto"` of
  [Histograms instead of tiles](#histograms-instead-of-tiles-for-images-of-32-bits-or-less) takes
  the tiles: cells run on the tiles. The plan has 1,677 tiles of 186 owned cells in the median (871
  at most); the largest tile is 1.18 times a chunk, as the largest cell has 14,535 pixels, but 1,085
  tiles (65%) reach into all 8 neighbouring chunks, so their tasks receive 9 whole blocks per
  channel. Two runs each, wall time and peak RSS:

  | Statistics                         | Time        | Peak RSS    |
  | ---------------------------------- | ----------- | ----------- |
  | median                             | 27.8–29.9 s | 7.5–7.6 GiB |
  | median, q0.1, q0.9, IQR and MAD    | 29.0–29.4 s | 7.2–7.8 GiB |
  | `MomentAggregator`, mean, variance | 8.0 s       | 0.77 GiB    |

  The medians of three random cells equal `np.median` of their pixels, in all 4 channels. All four
  statistics cost what the median costs, as they come from one sort. Of a median run: the
  bounding-box pass 4.4 s, building the graph of 38,316 tasks 3.5 s, Dask's graph optimization in
  `compute` about 9.5 s (the compute takes 14.3 s instead of 23.8 s with `optimize_graph=False`),
  and the tasks 14 s, of whose thread time reading the blocks takes 50%, the statistics 34% and the
  grouping 15%. So a third of the run is overhead of the graph, likely of its shape: 6,708
  `from_delayed` arrays joined by `da.concatenate`. Memory stays at 4.5 to 6.5 GiB for most of the
  run, with or without the optimization, ten times `MomentAggregator`. The grouped tiles are not
  the cause: at most 4 wait for their statistics tasks at any time.

  What holds the memory, median, peak RSS of one process per run:

  | Image                                   | Peak RSS    | Time        |
  | --------------------------------------- | ----------- | ----------- |
  | 4 channels, full width (53 chunks)      | 6.2–7.3 GiB | 28.2–28.9 s |
  | 1 channel, full width                   | 4.4 GiB     | 11.8–13.6 s |
  | 4 channels, half width (27 chunks)      | 3.7 GiB     | 14.3–14.8 s |
  | 4 channels, half height (19 chunk rows) | 3.6–3.8 GiB | 14.5–15.0 s |

  The bounding-box pass peaks at 0.81 to 0.86 GiB; the rest is the tiles. The peak halves with the
  width and with the height alike, and grows by less than the channels. The task profile says why: a
  block is in memory from its read to the end of the last task that needs it, and at the peak Dask
  holds 541 mask blocks (2.1 GiB) and 2,172 image blocks (4.2 GiB), 4 channels of the same chunks.
  Most blocks are released 0.8 s after their read, but some wait up to 11 s. Grouped tiles are held
  for 0.1 s at most.

  The held blocks do not form a band across the width. Mapped by chunk position at the peak, they
  lie on the border between the tiles that have finished and those still waiting, and Dask's order
  finishes the tiles in patches, not row by row: by the peak, it has finished a band of rows 16 to 22,
  a strip of 3 columns over rows 4 to 12, a part of rows 2 and 3, and scattered patches in rows 23 to 36. That border runs along every patch, so it is 541 chunks long, 28% of the 1,961 chunks; a sweep
  row by row would hold about 2 rows, some 106 chunks. 2,553 of the 2,713 held blocks wait for a tile
  in the next row of chunks, and the other 160 for a tile in their own row: they are held for
  neighbours, as a block is needed by up to 9 tiles, which Dask's order does not run close together.
  With half the width or half the height the peak is the same, so it follows the number of chunks,
  not the width; whether it stays in proportion for larger slides has not been measured. The
  remedies to compare: passing each task the pieces it needs instead of whole blocks (under
  [Out of scope](#out-of-scope)), so that a block is released once its pieces are cut and the border
  holds small pieces; or computing the tiles in bands of rows of chunks, each a `dask.compute` of
  its own, which bounds the blocks held to a band and reads the blocks at the border of two bands
  twice.

- 2026-12-24: both remedies of the entry above, prototyped in a scratch script on the same dataset:
  median of the 4 channels, 12 threads, two runs per variant, each in a process of its own; the
  times include the 4.4 s of the bounding-box pass. Every variant reuses `_group_tile` and
  `_tile_statistics` as they are, and its medians equal those of `aggregate_stats`.

  | Variant                                      | Computes | Time        | Peak RSS      |
  | -------------------------------------------- | -------- | ----------- | ------------- |
  | `aggregate_stats` today                      | 1        | 29.2–30.0 s | 6.3–7.2 GiB   |
  | the same tasks, as a list of delayed results | 1        | 22.4–23.2 s | 3.8–3.9 GiB   |
  | bands of 1 row of chunks, each such a list   | 37       | 27.7–31.0 s | 1.15–1.16 GiB |
  | bands of 2 rows                              | 19       | 23.3–23.7 s | 1.23–1.34 GiB |
  | bands of 4 rows                              | 10       | 21.0–21.9 s | 1.62–1.71 GiB |
  | bands of 8 rows                              | 5        | 21.5–21.7 s | 2.31–2.32 GiB |
  | pieces, one list                             | 1        | 30.1–32.5 s | 2.26–2.63 GiB |

  The list has no `from_delayed` arrays and no `da.concatenate`, so `dask.compute` does not optimize
  an array graph, and it holds fewer blocks: 7 s and about 3 GiB less, with the same tasks (why it
  holds fewer, and that it does not on a cluster: see the entries of 2026-12-25 and 2026-12-26). A
  band is the tiles owned by consecutive rows of chunks along y, computed as such a list, one
  `dask.compute` per band, so no block waits for a tile of a later band; the next band reads the
  blocks next to it again. The memory grows with the rows per band. From 2 rows up, reading those
  blocks again costs less than the list saves; with 1 row, every block is read three times, which
  costs more. Pieces: one task per block cuts copies of the pieces its neighbouring tiles need, and
  the tile its chunk owns gets the whole block, all in one list. That halves the memory of the list
  but adds 8 to 9 s, for 8,570 more tasks and their copies, and a block whose own tile still waits
  is held whole, as expected. Bands of 4 rows, 212 chunks, were the fastest, with a quarter of the
  memory of today. They were proposed in a section of their own, which
  [Tiles as one graph layer, with pieces](#tiles-as-one-graph-layer-with-pieces) replaced on
  2026-12-26. Not measured: bands along x, wider images, more channels, other masks than cells, and
  tiles that reach more than one row beyond their chunk.

- 2026-12-25: the bands reviewed against Dask's best practices, after the concern that a loop of
  `dask.compute` calls over plain lists is a Dask anti-pattern, tuned on a laptop. The prototypes of
  the entry above, on a `LocalCluster` of 4 worker processes × 3 threads, 7 GiB each, on the same
  machine: wall time, the peak of the summed memory of the workers (`MemorySampler`), and the bytes
  the workers sent each other. Two runs each, one for `MomentAggregator`; no spilling to disk, and
  the medians equal to those of `aggregate_stats` in every run:

  | Variant                                      | Time        | Memory of the workers | Sent between workers |
  | -------------------------------------------- | ----------- | --------------------- | -------------------- |
  | `aggregate_stats` today                      | 43.7–45.9 s | 8.2–8.7 GiB           | 45.9 GiB             |
  | the same tasks, as a list of delayed results | 31.8–34.8 s | 6.9–8.3 GiB           | 44.3–45.2 GiB        |
  | bands of 4 rows, 10 computes                 | 35.4–40.7 s | 3.5–3.6 GiB           | 50.4–51.0 GiB        |
  | pieces, one list                             | 44.1–46.5 s | 4.5–4.7 GiB           | 17.5–18.1 GiB        |
  | `MomentAggregator`, mean and variance        | 16.8 s      | 2.0 GiB               | 13.6 GiB             |

  On the cluster, the list keeps its time gain but loses most of its memory gain. The bands bound
  the memory but are slower than the list and send the most, as each band reads and sends the
  blocks at its border again. Whole blocks send twice the 22.7 GiB of the dataset: the reads land
  on any worker, and a tile needs up to 9 blocks per channel. Pieces send 2.6 times less.
  `MomentAggregator` sends 13.6 GiB too, as the mask and the image block of a chunk are read by
  separate tasks, often on different workers; not looked into.

  An independent review, with a small copy of the graph: the chunk grid of the dataset with chunks
  of 32 pixels, the real task functions, 12 threads. One `dask.compute` of a list is the idiom of
  Dask's best practices, but one per band is what they advise against. The time the list saves
  comes from the number of graph layers, one per `dask.delayed` call and per `from_delayed`, which
  one layer in one array saves too: building and optimizing took 0.2 s instead of 13 s in the copy.
  The memory the list saves with threads comes from leaving out the final task that gathers the
  array, together with the threaded scheduler running the most recently readied task first, not
  from Dask's order, as the entry above said. The review ranked the whole blocks as the largest
  cost on a cluster, and proposed one graph layer, pieces, and ordering hints in one graph instead
  of bands.

- 2026-12-26: one graph layer and pieces, prototyped in the scratch scripts of the entries above:
  the tasks of today, and those of the pieces, in one graph layer of one dask array, computed as
  the array or as its chunks. The chunks were computed in two ways, which held the same:
  `dask.compute(*stats.to_delayed().ravel())`, and the chunk keys with the scheduler's `get`. The
  medians equal those of `aggregate_stats` in every run; the times include the bounding-box pass.
  One run each for today and the list with threads, one for today on the cluster, two to four for
  the others:

  | Variant                            | Threads: time | Threads: peak RSS | Cluster: time | Cluster: memory of the workers | Cluster: sent between workers |
  | ---------------------------------- | ------------- | ----------------- | ------------- | ------------------------------ | ----------------------------- |
  | `aggregate_stats` today            | 26.4 s        | 5.85 GiB          | 38.1 s        | 8.86 GiB                       | 46.4 GiB                      |
  | the same tasks, as a list          | 21.5 s        | 3.96 GiB          |               |                                |                               |
  | one layer                          | 15.4–17.4 s   | 6.20–6.70 GiB     | 24.1–26.9 s   | 8.1–11.8 GiB                   | 45.1–45.4 GiB                 |
  | one layer, chunks computed         | 14.8–15.9 s   | 3.68–3.72 GiB     | 24.5–25.8 s   | 8.2–8.3 GiB                    | 44.3 GiB                      |
  | one layer, pieces                  | 16.0–16.1 s   | 3.49–3.56 GiB     | 23.8–25.4 s   | 6.1–6.2 GiB                    | 17.5–17.9 GiB                 |
  | one layer, pieces, chunks computed | 15.9–18.2 s   | 2.17–2.18 GiB     | 25.4–26.3 s   | 4.5–4.6 GiB                    | 17.5–18.2 GiB                 |

  The graph is built in 0.1 to 0.3 s. Built in one layer, the pieces no longer cost time: the 8 to
  9 s they added on 2026-12-24 were the overhead of their `dask.delayed` calls. Computing the chunks
  instead of the array lowers the memory with pieces, with threads and on the cluster, and with
  whole blocks only with threads; through `to_delayed`, it took about 1 s more with threads than
  the chunk keys directly. With the top half of the dataset (18 of 37 rows of chunks, 230,886
  cells), the peak with threads was 1.63 GiB with pieces and chunks computed, 2.04 GiB with whole
  blocks and chunks computed, and 3.64 GiB today: with pieces it grows by less than the image, but
  it grows. On the dataset, the tile with the largest piece of a block is the tile of the block's
  own chunk for all but 4 of the 1,657 blocks that several tiles read; a cut holds 9% of its block
  in the median, 19% at most; and for the mask and per channel, the tasks receive 2.9 G pixels
  instead of 13.0 G (first logged as 1.9 G, which counted each cut once instead of once per tile
  that receives it; see the last entry). The section Tiles in bands of chunk rows is rewritten as
  [Tiles as one graph layer, with pieces](#tiles-as-one-graph-layer-with-pieces), step 6 of the
  [Implementation order](#implementation-order) points to it, and the pieces leave
  [Out of scope](#out-of-scope).

- 2026-12-26: in [Tiles as one graph layer, with pieces](#tiles-as-one-graph-layer-with-pieces),
  the drawing of today's tasks against the pieces, which showed one of the three changes, is
  replaced by a schematic of what the code builds: the cut plan on the client, the tasks of the one
  graph layer with their keys, the tasks of one tile over two channel chunks, and how each method
  computes; with pseudo code of `plan_cuts`, the layer, the cut task and the compute. Writing it
  out raised five issues. Two became decisions: a guard that passes a block whole to every tile
  when its cut would hold more pixels than the block, as every tile that uses a cut receives the
  whole tuple; and int32 grouping results for tiles of fewer than 2³¹ pixels, as at 16 bytes per
  owned pixel they take 9.2 GiB on the dataset, more than the 7.6 GiB of the mask (0.62 G owned
  pixels, up to 15 MiB per tile; measured in a scratch script). Three went to Open: when a block
  is freed, Dask's planned switch of dask arrays to expressions, under which `da.Array` no longer
  takes a graph, and the number of tasks with many channel chunks. The Code and Tests tasks
  follow the two decisions, and the timing task measures the share of the grouping results in
  the bytes sent between workers.
- 2026-12-26: in [Tiles as one graph layer, with pieces](#tiles-as-one-graph-layer-with-pieces),
  the changes restructured, as it was not clear what the code does today, what changes and what
  that fixes, and "cut task" was used long before it was defined. The three changes become four,
  each with Today, Proposed and Fixes and a small schematic: one graph layer; cut tasks, defined
  where they first appear, with the strip picture and the table of what each task receives today
  and with the cuts, moved there from below the schematic of what the code builds; computing the
  chunks of the array; and the grouping results in int32, which was only a decision before. The
  list of today's three costs is removed, as the Today parts of changes 1 and 2 hold it; the bands
  follow the changes, as not taken; and the results table says that it measures changes 1 to 3.
- 2026-12-26: the int32 grouping results and the guard, prototyped in a scratch script that
  follows the pseudo code of
  [Tiles as one graph layer, with pieces](#tiles-as-one-graph-layer-with-pieces): one graph layer,
  the tile with the largest piece of a block receiving it whole, the chunks computed; with or
  without the guard, in int64 or int32. Medians equal to those of today in every run. On the
  dataset, median of the 4 channels, the guard never applies:

  | Variant | Threads: time | Threads: peak RSS | Cluster: time | Cluster: memory of the workers | Cluster: sent between workers | Of which grouping results |
  | ------- | ------------- | ----------------- | ------------- | ------------------------------ | ----------------------------- | ------------------------- |
  | int64   | 16.2–17.1 s   | 1.99–2.17 GiB     | 25.4–29.0 s   | 4.76–4.87 GiB                  | 18.2–18.6 GiB                 | 4.5–4.9 GiB, 1,546 sent   |
  | int32   | 16.2–16.4 s   | 2.13–2.27 GiB     | 25.5–28.2 s   | 4.45–4.68 GiB                  | 16.9–17.1 GiB                 | 4.8–4.9 GiB, 2,238 sent   |

  Two to four runs each; the sent counts are from one run each, with the transfer log of the
  workers kept whole. With threads int32 changes nothing; on the cluster it sends 7 to 8% less and
  holds 0.1 to 0.4 GiB less, but the grouping results send as much as before, as more of them
  travel: the scheduler runs a task where most of its input bytes are, and in int32 the grouping
  result draws a statistics task less than the whole image block does, so fewer image blocks
  travel (3,185 instead of 3,754) and more grouping results. Of the 18.2 GiB sent in int64: whole
  image blocks 7.4 GiB, grouping results 4.5 to 4.9, image cuts 2.9, whole mask blocks 1.8 to 2.0
  and mask cuts 1.45. The largest-piece rule measures as the own-chunk rule of the entry above.

  The guard, on a crop of 2048² pixels from the middle of the dataset (1,878 cells), rechunked to
  64² and to 32² pixels, where the cells are large for the chunks. The mask pixels the tasks
  receive, counting the whole cut for every tile that uses it:

  | Chunks | Without the guard                                                  | With the guard             | Whole blocks, today |
  | ------ | ------------------------------------------------------------------ | -------------------------- | ------------------- |
  | 64²    | 17.3 M; 190 of 1,024 blocks send more than whole, up to 1.61 times | 16.7 M; none (190 guarded) | 21.4 M              |
  | 32²    | 10.7 M; 468 of 4,096 blocks send more than whole, up to 1.79 times | 10.4 M; none (468 guarded) | 13.6 M              |

  On the 64² crop, with threads and on the cluster, the medians with the guard equal those of
  `aggregate_stats` today on the same crop; the crop is too small to show a difference in time,
  memory or traffic (0.25 GiB sent in all). Counting the cuts this way also corrects the pixels the
  tasks receive on the dataset: 2.9 G per channel and for the mask, not 1.9 G. The spec is
  updated: change 2 with the 2.9 G and the guard, change 4 and its decision with the measured
  effect of int32, the decision on the guard with the crop, and a new Open item on where the
  traffic between workers goes, with two remedies not prototyped: one task per tile for the
  grouping and every channel chunk, and placing the tasks of a tile together.

- 2026-12-26: in [Tiles as one graph layer, with pieces](#tiles-as-one-graph-layer-with-pieces),
  the guard confirmed, the first of its decisions: it costs a comparison in the cut plan and
  reuses the path of the block whole, and it keeps every block from sending more than today. Two
  drawings under it show one block that three tiles reach into: with cells small for the chunks,
  the cut holds strips, 10% of the block, and is kept; with cells large for the chunks, the pieces
  overlap, the cut holds 140% of the block, and every tile receives the block whole, as today. In
  change 2, the table of what each task receives switched halfway from one tile to one block, with
  a row for tile 0, which the drawing did not show. It is split in two, what the tasks of tile 1
  receive and who receives mask block 0, with a line under the drawing for tiles 0 and 2. Its
  rows now say that a tile receives the whole cut and takes its strip from it, and the paragraph
  below keeps only that tiles 1 and 2 have the largest pieces of their own blocks.
- 2026-12-26: in [Tiles as one graph layer, with pieces](#tiles-as-one-graph-layer-with-pieces),
  the int32 grouping results confirmed, the second of its decisions: a cast and a small helper
  for the dtype, int64 kept for tiles of 2³¹ pixels or more, for 7 to 8% less sent between the
  workers of a cluster. Its code task said that `sort_by_instance` would compile once more for
  int32 indices; it does not, as it converts the index to uint64 in NumPy before its numba sort,
  and `_tile_statistics` indexes the image with the positions in NumPy, so both take int32 as
  they are. The prototype ran them unchanged on int32 grouping results, with equal medians.
- 2026-12-27: a second independent review of
  [Tiles as one graph layer, with pieces](#tiles-as-one-graph-layer-with-pieces), before
  implementation, by an agent given the code, the section and the installed Dask, but not this
  Log. It found no error in the cut plan: results bitwise equal to those of today's
  `_build_graph` in 2D and 3D, with the image chunked differently from the mask, two channel
  chunks, `depth` 0 and 3, an `index` subset, float32 with NaN, a bar across many chunks, chunks
  that own nothing, exact ties and a chunk of size 0, with and without the guard, in int32 and
  int64. The one layer works with culling, `persist`, `to_delayed`, `da.store` and `to_zarr`, and
  is the construct that fits: `blockwise` and `map_blocks` cannot give each tile its own blocks,
  and `map_overlap` needs one depth. Its findings, taken into the section: the task names of the
  prototype, from a `tokenize` that left out `index`, `nan_policy` and `depth`, collided, and two
  arrays computed together got each other's values, so a decision gives them a `uuid4`, with a
  test; `dask.compute(*stats.to_delayed().ravel())` takes a time that grows with the square of
  the number of chunks, so change 3 uses `persist().compute()`; in Dask's order the memory held
  grows with the area of the image, so the decision of no ordering hints is back in Open, with
  the review's table, and the timing task adds an image twice as tall; the cluster numbers are a
  favourable case, said above the results table, and the timing task measures the bytes sent as
  a share of those received, with 2 and 4 workers, and the peak of each worker; the guard
  compares with "as many or more"; today's code already needs the old mode of dask arrays, as it
  uses `to_delayed`; the statistics tasks receive `owned_ids` only under `"raise"`, as the graph
  can pass the 10 MB at which a distributed scheduler warns; the test that calls `_group_tile`
  follows its new arguments; and two questions in Open, on skipping image cuts with many channel
  chunks and on suggesting `persist()` for `aggregate_stats_lazy`. Not taken into the section:
  Dask estimates the bytes of a tuple of more than 10 items from a sample of 10
  (`dask/sizeof.py`), so those of large cuts are estimates, which only steer where tasks run; and
  the oldest Dask that Harpy's dependencies allow, 2025.12.0 through spatialdata 0.7.3 and
  ome-zarr 0.14.0, has `dask.task_spec`, while Harpy declares no Dask bound of its own: whether
  to add `dask>=2025.12.0` is to decide.

  The time of computing many chunks, on trivial chunks with threads (script of the review, rerun):

  | Chunks | `dask.compute(*chunks)` | `x.compute()` | `x.persist().compute()` |
  | ------ | ----------------------- | ------------- | ----------------------- |
  | 13,416 | 2.4 s                   | 0.6 s         | 0.8 s                   |
  | 26,832 | 8.0 s                   | 1.1 s         | 1.4 s                   |
  | 53,664 | 29.2 s                  |               | 3.0 s                   |

  On the dataset, the prototype with the four changes, two runs of each, alternating; medians
  equal in every run:

  | Computed with                | Threads: time | Threads: peak RSS | Cluster: time | Cluster: memory of the workers | Cluster: sent between workers |
  | ---------------------------- | ------------- | ----------------- | ------------- | ------------------------------ | ----------------------------- |
  | `dask.compute` of the chunks | 18.7, 19.3 s  | 2.15, 2.05 GiB    | 25.9, 25.4 s  | 4.01, 3.90 GiB                 | 16.97, 16.89 GiB              |
  | `persist().compute()`        | 17.4, 17.4 s  | 2.06, 1.92 GiB    | 25.2, 26.1 s  | 3.89, 3.78 GiB                 | 16.80, 16.89 GiB              |

  The same on the dataset, within the spread of the runs. The cluster held 3.8 to 4.0 GiB in this
  session, against 4.5 to 4.7 GiB for the same variant in the entry of the int32 prototype.

- 2026-12-27: `pyproject.toml` requires `dask>=2025.12.0` itself, as the code will import
  `dask.task_spec`; the oldest Dask that spatialdata 0.7.3 and ome-zarr 0.14.0 allow already was
  2025.12.0, and it has `dask.task_spec`, so the code task of that check is done. `uv.lock` is not
  updated: it lists the dependencies of the project, and `uv lock` is left to the maintainer; the
  locked dask 2026.11.0 meets the bound.
- 2026-12-27: in [Tiles as one graph layer, with pieces](#tiles-as-one-graph-layer-with-pieces),
  `persist().compute()` in `aggregate_stats` confirmed, after asking whether it is a workaround.
  It is one, as is `dask.compute(*stats.to_delayed().ravel())`: both leave out the task that
  `compute()` adds to gather the chunks, around which Dask orders the whole graph. The number of
  chunks that makes the second slow is not unusual: tiles × channel chunks, with one channel per
  chunk as in multiplex images, about 67,000 for 40 channels on an image the size of the
  dataset. `stats.compute()`, the plain form, held 1.4 to 1.6 times as much. Taken, as the gain
  costs one line and never correctness: should Dask's order change, it falls back to the
  results and the memory of `stats.compute()`. The decision now holds the code comment that says
  so, and Tests a test of the shape of the graph, `test_aggregate_stats_without_final_task`: a
  scheduler that records each call finds that the statistics tasks run with their chunks as the
  outputs and no task over all of them. Checked in a scratch script on a toy array of 12 chunks:
  with `compute()` one call asks for 1 key, of a task over all 12 chunks; with
  `persist().compute()` one call asks for the 12 chunks, without such a task, and a second joins
  them. The scheduler receives an expression, not a dict, whose graph `__dask_graph__()` gives.
- 2026-12-28: in [Tiles as one graph layer, with pieces](#tiles-as-one-graph-layer-with-pieces),
  the remaining decisions confirmed on 2026-12-27 (one layer of `dask.task_spec` tasks, task
  names from a `uuid4`, the cut tasks, the forms not taken for the pieces, `aggregate_stats_lazy`
  as today and `depth`), and the first code task done: the cut plan in `_layout.py`, with its
  tests. `plan_cuts(tiles, chunks)` returns a `BlockPlan` per block that a tile overlaps, keyed by
  its chunk index: `whole`, the tiles that receive the block whole, and `cut`, per other tile the
  slices of its piece, which the cut task will return keyed by tile. It was first written per
  tile, as a `CutPlan` of pieces, each `None` for a whole block or its position in a tuple that
  the cut returned; that was hard to follow, and a plan per block says what happens to each
  read, which is what the graph decides. The tests are the row of three chunks of change 2, with
  a cut and with the guard at exactly as many pixels; a tie in a chunk that owns no instance; and
  the plans of synthetic masks in 2D and 3D, where every tile that needs a block is in `whole`
  or a key of `cut`. Those first expected the guard only with chunks of 8 × 8 pixels; it also
  applies with chunks of 40 × 50 in 2D and 2 × 30 × 40 in 3D, where tiles of bars and rings
  overlap, so the test asks for it in each case. `test_distribution.py`: 27 passed. The
  docstrings went through several rounds: the module docstring explains the cuts in three parts,
  the problem, the remedy and what it solves, followed by the guard and its drawing of large
  cells; the docstring of `BlockPlan` holds the worked example, the row of three chunks with each
  tile drawn over its columns, as the module docstring had a second copy of it that disagreed on
  the cut of the middle block. It also says why the plan is per block, how to read one, and that
  a tile is numbered by its position in plan order, not by its chunk: the two agree in the
  example but not in general, as a chunk that owns no instance has no tile. `plan_cuts`, run on
  the tiles of the drawing, gives the plans it shows.
- 2026-12-28: one term, chunk, for both the place in the grid of an array and the NumPy array a
  task receives for it. The terms of the tiles had a chunk for the place, named by its index and
  known before anything is read, and a block for its data; `plan_cuts` took `chunks` and planned
  per block, and its code named a chunk index `block` and a slice within the chunk `in_block`,
  where `tile_pieces` and `assemble_tile` said chunk index and `in_chunk`. The distinction needs
  no word of its own, as the context always says which is meant, and Dask does not keep it either:
  `map_blocks` passes a `block_id` that its `block_info` calls `chunk-location`. Chunk, not block:
  the glossaries of `aggregation.md` and `moments.md` define only Chunk and already use it for the
  data; owner chunk, the `chunk_y` and `chunk_x` of `instance_table`, `X.chunks` and Zarr say
  chunk; and `aggregation.md` calls the result of a statistics task a block. `BlockPlan` is now
  `ChunkPlan`, a plan per chunk next to the `TilePlan` per tile; `_block_instance_boxes` is
  `_chunk_instance_boxes`; and the arguments that hold NumPy arrays are named `arrays` in
  `assemble_tile`, `_group_tile` and `_tile_statistics`, as `chunks` stays the layout of an array,
  as in Dask. Changed in `_layout.py`, `distribution/_aggregator.py`, `_partials.py` (whose
  `_group_labels` now takes `mask_chunk`, passed by position by every caller), the tests of the
  cut plan, and the tiles section of this spec, about 140 uses; the Log keeps block as written.
  `test_distribution.py`, `test_moments.py` and `test_reference.py`: 175 passed. Then also in
  `moments/_aggregator.py`, which called `_group_labels` with a `mask_block` and named its
  arguments per block in functions named per chunk: `delayed_mask` and `delayed_image` for the
  results of `to_delayed`, `_chunk_partial(mask_chunk, ..., *image_chunks)` and
  `_chunk_image_stats(group, image_chunk, ...)`, both called by position; and in
  `test_moments.py`, whose `record` follows `_chunk_partial`. `test_moments.py`: 52 passed. Not
  changed: the glossaries, which define a chunk as "a block of the mask" in plain words; and
  `storage.md`, whose Block and Stored chunk tell a Dask piece from a Zarr one.
- 2026-12-28: the module docstring of `_layout.py` says in words what `tile_pieces` gives for a
  piece: which chunk it comes from, where it lies within that chunk and where it goes within the
  tile. It wrote the tuple out in the sentence, "(chunk index, slice within the chunk, slice
  within the tile)", and then named its slices by position, "the first slice of each chunk" and
  "at the second", which sent the reader back to count and read as if a chunk had several
  slices. The three phrases match the columns of the table of the example below it; the order of
  the tuple stays where code needs it, in the comment of the `Piece` alias and in the docstring
  of `tile_pieces`.
- 2026-12-28: tests for what the module docstring of `_layout.py` claims of the cuts. The tests of
  the cut plan checked its rule, who receives a chunk whole and what its cut holds, not what that
  gives. "The problem" says that every chunk goes whole to every tile that reaches into it; "What
  it solves", that a chunk is held only until its cut and one tile have run, and that the other
  tiles receive copies of their strips. Added to `test_distribution.py`, from the plan alone: the
  pixels the tasks receive per chunk, whole to every tile against the plan, where every tile that
  uses a cut receives all of it. In the row of three chunks, chunk 1 sends 40 pixels against 48
  with the cut, and 48 against 48 under the guard; on the synthetic masks, in 2D and 3D and with
  chunks of 8 × 8 pixels, a chunk with a cut sends fewer, one without as many, and the mask fewer
  in all. This also checks the claim of the guard decision that no tile receives more from a
  chunk than today, which no test checked. 11 tests of the cut plan passed. Added to Tests, for
  the step of `_aggregator.py`: the graph shows the rest, as the read task of a chunk has only its
  cut task and the tiles in `whole` as dependents, the other tiles depend on the cut, and the cut
  returns copies that share no memory with the chunk. Not planned: a test of the release at run
  time, which would test Dask's own counting through an internal of the local scheduler.
- 2026-12-28: the grouping results in int32, change 4 of
  [Tiles as one graph layer, with pieces](#tiles-as-one-graph-layer-with-pieces), the second step
  of its order after the cut plan. `_index_dtype(n_pixels)` in `_aggregator.py` gives int32 below
  2³¹ pixels and int64 from 2³¹ on; `_group_tile` casts `pixel_positions` and `instance_index` to
  it after `np.flatnonzero`, and the counts stay `np.intp`. The instance index fits wherever the
  positions do, as the owned ids come from the boxes of the mask and the tile covers their boxes,
  so each owned instance has a pixel in the tile. The type hints of the result of `_group_tile`
  and of `group` in `_tile_statistics` say `np.signedinteger` instead of `np.intp`; nothing else
  changes, as `sort_by_instance` converts the index to uint64 before its radix sort and its
  `np.lexsort` path takes int32 too. New test `test_index_dtype_switches_to_int64_at_2_31_pixels`,
  at 1, 2³¹ − 1, 2³¹ and 2⁴⁰ pixels; `test_group_tile_finds_the_owned_pixels` checks that a small
  tile returns int32. The int64 path of `_group_tile` itself is not tested, as it needs a tile of
  2³¹ pixels. `test_distribution.py` and `test_reference.py` (132) pass. The class Notes still
  give the 20 to 30 bytes per owned pixel of a statistics task and the 21 bytes per tile pixel of
  the grouping task, measured with int64 results: a statistics task now receives 8 bytes per owned
  pixel of grouping results instead of 16, and the grouping task holds up to 4 bytes per owned
  pixel more while it casts. Both figures are to be measured again with the class Notes task of
  the step of `_aggregator.py`, which rewrites that paragraph.
- 2026-12-28: the step of `_aggregator.py` of
  [Tiles as one graph layer, with pieces](#tiles-as-one-graph-layer-with-pieces), changes 1 to 3.
  `_build_graph` names its tasks with one uuid4 per call, plans the cuts of the mask and of the
  image with `plan_cuts`, and writes the cut, group and statistics tasks as `Task` and `TaskRef`
  of `dask.task_spec` into one layer, which `_array_from_layer` wraps in one dask array, the one
  function that a switch to dask arrays as expressions changes. `_chunk_key` takes the key of a
  chunk from `__dask_keys__()`, `_cut_tasks` writes the cut tasks of an array, `_cut` copies the
  pieces and returns them keyed by tile, and `_piece_inputs` gives per piece of a tile a
  `TaskRef` to the whole chunk or to its cut. `_group_tile` and `_tile_statistics` take the index
  of their tile first; `_pieces_from_inputs` takes the tile's own copy out of a cut. Unlike the
  `pieces_of` of the pseudo code, which would hand `assemble_tile` the pieces themselves, it
  leaves `assemble_tile` unchanged: the copy of a cut is the piece itself, so its slice within
  the chunk becomes the whole copy. The statistics tasks receive `owned_ids` only under
  `"raise"`, and `None` otherwise; the size of the graph is not measured. `aggregate_stats`
  computes with `persist().compute()`, with the comment of its decision. The comment on the
  chunks as separate arguments of `dask.delayed` went with the calls. New tests in
  `test_distribution.py`: `test_cuts_in_the_graph_of_aggregate_stats_lazy`,
  `test_aggregate_stats_lazy_adds_one_graph_layer`,
  `test_two_arrays_computed_together_keep_their_own_values` (two `nan_policy` values, and two
  `index` subsets with as many tiles) and `test_aggregate_stats_without_final_task`; the test of
  `_group_tile` passes the index of its tile. The graph tests count dependents with
  `dask.core.get_dependencies`, as `da.from_array` stores its chunks as arrays, not tasks.
  `test_distribution.py` and `test_reference.py` (137) pass. Each new test was checked to fail,
  with the code patched in a scratch script: one name for every call (the `index` pair then
  fails with a `ValueError`, as `dask.compute` returned fewer results than arrays), `persist`
  returning the array itself, so that `compute()` runs alone, and every tile receiving its
  chunks whole. Still to do: the class Notes, whose peak-memory paragraph still says that a task
  receives every chunk its tile overlaps, whole; the docs; and the timing task.
- 2026-12-28: the timing task of
  [Tiles as one graph layer, with pieces](#tiles-as-one-graph-layer-with-pieces), with the code of
  the branch, in one session, in scratch scripts that read the dataset only. Medians equal to
  those of `aggregate_stats` before this section in every run; for the variants, the reference
  put together for them. The prototype of the last row of the table of the changes ran in the
  same session, its calls passing the tile index. Times include the bounding-box pass, 4.0 to
  4.7 s on the dataset with threads. Peak RSS is `ru_maxrss` of the process. The cluster is a
  `LocalCluster` of 4 worker processes × 3 threads, 7 GiB each, unless it says 2 workers; its
  memory is that of all workers, sampled every 0.5 s, and the peak per worker the `ru_maxrss` of
  each. Twice as wide and twice as tall: the dataset and a copy of it with its labels shifted
  past the largest id, side by side or one above the other. 16 channels: the 4 repeated. The
  writes rechunk to 2¹⁴ rows, as `to_zarr` needs regular chunks:

  | Variant                                             | Threads: time | Threads: peak RSS | Cluster: time | Cluster: memory of the workers | Cluster: peak per worker | Cluster: sent between workers |
  | --------------------------------------------------- | ------------- | ----------------- | ------------- | ------------------------------ | ------------------------ | ----------------------------- |
  | dataset                                             | 15.7–18.0 s   | 2.04–2.20 GiB     | 24.8–24.9 s   | 4.34–4.63 GiB                  | 1.07–1.20 GiB            | 16.9–17.1 GiB                 |
  | dataset, the prototype                              | 16.0–16.1 s   | 2.14–2.18 GiB     | 25.9–26.1 s   | 4.33–4.56 GiB                  |                          | 17.1–17.3 GiB                 |
  | dataset, 2 workers                                  |               |                   | 35.7–36.7 s   | 3.05–3.08 GiB                  | 1.50–1.58 GiB            | 9.5–9.6 GiB                   |
  | twice as wide                                       | 30.8–32.7 s   | 2.91–2.96 GiB     | 53.6 s        | 5.37 GiB                       | 1.32–1.39 GiB            | 35.6 GiB                      |
  | twice as tall                                       | 30.3–34.1 s   | 2.78–2.83 GiB     | 56.3 s        | 5.03 GiB                       | 1.26–1.35 GiB            | 37.9 GiB                      |
  | 16 channels                                         | 34.0–36.1 s   | 3.14–3.22 GiB     | 60.8 s        | 5.69 GiB                       | 1.41–1.59 GiB            | 48.7 GiB                      |
  | image rechunked to 1536², the mask at 1024²         | 18.7–19.2 s   | 3.73–3.99 GiB     | 28.8 s        | 6.08 GiB                       | 1.50–1.60 GiB            | 36.2 GiB                      |
  | mask and image rechunked to 1536²                   | 18.0–18.6 s   | 3.34–3.38 GiB     |               |                                |                          |                               |
  | `aggregate_stats_lazy`, `compute()`                 | 17.0–17.3 s   | 3.40–3.52 GiB     |               |                                |                          |                               |
  | `aggregate_stats_lazy`, `to_zarr`                   | 17.0–17.5 s   | 3.95–4.34 GiB     | 28.7 s        | 6.56 GiB                       | 1.62–1.68 GiB            | 16.6 GiB                      |
  | `aggregate_stats_lazy`, `persist()`, then `to_zarr` | 17.3–18.4 s   | 2.11–2.16 GiB     | 24.7 s        | 4.24 GiB                       | 1.04–1.08 GiB            | 17.1 GiB                      |

  The branch and the prototype agree within the spread of the runs. The graph is built in 0.25 s
  with threads (0.16 s in the prototype, which planned no cuts of its own for the image), in 0.6
  s for twice the tiles or 16 channels.

  Memory grows less than the image: twice the area holds 2.78 to 2.96 GiB with threads instead of
  2.04 to 2.20, and 5.0 to 5.4 GiB on the cluster instead of 4.3 to 4.6, wide and tall alike, 1.26
  to 1.39 GiB per worker instead of 1.07 to 1.20. These include the memory of the processes
  themselves, about 0.4 GiB with threads; the time doubles. For the first Open item.

  Of the bytes that the tasks of the layer receive, 69.7 GiB on the dataset (39.8 to the
  statistics tasks, 12.9 to the image cut tasks, 10.6 to the group tasks and 6.4 to the mask cut
  tasks, added up per task by a scheduler plugin), 24% travels between 4 workers and 14% between
  two. The second independent review expected about (W − 1)/W, 75% and 50%, with the reads placed
  on any worker; the scheduler places most tasks where their inputs are. Twice as wide or tall
  25 to 27%, with 16 channels 21%, with the image rechunked 25%. Sent on the dataset: whole image
  chunks 6.3 to 6.5 GiB, grouping results 4.6 to 4.7 GiB (27% of all), image cuts 2.9 GiB, whole
  mask chunks 1.5 to 1.6 GiB and mask cuts 1.4 to 1.5 GiB.

  `aggregate_stats_lazy`, for the second Open item: computed with `compute()` the array holds 3.40
  to 3.52 GiB, and written with `to_zarr` 3.95 to 4.34 GiB with threads and 6.56 GiB on the
  cluster; `persist()` before the rechunk holds what `aggregate_stats` holds, 2.11 to 2.16 GiB and
  4.24 GiB, in the same time.

  16 channels, 56,678 tasks: twice the time of 4 channels, 3.14 to 3.22 GiB with threads, 48.7 GiB
  sent on the cluster. The image chunked differently: rechunked to 1536² while the mask stays at
  1024², 3.73 to 3.99 GiB with threads; with the mask rechunked too, 3.34 to 3.38 GiB, so the
  rechunk and the larger chunks account for most of the rise, and the different chunks for 0.4 to
  0.6 GiB. On the cluster its image cuts send 15.2 GiB instead of 2.9, and the rechunk itself
  about 7 GiB; not analysed further.

  The size of the graph: the layer takes 5.6 MiB pickled under `"propagate"` and 5.7 MiB under
  `"raise"`, not the 13 MB estimated in the code task of `owned_ids`: one pickle of the layer
  stores each `owned_ids` array once, as the group task of the tile holds the same array (pickled
  apart, the statistics tasks take 2.1 and 3.7 MiB). Twice as wide 11.3 MiB, and with 16 channels
  12.2 to 12.3 MiB: above the 10 MB at which a distributed scheduler warns of a large graph, which
  it did on those runs, advising to load the data with Dask, which the layer already does; its
  size is the pieces, cut slices and owned ids written into the tasks.

  Per task, for the class Notes, with `tracemalloc` on a tile of 1200² pixels in one piece, as on
  2026-12-23: `_tile_statistics` allocates 21 to 30 bytes per owned pixel, for every request (21
  for uint8, 22 for uint16, 24 for int32 and int64, 25 for float64, 30 for float32), as before,
  and now receives 8 bytes per owned pixel of grouping results instead of 16. `_group_tile` peaks
  at 24.2 bytes per tile pixel instead of 21, with 81% of the pixels owned, for every dtype of the
  mask: the int32 cast copies while the int64 positions and index are alive. It returns 8 bytes
  per owned pixel.

- 2026-12-28: after the timing task, in
  [Tiles as one graph layer, with pieces](#tiles-as-one-graph-layer-with-pieces). Three Open items
  decided: no order for larger images, as twice the area held far less than twice the memory;
  with it, no cut of the largest piece, so the tile with the largest piece keeps receiving the
  chunk whole; and the docstring of `aggregate_stats_lazy` now suggests `persist()` before
  computing or writing, as `compute()` and `to_zarr` held 1.5 to 2 times the memory of
  `aggregate_stats`. Its example persists, rechunks and writes with `to_zarr`, and saves
  `instance_ids` next to the array, as its rows are in tile order. The rechunk gives chunks of
  whole rows, with all channels and statistics, of about 4 MiB, the stored chunks of Harpy's table
  writers (`_STORED_CHUNK_BYTES`); first 2¹⁴ rows, 256 KiB on the dataset. Zarr needs chunks of
  one size; without the rechunk, `to_zarr` of dask 2026.11 warns and rechunks to the largest
  chunk per axis: the rows of the largest tile and one channel. The comment on
  `_STORED_CHUNK_BYTES` in `_storage/_anndata.py` lists the example among the places that state 4
  MiB. The example, run on a small synthetic mask, writes without a warning and reads back the
  values of `aggregate_stats`. `_group_tile` frees `candidate_index` before the int32 casts, so
  that their copies do not add to its peak: 21.0 bytes per tile pixel again, measured as in the
  entry above, instead of 24.2. The size of the graph, 11 to 12 MiB twice as wide or with 16
  channels, above the 10 MB at which a distributed scheduler warns, joins the Open item on the
  number of tasks. `test_distribution.py` and `test_reference.py` (137) pass. Later the same day,
  the example went back to 2¹⁴ rows, with a comment that a chunk takes 64 KiB per channel and
  statistic: the derivation of 4 MiB drew attention from what the example shows, to persist
  before writing. The comment in `_storage/_anndata.py` no longer lists it.

- 2026-12-28: in [Tiles as one graph layer, with pieces](#tiles-as-one-graph-layer-with-pieces),
  the Open item on dask arrays as expressions decided: no support for the mode while it is
  unfinished, and a clear error instead. With the setting `array.query-planning` on, the
  aggregator failed at `to_delayed` in the bounding-box pass. A version for both modes, tried in a
  scratch script, built the bounding-box pass as tasks on the keys of the mask chunks and used
  `from_graph` with the setting on; it gave the medians of NumPy in both modes on a small
  synthetic mask. It was left out: it needs `from_graph` of the private module
  `dask.array._array_expr`, and in dask 2026.11 arrays in the mode also lack `.blocks`, and one
  with unknown chunk sizes fails to compute. `DistributionAggregator.__init__` now raises a
  `NotImplementedError` when `dask.array.array_expr_enabled()`, Dask's public check for other
  libraries, is true. The message says how to turn the setting off before `dask.array` is first
  imported: the environment variable `DASK_ARRAY__QUERY_PLANNING=False`, or `dask.config.set`.
  `test_dask_arrays_as_expressions_raise_a_clear_error` turns the setting on in a process of its
  own, as Dask reads it once per process, and checks the message; it takes about 2.5 s, most of it
  the import of harpy. The docstring of `_array_from_layer` now says in plainer words why the
  function exists, names `compute_instance_boxes` as the other place a switch changes, and adds
  that the aggregator raises until then. `test_distribution.py` and `test_reference.py` (138)
  pass.

- 2026-12-28: the documentation of
  [Tiles as one graph layer, with pieces](#tiles-as-one-graph-layer-with-pieces), which completes
  step 6 of the [Implementation order](#implementation-order). Two of its Open items stay open:
  the number of tasks with many channel chunks, and where the traffic between workers goes.
  - The docstring of `_build_graph` lists the three kinds of task of the layer, cut, group and
    statistics, and says which chunk of the array each statistics task is. Its Examples take the
    row of three chunks of the docstring of `ChunkPlan`: a drawing of the tasks of tile 1 in one
    channel chunk, in three columns, read, cut and the tasks of the tile, with every task a box
    that says what it does, arrows that say what travels, a whole chunk or a copy, and what each
    task returns; and a table of every task of the layer with its inputs, listed from the graph
    of that example built in a scratch script.
  - The class Notes: a paragraph on the pieces, the cuts and the guard, and the peak memory per
    kind of task, with the figures of the timing task (see the code task of the class Notes).
    Later the same day, the Notes were shortened to the tile and the sort, with a link to
    `docs/development/aggregation.md` for the steps and the cuts, which it already describes;
    the peak memory per kind of task stays, as the page refers to the Notes for it. The docstring
    of `aggregate_stats_lazy` no longer calls the bounding-box pass "step 1", as the Notes no
    longer number their steps.
  - `docs/development/aggregation.md`: five terms, with Piece and Cut new and the Tile term
    rewritten; a paragraph "Pieces and cuts", with the row of three chunks drawn as in
    `ChunkPlan`, the guard in words, and why the largest piece is not cut too: it is usually most
    of the chunk, so a copy of it would cost nearly a whole chunk more and free only the pixels
    that no tile needs. The flowchart and the table of steps add the cut plan and the cut tasks
    as steps 4 and 5, so that grouping, statistics and stacking are steps 6 to 8. In the
    walkthrough of the small mask, the tile drawings name their pieces, a and c for tile (0, 0)
    and b for tile (0, 1); steps 4 and 5 show the one cut of that mask, of chunk (0, 1) for tile
    (0, 0), checked with `plan_cuts`, in a table of the pieces and a drawing of the tasks in the
    style of the one in `_build_graph`; steps 6 and 7 refer to the pieces.
  - The module docstring of `_layout.py`, in "The remedy.", says why the largest piece is not cut
    too; the [Limitations](#limitations) bullet on whole chunks follows the cuts.
  - The docstring of `test_cuts_in_the_graph_of_aggregate_stats_lazy` refers to "What it solves"
    in the module docstring of `_layout.py`, and says why the image is chunked differently from
    the mask: with the same chunks, the test would also pass for a graph that cut the image by
    the plans of the mask. A scratch script that planned the image with the chunks of the mask
    made the test fail, with a `KeyError` while building the graph.

  Pre-commit passes on every changed file; the class Notes parse as reStructuredText without
  warnings. The docs were not built with Sphinx, so the mermaid flowchart is not checked
  rendered. No code changed, so no tests ran.

- 2026-12-28: an independent review of `DistributionAggregator` and its developer docs, by two
  reviewers, one for the code and one for the docs. The code of
  [Tiles as one graph layer, with pieces](#tiles-as-one-graph-layer-with-pieces) held up: 13
  configurations equal a brute-force NumPy reference, among them the guard, an image chunked
  differently from the mask, irregular and empty chunks, `depth`, `index` and the lazy path, and
  worker processes give the results of threads. The defects were in older code that feeds the
  tiles, and are fixed:
  - uint64 ids of 2⁶³ or more wrapped to negative values in the int64 table of the bounding-box
    pass, so the ids were not sorted and `index` rejected valid ids. The ids now go back to the
    dtype of the mask before they are sorted.
  - `index` in another dtype than uint64 ids was compared as float64, which cannot tell ids above
    2⁵³ apart, so valid ids were rejected. The search now runs in the dtype of the ids.
    `MomentAggregator` had the same defect and gave count 0 and mean NaN without an error; since
    2026-12-29 both use `find_ids` of the new `harpy/aggregation/_index.py`.
  - The time of the bounding-box pass grew with the square of the number of mask chunks, as it
    computed one `dask.delayed` per chunk. It is now one `map_blocks`: 2.0 s instead of 8.4 s for
    10,000 chunks of 4 × 4 pixels, and 8.0 s instead of 127 s for 40,000.
  - Clear errors for unknown chunk sizes and for an image without channels; an empty mask with
    `index` gives the error for ids not in the mask; `depth` takes a 0-d array.

  In the docs, step 8 was drawn as a task that stacks the results, which no task does; a tile
  inside one chunk was said to be used without a copy, but flattening it copies it; and a task was
  said to receive its own copies of a cut, where it receives all of them. These are corrected, and
  the page now says how a task receives its pieces.

  Left as they are: an image whose chunks have another dtype than it declares, where a tile inside
  one chunk keeps the dtype of the chunk and a stitched tile takes the declared one; and an
  instance without a pixel in its tile under `depth`, which gets NaN without a message, only the
  `truncated` flag. Not tested: the values of instances that `depth` truncates, and int64 and
  uint64 images; the reviewer found both correct.

- 2026-12-29: [Histograms instead of tiles](#histograms-instead-of-tiles-for-images-of-32-bits-or-less),
  which completes step 7 of the [Implementation order](#implementation-order). What was built, where it
  differs from the plan, and the measurements are in that section; in short:
  - `DistributionAggregator` counts images of 32 bits or less in histograms, in one pass for images of
    16 bits or less and in two to six for images of 32 bits. The results equal those of the tiles.
  - The rule of `"auto"` changed after the measurements: images of 16 bits follow the rule of 32 bits,
    not of 8 bits. The path taken and the reason are logged, with a warning when the tiles are taken
    although the largest is over the budget.
  - `test_reference.py` compares the histograms with scipy and NumPy too, now also for bool, int8 and
    uint32 images, for an instance with infinite values, and for a pass split into several bundles.
  - The bool images showed an older defect in `MomentAggregator`: `"max"` was always True for them, as
    the merge started from a value that no bool can exceed. It is fixed.
  - Images and masks in another byte order than that of the machine are converted in the constructor of
    both aggregators; the MAD of a big-endian image failed in numba before.
  - Docs: the page `docs/development/histograms.md`; the table of the path per case, in the class Notes
    and in `aggregation.md`, checked row by row against `choose_path`; which
    [Limitations](#limitations) concern only the tiles; and `moments.md`, which said that the
    histograms would share `_tree_reduce`.

- 2026-12-29: [Section 3](#3-hptbadd_feature_matrix), step 8: `hp.tb.add_feature_matrix` takes
  `"median"`, `"iqr"`, `"mad"` and `"q<value>"`, and `nan_policy`, which its metadata records. The
  rule for the names is in `harpy/table/_distribution_features.py`, for section 4 too. Metadata that an
  update cannot keep is now rejected before the calculation, except for other columns or channels. The
  warning of `"auto"` about large tiles names what `hp.tb` users can do.

- 2026-12-29: [Section 4](#4-hptbaggregate_image), step 9: `hp.tb.aggregate_image` takes
  `mode="median"`, the distribution statistics in `obs_stats`, and `nan_policy`. It joins the
  statistics and the center of mass on the instance ids. The arguments are checked before anything is
  read, and duplicates in `obs_stats` are dropped; before, a statistic given twice was computed and
  joined twice. For the modes and statistics that existed, the tables equal those of the code before
  this step in 80 cases: 2D and 3D, uint16 and float32 with NaN pixels, each with `append=True`.

- 2026-12-29: the bounding-box pass finds the boxes of a mask chunk without sorting its pixels.
  `_group_labels` gives the areas and the instance index of every pixel, and a new numba kernel in
  `_layout.py`, `_boxes_kernel`, reads the boxes from that index, once per run of equal pixels in a
  row. This replaces `_sort_labels_with_positions`, which the entry of 2026-12-23 on the radix sort
  kept.
  - The results equal those of the sort on 3,000 random masks (2D and 3D, every integer dtype) and on
    the labels of 37,631 × 54,089 pixels, 407,124 instances. On those labels, the pass takes 1.6 s
    instead of 3.8 s, of which about 1 s is reading, and the process peaks at 0.64 GiB instead of 0.96.
  - Per chunk of 2048 × 2048 pixels, on one thread: 7 ms instead of 94 with 60% of the pixels in
    cells, and 14 instead of 148 for scattered labels. A chunk with a single small cell takes 6.6 ms
    instead of 4.5, as the background pixels are grouped too.
  - New tests: `test_chunk_instance_boxes_matches_find_objects`, against `scipy.ndimage`, and
    `test_chunk_instance_boxes_without_instances`.

- 2026-12-29: step 10 of the [Implementation order](#implementation-order), the broader run, with the
  changes of steps 8 and 9 and the new bounding-box pass: `test_table` 1401 passed and 2 skipped,
  `test_utils` 47 passed, `test_aggregation` 467 passed and 18 skipped, all 18 for histograms of
  64-bit images, which do not exist.
- 2026-12-29: `test_depth_limits_the_pixels_of_an_instance` checks the values of instances that `depth`
  cuts off, in 2D and 3D and with a different depth per axis, against NumPy on the pixels in the owner
  chunk grown by `depth`. Before, only the values of the complete instances were compared. An instance
  without any pixel there gets NaN.

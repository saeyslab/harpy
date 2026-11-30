# CosMx reader: group FOVs into a given number of sections

Spec for [#299](https://github.com/saeyslab/harpy/issues/299), started 2026-11-29.

This is a working document: it replaces the issue as the spec while #299 is implemented, and tracks
progress with the checkboxes below. Update it when a decision is taken or a task is done. Delete it in
the last commit of the PR; the docstrings of `hp.io.cosmx` and `hp.io.CosmxSample` then describe the
result.

Links to the code as it was before the change are permalinks at 22c5e22. Links in the tasks are
relative paths without line numbers, as the code moves while it changes.

## Decisions

- [x] All of #299 is implemented in one PR. Nothing has to keep working in between.
- [x] No backward compatibility. `mosaic_mode` and `adjacency_tolerance_px` are removed without a
      deprecation period. Stores written before keep their mosaics and their old `mosaic_grouping`;
      they must be written again with the reader.
- [x] FOVs are grouped by single linkage on the edge-to-edge distance between FOV rectangles, as in
      #299: 0 when they touch or overlap, the gap along one axis when they overlap along the other,
      and the distance between the nearest corners otherwise. FOVs that meet at a corner are close.
- [x] **`sections` is a required keyword-only field.** `CosmxSample` puts `KW_ONLY` after `path`
      (Python 3.10 or later), so `sections` has no default, and every field after `path` is
      keyword-only. Without `sections`, Python raises its own `TypeError`, "missing 1 required
      keyword-only argument: 'sections'"; the docstring of `sections` says to pass the number of
      tissue sections on the slide. A custom message would need `sections: int | None = None`, a
      signature that shows a default it does not have. There is no default because a default that
      guesses the number of sections is what failed in #299, and one mosaic per sample as a default
      gives a canvas spanning the sections and the gaps between them, mostly background.
- [x] **No `max_gap_px`.** #299 offered it as an alternative to `sections`, exclusive with it, for
      users who know their gaps. `sections`, `min_section_fovs` and `fovs` cover its uses:
  - a stray in a sample of one section gets a mosaic of its own with `sections=2` and
    `min_section_fovs=1`, or is left out of `fovs`;
  - a real fragment split off as a stray joins its section with `min_section_fovs` at most its size;
  - an off-tissue FOV joined to a section is left out of `fovs`;
  - TMA cores, and the test fixture's two mosaics, are `sections=<number of groups>` with
    `min_section_fovs=1`.

  The one use it covers alone is many groups of unknown number, such as a TMA of many cores, or a
  batch of slides whose section counts vary but whose spacing is known; see
  [Out of scope](#out-of-scope). Without it, `sections` is the one required setting, and there is no
  exclusivity to check.

- [x] **`sections=1` is one mosaic of all FOVs.** It replaces `mosaic_mode="single"`. It does not
      split off strays, as there is no section gap to measure them against; the diagnostics report
      the largest gap bridged instead, with a way out.
- [x] **The diagnostics for `sections=1`** report the largest gap bridged and what it joins, and the
      next largest gap, at info level, without a warning: on most slides the largest gap is a
      harmless hole inside the section. The user judges whether it joins something off the tissue,
      and the line says how to change the grouping:
  - When the smaller group has fewer than `min_section_fovs` FOVs, the line names its FOVs, and gives
    two ways out: leave them out of `fovs`, or pass `sections=2` and `min_section_fovs=1` instead of
    `sections=1`. With `min_section_fovs=1` every group counts, so the largest gap, the one to the
    small group, becomes the section gap, and the small group a mosaic of its own.
  - Otherwise both sides are large, most likely two sections, and the line says to pass `sections=2`
    instead of `sections=1`.
  - Each way out names the fields and where they go, "in this sample's `hp.io.CosmxSample`", since
    `fovs`, `sections` and `min_section_fovs` are fields of `CosmxSample`, not parameters of
    `hp.io.cosmx`; the log line names the sample. `fovs` lists the FOVs to include, so the line says
    "leave it out of `fovs`".
  - Edge cases: with one FOV, or with FOVs that all touch, there is no gap; the line says "no gap
    bridged" and has no way out. With a single gap bridged, as with two FOVs, or when all other
    FOVs touch, the line leaves the next largest gap out.
- [x] **`min_section_fovs` is public** on `CosmxSample`, default 5, used with `sections` of 2 or
      more, and with `sections=1` only to choose the way out in the log. Samples whose sections have
      fewer FOVs, such as TMA cores and small biopsies, need it. The error for `sections` larger than
      possible names it. With `min_section_fovs=1` every group is a section candidate and no FOV is a
      stray: plain single linkage, cut into `sections` groups, the "strays counted in `sections`"
      alternative of #299.
- [x] **`stray_fraction` stays private**, a module constant of 0.25. Its window, 0.06 to 0.63 in
      #299, rests on one real stray. A misclassified FOV has a way out without it: an off-tissue FOV
      joined to a section is left out of `fovs`; a real fragment split off as a stray joins its
      section with `min_section_fovs` at most its size.
- [x] **The record holds only the settings.** `mosaic_grouping` records the settings of the grouping
      and stays the same across the coordinate systems of a sample, as the validator requires. There
      is no `stray` field, and no outcome such as the section gap or the margin: whether a mosaic is
      a stray section is the output of a heuristic, the private `stray_fraction`, and the section gap
      and margin are diagnostics. All three are in the log; recording them would only add fields to
      keep track of and validate.
- [x] **`stray_fraction` is not recorded.** It is not a setting, and the Harpy version in the store's
      provenance pins it.
- [x] **The validator checks the numbering, per record.** As there is no `stray` field, the number
      of a mosaic is what tells a section from a stray section; the validator checks it against the
      record's own `fovs` and `mosaic_grouping`: with `sections=1`, the mosaic is number 1; otherwise
      a mosaic numbered up to `sections` has at least `min_section_fovs` FOVs, and one numbered after
      it fewer. It does not require every mosaic of a sample to be present, as it does not require
      contiguous mosaic numbers now.
- [x] **No gap inside the sections.** When no section bridges a gap, because all their FOVs touch,
      the margin would be infinite. The diagnostics then say "no gap inside the sections" instead of
      a margin, and do not warn.
- [x] **Steps 4 and 5 of #299 are one replay** of the merges, in increasing order of gap, below the
      section gap: a merge at the section gap itself is not repeated. A merge that involves a group of fewer than `min_section_fovs` FOVs is refused
      when its gap is at least `stray_fraction` times the section gap; the small group stays a stray
      section. This equals "the distance to the nearest FOV of the section", counting fragments that
      have already joined it. Step 4 as written in #299, all gaps below the section gap, would attach
      every stray closer than the section gap.
- [x] **Deterministic merge order**: by gap, then by the two FOV numbers.
- [x] **`sections` larger than possible raises**, without a fallback, in two cases:
  - Fewer than `sections - 1` merges join two section candidates, so there are not enough gaps
    between sections. The message names `min_section_fovs`. The condition counts merges, not groups,
    because a section candidate exists only at some point of the merging.
  - The section gap is 0: the sections touch. This happens, for example, with `sections=2` for a
    section whose FOVs all touch, as groups of `min_section_fovs` or more FOVs then already merge at
    gap 0, and the replay, which repeats only the merges below the section gap, would merge nothing.
    The message says that the sections touch, and suggests `sections=1`.
- [x] **The count is checked.** If the replay does not give exactly `sections` sections, the reader
      raises, with the diagnostics. This happens with a tie at the section gap, or when a group
      reached `min_section_fovs` in the merges only by taking in a stray that the replay refuses.
- [x] **The margin warning is a warning.** A margin below 2 is logged with `log.warning`; the preview
      keeps warnings apart from its diagnostics, which are logged at info level. The margin is the
      main safety net: a block of `min_section_fovs` or more FOVs that the user did not count takes
      the place of a section, and the merged section then bridges almost the section gap.
- [x] The grouping is a Kruskal pass over all pairs of FOVs, written out, without scipy: a slide has
      at most a few hundred FOVs, and the sizes of the groups at each merge are simpler to track by
      hand than to read from a linkage matrix.
- [x] **The grouping has its own module**, `io/_cosmx/_sections.py`, with its tests in
      `test_sections.py`. It is self-contained, about 300 lines, and has its own vocabulary: section
      gap, strays, replay, margin. `_preview.py` keeps the selection of FOVs and the mosaic geometry,
      and calls `_group_fovs`. The name follows the setting `sections`; `_fovs.py` is
      `assign_cosmx_fovs`.
- [x] Mosaic numbering: the sections first, by decreasing FOV count, then position, as now; then the
      stray sections, in the same order. The docstring of `hp.io.cosmx` states this numbering, so a
      stray section is recognizable without a field of its own: its number is greater than
      `sections` in `mosaic_grouping`.
- [x] **Tests state their grouping.** The private `_preview_cosmx` takes `sections` without a default
      too, so every test that builds a preview or a `CosmxSample`, about 78 calls, passes it: the
      fixture's full selection `sections=2, min_section_fovs=1`, and a selection of one group, such
      as `fovs=(1,)` or `fovs=(1, 2)`, `sections=1`.
- [x] **The grouping is a pure function** of the positions, the tile shape, `sections` and
      `min_section_fovs`. It returns a small private dataclass with the groups in mosaic order,
      sections first, then stray sections, the diagnostics and the warnings; `_mosaic_geometry`
      builds the mosaics from the groups, as now. Which groups are strays stays inside it.
- [x] **Sections and strays after the replay**: the sections are the groups of at least
      `min_section_fovs` FOVs, the other groups stray sections. The count check compares the number
      of sections with `sections`.
- [x] **The margin** is the section gap over the largest merge the replay accepts: fragments that
      joined a section count, stray sections do not. Its warning threshold, 2, is a private constant
      next to `stray_fraction`.
- [x] **The distance of a stray section to the nearest section** is the smallest distance between
      its FOVs and the FOVs of the sections, from the distance matrix. It is not the gap of the
      refused merge, which can be with another stray section.
- [x] **Formatting in the log**: gaps as rounded integers with thousands separators, as in the
      examples, and the canvas as height × width, the order of `tile_shape`.
- [x] **Section 1 comes in two steps.** Step 1 is the pure grouping and its unit tests on synthetic
      positions, without the fixture. Step 2 wires it into `_preview_cosmx`, together with the part
      of section 2 for `_CosmxPreview`, which still requires and checks `mosaic_mode` and
      `adjacency_tolerance_px`, and has no field for warnings. After step 2, the reader, the record
      and the old tests are broken until sections 3 and 4 and the test updates land.
- [x] This document is deleted in the last commit of the PR.

## Open

None.

## Background

### The grouping today

- [`_mosaic_geometries`](https://github.com/saeyslab/harpy/blob/22c5e22/src/harpy/io/_cosmx/_preview.py#L156)
  joins two FOVs when their gap along one axis is at most `adjacency_tolerance_px` while they overlap
  along the other
  ([the rule](https://github.com/saeyslab/harpy/blob/22c5e22/src/harpy/io/_cosmx/_preview.py#L236)),
  with a union-find over all pairs. FOVs that meet only at a corner never join.
- The default tolerance is 2% of the tile size, 85 px for 4256 px tiles
  ([`_default_adjacency_tolerance_px`](https://github.com/saeyslab/harpy/blob/22c5e22/src/harpy/io/_cosmx/_preview.py#L278)).
- `mosaic_mode="single"` places all FOVs in one canvas
  ([`_preview_cosmx`](https://github.com/saeyslab/harpy/blob/22c5e22/src/harpy/io/_cosmx/_preview.py#L98)).
- The settings live on
  [`CosmxSample`](https://github.com/saeyslab/harpy/blob/22c5e22/src/harpy/io/_cosmx/_models.py#L72)
  and [`_CosmxPreview`](https://github.com/saeyslab/harpy/blob/22c5e22/src/harpy/io/_cosmx/_models.py#L300).
  They are recorded as `mosaic_grouping`
  ([`_metadata.py`](https://github.com/saeyslab/harpy/blob/22c5e22/src/harpy/io/_cosmx/_metadata.py#L45))
  and validated
  ([`_validation.py`](https://github.com/saeyslab/harpy/blob/22c5e22/src/harpy/io/_cosmx/_validation.py#L606)).
- The preview's diagnostics are logged at info level
  ([`_log_prepared_samples`](https://github.com/saeyslab/harpy/blob/22c5e22/src/harpy/io/_cosmx/_reader.py#L549)).

### What #299 found

On an AtoMx export of 16 flowcells, each with two tissue sections of 42–86 FOVs:

- The current rule fits all 16 flowcells only with a tolerance between 18,976 and 37,504 px. The
  default of 85 px splits 9 of the 16 into 3–11 mosaics.
- With `sections=2`, the proposal gives every flowcell its two sections, and the one off-tissue FOV,
  in flowcell H, becomes a stray section. The margin ranges from 3.0 to over 300.
- Small groups that belong to a section join it across at most 0.06 of the section gap; the one
  stray lies at 0.63.
- The sections are right for any `min_section_fovs` from 2 to 15; the smallest section has 17 FOVs.
- k-means, Ward, complete and average linkage on FOV centres cut elongated sections early; complete
  and average linkage also fail with a far stray. Single linkage fails only when the section gap
  shrinks to about the largest gap inside a section, which the margin shows.

## Target layout

### `CosmxSample`

```python
CosmxSample(path, sections=2)                       # the number of tissue sections
CosmxSample(path, sections=1)                       # one mosaic of all FOVs
CosmxSample(path, sections=12, min_section_fovs=1)  # small sections, such as TMA cores
CosmxSample(path, sections=2, min_section_fovs=1)   # every group counts, strays included
```

`sections` and every field after `path` are keyword-only. It raises:

- without `sections`: Python's `TypeError` for a missing keyword-only argument;
- for `sections` or `min_section_fovs` below 1;
- in the preview, when fewer than `sections - 1` merges join two section candidates, naming
  `min_section_fovs`;
- in the preview, when the section gap is 0: the sections touch; the message suggests `sections=1`;
- in the preview, when the replay does not give exactly `sections` sections.

### The coordinate-system record

The fields of `mosaic_grouping` are the settings, and nothing else:

```text
coordinate_systems
└── <sample>_<coordinate_system>_<n>
    ├── ...                                  as now
    └── mosaic_grouping                      the same in each coordinate system of a sample
        ├── sections: <int>
        └── min_section_fovs: <int>
```

A mosaic whose number `<n>` is greater than `sections` is a stray section.

### Diagnostics

Per sample, logged at info level:

- the number of sections and stray sections, and the section gap;
- per section: its FOV count, the largest gap bridged inside it, and the two FOVs that gap joins;
- the margin, one number per sample,
  `section gap / max(largest gap bridged inside each section)`, strays excluded, with both numbers in
  the line; or "no gap inside the sections" when no section bridges a gap;
- per stray section: its FOVs, its distance to the nearest section, and that distance as a fraction
  of the section gap.

Logged with `log.warning`: a margin below 2.

With `sections=1`, one line per sample, logged at info level. For a small group far from the rest,
such as flowcell H read with `sections=1`:

```text
CosMx sample 's1': Placed 62 FOVs in one mosaic of 41,000 × 39,000 px. Largest gap bridged: 35,290 px,
between 1 FOV (FOV 61) and 61 FOVs; the next largest is 224 px. If FOV 61 lies off the tissue, leave
it out of fovs in this sample's hp.io.CosmxSample, or give it a mosaic of its own with sections=2 and
min_section_fovs=1 instead of sections=1.
```

For two large groups:

```text
CosMx sample 's1': Placed 106 FOVs in one mosaic of 52,000 × 81,000 px. Largest gap bridged:
55,589 px, between 53 FOVs and 53 FOVs. If these are two tissue sections, pass sections=2 instead of
sections=1 in this sample's hp.io.CosmxSample.
```

## 0. Check before implementing

- [ ] The gaps of #299 come from `RNA_FOV_Locations.csv`; the reader groups on the morphology TIFFs'
      `X_mm`/`Y_mm`, rounded to pixels (`_discovery.py`, `_normalize_positions`). Confirm on
      flowcell H, at least, that the reader's positions give the same section gap and the stray at
      0.63 of it. Check also, on the 16 flowcells, whether a stray lies between two sections, as a
      stepping stone that lowers the section gap; see [Limitations](#limitations).

## 1. The grouping

Step 1, the pure grouping and its unit tests, in
[`io/_cosmx/_sections.py`](../../src/harpy/io/_cosmx/_sections.py):

- [x] The edge-to-edge distances between all pairs of FOV rectangles (`_fov_distances`).
- [x] The single-linkage merges, by Kruskal in the deterministic order: per merge, the gap, the two
      FOVs it joins, and the FOV counts of the two groups (`_single_linkage_merges`).
- [x] With `sections` of 2 or more: the section gap, the replay with refused merges, the count check,
      the stray sections, and the diagnostics and warnings (`_section_grouping`).
- [x] With `sections=1`: one mosaic of all FOVs, and its diagnostics: the largest and next largest
      gap bridged, from the same merges, and the way out (`_one_section_diagnostic`).
- [x] Mosaic numbering as decided (`_ordered_groups`).
- [x] The two errors for `sections` larger than possible: too few merges between section
      candidates, and a section gap of 0.
- [x] The grouping tests of [Tests](#tests), on synthetic positions, in `test_sections.py`.

Step 2, in [`io/_cosmx/_preview.py`](../../src/harpy/io/_cosmx/_preview.py), with the part of
section 2 for `_CosmxPreview`:

- [x] `_preview_cosmx` takes `sections`, without a default, and `min_section_fovs`, default 5 as on
      `CosmxSample`, uses the grouping, and returns the warnings apart from the diagnostics. The
      grouping's diagnostics replace the line on the adjacency tolerance; the line on excluded FOVs
      stays.
- [x] Remove the axis rule, `_mosaic_geometries`, `_default_adjacency_tolerance_px`,
      `_DEFAULT_ADJACENCY_TOLERANCE_FRACTION` and `_single_mosaic_geometry`, and their tests in
      `test_preview.py`.
- [x] The preview tests: remove those of the axis rule, the default and configurable tolerance,
      single mode and invalid tolerances; pass the grouping in the others, where corner contact now
      joins FOVs; add a `sections=1` preview of all FOVs, and the warnings reaching the preview.

After step 2, `test_sections.py`, `test_preview.py` and `test_models.py` pass. The reader, which still
passes `mosaic_mode` to `_preview_cosmx`, and every test that builds a store fail until sections 3
and 4 and the test updates land.

## 2. The models

In [`io/_cosmx/_models.py`](../../src/harpy/io/_cosmx/_models.py).

- [x] `CosmxSample`: `sections`, required and keyword-only after `KW_ONLY`, and `min_section_fovs`
      replace `mosaic_mode` and `adjacency_tolerance_px`, with the checks and the docstring. The
      docstring of `sections` says to pass the number of tissue sections on the slide. Done together
      with the first two tasks of section 4, the reader's call to `_preview_cosmx`, as the reader
      reads the old fields; the reader then runs until it writes the records, section 3. In
      `test_models.py`, the test of single-mode normalization gives way to tests of a missing
      `sections`, of values out of range, of keyword-only fields, and of copied sequences.
- [x] `_CosmxPreview`, in step 2 of section 1: `sections` and `min_section_fovs` as required fields,
      and `warnings`, default `()`, with their checks, replacing `mosaic_mode`,
      `adjacency_tolerance_px` and their checks; and the `_preview()` helper of `test_models.py`.
      Which groups are stray sections stays inside the grouping, for the numbering and the
      diagnostics; it is not a field of the preview or of `_CosmxMosaicGeometry`.
- [x] `_CosmxPreview` checks the numbering of sections and stray sections
      (`_validate_section_mosaics`): with `sections=1`, one mosaic; otherwise at least `sections`
      mosaics, the first `sections` with at least `min_section_fovs` FOVs each, the later ones fewer.
      A sanity check of the contract that a mosaic numbered above `sections` is a stray section; the
      grouping's count check already guarantees it for `_preview_cosmx`.
- [x] `_CosmxMosaicGeometry`: a docstring that no longer speaks of the configured adjacency rule.

## 3. The record and its validation

- [x] `_coordinate_system_record` (`_metadata.py`) writes the new `mosaic_grouping`.
- [x] `_validate_coordinate_system_record` (`_validation.py`) checks it, in
      `_validate_mosaic_grouping`. `mosaic_grouping` stays in `_RUN_FIELDS`. A store written before
      has no `sections`, and is told to run the reader again.
- [x] The validator checks the numbering of sections and stray sections per record, as decided.
- [x] The validator's tests: the `reader_store` fixture of `test_validation.py` passes its grouping,
      `sections=2` with `min_section_fovs=1`, and the record of `_write_points_store` the new
      `mosaic_grouping`; the reader's two mosaics, which are both sections, and stray sections are
      accepted; missing or invalid settings, and mosaics whose numbers disagree with their FOV
      counts, are rejected. The two reader tests that assert the record, and the
      `ingestible_cosmx_path` fixture they use, pass their grouping.
- [x] Remove `_MOSAIC_MODES` and `_MosaicMode` (`_models.py`), once the validator no longer checks
      the old `mode` and `CosmxSample` no longer has `mosaic_mode`: `_validation.py` imports
      `_MOSAIC_MODES`, so removing them earlier breaks the import of `harpy.io._cosmx`.

## 4. The reader

- [x] `_prepare_cosmx_samples` passes the new settings to the preview; with `CosmxSample`, section 2.
- [x] Name the sample in the grouping's errors; with `CosmxSample`, section 2. It re-raises every
      `ValueError` of the preview, so also the other errors of the selection name the sample. Tested in
      `test_cosmx_names_the_sample_in_grouping_errors`. They say "in this sample's `hp.io.CosmxSample`", but
      `_group_fovs` does not know the sample; `_prepare_cosmx_samples` re-raises them prefixed with
      the sample ID, as `_log_prepared_samples` prefixes the log lines. It changes the call to
      `_preview_cosmx` anyway.
- [x] `_log_prepared_samples` logs the preview's warnings with `log.warning`, prefixed with the
      sample ID, after its diagnostics. Until then, the preview collects them, but nothing logs them.
- [x] The docstring of `hp.io.cosmx`: the paragraph on mosaics, which points to `mosaic_mode` and
      gets the numbering of sections and stray sections; the metadata tree; and the paragraph on
      `mosaic_grouping`, which says that it is in pixels of the CosMx source, as the tolerance was.

## Tests

Grouping, from #299:

- [x] Two blocks of FOVs, with holes inside each smaller than the gap between them: `sections=2`
      gives the two blocks, with the expected section gap and margin.
- [x] A block selected in a staircase, whose FOVs touch only at corners, is one section.
- [x] A single FOV between the blocks, further from both than a quarter of the gap between them, is a
      stray section, not counted in `sections`.
- [x] A single FOV further from the blocks than the gap between them is a stray section, also not
      counted.
- [x] A fragment of 1–4 FOVs close to a block joins it.
- [x] A fragment of `min_section_fovs` or more FOVs joins its block at any gap below the section gap.

Grouping, added:

- [x] The example drawn in the docstring of `_group_fovs`, so that the picture cannot drift from the
      code.
- [x] Small groups join through a fragment that has already joined the section, as in the replay.
- [x] `sections=1` gives one mosaic, also with a far FOV.
- [x] The `sections=1` line with one FOV, and with FOVs that all touch, says "no gap bridged"; with
      two FOVs, it has no next largest gap.
- [x] With `sections=1`, the log line names the largest gap and what it joins. With a far single FOV,
      it names that FOV and suggests `sections=2` with `min_section_fovs=1`; those settings give the
      FOV a mosaic of its own and keep the rest together. With two large groups, it says to pass
      `sections=2`.
- [x] Small sections with a lower `min_section_fovs`.
- [x] `min_section_fovs=1`: every group counts, and no FOV is a stray; `sections` groups come out,
      cut at the largest gaps.
- [x] The count check raises, for example on a tie at the section gap.
- [x] A margin below 2 is logged as a warning.
- [x] Mosaic numbering: sections by size, then stray sections.

Settings and records:

- [x] `CosmxSample` raises a `TypeError` without `sections`, and a `ValueError` for values out of
      range; its fields after `path` are keyword-only.
- [x] The preview raises when fewer than `sections - 1` merges join two section candidates, naming
      `min_section_fovs`: in `test_sections.py`, and through the preview in `test_preview.py`.
- [x] The preview raises when the section gap is 0, as with `sections=2` for a block whose FOVs all
      touch, and suggests `sections=1`: in `test_sections.py`; the preview passes the error on.
- [x] The reader writes the new `mosaic_grouping`; the validator accepts it, and rejects one with
      missing fields or wrong types.
- [x] The reader logs the preview's warnings at warning level, prefixed with the sample ID, after
      the diagnostics at info level. Tested on `_log_prepared_samples` directly, with a loguru sink,
      as the fixture gives no margin: its sections bridge no gap.
- [x] The validator rejects a mosaic whose number disagrees with its FOV count: a section with fewer
      than `min_section_fovs` FOVs, a stray section with more, and a mosaic other than 1 with
      `sections=1`.
- [x] The existing tests that build a preview or a `CosmxSample`, about 78 calls, pass their grouping:
      the fixture's full selection (FOVs 1 and 2 touch, FOV 3 is far) `sections=2` with
      `min_section_fovs=1`, and a selection of one group, such as `fovs=(1,)` or `fovs=(1, 2)`,
      `sections=1`. Done for `test_preview.py` and `test_models.py` in step 2. A selection of two
      groups, `fovs=[2, 3]` or `fovs=[1, 3]`, is `sections=2` with `min_section_fovs=1` too; the
      records built by hand in `test_images.py`, `test_labels.py` and `test_transcripts.py` hold the
      new `mosaic_grouping`.

## Implementation order

1. [ ] The check in section 0, on the 16 flowcells.
2. [x] The grouping and its tests (section 1, step 1).
3. [x] The preview and the models (section 1, step 2, and section 2), with the reader's call to the
       preview (the first two tasks of section 4).
4. [x] The record and its validation (section 3).
5. [x] The reader and its docstrings (section 4); the existing tests; the CosMx tests.

## Limitations

- With `sections=1` there is no section gap, so strays are not split off.
- The window for `stray_fraction` is well supported on the side of normal fragments, but on the
  stray side it rests on one FOV.
- Single linkage chains: a line of FOVs running between two sections would join them. The margin
  shows how close a sample is to that.
- A stray between two sections is a stepping stone. The section gap is fixed in the first pass,
  before strays are known, so single linkage reaches one section from the other through the stray,
  and the section gap is the larger of the two steps, smaller than the distance between the sections
  themselves. In `test_group_fovs_splits_off_a_stray_between_the_sections`, the sections lie
  2,000 px apart, but the section gap is 1,000 px, from the stray to the second section. The cut
  stays correct; the stray threshold is stricter and the margin lower, on the side of caution. One
  stray halfway between two sections halves the section gap; fragments of fewer than
  `min_section_fovs` FOVs, which join their section across at most 0.06 of it in #299, still join.
  Several strays in a chain between two sections lower it further. One number drives the cut, the
  stray threshold, the margin and the log, so that the log can be checked against the rules applied;
  the distance between the sections themselves is not reported.

## Out of scope

- Guessing the number of sections.
- A reference for strays with `sections=1`, such as the size of the section.
- A public `stray_fraction`.
- `max_gap_px`: grouping by a given gap instead of a number of sections, for many groups of unknown
  number, such as a TMA of many cores, or a batch of slides whose section counts vary but whose
  spacing is known. It can be added later without breaking anything.

## Log

- 2026-11-29: spec created from #299 and its review; decisions taken on the required choice,
  `sections=1`, a public `min_section_fovs`, a private `stray_fraction`, and the `stray` field.
- 2026-11-29: no `stray` field after all, and no outcome in `mosaic_grouping`: the record holds only
  the settings. A stray section is recognizable by its number, greater than `sections`.
- 2026-11-29: closed two open items: `stray_fraction` is not recorded, and the diagnostics say "no
  gap inside the sections" instead of an infinite margin.
- 2026-11-29: closed the last open item: with `sections=1`, the log reports the largest gap bridged,
  with a way out that names the field of `hp.io.CosmxSample` to change.
- 2026-11-29: dropped `max_gap_px`: `sections` is the one required setting. `min_section_fovs=1`
  covers its uses but one, many groups of unknown number, which is out of scope.
- 2026-11-29: readiness review. `sections` is a required keyword-only field; `sections` larger than
  possible raises, also for a section gap of 0, without a fallback; the replay repeats the merges
  below the section gap; the edge cases of the `sections=1` line; tests state their grouping, and
  `_preview_cosmx` requires `sections` too.
- 2026-11-29: recorded the implementation choices for the grouping, and split section 1 in two
  steps. Step 1 done: `_group_fovs` in `_preview.py`, next to the old grouping, with 28 unit tests on
  synthetic positions. The `sections=1` line leaves out a next largest gap of 0. Step 2 also names
  the sample in the grouping's errors.
- 2026-11-29: a diagram of an example in the docstring of `_group_fovs`, with a test that reproduces
  it. Moved the grouping to its own module, `_sections.py`, and its tests to `test_sections.py`;
  `_preview.py` and `test_preview.py` are back to their state at 22c5e22 until step 2.
- 2026-11-30: worked examples with tests in the docstrings of `_single_linkage_merges` and
  `_section_grouping`, a schematic of the distance in `_fov_distances`, and the margin's formula,
  with both numbers in its log line. Kept one section gap for the cut, the stray threshold, the
  margin and the log; a stray between two sections lowers it, recorded under Limitations and to be
  checked in section 0.
- 2026-11-30: readiness review of step 2. Removing `_MOSAIC_MODES` and `_MosaicMode` moves to
  section 3, as `_validation.py` imports them; naming the sample in the grouping's errors moves to
  section 4, with the reader's call to `_preview_cosmx`. `_CosmxPreview` requires `sections` and
  `min_section_fovs`; `_preview_cosmx` defaults `min_section_fovs` to 5.
- 2026-11-30: step 2 done. `_preview_cosmx` groups with `_group_fovs`; `_CosmxPreview` holds
  `sections`, `min_section_fovs` and `warnings`; the old grouping and its tests are gone.
  `test_sections.py`, `test_preview.py` and `test_models.py` pass. As expected, the other CosMx
  tests fail, all on calls to `_preview_cosmx` without `sections` (88) or with `mosaic_mode` from the
  reader (64), until sections 3 and 4 and the test updates.
- 2026-11-30: `_CosmxPreview` checks the numbering of sections and stray sections. The rest of
  section 2 done, with the reader's call to the preview: `CosmxSample` has `sections`, required and
  keyword-only, and `min_section_fovs`; the reader passes them, and names the sample in the errors
  of the preview. The reader now runs until it writes the records, where `_metadata.py` still reads
  `preview.mosaic_mode` (section 3). The other CosMx tests fail only for lack of `sections`: 88 calls
  to `_preview_cosmx` and 68 to `CosmxSample`, until the test updates.
- 2026-11-30: `sections` stays required, without a default of 1: a slide of several sections read
  as one mosaic would be silent, and costly to rewrite. Decided the last item of section 3: the
  validator checks the numbering of sections and stray sections, per record.
- 2026-11-30: section 3 done. The record holds `sections` and `min_section_fovs`;
  `_validate_mosaic_grouping` checks them and the numbering; `_MOSAIC_MODES` and `_MosaicMode` are
  gone. The reader runs to the end on the test fixture. The other CosMx tests fail only for lack of
  `sections`: 41 calls to `_preview_cosmx` and 32 to `CosmxSample`, until the test updates.
- 2026-11-30: section 4 done. The reader logs the grouping's warnings, which the preview collected
  but nothing logged; the docstring of `hp.io.cosmx` describes the sections, the stray sections and
  their numbering, and the new `mosaic_grouping`. Left: the test updates and the check of section 0.
- 2026-11-30: the mosaics paragraph of `hp.io.cosmx` split in three: grouping, numbering, elements.
  `hp.io.CosmxSample` explains the grouping in its Notes, for users: the four steps, the example of
  `_group_fovs`, which `test_group_fovs_docstring_example` reproduces, the margin, and how to change
  the grouping; `hp.io.cosmx` points there. `assign_cosmx_fovs` no longer calls a mosaic a group of
  adjacent FOVs.
- 2026-11-30: the test updates done. Every test states its grouping; no expectation changed, as the
  fixture's FOVs 1 and 2 touch, or lie 1 px apart, and FOV 3 lies far from them, which the new
  grouping splits as the old did. The 276 CosMx tests pass. Left: the check of section 0.

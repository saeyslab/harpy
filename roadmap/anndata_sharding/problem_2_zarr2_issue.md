# Dask writes into Zarr v2 groups get shards and fail (AnnData 0.14)

Problem 2 of 2 found in the stable CI jobs of
[PR #304](https://github.com/saeyslab/harpy/pull/304), run
[48594687754](https://github.com/saeyslab/harpy/actions/runs/48594687754), 2026-12-10. Problem 1 is in
[`problem_1_shard.md`](problem_1_shard.md). Started 2026-12-11.

This is a working document. Update it when a decision is taken or a task is done, and delete it in the
last commit of the PR that fixes the problem. Links to Harpy code are permalinks at 51e2e16 (main when
this was written). Links in the tasks are relative paths without line numbers, because the code moves
while it changes.

## Summary

AnnData 0.14 dropped support for writing Zarr v2. Its Dask dense writer now adds shards without
checking the format of the target group. As a result, writing a Dask array into a Zarr v2 group fails
when the array has regular blocks and `dataset_kwargs` has neither `chunks` nor `shards`:

```text
ValueError: Zarr format 2 arrays can only be created with `shard_shape` set to `None`. Got `shard_shape=(4, 2)` instead.
Error raised while writing key 'lazy' of <class 'zarr.core.group.Group'> to /reference/layers
```

Three tests fail. In all three, the failing write is a plain AnnData reference write in a test helper,
not Harpy's writer. Still, it raises the question of whether Harpy keeps writing Zarr v2 stores under
AnnData 0.14. PR #304 does not cause the failure, and main is affected in the same way.

## Where CI fails

| Job                                    | AnnData                              | Result                                |
| -------------------------------------- | ------------------------------------ | ------------------------------------- |
| Python 3.12 locked, Python 3.13 locked | 0.13.4 (`uv.lock`)                   | pass                                  |
| Python 3.12 stable                     | 0.13.5 (0.14 requires Python ≥ 3.13) | pass (0.13.5 still checks the format) |
| Python 3.13 stable                     | 0.14.0                               | these 3 fail, plus the 7 of problem 1 |

Failing tests (all in `src/harpy/_tests/test_storage/test_anndata.py`):

- `test_writer_stores_dense_matrices_in_row_only_chunks[2]`
- `test_writer_stores_in_memory_sparse_layer_in_fixed_length_chunks[2]`
- `test_writer_keeps_anndata_defaults_for_other_arrays[2]`

All three call
[`_write_layout_test_tables`](https://github.com/saeyslab/harpy/blob/51e2e16/src/harpy/_tests/test_storage/test_anndata.py#L236).
That helper writes the same table twice into a store of the given Zarr format. The first write uses
Harpy's writer and succeeds. The second is a reference write with plain
`write_elem(root, "reference", table)`
([L277](https://github.com/saeyslab/harpy/blob/51e2e16/src/harpy/_tests/test_storage/test_anndata.py#L277)),
and it fails on the Dask layer `layers["lazy"]`, which has blocks of (4, 2)
([L255](https://github.com/saeyslab/harpy/blob/51e2e16/src/harpy/_tests/test_storage/test_anndata.py#L255)).

## Cause

`write_basic_dask_dask_dense` in AnnData's `methods.py` checks the Zarr format of the group in
[0.13.5](https://github.com/scverse/anndata/blob/0.13.5/src/anndata/_io/specs/methods.py#L644):

```python
if ad.settings.auto_shard_zarr_v3 and f.metadata.zarr_format == 3:
```

and no longer does in
[0.14.0](https://github.com/scverse/anndata/blob/0.14.0/src/anndata/_io/specs/methods.py#L681):

```python
if ad.settings.auto_shard_zarr_v3:
    ...
    zarr_chunks = try_create_one_mb_subchunks(dask_chunks, elem.dtype)
dataset_kwargs = {..., "chunks": zarr_chunks, "shards": dask_chunks}
```

The upstream history shows that this follows from a deliberate change, not an accidental regression:

- [scverse/anndata#2628](https://github.com/scverse/anndata/pull/2628), "disable zarr v2 writing (at
  least as far as we can control it)", was merged 2026-09-08 and is listed under breaking changes in
  0.14.0. It removed the setting `anndata.settings.zarr_write_format`. A group that the caller opens as
  Zarr v2 is still accepted, but AnnData no longer tests that case.
- [#2680](https://github.com/scverse/anndata/pull/2680), merged on main on 2026-10-09, brought back
  automatic sharding for Dask writes, with shards equal to the Dask blocks. Main no longer wrote Zarr
  v2, so the PR has no format check.
- [#2701](https://github.com/scverse/anndata/pull/2701) backported #2680 to 0.13.x, which still writes
  Zarr v2, and added `and f.metadata.zarr_format == 3`. That backport was released in 0.13.5.
- The NumPy path, `zarr_v3_sharding`, still checks `format == 3` in
  [0.14.0](https://github.com/scverse/anndata/blob/0.14.0/src/anndata/_io/specs/methods.py#L128). Only
  the Dask dense path is affected. AnnData main is unchanged as of 2026-12-11.

The error needs all of the following:

- the target group is Zarr v2;
- the value is a dense Dask array (Dask sparse matrices go through another writer);
- its Dask blocks are regular;
- `dataset_kwargs` has neither `chunks` nor `shards`;
- `ad.settings.auto_shard_zarr_v3` is `True`, the default.

## Where Harpy is exposed

- Harpy's writer,
  [`_write_element_with_layout`](https://github.com/saeyslab/harpy/blob/51e2e16/src/harpy/_storage/_anndata.py#L814),
  passes `chunks` and `shards=None` for dense matrices at matrix paths
  ([L919](https://github.com/saeyslab/harpy/blob/51e2e16/src/harpy/_storage/_anndata.py#L919)), so the
  condition above never holds for them. This is why the Zarr v2 cases of the other write tests
  (about 25 tests parametrized over `zarr_format` `[2, 3]`) pass under 0.14.0.
- Every other element goes to AnnData with its defaults
  ([L929](https://github.com/saeyslab/harpy/blob/51e2e16/src/harpy/_storage/_anndata.py#L929)). A
  dense Dask array outside the matrix paths, written into a Zarr v2 store, therefore fails. One example
  is a Dask array in `uns`. Another is a backed `zarr.Array` value, which
  [`_prepare_anndata_value`](https://github.com/saeyslab/harpy/blob/51e2e16/src/harpy/_storage/_anndata.py#L1014)
  wraps in `da.from_zarr` whatever its path. No test covers either case, and it has not been checked
  whether any Harpy function produces them.

## Options

- **A. Keep supporting Zarr v2 writes in Harpy** (proposed for now). When the parent group is Zarr v2,
  make AnnData write the way 0.13.5 did. One way is to write those elements under
  `ad.settings.override(auto_shard_zarr_v3=False)`, which makes AnnData store chunks equal to the Dask
  blocks; this is a global setting, so check how it behaves with concurrent writes. The other way is to
  pass `chunks` equal to the Dask blocks explicitly for Dask values with regular blocks. Do not pass
  only `shards=None`: Zarr would then choose chunks that need not align with the Dask blocks, so two
  tasks could write the same chunk. In the test helper, write the Zarr v2 reference under
  `ad.settings.override(auto_shard_zarr_v3=False)`. The Dask layer is at a matrix path and is not
  among the arrays that `test_writer_keeps_anndata_defaults_for_other_arrays` compares, so the
  comparisons do not change.
- **B. Report it upstream.** Ask AnnData either to restore the format check, a one-line change that
  matches the 0.13.x backport and `zarr_v3_sharding`, or to raise a clear error for Zarr v2 groups.
  Given #2628, they may answer that Zarr v2 writes are unsupported. Either way, B does not fix Harpy
  under 0.14.0, so it complements A or C.
- **C. Drop Zarr v2 writes in Harpy, following AnnData.** Reject Zarr v2 stores on write with an
  actionable error, and remove the `2` cases of the write tests. This is a larger decision. It depends
  on whether SpatialData (0.9.0 in the stable jobs) still writes container format V01 (Zarr v2), which
  has not been checked.

## Decisions

- [x] Option A: Harpy keeps writing Zarr v2 stores, and makes AnnData 0.14 write dense Dask arrays into
      them the way AnnData 0.13.5 did. Decided 2026-12-13. In detail:
  - **The writer.** In `_write_element_with_layout`, when the parent group is Zarr v2 and the value is a
    dense Dask array with neither `chunks` nor `shards` in `dataset_kwargs`, Harpy passes `chunks` equal
    to its Dask block size (`value.chunksize`) and `shards=None`. Each Dask block then becomes one Zarr
    chunk, so no two tasks write the same chunk, as AnnData 0.13.5 did for Zarr v2.
  - **Not the global setting.** Harpy does not write those elements under
    `ad.settings.override(auto_shard_zarr_v3=False)`: that setting is global, and concurrent writes
    could interfere. Passing `chunks` is local.
  - **Only elements outside the matrix paths are concerned.** With the plan of
    [`problem_1_shard.md`](problem_1_shard.md), dense matrices always get an explicit `shards` key
    (`None` for Zarr v2), and Dask sparse matrices go through Harpy's own writer. What this covers are
    dense Dask arrays outside the matrix paths: a Dask array in `uns`, or a backed `zarr.Array` outside
    the matrix paths that `_prepare_anndata_value` wraps in Dask.
  - **The test helper.** `_write_layout_test_tables` writes the Zarr v2 reference table under
    `ad.settings.override(auto_shard_zarr_v3=False)`. In a test that is harmless. The Dask layer that
    fails is at a matrix path, which the tests do not compare with the reference, so the comparisons do
    not change.
- [x] Option B, reporting the missing format check upstream: not pursued. Harpy does not report it to
      AnnData; option A covers Harpy either way. Decided 2026-12-14.

## Open

- Does any Harpy function write a dense Dask array outside the matrix paths? Under A, the writer change
  covers that case either way; the two new tests check it.

## Tasks

- [x] Fix the reference write in `_write_layout_test_tables` in
      [`src/harpy/_tests/test_storage/test_anndata.py`](../../src/harpy/_tests/test_storage/test_anndata.py):
      write the Zarr v2 reference under `ad.settings.override(auto_shard_zarr_v3=False)`. Done
      2026-12-13: the override is `auto_shard_zarr_v3=zarr_format == 3 and ad.settings.auto_shard_zarr_v3`,
      off for Zarr v2 and unchanged for Zarr v3.
- [x] In `_write_element_with_layout` in
      [`src/harpy/_storage/_anndata.py`](../../src/harpy/_storage/_anndata.py), for Zarr v2 parents, give
      dense Dask arrays without `chunks` or `shards` the `chunks` of their Dask blocks and `shards=None`.
      Done 2026-12-13.
- [x] Two new tests, each writing into a Zarr v2 store: a Dask array in `uns`, and a backed `zarr.Array`
      outside the matrix paths. Both keep their values, and their chunks equal the Dask blocks. Done
      2026-12-13, as the two cases of
      `test_dense_dask_arrays_outside_matrix_paths_are_written_to_zarr_v2_in_dask_blocks`.
- ~~Option B, if decided: open an issue on scverse/anndata with a minimal reproduction, a Zarr v2
  group and `write_elem` of a Dask array with regular blocks.~~ Dropped 2026-12-14: option B is not
  pursued (see Decisions).
- [x] Run the three tests listed above. `uv.lock` was bumped to AnnData 0.14.0 for Python 3.13 at the
      start of this PR (see "Environment" in [`problem_1_shard.md`](problem_1_shard.md)), and `.venv`
      has it. The tests therefore fail locally until the fix, so they confirm it locally. Done
      2026-12-13: they pass with AnnData 0.14.0, the first one renamed to
      `test_writer_stores_dense_matrices_in_row_only_chunks_and_shards` by problem 1, and so do the two
      new tests.
- [x] Both problems must be fixed for the PR to pass: since the bump, the locked Python 3.13 CI job fails
      these tests too. Both are fixed locally with AnnData 0.14.0, 2026-12-14: the `test_storage`,
      `test_table` and `test_io` directories pass. The PR's CI confirms them.

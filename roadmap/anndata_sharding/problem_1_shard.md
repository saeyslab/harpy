# Dense `"storage"` blocks are shards, and Harpy shards its matrices (#270)

Problem 1 of 2 found in the stable CI jobs of
[PR #304](https://github.com/saeyslab/harpy/pull/304), run
[48594687754](https://github.com/saeyslab/harpy/actions/runs/48594687754), 2026-12-10. Problem 2 is in
[`problem_2_zarr2_issue.md`](problem_2_zarr2_issue.md). Started 2026-12-11.

The fix also implements [#270](https://github.com/saeyslab/harpy/issues/270), "Automatic sharding no
longer groups the stored chunks of dense matrices", in two steps: dense matrices first, implemented and
unit-tested, then sparse matrices (see "Second step: sparse matrices").

This is a working document. Update it when a decision is taken or a task is done, and delete it in the
last commit of the PR that fixes the problem. Links to Harpy code are permalinks at 51e2e16 (main when
this was written). Links in the tasks are relative paths without line numbers, because the code moves
while it changes.

An independent review on 2026-12-13 checked the claims, the design and the task lists against the
code, AnnData's sources and experiments. Its findings are incorporated: corrections in place, new tasks
and tests, and decisions dated 2026-12-13.

## Summary

Since AnnData 0.13.5, `read_elem_lazy(elem, chunks=None)` builds Dask blocks of the **shard** shape for
sharded Zarr arrays, where it used to build blocks of the stored (inner) chunk shape. Harpy passes
`chunks=None` in two cases: for `dense_chunks="storage"`, and for string arrays in every mode. It
documents that both keep the stored chunks, and seven tests check that. PR #304 does not cause the
failure, and main is affected in the same way.

The plan has two parts:

- **Reads.** `"storage"` and string arrays get one block per shard, or per chunk when the array is not
  sharded. Harpy passes these chunks explicitly, so the result no longer depends on the AnnData
  version. `"auto"` rounds its rows down to whole shards when its target holds at least one shard, and
  to whole inner chunks otherwise. Integers keep rounding to whole inner chunks.
- **Writes.** Harpy writes its dense matrices with its own shards of `_STORED_SHARD_BYTES` (128 MiB),
  holding whole 4 MiB inner chunks. This replaces the temporary `shards=None`. Dask inputs are
  rechunked into write blocks of whole shards, so each shard is written once.

These two parts are the first step. The second step, once the first is implemented and unit-tested,
gives sparse matrices Harpy's own shards too, and writes Dask sparse matrices in whole shards (see
"Second step: sparse matrices").

## Where CI fails

| Job                                    | AnnData                              | Result                                |
| -------------------------------------- | ------------------------------------ | ------------------------------------- |
| Python 3.12 locked, Python 3.13 locked | 0.13.4 (`uv.lock`)                   | pass                                  |
| Python 3.12 stable                     | 0.13.5 (0.14 requires Python ≥ 3.13) | these 7 fail                          |
| Python 3.13 stable                     | 0.14.0                               | these 7 fail, plus the 3 of problem 2 |

Failing tests, the same in both stable jobs (all under `src/harpy/_tests/`):

- `test_io/test_read_zarr.py::test_dense_chunk_setting_survives_attachment[3-storage-expected2]`
- `test_table/test_io/test_components_by_region.py::test_unbacked_update_reads_storage_backed_existing_matrices_with_the_settings[dense-settings1-expected_chunks1]`
- `test_table/test_io/test_components_by_region.py::test_full_update_reads_storage_backed_inputs_with_the_settings[dense-settings1-expected_chunks1-False]`
- `test_table/test_io/test_components_by_region.py::test_full_update_reads_storage_backed_inputs_with_the_settings[dense-settings1-expected_chunks1-True]`
- `test_storage/test_anndata.py::test_dense_lazy_chunks_cover_other_dimensions_empty_columns_strings_and_shards`
  (the `strings` array)
- `test_table/test_io/test_write_components_by_region.py::test_lazy_matrix_storage_setting_keeps_stored_chunks_of_storage_backed_dense_inputs_only`
- `test_table/test_io/test_write_components_by_region.py::test_storage_setting_keeps_stored_chunks_of_existing_dense_matrices_only[False]`

Each test writes its input with a plain `write_elem` and explicit `chunks`, for example
[test_read_zarr.py#L136](https://github.com/saeyslab/harpy/blob/51e2e16/src/harpy/_tests/test_io/test_read_zarr.py#L136),
[conftest.py#L44](https://github.com/saeyslab/harpy/blob/51e2e16/src/harpy/_tests/test_table/test_io/conftest.py#L44),
[test_components_by_region.py#L261](https://github.com/saeyslab/harpy/blob/51e2e16/src/harpy/_tests/test_table/test_io/test_components_by_region.py#L261)
and [test_write_components_by_region.py#L35](https://github.com/saeyslab/harpy/blob/51e2e16/src/harpy/_tests/test_table/test_io/test_write_components_by_region.py#L35).
AnnData's automatic sharding, on by default since 0.13, then adds shards to those inputs. Reading
them with `"storage"`, or reading a string array, returns blocks of the shard shape. Under AnnData
0.13.4 the same writes give the shards below, and they match the blocks CI got. Under this plan, the
blocks CI got are the correct result.

| Stored chunks | Automatic shards | Shape           | Blocks in CI        | Expected today              |
| ------------- | ---------------- | --------------- | ------------------- | --------------------------- |
| (1, 1)        | (2, 2)           | 2 × 2           | `((2,), (2,))`      | `((1, 1), (1, 1))`          |
| (3, 2)        | (6, 4)           | 12 × 5          | `((6, 6), (4, 1))`  | `((3, 3, 3, 3), (2, 2, 1))` |
| (2, 1)        | (4, 2)           | 10 × 2, strings | `((4, 4, 2), (2,))` | `((2,) * 5, (1, 1))`        |

## Cause

`read_zarr_array` in AnnData's `lazy_methods.py` changed its default
([0.13.5](https://github.com/scverse/anndata/blob/0.13.5/src/anndata/_io/specs/lazy_methods.py#L235),
[0.14.0](https://github.com/scverse/anndata/blob/0.14.0/src/anndata/_io/specs/lazy_methods.py#L251)):

```python
if chunks is None:
    if hasattr(elem, "shards") and (elem.shards is not None):
        chunks = elem.shards
    else:
        chunks = elem.chunks
```

Up to 0.13.4, `chunks=None` meant `elem.chunks`, which is the inner chunk shape of a sharded array. The
change came with [scverse/anndata#2680](https://github.com/scverse/anndata/pull/2680), "bring back
auto-sharding for dask" (merged 2026-10-09). That PR was backported to 0.13.x in
[#2701](https://github.com/scverse/anndata/pull/2701) and released in 0.13.5. Dask's `da.from_zarr`
does not follow it: in 2026.8, without `chunks`, it still uses `z.chunks`, the inner chunks. An array with
chunks of (3, 4) and shards of (6, 4) gives 3-row blocks from `da.from_zarr`, and 6-row blocks from
`read_elem_lazy(chunks=None)` under AnnData 0.14.0.

Harpy relies on the old default in three places:

- [`_decode_anndata_element`](https://github.com/saeyslab/harpy/blob/51e2e16/src/harpy/_storage/_anndata.py#L215)
  passes `chunks=None` for string arrays, and whenever `_dense_lazy_chunks` returns `None`
  ([L301](https://github.com/saeyslab/harpy/blob/51e2e16/src/harpy/_storage/_anndata.py#L301),
  [L303](https://github.com/saeyslab/harpy/blob/51e2e16/src/harpy/_storage/_anndata.py#L303)).
- [`_dense_lazy_chunks`](https://github.com/saeyslab/harpy/blob/51e2e16/src/harpy/_storage/_anndata.py#L474)
  returns `None` for `"storage"`
  ([L494](https://github.com/saeyslab/harpy/blob/51e2e16/src/harpy/_storage/_anndata.py#L494)).
- The docstring at
  [L243](https://github.com/saeyslab/harpy/blob/51e2e16/src/harpy/_storage/_anndata.py#L243) and
  [docs/development/storage.md#L711](https://github.com/saeyslab/harpy/blob/51e2e16/docs/development/storage.md#L711)
  promise that `"storage"` keeps the stored chunks.

## Why `"storage"` becomes the shard

- **It keeps the original intent.** `"storage"` was added in #264 as "pass `chunks=None`, so AnnData
  keeps the stored layout": it opts out of Harpy's row-only blocks and returns the store's native
  layout. AnnData now reads that native layout by shard. (Dask's `da.from_zarr` does not; see Cause.)
- **A shard is the unit Zarr writes and stores as one object.** The inner chunk is only the smallest
  unit that Zarr reads and decompresses. A lazy block that is one shard can be written back into the
  same layout without rechunking. This matters for the regional writer, whose output keeps the blocks
  of the existing matrix
  ([storage.md#L412](https://github.com/saeyslab/harpy/blob/51e2e16/docs/development/storage.md#L412)).
  With inner-chunk blocks, every shard would first have to be regrouped, or Zarr would rewrite it once
  for each of its blocks.
- **Inner-chunk blocks would be too small.** Once Harpy shards dense matrices, an inner-chunk
  `"storage"` would give 4 MiB blocks for Harpy's own matrices, 32 times smaller than `"auto"`.

## How `"auto"` and integers round

Today,
[`_dense_lazy_chunks`](https://github.com/saeyslab/harpy/blob/51e2e16/src/harpy/_storage/_anndata.py#L474)
rounds the requested rows down to whole stored chunks, read from `element.chunks`
([L497](https://github.com/saeyslab/harpy/blob/51e2e16/src/harpy/_storage/_anndata.py#L497),
[L506](https://github.com/saeyslab/harpy/blob/51e2e16/src/harpy/_storage/_anndata.py#L506)). After the
change:

- **`"auto"`** rounds down to whole shards when its target holds at least one shard, and to whole
  inner chunks otherwise. It never rounds up, so a block never exceeds `array.chunk-size`.
- **Integers** keep rounding down to whole inner chunks. An integer requests an explicit number of
  rows, and rounding it to whole shards could nearly halve it: a request of 1.9 shards' rows would get
  one shard. `"auto"` is a memory target, so coarser rounding fits it.

### Alignment comes from the rule, not from the default

The shard rule makes `"auto"` blocks whole shards for every target of at least one shard: at 128 MiB,
256 MiB and 1000 MiB alike (see Measurements). That `_STORED_SHARD_BYTES` equals Dask's default
`array.chunk-size` is a convenience, not what makes reads and writes fit: at the default, a block is
exactly one shard. If Dask raised its default, blocks would hold several whole shards, and nothing
would get worse.

At the default, the shard rule and inner-chunk rounding also give the same blocks. Take c rows per
stored chunk, b bytes per row, T = Dask's `array.chunk-size` and S = `_STORED_SHARD_BYTES`:

- inner-chunk rounding gives ⌊⌊T / b⌋ / c⌋ · c rows;
- shard rows are ⌊S / (c · b)⌋ · c.

The two are equal when T = S, because nested floor division by integers can be combined. Both are also
at least one chunk and are cut at the array's rows. With S = 128 MiB, this is the "32 chunks of 4 MiB
per 128 MiB block" in the comment at
[L56](https://github.com/saeyslab/harpy/blob/51e2e16/src/harpy/_storage/_anndata.py#L56). The shard
rule therefore changes `"auto"` only when `array.chunk-size` holds at least one shard but is not a
whole number of shards. Common settings do that: Dask reads `"256MB"` as decimal, which is 244 MiB,
just under two shards.

What still depends on Dask's setting is a target below one shard, when a user lowers
`array.chunk-size`, or if Dask lowered its default. `"auto"` then rounds to whole inner chunks, and the
blocks are smaller than a shard. Results stay correct, and reads cost more requests. When the blocks
are written back, the writer merges them up to one shard. When the target is not a whole fraction of a
shard, as with 96 or 100 MiB, the writer also cuts them, and a write block takes pieces of two or three
read blocks. Rounding below one shard to whole fractions of a shard would close this gap, but it was
rejected (see Decisions).

A test pins the convenience: it asserts that Dask's default `array.chunk-size` equals
`_STORED_SHARD_BYTES` (see Tasks). If Dask changes its default, the test fails, so that the choice is
revisited instead of the behaviour shifting silently.

### Measurements

These were measured with
[`scripts/shard_alignment.py`](scripts/shard_alignment.py) (Zarr 3.4.1, Dask 2026.8.0, on a local
store), using a scaled-down copy of the layout: chunks of 8 rows, 32 chunks per shard, 16 shards. The
sizes below are converted to the real layout, 4 MiB chunks and 128 MiB shards, so the 16 shards stand
for a 2 GiB matrix. The middle columns are for inner-chunk rounding. "Rechunk before writing" is what
`_rechunk_to_write_blocks`, given the shard rows, does with the blocks before Harpy writes them:
"merge" merges whole read blocks, "split and merge" also cuts read blocks, so that one read block feeds
two write blocks. The last column gives the blocks of the shard rule where they differ.

| `array.chunk-size` | Block size  | Block boundaries inside a shard | Store requests | Rechunk before writing                               | With the shard rule                                       |
| ------------------ | ----------- | ------------------------------- | -------------- | ---------------------------------------------------- | --------------------------------------------------------- |
| 32 MiB             | 0.25 shard  | 48                              | 128            | merge 4 blocks into 1                                | the same                                                  |
| 64 MiB             | 0.5 shard   | 16                              | 64             | merge 2 blocks into 1                                | the same                                                  |
| 96 MiB             | 0.75 shard  | 16                              | 64             | split and merge                                      | the same                                                  |
| 100 MiB            | 0.78 shard  | 20                              | 72             | split and merge, up to 3 read blocks per write block | the same                                                  |
| 128 MiB (default)  | 1 shard     | 0                               | 16             | none                                                 | the same                                                  |
| 200 MiB            | 1.56 shards | 10                              | 46             | split and merge                                      | 1 shard: 0 boundaries, 16 requests, no rechunk            |
| 256 MiB            | 2 shards    | 0                               | 16             | none                                                 | the same                                                  |
| 384 MiB            | 3 shards    | 0                               | 16             | none                                                 | the same                                                  |
| 500 MiB            | 3.91 shards | 4                               | 28             | split and merge                                      | 3 shards: 0 boundaries, 16 requests, no rechunk           |
| 1000 MiB           | 7.81 shards | 2                               | 22             | split and merge                                      | 7 shards (896 MiB): 0 boundaries, 16 requests, no rechunk |

- **For reads, splitting a shard costs little.** Zarr reads a whole shard in one request. Part of a
  shard takes two requests: the shard index, then one combined range of its chunks. The bytes read are
  the same in every row, and no chunk is decompressed twice. A split shard therefore costs three extra
  requests, which is negligible on a local disk and adds latency on object stores.
- **For a read followed by a write, splitting a shard costs memory.** Harpy often reads a matrix
  lazily and writes it back: the regional writer reads the existing matrix with the caller's
  `dense_chunks`, and `write_table` and `add_table_components` write lazily read tables. Blocks that
  split shards must be rechunked into whole-shard write blocks, and each write block then takes pieces
  of two read blocks. Dask keeps a read block in memory until both write blocks that use it are done.
  At 200 MiB, that is up to two 200 MiB read blocks and one 128 MiB write block per thread. With the
  shard rule, the read blocks are 128 MiB and are written as they are.

### What the shard rule costs

- **`"auto"` blocks can be smaller than the target.** Between whole numbers of shards, the blocks
  shrink: 128 MiB at 200 MiB, and 384 MiB at 500 MiB. In the worst case, a target just under two
  shards, a block is about half the target. `"auto"` already rounds down, so it already means "at most
  `array.chunk-size`", only with coarser steps now.
- **Below one shard, nothing changes.** The rule does not round up past the target, so blocks stay
  smaller than a shard. At 32 or 64 MiB, whole fractions of a shard, the writer only merges them, up
  to the accepted floor of one shard per write block (see Trade-offs). At 96 or 100 MiB, it also cuts
  them (see "Alignment comes from the rule, not from the default").
- **Large arrays in stores written by other tools are rarely affected; small ones are.** The shards
  of large arrays are mostly larger than `array.chunk-size` (see Trade-offs), so the rule does not
  apply. Small arrays get small automatic shards, and then it does. For example, a 30-row array that
  AnnData wrote with chunks of (7, 3) gets shards of (21, 9), so a 30-row target gives 21-row blocks
  instead of 28 (`test_auto_dense_chunks_read_row_bands_aligned_with_stored_chunks`, see Tasks).
  Writing such a store with Harpy changes its layout and rechunks in any case.

The `sharded` case in `test_dense_lazy_chunks_cover_other_dimensions_empty_columns_strings_and_shards`
gives the same blocks under both rules: a target of 7 rows, with chunks of 3 rows and shards of 6 rows,
gives 6 rows either way. It needs targets where the rules differ.

## Plan

### Reads

```python
def _stored_blocks(element: zarr.Array) -> tuple[int, ...]:
    """The unit Zarr writes as one object: the shard, or the chunk when unsharded (always for Zarr v2)."""
    return tuple(element.shards or element.chunks)
```

- `_dense_lazy_chunks` returns `_stored_blocks(element)` for `"storage"` instead of `None`. It still
  returns `None` for 0-d arrays.
- `_dense_lazy_chunks` rounds `"auto"` to whole shards when at least one fits:

  ```python
  unit_rows = int(element.chunks[0])
  if dense_chunks == "auto":
      ...  # bytes_per_row, and the early return for arrays without columns, as today
      requested_rows = _chunk_size_target() // bytes_per_row
      # A shard Harpy capped at the array can be longer than the array (1,048 rows for 1,000).
      if element.shards is not None and requested_rows >= min(element.shards[0], n_rows):
          unit_rows = int(element.shards[0])
  else:
      requested_rows = dense_chunks  # integers: whole inner chunks
  rows = max(requested_rows // unit_rows, 1) * unit_rows
  ```

  The comparison uses `min(element.shards[0], n_rows)`. Without it, an array shorter than its capped
  shard, with a target between its rows and the shard's rows, would be split into whole chunks instead
  of being read as one block.

- `_decode_anndata_element` passes `_stored_blocks(element)` for string arrays instead of `None`.
- `_block_length` applies the same shard rule
  ([`_block_length`](https://github.com/saeyslab/harpy/blob/51e2e16/src/harpy/_storage/_anndata.py#L577)).
  It sizes the blocks of values without a stored layout: dense values in memory that the regional writer
  wraps in Dask, and new regional entries
  ([`_write_by_region.py#L389`](https://github.com/saeyslab/harpy/blob/51e2e16/src/harpy/table/io/_write_by_region.py#L389),
  [`#L393`](https://github.com/saeyslab/harpy/blob/51e2e16/src/harpy/table/io/_write_by_region.py#L393)).
  Today, for `"auto"` and `"storage"`, it returns the rows that fit in `array.chunk-size`, unrounded:
  16,777 rows for 8,000-byte rows. Harpy's shards for those rows are 16,768 rows, so the writer would
  split every block, and each write block would take pieces of two computed blocks. Instead,
  `_block_length` rounds those rows the way `_dense_lazy_chunks` does, against the layout the value will
  be written in: down to whole shards when at least one fits, otherwise down to whole chunks. That
  layout follows from the destination's shape and dtype (`_choose_dense_stored_chunks` and
  `_choose_dense_stored_shards`). For a new entry, the shape has the table's rows. Blocks of whole
  shards are also whole chunks, so they fit unsharded destinations too. Integers stay exact, as today.

  Two clarifications:

  - **Which values this concerns.** Only dense values without a stored layout that are still split
    into Dask blocks: in-memory values the regional writer wraps through `_lazy_matrix`, and new
    regional entries. An in-memory matrix that is written as it is, such as a NumPy array passed to
    `write_table`, is not split into blocks; Zarr writes whole shards from it directly. Matrices already
    in a store go through `_dense_lazy_chunks`.
  - **Each size keeps its role.** `_block_length` does not replace the 4 MiB chunk with the shard. Three
    sizes are involved:

    | Size                  | What it is                                               | Value                                   | Role in `_block_length`                                                                                                                          |
    | --------------------- | -------------------------------------------------------- | --------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------ |
    | `array.chunk-size`    | Dask's setting for how much memory one block should hold | 128 MiB by default; users can change it | The target: how many rows a block aims for (16,777 for 8,000-byte rows). Unchanged.                                                              |
    | `_STORED_SHARD_BYTES` | Harpy's shard size on disk                               | 128 MiB, fixed                          | What the rows are rounded down to when the target holds at least one shard (16,768 rows)                                                         |
    | `_STORED_CHUNK_BYTES` | Harpy's stored chunk size on disk                        | 4 MiB, fixed                            | What the rows are rounded down to below one shard; also the building block of the shard (32 chunks, 32 × 524 = 16,768 rows) and the unit on disk |

    The first two are both 128 MiB but are different things: Dask's setting, which users can change,
    and Harpy's fixed constant. They are equal only because the shard size was chosen to match Dask's
    default.

    `_STORED_CHUNK_BYTES` matters well beyond `_block_length` below one shard. After the change it has
    four roles:

    1. **On disk, for every matrix Harpy writes, always.** It sets the inner chunks: row-only 4 MiB
       chunks for dense matrices (`_choose_dense_stored_chunks`), and the chunk length of `data`,
       `indices` and `indptr` for sparse ones (`_choose_sparse_stored_chunks`). The chunk is the unit
       Zarr compresses and decompresses, so reading a few rows costs one 4 MiB chunk, not a 128 MiB
       shard. That is the main reason to keep it small.
    2. **It shapes the shard.** A shard is a whole number of chunks: dense shards are
       `_STORED_SHARD_BYTES // chunk bytes` chunks, sparse shards the chunk length ×
       `_STORED_SHARD_BYTES // _STORED_CHUNK_BYTES`. That is why a shard has 16,768 rows, not 16,777.
    3. **The unit for rounding when no shard applies:** `"auto"` below one shard, on reads and in
       `_block_length`; integer `dense_chunks` on reads, at any size; and stores without shards (Zarr
       v2, `auto_shard_zarr_v3=False`, or matrices Harpy wrote before this change), where `"auto"` and
       integers round to whole chunks and `"storage"` gives one block per chunk.
    4. **The writer's unit when the destination has no shards.** The writer aligns write blocks to
       `(shards or chunks)[0]`, so for Zarr v2 or with sharding off, to the chunk.

    On reads, Harpy rounds to the array's own stored chunk, `element.chunks[0]`, not to the constant.
    That is 4 MiB only for matrices Harpy wrote; a store written by another tool has its own chunk size.
    The constant itself is used when writing, and in `_block_length`, which computes the destination
    layout from Harpy's constants. The shard does not replace the chunk; it adds a larger unit on top of
    it, for writes, for files, and for `"auto"` blocks from one shard up.

    Today `_block_length` rounds to nothing; 4 MiB only comes in when the writer aligns. After the
    change, it rounds against the destination layout. For 8,000-byte rows:

    | `array.chunk-size`     | Rows that fit | Today  | After                                |
    | ---------------------- | ------------- | ------ | ------------------------------------ |
    | 128 MiB (default)      | 16,777        | 16,777 | 16,768: one shard                    |
    | 200 MiB                | 26,214        | 26,214 | 16,768: one shard                    |
    | 64 MiB                 | 8,388         | 8,388  | 8,384: 16 whole chunks, half a shard |
    | integer `dense_chunks` | the integer   | exact  | exact, unchanged                     |

    The 9 rows between 16,777 and 16,768 come from rounding each chunk down to whole rows. 8,000 bytes
    do not divide 4 MiB, so each 524-row chunk leaves 2,304 bytes unused, 73,728 bytes over 32 chunks:
    9.2 rows. Today's writer, which aligns to whole chunks, splits the 16,777-row blocks in the same way.
    The misalignment is not new; the rounding removes it for any row size.

- `_prepare_anndata_value` gives backed Zarr arrays explicit blocks
  ([L1014](https://github.com/saeyslab/harpy/blob/51e2e16/src/harpy/_storage/_anndata.py#L1014)).
  It wraps them in `da.from_zarr(value)`, which gives blocks of one inner chunk (see Cause), so the
  writer has to merge 32 or more read tasks into each shard. Numeric arrays get
  `_dense_lazy_chunks(value, dense_chunks="auto")`, and other arrays `_stored_blocks(value)`.

  `_prepare_anndata_value` does not know the path, so this also applies to backed arrays outside the
  matrix paths, such as arrays in `uns`. Harpy passes no layout for those, so their Dask blocks become
  their stored layout:

  - Zarr v3: AnnData makes each Dask block a shard, with inner chunks of about 1 MB. A large array goes
    from shards of one source chunk to shards of about 128 MiB, which AnnData itself recommends: it
    warns when the shards of a large array are under 100 MB.
  - Zarr v2: Harpy's Zarr v2 branch (option A of problem 2) makes each Dask block one Zarr chunk. A
    large array goes from chunks the size of the source's to chunks of about 128 MiB, and Zarr v2 has
    no inner chunks, so reading a few rows decompresses a whole chunk. An array under 128 MiB becomes
    one chunk.

  Accepted (see Decisions): large backed arrays in `uns` are rare, the cost is limited to Zarr v2
  stores, and Zarr v3 stores gain. Applying the blocks only at matrix paths would mean passing the
  path into `_prepare_anndata_value`, which is called both on whole tables and on single components.

Checked with Zarr 3.4.1: `.shards` is `None` for Zarr v2 arrays and for unsharded Zarr v3 arrays.

### Writes (dense half of #270)

The constant is `_STORED_SHARD_BYTES = 128 * 1024 * 1024`, next to `_STORED_CHUNK_BYTES`. Like
the chunk size, it is fixed, and it does not depend on the AnnData, Zarr or Dask settings of whoever
writes the store.

```python
def _choose_dense_stored_shards(chunks, shape, itemsize) -> tuple[int, ...]:
    chunk_rows = chunks[0]
    chunk_bytes = itemsize * chunk_rows * prod(shape[1:])
    chunks_per_shard = max(_STORED_SHARD_BYTES // chunk_bytes, 1) if chunk_bytes else 1
    # Not more chunks than the array's rows need.
    chunks_per_shard = min(chunks_per_shard, max(-(-shape[0] // chunk_rows), 1))
    return (chunks_per_shard * chunk_rows, *chunks[1:])
```

In
[`_write_element_with_layout`](https://github.com/saeyslab/harpy/blob/51e2e16/src/harpy/_storage/_anndata.py#L814),
this replaces `shards=None`
([L919](https://github.com/saeyslab/harpy/blob/51e2e16/src/harpy/_storage/_anndata.py#L919)):

```python
# Needs `import anndata as ad` in _anndata.py, for ad.settings.
chunks = _choose_dense_stored_chunks(value.shape, value.dtype.itemsize)
shards = (
    _choose_dense_stored_shards(chunks, value.shape, value.dtype.itemsize)
    if parent.metadata.zarr_format == 3 and ad.settings.auto_shard_zarr_v3
    else None
)
if isinstance(value, da.Array):
    value = _rechunk_to_write_blocks(value, chosen_chunk_rows=(shards or chunks)[0])
dataset_kwargs = {**dataset_kwargs, "chunks": chunks, "shards": shards}
```

- Sharding follows AnnData's `auto_shard_zarr_v3` setting, as all other arrays already do. Zarr v2 stores
  are never sharded.
- [`_rechunk_to_write_blocks`](https://github.com/saeyslab/harpy/blob/51e2e16/src/harpy/_storage/_anndata.py#L757)
  already works for any number of rows. Given the shard rows, each shard lies in exactly one write block
  and is written once. This solves the first point under "Related limits" in #270. Its parameter and
  docstring should name the unit generically: the shard, or the chunk when unsharded.
- Because the `shards` key is always passed, `None` when unsharded, AnnData's own automatic sharding is
  skipped on every AnnData version. Passing only `chunks` would not be enough: AnnData 0.13.5 still adds
  automatic shards then. Problem 2 is not involved: it only occurs when neither `chunks` nor `shards` is
  given.
- Checked with Zarr 3.4.1: Zarr accepts a shard longer than the array, and reads and writes it
  correctly.

### Behaviour after the change

| Stored array                                                                                     | `"storage"` blocks                            |
| ------------------------------------------------------------------------------------------------ | --------------------------------------------- |
| Dense matrix written by Harpy after the change, Zarr v3, `auto_shard_zarr_v3=True` (the default) | the 128 MiB shard, equal to default `"auto"`  |
| Dense matrix written by Harpy before the change, in Zarr v2, or with `auto_shard_zarr_v3=False`  | the 4 MiB chunk, as today                     |
| Dense matrix written by other tools                                                              | that store's shard, or its chunk if unsharded |
| String array, in any mode                                                                        | its shard, or its chunk if unsharded          |

No migration is needed: a matrix gets shards the next time Harpy writes it.

### Read modes and the write rechunk

Two steps decide the blocks of a matrix that is read lazily and written back:

- **The read modes only decide the blocks of a lazy read.** These are `"auto"`, an integer and
  `"storage"`, in
  [`_dense_lazy_chunks`](https://github.com/saeyslab/harpy/blob/51e2e16/src/harpy/_storage/_anndata.py#L474).
- **The rechunk to whole shards happens when writing, whatever the read mode.** Every dense Dask
  matrix that Harpy writes goes through
  [`_write_element_with_layout`](https://github.com/saeyslab/harpy/blob/51e2e16/src/harpy/_storage/_anndata.py#L814),
  which calls
  [`_rechunk_to_write_blocks`](https://github.com/saeyslab/harpy/blob/51e2e16/src/harpy/_storage/_anndata.py#L757).
  The writer does not know how, or whether, the matrix was read; it only sees the blocks it gets.

#### How `"auto"` uses Dask's `array.chunk-size`

"Chunk" means two different things here:

- **Zarr chunks and shards** are pieces of the array on disk. Harpy's writer fixes them when it
  writes, from its own constants (4 MiB chunks in 128 MiB shards). Dask settings play no part in this.
- **Dask chunks**, called blocks in Harpy's code, are pieces of the lazy array in memory. One Dask task
  computes one block and holds it in memory whole.

Dask's `array.chunk-size` setting is about blocks: how much memory one block should hold. Dask uses it
for its own `chunks="auto"`, and Harpy's `"auto"` borrows the same setting as its target, so one setting
sizes blocks across Dask and Harpy (see the comment at
[L47](https://github.com/saeyslab/harpy/blob/51e2e16/src/harpy/_storage/_anndata.py#L47)). For a lazy
read with `"auto"`, after `dask.config.set({"array.chunk-size": "200MiB"})`:

1. [`_chunk_size_target`](https://github.com/saeyslab/harpy/blob/51e2e16/src/harpy/_storage/_anndata.py#L390)
   reads the setting: 200 MiB, or 209,715,200 bytes. This is the only point where it comes in.
2. The requested rows are the rows that fit in it: 209,715,200 ÷ 8,000 bytes per row = 26,214
   ([L503](https://github.com/saeyslab/harpy/blob/51e2e16/src/harpy/_storage/_anndata.py#L503)).
3. Harpy rounds them to the stored layout: down to whole shards, 16,768 rows. A block then never
   splits a shard and never exceeds the target.
4. Harpy passes these chunks explicitly, `read_elem_lazy(element, chunks=(16768, -1))`
   ([L303](https://github.com/saeyslab/harpy/blob/51e2e16/src/harpy/_storage/_anndata.py#L303)). Dask
   chooses nothing itself; it builds an array with the blocks it is given. Each block is read from
   disk only when a task computes it.

The setting plays no part with an integer `dense_chunks`, whose requested rows are the integer, or with
`"storage"`, whose blocks are the stored shards or chunks. It never changes what is on disk. It is read
when the lazy array is built, so changing it afterwards does not affect arrays already built. Most
users never set it, so `"auto"` normally works from Dask's default of 128 MiB: one shard per block.

##### The contract at a glance

The same table is at the top of the docstring of `_dense_lazy_chunks`:

```text
              step 1: requested rows      step 2: rounded down to                 blocks span
  "storage"   -                           -  (one block per stored shard,         the stored layout
                                             or per chunk without shards)         (may split columns)
  "auto"      rows that fit in            whole shards if >= 1 shard fits,        all columns
              array.chunk-size            otherwise whole stored (inner) chunks
                                          (>= 1 chunk; 4 MiB for Harpy's matrices)
  integer     the integer                 whole stored (inner) chunks             all columns
                                          (>= 1 chunk)

  Step 1 sets the memory per task (the user's setting); step 2 aligns it with the
  stored layout (the store's). A block holds more than the requested rows only
  when one stored (inner) chunk does.
```

`"auto"` does not go straight to the shards, because that is what `"storage"` does, and the shards
are a poor answer to how much memory one Dask task should hold. Whoever wrote the store chose them: one
128 MiB shard for a matrix Harpy wrote, 722 MiB shards that split the columns for a matrix AnnData wrote
from memory, no shards at all (4 MiB chunks) in a Zarr v2 store. With blocks equal to shards, the memory
per task would depend on who wrote the file, and `array.chunk-size` would have no effect. For Harpy's
own matrices at the default setting, the target lands exactly on the shards, because the shard size was
chosen to match Dask's default.

##### Stores with large shards

A target below one shard rounds to whole inner chunks, so the blocks stay near the target and cut
through the shards. In the AnnData-written store above (200,000 × 2,000 float32, shards of 96,875 rows
made of 31 inner chunks of 3,125 rows), `"auto"` at 128 MiB requests 16,777 rows and rounds them down to
5 chunks: 15,625 rows, 119 MiB, all columns. That is about 6.2 blocks per shard, drawn to scale at 2
characters per chunk:

```text
shards   |                           shard 0                           |  shard 1
chunks   | | | | | | | | | | | | | | | | | | | | | | | | | | | | | | | | | | | | |
"auto"   | block 0 | block 1 | block 2 | block 3 | block 4 | block 5 | block 6 |
```

Reading costs little extra: Zarr reads only each block's inner chunks through the shard index, and no
chunk is decompressed twice. Writing back does not depend on the source's shards: Harpy writes its own
layout, with 128 MiB shards, and regroups the blocks into those.

Checked with `_dense_lazy_chunks` on the same store:

| Setting           | Blocks                                                             |
| ----------------- | ------------------------------------------------------------------ |
| `"auto"`, 128 MiB | 15,625 rows: 5 chunks, all columns                                 |
| `"auto"`, 1 GiB   | 96,875 rows: one whole shard, since the target now holds one       |
| integer 30,000    | 28,125 rows: 9 chunks                                              |
| `"storage"`       | 96,875 × 1,953: one 722 MiB block per shard, splitting the columns |

The one case where a block exceeds the target is a stored chunk larger than the target: a block never
splits a chunk, so it holds at least one. With 191 MiB chunks, `"auto"` gives one chunk of 25,000 rows
per block.

##### The flowchart and the row diagram

The flowchart shows how the block size of a lazy read is decided, and what the writer does with the
blocks. `array.chunk-size` enters only on the `"auto"` branch, and only as a memory target; the layout
on disk comes from Harpy's constants alone. For a Zarr v2 store, or with `auto_shard_zarr_v3=False`,
there are no shards: `"auto"` and integers round to whole chunks, `"storage"` gives one block per chunk,
and the writer aligns its write blocks to whole chunks.

```mermaid
flowchart TD
    start(["Lazy read of a dense matrix<br/>(read_table, read_zarr, regional writers)"]) --> mode{"dense_chunks"}
    mode -- "'auto' (default)" --> target["Target: Dask's array.chunk-size,<br/>read once, when the lazy array is built<br/>(128 MiB unless the user set it)"]
    target --> requested["Requested rows =<br/>target ÷ bytes per row"]
    requested --> fits{"Requested rows hold<br/>at least one shard?"}
    fits -- yes --> shards["Round down to whole shards"]
    fits -- "no, or not sharded" --> chunks["Round down to whole chunks,<br/>at least one"]
    mode -- "an integer" --> integer["Requested rows = the integer"]
    integer --> chunks
    mode -- "'storage'" --> stored["One block per shard,<br/>or per chunk if not sharded"]
    shards --> lazy["read_elem_lazy(element, chunks=(rows, -1)):<br/>Dask blocks of that many rows, all columns.<br/>Nothing is read from disk yet"]
    chunks --> lazy
    stored --> lazy_stored["read_elem_lazy(element, chunks=stored shape):<br/>one block per shard or chunk, which may split<br/>columns in stores written by other tools"]
    lazy_stored --> written
    lazy --> written{"Written back<br/>by Harpy?"}
    written -- no --> compute(["Each task reads and<br/>computes one block"])
    written -- yes --> whole{"_rechunk_to_write_blocks:<br/>blocks of whole shards?"}
    whole -- yes --> as_is["Written as they are"]
    whole -- "no: smaller, and a whole<br/>fraction of a shard" --> merge["Merged up to one shard"]
    whole -- "no: otherwise" --> split["Split and merged into whole shards:<br/>a write block takes pieces<br/>of two or more read blocks"]
    as_is --> disk[("On disk: 4 MiB chunks in 128 MiB shards,<br/>from Harpy's constants, whatever the read")]
    merge --> disk
    split --> disk
```

The row diagram is drawn to scale, 14 characters per shard. It compares `"auto"` at 200 MiB with an
integer request, both as they behave after the change:

```text
8,000 bytes per row: chunks of 524 rows (4 MiB), shards of 16,768 rows (32 chunks, 128 MiB)

shards                |   shard 0   |   shard 1   |   shard 2   |   shard 3   |
"auto", 200 MiB       |   block 0   |   block 1   |   block 2   |   block 3   |   26,214 rows requested: one whole shard
dense_chunks=30_000   |        block 0         |        block 1         |        29,868 rows: 57 whole chunks
write blocks          |   write 0   |   write 1   |   write 2   |   write 3   |
```

With `"auto"`, the read blocks are the write blocks, so each shard is written once, as it was read.
With an integer that is not a multiple of a shard's rows, write 1 takes the end of block 0 and the start
of block 1, so both stay in memory until write 1 is done. `dense_chunks=33_536`, two shards, would be
written as read.

#### Read blocks and what the writer does with them

Because of these two steps, the read mode decides whether the blocks already fit the shards when they
reach the writer, and so whether the writer has to rechunk them. The table takes a matrix that Harpy
wrote, read and written back: float32 with 2,000 columns, so 8,000 bytes per row, chunks of 524 rows
(4 MiB) and shards of 16,768 rows (128 MiB). For `"auto"`, the requested rows are Dask's
`array.chunk-size` divided by the bytes per row; for an integer, they are the integer itself.

| Read with                                            | Requested rows          | Read blocks                                  | What the writer does                                                                                                                   |
| ---------------------------------------------------- | ----------------------- | -------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------- |
| `"auto"`, `array.chunk-size` = 128 MiB (the default) | 16,777                  | 16,768 rows: one whole shard                 | nothing: they are already whole shards                                                                                                 |
| `"auto"`, `array.chunk-size` = 200 MiB               | 26,214 (1.56 shards)    | 16,768 rows: rounded down to one whole shard | nothing                                                                                                                                |
| `"auto"`, `array.chunk-size` = 64 MiB                | 8,388 (below one shard) | 8,384 rows: rounded down to 16 whole chunks  | merges two blocks into one shard                                                                                                       |
| `"storage"`                                          | none                    | 16,768 rows: one shard                       | nothing                                                                                                                                |
| `dense_chunks=33_536`                                | 33,536 (two shards)     | 33,536 rows: 64 whole chunks, as requested   | nothing                                                                                                                                |
| `dense_chunks=30_000`                                | 30,000 (1.79 shards)    | 29,868 rows: rounded down to 57 whole chunks | splits and merges them into blocks of one shard                                                                                        |
| `dense_chunks=5_000`                                 | 5,000                   | 4,716 rows: rounded down to 9 whole chunks   | splits and merges them into blocks of one shard: up to 5 read blocks per write block, because 9 chunks do not divide the 32 of a shard |

The two `"auto"` rows that need no rechunk get there differently. At 128 MiB, Dask's default, the
target is exactly one shard, because the shard size was chosen to match it. At 200 MiB, the shard rule shrinks the block to one shard, 128 MiB, smaller than
the target, because 1.56 shards round down to one. Without the shard rule, the block would be 26,200
rows (50 chunks, 200 MiB). The writer would then cut at every 16,768 rows, so the second write block
(rows 16,768 to 33,536) would take rows from both the first and the second read block (see "How
`"auto"` and integers round").

The other cases follow the same rules:

- Dask arrays that the caller supplies keep their own blocks, and the writer rechunks them to whole
  shards in the same way.
- Values in memory that are written as they are, are not rechunked; Zarr writes whole shards from them
  directly. Values in memory that the regional writer wraps in Dask, and new regional entries, get
  blocks from `_block_length`, which applies the same shard rule (see Reads).
- Backed Zarr arrays that `_prepare_anndata_value` wraps in Dask get blocks from `_dense_lazy_chunks`
  (see Reads), not from `da.from_zarr`'s default of one inner chunk per block.
- Zarr v2 stores, or `auto_shard_zarr_v3=False`, have no shards. The writer then aligns to whole 4 MiB
  chunks, as it does today.
- A store written by another tool is rewritten in Harpy's layout, so the writer aligns to Harpy's
  shards, not to the source's.

What ends up on disk is the same in every case: whole shards. The `"auto"` shard rule and the integer
rule only decide whether the writer has to rechunk on the way. With `"auto"` above one shard it never
does, for reads of Harpy's matrices and for the values `_block_length` sizes alike; with an integer it
does unless the integer is a multiple of a shard's rows. Caller-supplied Dask arrays keep their blocks,
so whether they need a rechunk depends on the caller.

## Trade-offs

- **Write memory has a floor of one shard.** Today, write blocks keep about the memory of the input
  blocks, with 4 MiB as the minimum. With shards, every write block holds at least one 128 MiB shard,
  and Zarr has to hold a whole shard to write it. Inputs with small blocks are merged up to that size.
  This is the cost that the comment at
  [L57](https://github.com/saeyslab/harpy/blob/51e2e16/src/harpy/_storage/_anndata.py#L57) warns about.
  It is accepted here for three reasons:
  - the default lazy read blocks are already 128 MiB;
  - Harpy rewrites whole matrices, never parts of a shard;
  - the file count drops by 32: for example, a 10 GiB matrix is stored as 80 shard objects instead of
    2,560 chunk objects.

  A smaller target, for example 32 MiB, lowers the floor and makes targets below one shard rarer. It
  gives four times as many files, though, and four store requests per default `"auto"` block instead
  of one. With the shard rule, both sizes give `"auto"` blocks of whole shards at the default.

  A larger layout, with inner chunks equal to `array.chunk-size` (128 MiB) and shards of five times
  that (640 MiB), was considered and rejected (see Decisions). It ties together three sizes that each
  bound a different cost:

  | Size        | Bounds                                                                                       | Plan               | Rejected alternative |
  | ----------- | -------------------------------------------------------------------------------------------- | ------------------ | -------------------- |
  | Inner chunk | the cost of a partial read (Zarr decompresses whole chunks), and the smallest possible block | 4 MiB              | 128 MiB              |
  | Shard       | the number of files, and the memory of a write block (Zarr writes whole shards)              | 128 MiB            | 640 MiB              |
  | Block       | the memory of one Dask task, chosen when reading                                             | `array.chunk-size` | `array.chunk-size`   |

  What it would cost:

  1. **Five times more write memory.** Every write block must hold whole shards: at least 640 MiB per
     block and thread, plus Zarr's buffer for the shard. When Harpy reads its own matrix in 128 MiB
     blocks and writes it back, the writer must merge five read blocks into each write block. The only
     alternative is rewriting partial shards, which reads shards back and writes them twice (see the
     shard-writes table above).
  2. **Partial reads 32 times as costly.** Reading a few rows decompresses a whole chunk: 128 MiB
     instead of 4 MiB, for example when selecting a region or sample, or indexing a backed table.
  3. **No memory control below 128 MiB.** A block never splits a chunk, so `"auto"` could not make
     blocks smaller than 128 MiB, even with a lower `array.chunk-size` on a laptop or a GPU. With 4 MiB
     chunks, blocks can go down to 4 MiB.
  4. **640 MiB blocks for readers that read by shard:** AnnData's lazy reader and Harpy's `"storage"`.
     With 128 MiB shards they get blocks of the default size.
  5. **"Equal to `array.chunk-size`" cannot be literal.** The stored layout must not depend on the
     Dask settings of whoever wrote the store (#270, and the comment at `_STORED_CHUNK_BYTES`), so it
     would be a fixed 128 MiB, and a user with another setting would read misaligned blocks.

  What it would gain is five times fewer files:

  | Matrix  | 4 MiB chunks, no shards | 128 MiB shards (plan) | 640 MiB shards |
  | ------- | ----------------------- | --------------------- | -------------- |
  | 10 GiB  | 2,560                   | 80                    | 16             |
  | 100 GiB | 25,600                  | 800                   | 160            |
  | 1 TiB   | 262,144                 | 8,192                 | 1,639          |

  The 128 MiB shards already remove most of the file-count problem that shards are for, 32 times fewer
  files than unsharded. The step from 800 to 160 files for a 100 GiB matrix rarely matters, while the
  extra write memory matters on every write. The balance could tip for tables of a TiB or more, or on
  object stores with a high cost per object. Even then, a larger shard on the same 4 MiB chunks,
  accepting the higher write memory, is the better option, rather than larger chunks.

- **Writing in-memory matrices with shards.** A matrix in memory, written whole, makes Zarr encode up to
  its `async.concurrency` shards at once (10 by default), each held uncompressed and compressed. Dask
  inputs do not have this problem: `dask.array.store` writes one write block at a time. Measured with
  [`scripts/write_memory.py`](scripts/write_memory.py) on a 1 GiB float32 matrix with 2,048 columns
  (chunks of 512 rows, shards of 16,384 rows), each case in its own process, Zarr 3.4.1, Dask 2026.8.0,
  AnnData 0.14.0:

  | Write                                                | Peak above baseline                                                           | Time  |
  | ---------------------------------------------------- | ----------------------------------------------------------------------------- | ----- |
  | NumPy, no shards                                     | 281 MiB                                                                       | 0.4 s |
  | NumPy, shards, written whole                         | 1,748 MiB; 1,752 MiB for 2 GiB; 1,068 MiB at a concurrency of 4, 689 MiB at 2 | 0.3 s |
  | NumPy, shards, wrapped in Dask with one-shard blocks | 1,507 MiB; 2,533 MiB for 2 GiB                                                | 1.8 s |
  | **NumPy, shards, one shard at a time (the plan)**    | **472 MiB, also for 2 GiB**                                                   | 0.4 s |
  | Dask, shards                                         | 471 MiB; 475 MiB for 2 GiB                                                    | 0.4 s |
  | Dask, no shards                                      | 288 MiB                                                                       | 0.3 s |

  Written whole, the peak grows with Zarr's concurrency, not with the matrix size. Wrapping the array in
  Dask makes it worse, because `dask.array.from_array` (Dask 2026.8) copies any array that has a
  `copy` method before wrapping it, so the peak then grows with the matrix size; `name=False` does not
  avoid that copy. Written one shard at a time, an in-memory matrix costs about as much as a Dask input,
  whatever its size. The plan writes NumPy arrays that way (see Decisions); other in-memory types, such
  as GPU arrays, keep AnnData's own writer.

- **Dask blocks that split shards are rechunked into whole shards before writing.** A shard is one
  object on disk: its compressed inner chunks plus an index of where each one sits. Zarr can read part
  of a shard, but cannot write part of one in place. To change some inner chunks of a shard that
  already exists, it reads the whole shard, replaces those chunks, and writes the whole object again.
  A shard shared by two write blocks is therefore read back once and written twice.
  `_rechunk_to_write_blocks` prevents this, as it already does for unsharded chunks today (see
  `test_misaligned_dask_inputs_write_each_stored_chunk_once`). With shards, the unit grows from 4 MiB
  to 128 MiB, so a shared unit costs 32 times more to rewrite.

  Measured with [`scripts/shard_writes.py`](scripts/shard_writes.py), on the same scaled-down layout as
  above, with `dask.array.store` on 8 threads, as AnnData writes Dask arrays:

  | Dask blocks                   | Lock            | Shard writes         | Shards read back | Bytes written        | Rows lost               |
  | ----------------------------- | --------------- | -------------------- | ---------------- | -------------------- | ----------------------- |
  | 1 shard (aligned)             | with or without | 16, one per shard    | 0                | 1.91 MiB             | 0                       |
  | 1.56 shards                   | yes             | 26, ten shards twice | 10               | 2.55 MiB (+33%)      | 0                       |
  | 1.56 shards                   | no              | 26                   | 1 to 2           | about 2 MiB          | 624 to 848 of 4,096     |
  | 0.97 shard, every shard split | yes             | 32                   | 16               | about 2.5 MiB (+30%) | 0                       |
  | 0.97 shard, every shard split | no              | 32                   | 2 to 3           | about 2 MiB          | 1,016 to 1,080 of 4,096 |

  The ranges come from several runs; the rows lost without a lock vary between runs and machines.

  Correctness does not depend on the rechunk today. AnnData writes Dask arrays with
  `da.store(elem, g)`, whose default `lock=True` makes Dask choose a lock that fits the scheduler: a
  thread lock, a multiprocessing manager lock, or `distributed.Lock`. The writes of one array therefore
  never overlap, and blocks that split shards still give the right values, at the cost of the read-back
  and the second write. With aligned write blocks, correctness no longer depends on that lock. The cost
  of the rechunk itself is memory: a write block can take pieces of two read blocks (see "How `"auto"`
  and integers round").

- **Stores written by other tools can have very large shards.** For arrays written from memory, AnnData
  aims at shards of 1 GB uncompressed. Measured with Zarr 3.4.1 for float32 matrices, under that target
  and with Zarr's default chunks (metadata only):

  | Shape           | Inner chunks        | Shards                 |
  | --------------- | ------------------- | ---------------------- |
  | 200,000 × 2,000 | (3125, 63), 0.8 MiB | (96875, 1953), 722 MiB |
  | 1,000,000 × 50  | (62500, 4), 1.0 MiB | (750000, 48), 137 MiB  |
  | 2,000,000 × 500 | (31250, 8), 1.0 MiB | (968750, 248), 916 MiB |

  For such stores, a `"storage"` block can approach 1 GB and does not span all columns. `"storage"` is
  opt-in, and AnnData's own lazy default now returns the same blocks. The docstrings must say that a
  `"storage"` block is one shard, whose size the writer of the store chose. `"auto"`, the default,
  stays row-only and sized by `array.chunk-size`.

## Decisions

- [x] `"storage"` means the shard, or the chunk when the array is not sharded. Decided 2026-12-11.
- [x] String arrays follow the same rule.
- [x] `"auto"` rounds down to whole shards when its target holds at least one shard, and to whole inner
      chunks otherwise. It never rounds up. Decided 2026-12-11 (see "How `"auto"` and integers round").
- [x] Integers keep rounding down to whole inner chunks.
- [x] The dense half of #270 lands in the same PR. Dense shards follow `auto_shard_zarr_v3` and are only
      written to Zarr v3 stores.
- [x] Shard target: `_STORED_SHARD_BYTES` is 128 MiB, a fixed constant that does not depend on anyone's
      Dask settings. It trades the floor of one shard per write block against the number of files (see
      Trade-offs). It equals Dask's default `array.chunk-size`, so that default `"auto"` blocks are
      exactly one shard. That is a convenience, not a requirement (see "Alignment comes from the rule,
      not from the default").
- [x] A test asserts that Dask's default `array.chunk-size` equals `_STORED_SHARD_BYTES`, so that a
      change of Dask's default is noticed. Decided 2026-12-12.
- [x] Rejected: rounding `"auto"` below one shard to whole fractions of a shard. It would make blocks
      always fit within shards, also at 96 or 100 MiB. But it adds a third rounding rule, gives tiny
      blocks when the number of chunks per shard has few divisors (wide rows: 3 MB rows give 44 chunks
      per shard), and makes the code harder to follow and maintain. Decided 2026-12-12.
- [x] Rejected: inner chunks equal to `array.chunk-size` (128 MiB) in shards of five times that
      (640 MiB). It would give five times fewer files, but needs five times more write memory, makes
      partial reads 32 times as costly, takes away memory control below 128 MiB, and would tie the
      stored layout to a Dask setting. The plan keeps 4 MiB chunks in 128 MiB shards. If tables of a TiB
      or more become a use case, the shard size, one constant, can be raised on the same 4 MiB chunks
      (see Trade-offs). Decided 2026-12-13.
- [x] The sparse half of #270 lands in this PR too, as a second step, after the dense step is
      implemented and unit-tested. Its own decisions are in "Second step: sparse matrices". Decided
      2026-12-12.
- [x] `_block_length` applies the shard rule to dense values without a stored layout: in-memory values
      the regional writer wraps in Dask, and new regional entries. It rounds against the layout the
      value will be written in; integers stay exact (see Reads). Decided 2026-12-13.
- [x] Arrays of a single chunk are sharded too, with one chunk per shard. The shard index costs a few
      hundred bytes, and one rule is easier to follow than an exception. Decided 2026-12-13.
- [x] In-memory matrices with shards are written one shard at a time, dense and sparse alike (see
      "Writing in-memory matrices with shards" under Trade-offs). Written whole, Zarr encodes up to its
      `async.concurrency` shards at once. Decided 2026-12-13.
  - Dense, in the first step (done): AnnData creates the array and its encoding from an empty slice,
    and the shards are then assigned one at a time. Not by wrapping the array in Dask:
    `dask.array.from_array` copies the array first.
  - Sparse, in the second step: in-memory SciPy matrices go through the same streaming writer as Dask
    sparse matrices, instead of through AnnData's writer with explicit shards (see "Second step:
    sparse matrices").
- [x] The explicit blocks that `_prepare_anndata_value` gives backed Zarr arrays also apply outside the
      matrix paths, such as in `uns`, and become the stored layout there: shards of about 128 MiB in
      Zarr v3, and chunks of about 128 MiB in Zarr v2 for large arrays (see Reads). Accepted rather
      than passing the path into `_prepare_anndata_value`. Decided 2026-12-13.

## Open

- ~~Decide problem 2 before writing this plan's Zarr v2 tests.~~ Resolved 2026-12-13: option A, Harpy
  keeps writing Zarr v2 stores (see [`problem_2_zarr2_issue.md`](problem_2_zarr2_issue.md)). This
  plan's Zarr v2 branches and tests stay.
- ~~Measure the peak memory of an in-memory dense write with 128 MiB shards.~~ Measured 2026-12-13: up
  to about 2 GiB written whole, so in-memory matrices are now written one shard at a time (see
  Decisions, and "Writing in-memory matrices with shards" under Trade-offs).

Add questions that come up during implementation here.

## Tasks: dense matrices (first step)

### Environment

- [x] Bump AnnData in `uv.lock` with `uv lock --upgrade-package anndata`. This gives AnnData 0.13.5 for
      Python 3.12 and 0.14.0 for Python 3.13 and later, plus scverse-misc 0.1.10 for Python 3.13 and
      later; nothing else changes. `.venv`, on Python 3.13, was synced with `uv sync --extra dev` and has
      AnnData 0.14.0. The 10 tests that fail in the Python 3.13 stable CI job, of both problems, now fail
      locally too, and the locked CI jobs fail them until both problems are fixed. Done 2026-12-13.
- [x] Upgrade mudata to 0.4.2 with `uv lock --upgrade-package mudata`, which changes only mudata, then
      sync. mudata 0.4.1 fails on import with AnnData 0.14 (a dataclass `TypeError`), which breaks the
      clustering tests that use FlowSOM. Done 2026-12-13.

### Code, in [`src/harpy/_storage/_anndata.py`](../../src/harpy/_storage/_anndata.py)

- [x] Add `_stored_blocks`, and use it in `_dense_lazy_chunks` for `"storage"` and in
      `_decode_anndata_element` for string arrays. Done in part 1, 2026-12-13.
- [x] In `_dense_lazy_chunks`, round `"auto"` to whole shards when its target holds at least one shard,
      comparing with `min(element.shards[0], n_rows)`. Done in part 1, 2026-12-13.
- [x] Add `_STORED_SHARD_BYTES` and `_choose_dense_stored_shards`. Done in part 2, 2026-12-13.
- [x] In `_block_length`, round dense `"auto"` and `"storage"` rows to whole shards of the destination
      layout when at least one fits, otherwise to whole chunks; integers stay exact. Done in part 3,
      2026-12-13.
- [x] In `_write_element_with_layout`, write NumPy matrices with shards one shard at a time: AnnData
      creates the array from an empty slice, then a loop assigns one shard per step. Done in part 2,
      2026-12-13.
- [x] In `_prepare_anndata_value`, give backed Zarr arrays explicit blocks: `_dense_lazy_chunks(value,
dense_chunks="auto")` for numeric arrays, `_stored_blocks(value)` for the others. Done in part 3,
      2026-12-13. As in lazy reads, the encoding decides: arrays with AnnData's `string-array`
      encoding get `_stored_blocks`, all others `_dense_lazy_chunks`.
- [x] Add `import anndata as ad`. In `_write_element_with_layout`, pass shards for Zarr v3 parents when
      `ad.settings.auto_shard_zarr_v3` is set, and rechunk Dask inputs to whole shards. Done in part 2,
      2026-12-13.
- [x] Rename the parameter of `_rechunk_to_write_blocks`, and update its docstring and the docstrings
      of `_write_element_with_layout` and `_write_anndata_element`. Done in part 2, 2026-12-13: the
      parameter is now `unit_rows`, the rows of a write unit (a shard, or a stored chunk without
      shards).

### Tests

Tests that lower `_STORED_CHUNK_BYTES` must lower `_STORED_SHARD_BYTES` as well. Otherwise every small
test array is a single shard capped at its rows: tests of several shards, such as the counting-store
test, then pass without exercising more than one shard.

- [x] Rework the seven failing tests (done in part 1, 2026-12-13):
  - pass explicit `shards` in their inputs, rather than relying on AnnData's default automatic sharding;
  - expect shard blocks for `"storage"`;
  - add unsharded inputs, which keep chunk blocks.

  The fixture `regional_store` and the helpers `_dense_store` and `_input_matrix` take a `shards`
  argument, `None` by default. Two of the seven were renamed, as their names said "keeps stored chunks":
  `test_lazy_matrix_storage_setting_keeps_stored_layout_of_storage_backed_dense_inputs_only` and
  `test_storage_setting_keeps_stored_layout_of_existing_dense_matrices_only`.

- [x] Rework the tests the plan breaks besides those seven. The review found them by applying the dense
      step to the code temporarily and running the read and regional-writer test modules:
  - Done in part 1:
    [`test_auto_dense_chunks_read_row_bands_aligned_with_stored_layout`](../../src/harpy/_tests/test_table/test_io/test_read.py),
    renamed from `..._stored_chunks`, the case `((7, 3), 30, 28)`. AnnData auto-shards that input to
    (21, 9), so the shard rule gives 21-row blocks instead of 28. Its input now has explicit `shards`,
    and sharded cases were added.
  - Done in part 2:
    [`test_automatic_sharding_applies_to_sparse_matrices_only`](../../src/harpy/_tests/test_storage/test_anndata.py),
    both cases. It asserted that dense matrices have no shards, and they now have Harpy's shards.
    Renamed to `test_automatic_sharding_setting_gives_dense_matrices_harpys_shards`, with in-memory and
    Dask inputs, and the setting on and off; renamed again in sparse part 3 to
    `test_automatic_sharding_setting_gives_matrices_harpys_shards`, once sparse matrices got Harpy's
    shards too.
  - Done in part 2:
    [`test_misaligned_dask_inputs_write_each_stored_chunk_once`](../../src/harpy/_tests/test_storage/test_anndata.py):
    it counted writes per chunk object, and a shard is one object. It now counts per shard, with
    `_STORED_SHARD_BYTES` lowered so that the array spans several shards, and keeps an unsharded case.
    Renamed to `test_misaligned_dask_inputs_write_each_shard_or_chunk_once`.
  - Done in part 1:
    [`test_dense_chunks_default_to_whole_rows_and_storage_keeps_disk_layout`](../../src/harpy/_tests/test_table/test_io/test_read.py),
    renamed from `..._keeps_disk_chunks`, passed only because AnnData's automatic shards happened to
    equal its (1, 2) chunks. Its input now has explicit `shards`, with an unsharded and a sharded case.

  The write modules (`test_write`, `test_updates`, `test_write_table_updates`, `test_add_table_updates`,
  `test_lazy_reads`, `test_write_raw`) passed with the dense step applied: 297 tests.

  Part 3 broke two more, which the review's list missed: the new dense entries of
  `test_auto_settings_read_existing_matrices_as_read_table_and_size_new_entries` and of
  `test_storage_setting_keeps_stored_layout_of_existing_dense_matrices_only`. With the real 4 MiB
  chunks, their 12-row entry is one stored chunk, so `_block_length` gives one 12-row block instead of
  3 rows. Both now lower the constants to stored chunks of one row in shards of 2 rows, so the 3 rows
  that fit in `array.chunk-size` round down to one shard of 2 rows. Done in part 3, 2026-12-13.

- [x] String arrays, sharded and unsharded. Done in part 1, 2026-12-13.
- [x] `"auto"` on a sharded array (done in part 1, 2026-12-13, in the new test
      `test_dense_lazy_chunks_round_auto_to_whole_shards_when_one_fits` and in the sharded cases of
      `test_auto_dense_chunks_read_row_bands_aligned_with_stored_layout` and
      `test_integer_dense_chunks_round_down_to_stored_row_chunks`):
  - a target below one shard rounds to inner chunks;
  - a target between whole numbers of shards rounds down to whole shards;
  - an integer request above one shard keeps inner-chunk rounding;
  - the `sharded` case in `test_dense_lazy_chunks_cover_other_dimensions_empty_columns_strings_and_shards`
    gets targets where the two rules differ, and its docstring no longer says that blocks align with
    the inner chunks, not the shards.
- [x] A matrix read with `"auto"` at a target between whole numbers of shards is written back without a
      rechunk: `_rechunk_to_write_blocks` returns it unchanged. Done in part 2, 2026-12-13:
      `test_auto_blocks_of_a_sharded_matrix_are_written_back_as_they_are`.
- [x] `_choose_dense_stored_shards`, parametrized like `test_chosen_dense_stored_chunks_are_row_only_and_valid_for_zarr`:
      large arrays, small arrays, a row larger than the shard target, and empty axes. Done in part 2,
      2026-12-13: `test_chosen_dense_stored_shards_hold_whole_chunks_and_are_valid_for_zarr`.
- [x] Writer (done in part 2, 2026-12-13):
  - shards on Zarr v3;
  - no shards on Zarr v2, or with `auto_shard_zarr_v3=False` (Harpy keeps writing Zarr v2, option A
    of problem 2);
  - values unchanged, in the `test_writer_stores_dense_matrices_in_row_only_chunks` family.

  Covered by `test_writer_stores_dense_matrices_in_row_only_chunks_and_shards`, renamed from
  `..._row_only_chunks`, and by `test_automatic_sharding_setting_gives_matrices_harpys_shards`.

- [x] Write blocks of whole shards, and each shard written once, extending the counting-store test.
      Done in part 2, 2026-12-13: `test_misaligned_dask_inputs_write_each_shard_or_chunk_once`.
- [x] Default `"auto"` blocks equal the shards of a matrix written by Harpy. Done in part 2,
      2026-12-13: the `array.chunk-size` = `_STORED_SHARD_BYTES` case of
      `test_auto_blocks_of_a_sharded_matrix_are_written_back_as_they_are`.
- [x] `_block_length`: dense `"auto"` blocks of an in-memory value, and of a new regional entry, are
      whole shards of the destination layout, so the writer returns them unchanged; integers stay exact.
      Done in part 3, 2026-12-13:
      `test_dense_blocks_without_stored_layout_round_to_the_layout_they_are_written_in`, including a new
      entry whose layout follows from the table's rows, not the input's.
- [x] `_dense_lazy_chunks` with an array shorter than its capped shard and a target between the array's
      rows and the shard's: one block for the whole array. Done in part 1, 2026-12-13.
- [x] A NumPy matrix with shards is assigned one shard at a time, each shard written once and none read
      back, with AnnData's encoding:
      `test_in_memory_dense_matrices_with_shards_are_written_one_shard_at_a_time`. Done in part 2,
      2026-12-13.
- [x] A backed Zarr array passed to the writer is read in blocks from `_dense_lazy_chunks`, not one
      inner chunk per block. Done in part 3, 2026-12-13:
      `test_backed_arrays_are_wrapped_in_dask_in_the_blocks_lazy_reads_give`, numeric with and without
      shards, and strings, which get `_stored_blocks`.
- [x] Dask's default `array.chunk-size` equals `_STORED_SHARD_BYTES`. Read the default from
      `dask.config.defaults`, not from the current configuration, which tests and users change. The
      assertion message names both values and what to revisit: the comment at `_STORED_SHARD_BYTES`.
      Done in part 2, 2026-12-13: `test_dask_default_chunk_size_equals_the_stored_shard_size`.

### Documentation

The final documentation (`docs/development/storage.md`, the docstrings and the comment at
`_STORED_SHARD_BYTES`) describes only the behaviour after the change. Comparisons with how `"auto"`
rounded before, to whole chunks also above one shard, stay in this document and go with it.

- [x] The comment block at `_STORED_CHUNK_BYTES` (two sizes become three: stored chunk, shard and
      block), with `_STORED_SHARD_BYTES` next to it. It says why 128 MiB, that equality with Dask's
      default `array.chunk-size` is a convenience that the shard rule does not depend on, and that a
      test checks it. Done in part 5, 2026-12-13.
- [x] [`docs/development/storage.md`](../../docs/development/storage.md): the glossary at its start
      (add "shard", and update "write block", which today speaks of stored chunks), the stored layout of
      dense matrices (the "without shards for now" paragraph), the regional writer (`"storage"`), and
      the lazy read contract. Done in part 5, 2026-12-13. The glossary also gained "write unit", the
      term `_rechunk_to_write_blocks` uses, and the stored layout now points to
      `_write_element_with_layout` for the rules, as `_write_anndata_element` does.
- [x] The docstring of `_block_length`: the shard rule for values without a stored layout. Done in
      part 3, 2026-12-13, with the code.
- [x] The docstring of `_dense_lazy_chunks` (done in part 1, except the row diagram) and the
      `dense_chunks` docstrings of `read_table`,
      `add_table_components_by_region` and `write_table_components_by_region`: `"storage"` gives one
      block per shard, sized by whoever wrote the store; `"auto"` rounds to whole shards when at least
      one fits, otherwise to whole stored chunks; integers round to whole stored chunks. Add that an
      integer that is a multiple of a shard's rows avoids a rechunk when the blocks are written back.
      Also check `read_zarr`, which refers to them, and the public writer docstrings that state the
      4 MiB layout. Done in part 5, 2026-12-13: `read_table`, `add_table_components_by_region`,
      `write_table_components_by_region` and `write_table`; `read_zarr` and
      `read_table_components` refer to `read_table` and needed no change.
- [x] Move the schematics of "How `"auto"` uses Dask's `array.chunk-size`" out of this document,
      which is deleted at the end of the PR (done in part 5, 2026-12-13, as "How dense lazy blocks are
      sized" at the end of "Reading AnnData components and tables"):
  - the contract table, the large-shard diagram with its explanation, and the flowchart into
    `docs/development/storage.md`, in the lazy read contract ("Lazy reads choose a block layout"), with
    the note on Zarr v2 stores. The contract table is already at the top of the docstring of
    `_dense_lazy_chunks` (done in part 1);
  - the row diagram, comparing `"auto"` at 200 MiB with `dense_chunks=30_000`, into the docstring of
    `_dense_lazy_chunks`, in the style of the examples in the docstring of `_write_element_with_layout`.

  Reworked in review, 2026-12-13: the section in `storage.md` now gives the contract table, then the
  two cases of step 2, each with a to-scale diagram including the write blocks: rounding to whole
  shards (`"auto"` at 200 MiB) and rounding to whole stored chunks (`"auto"` at 90 MiB). Then why
  `"auto"` does not go straight to the shards, and the flowchart. The large-shard diagram of an
  AnnData-written store was replaced by one sentence in the second case. The docstring of
  `_dense_lazy_chunks` carries both diagrams too, the first with the `dense_chunks=30_000` row.

  Check that the flowchart renders in the built documentation. Built 2026-12-13 without warnings
  from the changed pages or docstrings; the flowchart renders, checked by eye 2026-12-14.

### Wrap-up

- [x] Run the focused tests: the seven, the reworked ones and the new ones. With AnnData 0.14.0 in
      `.venv`, the seven tests listed above fail locally until the fix, so they confirm it locally. As
      the step changed shared writer code, the run covers the `test_storage`, `test_table` and
      `test_io` directories (agreed 2026-12-14). AnnData 0.13.5, which the Python 3.12 jobs use, is
      left to the PR's CI. Done 2026-12-14: 1,863 passed and 3 skipped, in 3 min 46 s with
      `-n auto`. The skips are unrelated: the Zarr v2 case of the sharded `read_zarr` test, and
      `squidpy` and `transformers`, which `.venv` does not have.
- [x] Both problems must be fixed for the PR to pass: `uv.lock` moved to AnnData 0.13.5 and 0.14.0 at
      the start of this PR (see "Environment"), so the locked CI jobs fail until then. Both are fixed
      locally with AnnData 0.14.0, 2026-12-14; the PR's CI confirms them.
- [x] Once these tests pass, move on to the second step. Started 2026-12-14.

## Second step: sparse matrices (the sparse half of #270)

Start this step once the first step, for dense matrices, is implemented and its unit tests pass.

### How sparse matrices are written today

Harpy fixes the chunk length of a sparse matrix's `data`, `indices` and `indptr` arrays: 524,288
entries, at most 4 MiB per chunk
([`_choose_sparse_stored_chunks`](https://github.com/saeyslab/harpy/blob/51e2e16/src/harpy/_storage/_anndata.py#L735)).
It passes no shards
([L925](https://github.com/saeyslab/harpy/blob/51e2e16/src/harpy/_storage/_anndata.py#L925)), so
AnnData's automatic sharding decides them, differently per input:

- **In memory,** AnnData's `write_cs` creates each array at its full length, and Zarr infers the shards
  from that length, with AnnData's target of 1 GB. A small matrix gets one shard per array.
- **From Dask,** AnnData's
  [`write_dask_sparse`](https://github.com/scverse/anndata/blob/0.14.0/src/anndata/_io/specs/methods.py#L1000)
  writes the first block, whose length fixes the shards. It then computes the other blocks one at a time
  and [appends](https://github.com/scverse/anndata/blob/0.14.0/src/anndata/_core/sparse_dataset.py#L503)
  them. Each append resizes the three arrays and writes from where they ended. When that end falls
  inside a shard, Zarr reads the shard back and rewrites it.

The comments on #270 describe the same two effects: the first block decides the shards, and appends
rewrite partial shards.

### Measurements

These were measured with [`scripts/sparse_shard_writes.py`](scripts/sparse_shard_writes.py) (Zarr
3.4.1, Dask 2026.8.0, AnnData 0.13.4), using a scaled-down layout: chunks of 1,024 entries and shards of
32 chunks, for a CSR matrix of 445,037 values, which is 13.6 shards of `data`. The counts are for
`data`:

| How it is written                                            | Shard length                                                   | Objects | Writes  | Read back | Bytes written   |
| ------------------------------------------------------------ | -------------------------------------------------------------- | ------- | ------- | --------- | --------------- |
| Today, Dask blocks of 0.69 shards                            | 22,528, set by the first block                                 | 20      | 39      | 18        | 2.73 MiB (+76%) |
| Today, Dask blocks of 1.38 shards                            | 45,056, set by the first block                                 | 10      | 19      | 8         | 2.73 MiB (+76%) |
| Today, in memory                                             | 444,416, set by the full length: just under its 445,037 values | 2       | 2       | 0         | 1.55 MiB        |
| Fixed shards, AnnData's append, blocks of 0.69 / 1.38 shards | 32,768                                                         | 14      | 33 / 23 | 13 / 9    | +68% / +31%     |
| Fixed shards, whole-shard writer (prototype)                 | 32,768                                                         | 14      | 14      | 0         | 1.55 MiB        |
| Fixed shards, in memory (AnnData)                            | 32,768                                                         | 14      | 14      | 0         | 1.55 MiB        |
| Chunks only, no shards                                       | none                                                           | 435     | 454     | 19        | 1.57 MiB        |

Today's layout therefore depends on how the matrix was supplied: the same matrix got shards of 22,528,
45,056 or 444,416 entries. Dask writes also read back most shards and write them two or three times.
Fixing the shard length makes the layout consistent, but does not remove the rewrites. Writing without
shards avoids the rewrites, but gives 435 objects instead of 14, which is what #270 is about.

### Plan

1. **Harpy owns the sparse shard length,** as it owns the chunk length. `data`, `indices` and `indptr`
   get shards of k chunks, with k = `max(_STORED_SHARD_BYTES // _STORED_CHUNK_BYTES, 1)`: the chunk
   length (524,288 entries) × 32 = 16,777,216 entries, at most 128 MiB per array for 8-byte types. This is
   the "k chunks" #270 proposes. It must be a multiple of the chunk length, which Zarr requires of shards.
   `_STORED_SHARD_BYTES // 8` would only be one with the real constants: tests that lower
   `_STORED_CHUNK_BYTES` to 96 or 100 bytes get chunks of 12 entries, and Zarr 3.4.1 then raises
   `ValueError: Chunk edge length 16777216 ... is not divisible by the shard's inner chunk size 12`.
   Like the chunk length, the shard length is fixed and not capped at the matrix size, so matrices in
   memory and from Dask get the same layout. Sparse shards follow `auto_shard_zarr_v3` and are only
   written to Zarr v3 stores, as for dense matrices.
2. **In memory: the same streaming writer as from Dask** (decided 2026-12-13, see Decisions of the first
   step). AnnData's writer, with `shards` passed explicitly, would write each of `data`, `indices` and
   `indptr` whole, which makes Zarr encode up to its `async.concurrency` shards of the array at once,
   as measured for dense matrices (see "Writing in-memory matrices with shards" under Trade-offs). An
   in-memory SciPy matrix goes through the same writer as one block, written one shard at a time, each
   shard once (changed 2026-12-14, see Decisions; first planned as blocks sized by `_block_length`).
3. **From Dask, and from memory (item 2): a Harpy writer that writes only whole stored units:** the
   shard, or the chunk when the store is unsharded, so there is one path for both. In
   `_write_element_with_layout`, a sparse matrix at a matrix path no longer goes to AnnData's
   `write_func`; an in-memory one is one block:

   ```python
   def _write_sparse_in_units(parent, key, value, *, dataset_kwargs, chunks, shards):
       """Write a CSR/CSC matrix, in Dask blocks, so that each stored unit (shard, or chunk when unsharded) is written once."""
       unit = (shards or chunks)[0]
       # AnnData creates the group from an empty matrix with the full minor axis, so the attributes and
       # dtypes are AnnData's own, including the minimal indices dtype when that setting is on. The
       # incoming dataset_kwargs (e.g. a compressor) are kept, not replaced.
       write_elem(parent, key, _empty_like(value), dataset_kwargs={**dataset_kwargs, "chunks": chunks, "shards": shards})
       # Then, for each block along the major axis, in order: compute it (slicing, as AnnData does, so
       # that blocks split along the minor axis are joined), add its data, indices and indptr (offset by
       # the values so far) to what is waiting, and write only whole units. Write the remainders at the
       # end, then set attrs["shape"].
   ```

   `_empty_like` gives a matrix of the same format and dtype, with zero rows (CSR) or columns (CSC), and
   the index dtypes AnnData writes for that kind of input (decided 2026-12-14, see Decisions): `int64`
   `indptr` and `indices` for a Dask matrix, which AnnData's Dask writer converts them to, and the
   matrix's own index dtypes for an in-memory one, which AnnData's in-memory writer (`write_cs`) keeps,
   usually `int32`. Streaming an in-memory matrix with `int32` `indptr` cannot overflow: that `indptr`
   already holds all its values, so it has fewer than 2³¹.

   Checked with a prototype, the one in the script, with Zarr 3.4.1 and AnnData 0.13.4 and 0.14.0:
   - each shard is written once, and none is read back;
   - AnnData's `read_elem` returns the original values;
   - with `write_csr_csc_indices_with_min_possible_dtype` on, `indices` is `uint16` for 300 columns,
     as AnnData itself would write it.

   The review checked a version of the prototype inside a `write_dispatched` callback, with AnnData
   0.14.0. Values, group attributes and dtypes equalled AnnData's reference for CSR, CSC, blocks split
   along the minor axis, no values, zero rows, float32, and the minimal-indices-dtype setting off and on
   (`uint8` indices). Writing the matrix itself instead of calling `write_func` loses nothing: around
   the callback, AnnData's outer writer only adds `_add_to_column_order` and `_warn_unindexed_child`,
   which do nothing for these elements.

4. **Reads are unchanged.** Sparse read blocks cannot line up with shards, because the number of values
   per row varies. `_sparse_block_length` already accepts that blocks cut through stored chunks, and
   that holds for shards too.

### Trade-offs

- **Memory:** what waits to be written is less than one unit each of `data`, `indices` and `indptr`,
  at most 128 MiB each, kept as the pieces the blocks added. The pieces are joined once they hold a
  whole unit, so each value is copied at most once while it waits, and Zarr then encodes the unit
  whole. This holds for in-memory matrices too, which go through the same writer. Written whole by
  AnnData's writer, they would make Zarr encode up to its `async.concurrency` shards per array at
  once, as measured for dense matrices (see "Writing in-memory matrices with shards" under the first
  step's Trade-offs).

  Measured with [`scripts/sparse_block_batches.py`](scripts/sparse_block_batches.py) on a Dask CSR
  matrix of 1,000,000 × 2,000 with 20,000,000 float32 values, about 240 MiB written with `int64`
  indices, Zarr 3.4.1, Dask 2026.8.0, AnnData 0.14.0, 12 CPUs:

  | Writer                                   | Blocks per compute | Time  | Peak above baseline |
  | ---------------------------------------- | ------------------ | ----- | ------------------- |
  | Harpy, 128 MiB shards                    | 1                  | 0.6 s | 602 MiB             |
  | Harpy, 128 MiB shards                    | 12                 | 0.3 s | 687 MiB             |
  | Harpy, 32 MiB shards                     | 1                  | 0.6 s | 215 MiB             |
  | AnnData's `write_elem`, automatic shards | 1                  | 1.2 s | 66 MiB              |

  Harpy's writer needs about ten times AnnData's memory, the price of 128 MiB units: each array's
  values wait until a unit is full, and Zarr encodes the unit whole, as the dense writer's floor of
  471 MiB for 128 MiB shards shows. AnnData's writer holds about one block, but its shards follow the
  first block: here 1,000,000 entries, exactly one block's values, so this matrix's `data` happens to
  need no rewrites, while blocks of other sizes do (see "Measurements" above). It is also twice as
  slow. Smaller sparse
  shards would lower Harpy's peak, to 215 MiB at 32 MiB shards, with four times as many files;
  accepted as it is for now, 2026-12-14, and open to revisit as a separate decision.

  The first version of the buffer joined the waiting values with every new block, copying a growing
  array per block: it peaked at 1.4 to 1.8 GiB on the same matrix. Joining only once a unit is
  complete brought that down to the numbers above (fixed 2026-12-14, in sparse part 2).

- **Speed:** a batch of blocks is computed with one `dask.compute` call, as many as Dask's local
  scheduler has threads (decided 2026-12-14, see Decisions). On the matrix above, with blocks that
  share upstream work (the base rechunked so that most output blocks take rows from two base blocks):

  | Blocks per compute | Time  | Peak above baseline | Base blocks generated (20 if each once) |
  | ------------------ | ----- | ------------------- | --------------------------------------- |
  | 1                  | 0.5 s | 615 MiB             | 27                                      |
  | 12                 | 0.4 s | 723 MiB             | 20                                      |

  Without shared work, the batch cuts the time from 0.6 to 0.3 s (first table). The batch costs about
  100 MiB more memory, about one block per thread, as `da.store` holds for dense matrices.

- **Encoding:** Harpy writes the values of Dask sparse matrices itself, but AnnData still writes the
  encoding: the group, its attributes and the dtypes come from AnnData's own writer. Only the attribute
  `shape` is set at the end, as AnnData's `append` does.
- **Small matrices** get one mostly empty shard per array: for 500 values, 4,417 bytes on disk instead
  of 2,869, for the shard indexes.
- **The block copy stays:** `_prepare_anndata_value` copies every sparse Dask block
  ([L1015](https://github.com/saeyslab/harpy/blob/51e2e16/src/harpy/_storage/_anndata.py#L1015))
  because AnnData's Dask writer changes the first block's arrays in place. Harpy's writer does not, but
  Dask sparse values outside the matrix paths, for example in `uns`, still go through AnnData's writer,
  and `deepcopy(uns)` does not copy Dask blocks. So the copy must stay for those values. Keeping it for
  all values is simplest; skipping it for matrix paths only saves a copy per block.

### Decisions

- [x] Harpy writes Dask sparse matrices itself, writing only whole shards. Decided 2026-12-12.
- [x] The same writer handles unsharded stores, with the chunk as its unit, so there is one path.
      Decided 2026-12-12.
- [x] The writer follows AnnData's dtypes, including the setting
      `write_csr_csc_indices_with_min_possible_dtype`, by letting AnnData create the group. Decided
      2026-12-12.
- [x] In-memory sparse matrices go through the same writer, split into blocks along their compressed
      axis, rather than through AnnData's writer with explicit shards, so that they too are written one
      shard at a time. Decided 2026-12-13, with the same choice for dense matrices (see the first
      step's Decisions).
- [x] An in-memory sparse matrix is written as one block, one unit per assignment, not split into
      blocks sized by `_block_length` as first planned. It is already in memory, so blocks would bound
      nothing, while slicing a CSR matrix copies each block; as one block, `data` and `indices` are
      written from views, and only the offset `indptr` is copied. Decided 2026-12-14.
- [x] The index dtypes follow AnnData per kind of input: an in-memory matrix keeps its own `indptr` and
      `indices` dtypes, as AnnData's `write_cs` does, and a Dask matrix gets `int64`, as AnnData's
      `write_dask_sparse` does. With `int64` for both, as first planned, in-memory matrices, usually
      `int32`, would be stored with indices and pointers twice as wide: half as large again
      uncompressed for float32 data. The minimal-indices setting keeps working for both kinds, because
      AnnData creates the group. Decided 2026-12-14.
- [x] GPU matrices take Harpy's writers too, instead of falling back silently to AnnData's writer,
      which gave them AnnData's automatic shards, a write of each array whole, and from Dask the
      rewrites of #270. They are not rare: rapids-singlecell works on them. Zarr writes from host
      memory, so they are copied to the host, as AnnData's own GPU writer does with `.get()`:
  - an in-memory CuPy CSR/CSC matrix whole, then written as one block like a SciPy matrix;
  - each computed block of a Dask array with CuPy sparse blocks;
  - an in-memory CuPy dense matrix with shards one shard at a time, in the dense shard loop, so that
    the host holds one shard rather than the whole matrix.

  Other sparse types at matrix paths raise an error that names the type and the path, rather than
  falling back: AnnData writes only SciPy, CuPy and Dask matrices with the CSR/CSC encodings, so the
  fallback has no case left. GPU types are detected with AnnData's `anndata.compat.CupyCSMatrix` and
  `CupyArray`, which exist without CuPy as placeholder types. CuPy is neither in `.venv` nor, probably,
  in CI, so local tests use stand-ins for those types; a real check needs a machine with a GPU.
  Decided 2026-12-14, as an addition to sparse part 2.

- [x] A Dask sparse matrix is computed a batch of blocks at a time, not one block per `.compute()`
      call. One `.compute()` per block in a loop, as AnnData's `write_dask_sparse` does, is a Dask
      anti-pattern, with these costs:
  - no parallelism across blocks: each call is parallel only within its block;
  - upstream work shared between blocks is computed again for each, since results are not kept
    between calls, as in the regional writer's merge, where an input block can feed two row bands;
  - a pass over the graph per block;
  - with a distributed cluster, each block travels to the client, which writes.

  The writer needs the blocks in order, since a block's position in `data` and `indices` depends on
  all blocks before it. That rules out `da.store`, which writes blocks as they finish, and a single
  graph with an ordered chain of write tasks, whose memory the scheduler would not bound. Instead, the
  writer computes k blocks with one `dask.compute` call and feeds them to the buffer in order. k is
  the number of threads of Dask's local scheduler, its `num_workers` setting or else the CPU count,
  so that memory is about what `da.store` uses for dense matrices, about one block per thread.
  Shared work is then computed once within a batch, not across batches. A measurement checks that
  the gain is real (see Tasks). Decided 2026-12-14, as an addition to sparse part 2.

### Tasks: sparse matrices

#### Code, in [`src/harpy/_storage/_anndata.py`](../../src/harpy/_storage/_anndata.py)

- [x] Add `_choose_sparse_stored_shards` next to `_choose_sparse_stored_chunks`: the chunk length × `max(_STORED_SHARD_BYTES // _STORED_CHUNK_BYTES, 1)`.
      Done in sparse part 1, 2026-12-14, with
      `test_chosen_sparse_stored_shards_hold_a_fixed_number_of_whole_chunks`. Not used yet: part 2
      passes it to the writer.
- [x] Add `_write_sparse_in_units`, merging the incoming `dataset_kwargs`. Done in sparse part 2,
      2026-12-14.
- [x] In `_write_element_with_layout`, write sparse matrices at matrix paths with
      `_write_sparse_in_units`, sharded or not: Dask matrices as they are, in-memory ones split into
      blocks along their compressed axis, sized as `_block_length` sizes them. Shards only for Zarr v3
      parents with `auto_shard_zarr_v3` set. Done in sparse part 2, 2026-12-14, with in-memory matrices
      written as one block instead (see Decisions). SciPy matrices and Dask arrays with SciPy blocks
      take the new writer; other sparse types, such as GPU matrices, keep AnnData's writer with Harpy's
      chunks.
- [x] Keep `_copy_sparse_block` in `_prepare_anndata_value`, at least for Dask sparse values outside the
      matrix paths, which still go through AnnData's writer. Kept for all values, unchanged.
- [x] GPU matrices (decided 2026-12-14, see Decisions), an addition to part 2. Done 2026-12-14, checked
      with stand-ins for AnnData's CuPy types; Dask arrays with CuPy blocks are not checked locally:
  - in `_write_sparse_in_units`, copy an in-memory CuPy CSR/CSC matrix to the host, and each computed
    CuPy block of a Dask matrix;
  - in `_write_element_with_layout`, send both to `_write_sparse_in_units`, detected with
    `anndata.compat.CupyCSMatrix`, and replace the fallback for other sparse types with an error that
    names the type and the path;
  - in the dense branch, write an in-memory CuPy matrix with shards through the shard loop, copying
    one shard at a time to the host;
  - the docstrings and comments of both branches.
- [x] Batched block computation (decided 2026-12-14, see Decisions), an addition to part 2: in
      `_write_sparse_in_units`, slice k blocks along the compressed axis, compute them with one
      `dask.compute` call, and feed them to the buffer in order. k comes from a small helper, so that
      tests and the measurement can set it: Dask's `num_workers` setting, or else
      `dask.system.CPU_COUNT`, as the threaded scheduler chooses its threads. Done 2026-12-14: the
      helper is `_blocks_per_compute`.
- [x] Measure the batching with a script in [`scripts/`](scripts/), in the style of
      `write_memory.py`: a Dask CSR matrix whose blocks share upstream work, written with one block
      per call and in batches of k, comparing the time, the peak memory and how often the shared
      upstream work runs. Record the numbers under Trade-offs, and update its "Speed" bullet. Done
      2026-12-14 with [`scripts/sparse_block_batches.py`](scripts/sparse_block_batches.py), which also
      writes the matrix with 32 MiB sparse shards and with AnnData's writer, for reference. The
      measurement found the buffer's repeated joining (see Trade-offs, "Memory").
- [x] Join the waiting pieces only once they hold a whole unit, rather than with every block, in
      `write_whole_units` (found by the measurement, 2026-12-14): the peak went from 1.4 to 1.8 GiB down
      to about 0.6 GiB on the measured matrix.

#### Tests

- [x] Matrices in memory and from Dask, CSR and CSC, get the same chunks and shards whatever their first
      block, extending `test_sparse_matrices_get_the_fixed_chunk_length_whatever_their_first_block`.
      Done in sparse part 3, 2026-12-14: it now checks the shards too, and is renamed to
      `test_sparse_matrices_get_fixed_chunk_and_shard_lengths_whatever_their_first_block`. With it,
      the tests whose text still described AnnData's sparse writer were updated:
      `test_automatic_sharding_setting_gives_matrices_harpys_shards` (renamed from `..._dense_matrices_...`),
      which now checks Harpy's sparse shard length, and a comment in
      `test_end_to_end_csr_write_lazy_read_and_scanpy_pca`.
- [x] Each shard is written once and none is read back, for blocks smaller and larger than a shard
      (counting store). Done in sparse part 3, 2026-12-14:
      `test_sparse_matrices_write_each_shard_or_chunk_once`, with Dask blocks of 4 lines (fewer values
      than a shard) and of 25 lines (more than three shards), for CSR and CSC. It also checks that
      `data` takes exactly as many stored objects as its values need. `_CountingStore` now also counts
      Zarr v2 chunk keys, which have no `/c/`.
- [x] An in-memory sparse matrix, CSR and CSC, is streamed in blocks like a Dask one: each shard written
      once and none read back, with the same values, attributes and dtypes as an AnnData-written
      reference. Done 2026-12-14, as the in-memory cases of the two tests above and below; it is
      written as one block (see Decisions).
- [x] Values, attributes and dtypes equal those of an AnnData-written reference, with
      `write_csr_csc_indices_with_min_possible_dtype` off and on, for in-memory matrices (their own
      index dtypes, such as `int32`) and Dask matrices (`int64`) alike. Done 2026-12-14:
      `test_sparse_matrices_get_the_values_attributes_and_dtypes_anndata_writes`.
- [x] Zarr v2, and `auto_shard_zarr_v3=False`: no shards, and each chunk written once. Done 2026-12-14,
      as two cases of `test_sparse_matrices_write_each_shard_or_chunk_once`.
- [x] Edge cases: no values at all, zero rows (CSR) or columns (CSC), a first block without values, a
      single block, and blocks split along the minor axis. Done 2026-12-14:
      `test_sparse_writer_edge_cases_keep_the_values_and_the_shape`.
- [x] Incoming `dataset_kwargs`, such as a compressor, reach the arrays. Done 2026-12-14:
      `test_incoming_dataset_kwargs_reach_the_sparse_arrays`, with a gzip compressor, from memory and
      from Dask.
- [x] GPU matrices, with stand-ins for AnnData's CuPy types, since CuPy is not in `.venv`: an in-memory
      CuPy sparse matrix gets Harpy's chunks and shards, and the values, attributes and dtypes of
      AnnData's writer; an in-memory CuPy dense matrix is written one shard at a time; an unsupported
      sparse type raises the error. Done 2026-12-14: `test_gpu_sparse_matrices_are_written_like_in_memory_ones`,
      `test_gpu_dense_matrices_are_copied_to_the_host_one_shard_at_a_time` (the host copies are
      0, 6, 6, 6 and 4 rows) and `test_sparse_matrices_of_other_types_raise_with_their_path`, for an
      in-memory value and a Dask array whose blocks are of another type. The two
      GPU tests are skipped where CuPy is installed, since the stand-ins need AnnData's placeholder
      types. Dask arrays with CuPy blocks are not covered.
- [x] Batched computation: blocks reach the buffer in order and each shard is written once, for a batch
      size of one, one smaller than the number of blocks, and one larger; upstream work shared between
      the blocks of a batch runs once. Done 2026-12-14:
      `test_dask_sparse_blocks_are_computed_in_batches_and_written_in_order`, with 4 blocks over 6
      counted base blocks: 8 generations for one block per call, 6 for batches of 2 and for one batch.
- [x] Inputs stay unchanged (the writer contract), including a Dask sparse matrix in `uns`, which still
      goes through AnnData's writer. Done 2026-12-14: `test_sparse_inputs_stay_unchanged`, with an
      in-memory matrix and persisted Dask blocks in `layers` and in `uns`.
- [x] Review whether the tests, written after the code, suffice (2026-12-14). Line and branch coverage
      of the new code, from `test_anndata.py`, is complete. Five gaps that coverage does not show got
      tests:
  - in-memory edge cases, no values and no rows or columns: two more cases of
    `test_sparse_writer_edge_cases_keep_the_values_and_the_shape`;
  - lengths that are exact multiples of a unit, 96 values and 48 `indptr` entries:
    `test_sparse_arrays_that_fill_whole_units_leave_no_rest`;
  - SciPy's sparse arrays, `csr_array` and `csc_array`:
    `test_scipy_sparse_arrays_are_written_like_sparse_matrices`;
  - the rule of `_blocks_per_compute`:
    `test_blocks_per_compute_is_the_number_of_threads_of_dasks_local_scheduler`;
  - AnnData views: `test_sparse_matrices_of_anndata_views_are_written_like_sparse_matrices`.

  Not covered by unit tests: Dask arrays with CuPy blocks (no GPU), and the buffer's memory
  behaviour, which `scripts/sparse_block_batches.py` measures. The table writers' sparse paths are
  covered end to end by the table io modules, in the wrap-up's broader run.

- [x] As for the dense step, tests that lower `_STORED_CHUNK_BYTES` lower `_STORED_SHARD_BYTES` too, so
      that matrices span several shards. Done in sparse part 3, 2026-12-14, for every test that writes a
      sparse matrix with a lowered chunk size, to shards of four chunks: `_write_layout_test_tables`,
      whose shard size is now a required argument, three other tests in `test_anndata.py`, and one each
      in `test_write.py` and `test_allocation.py`. Sparse shards are not capped at the matrix size, so
      tiny chunks in 128 MiB shards gave shards of millions of chunks: `test_anndata.py` took 54 s
      instead of 11 s. Dense-only tests keep the real shard size, since dense shards are capped at the
      rows a matrix needs.

#### Documentation

The same rule as for the first step applies: the final documentation describes only the behaviour
after the change.

- [x] The comment block at `_STORED_CHUNK_BYTES` and the docstring of `_choose_sparse_stored_chunks`:
      the shard length, and why the lengths are fixed. The current reason, that AnnData calls the write
      callback a second time with the first block, no longer applies once Harpy writes Dask sparse
      matrices itself. The lasting reason is that the number of values of a Dask matrix is unknown
      until it is computed. Done in sparse part 4, 2026-12-14, with the comment at
      `_STORED_SHARD_BYTES`, which now covers sparse shards and says that default `"auto"` blocks are
      one shard for dense matrices only. The second call is not mentioned: since GPU matrices take
      Harpy's writer and other types raise, there is no fallback left in which it happens.
- [x] The comment on `_copy_sparse_block` in `_prepare_anndata_value`: AnnData's sparse Dask writer, which
      changes the first block in place, now writes only Dask sparse values outside the matrix paths,
      such as in `uns`, while the copy is kept for all values. Done in sparse part 4, 2026-12-14.
- [x] The sparse paragraphs of the docstrings of `_write_element_with_layout` and
      `_write_anndata_element`. Done in sparse part 2, 2026-12-14, with the code.
- [x] The docstring of `_sparse_block_length`: blocks cut through shards as through chunks, and each
      shard a block touches costs one index read. Done in sparse part 4, 2026-12-14, with "shard"
      added to its terms.
- [x] [`docs/development/storage.md`](../../docs/development/storage.md): the stored layout of sparse
      matrices, and the public writer docstrings that state it. Done in sparse part 4, 2026-12-14:
      `storage.md` and the sparse bullet of `write_table`, the only public docstring that states the
      sparse layout. The paragraph on writing each unit once was updated in sparse part 2.
- [x] The comment before writing `X` in
      [`src/harpy/table/_aggregation_writer.py`](../../src/harpy/table/_aggregation_writer.py), which says
      that AnnData's sparse writer computes and appends one row chunk at a time. After this step, Harpy's
      writer streams the blocks and writes whole shards. Done in sparse part 4, 2026-12-14.

#### Wrap-up

- [x] Run the focused tests. Done 2026-12-14: `test_anndata.py` while implementing, then, since the
      sparse writer is shared by every table writer, the `test_storage`, `test_table` and `test_io`
      directories with `-n auto`: 1,919 passed and 3 skipped, in 3 min 58 s. The skips are the same
      three as after the dense step, all unrelated.
- [ ] Reference #270 in the PR as closed by it. When the PR is opened; nothing is committed yet.

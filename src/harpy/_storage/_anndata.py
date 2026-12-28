"""Serialization and storage-backed reading for AnnData stored in Zarr.

These helpers own AnnData encodings and SpatialData's on-disk table format
metadata. They do not publish replacements or perform rollback; table writers
coordinate these operations through ``harpy._storage._publication``.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from copy import deepcopy
from functools import partial
from itertools import accumulate
from math import prod
from numbers import Integral
from pathlib import Path, PurePosixPath
from typing import Literal

import anndata as ad
import dask
import dask.array as da
import numpy as np
import zarr
from anndata import AnnData, Raw
from anndata.abc import CSCDataset, CSRDataset
from anndata.compat import CupyArray, CupyCSCMatrix, CupyCSRMatrix
from anndata.experimental import read_elem_lazy, write_dispatched
from anndata.io import read_elem, sparse_dataset, write_elem
from dask.system import CPU_COUNT
from dask.utils import parse_bytes
from scipy import sparse
from spatialdata.models import TableModel
from zarr.storage import LocalStore

# Harpy owns these literals as the compatibility boundary for tables assembled
# with the low-level AnnData writers, without depending on private SpatialData
# writer APIs.
_SPATIALDATA_TABLE_ENCODING_TYPE = "ngff:regions_table"
_SPATIALDATA_TABLE_FORMAT_VERSION = "0.2"
_ReadMode = Literal["backed", "lazy", "eager"]
_MATRIX_MAPPINGS = ("layers", "obsm", "varm", "obsp", "varp")
# AnnData's CuPy sparse types, placeholder types when CuPy is not installed.
_GPU_SPARSE_TYPES = (CupyCSRMatrix, CupyCSCMatrix)
# Lazy block sizes: "auto" derives them from Dask's array.chunk-size setting,
# an integer sets them directly, and dense "storage" gives one block per stored
# shard, or per stored chunk when the array is not sharded.
_SparseChunks = Literal["auto"] | int
_DenseChunks = Literal["auto", "storage"] | int
# Three sizes are easy to confuse here:
#
# - Stored chunk: a separately compressed piece of a Zarr array on disk. Zarr
#   always decompresses a stored chunk whole, so its size is the minimum cost
#   of reading any part of it. It is fixed when the array is written.
# - Shard: a group of whole stored chunks that Zarr v3 stores as one object,
#   with an index of where each chunk sits. Zarr reads single chunks of a shard
#   through that index, but writes a shard whole. It is fixed when the array is
#   written, and arrays without shards (Zarr v2, or AnnData's auto_shard_zarr_v3
#   setting off) store each chunk as its own object.
# - Block: a piece of a lazy Dask array in memory, computed by one task. Its
#   target size is Dask's array.chunk-size setting (128 MiB by default), and it
#   is chosen at read time; lazy reads combine whole shards into blocks, or
#   whole stored chunks when not even one shard fits.
#
# _STORED_CHUNK_BYTES sets the stored chunks of the matrices Harpy writes: the
# target size of a dense matrix's row-only chunks, and the upper limit of the chunks
# of each array of a sparse matrix. It is deliberately much smaller than
# array.chunk-size. A stored chunk is the smallest unit of reading, while lazy
# reads combine whole stored chunks into blocks of about array.chunk-size (32
# chunks of 4 MiB, one shard, per 128 MiB block), so computations still get
# large blocks. Larger stored chunks would make reading a few rows decompress
# the whole chunk. The layout on disk must also not depend on the Dask settings
# of whoever wrote the store.
#
# It is also fixed rather than growing with the array, as Zarr's default does
# (about 0.5 MiB for 10 MiB, 4 MiB for 10 GiB, 16 MiB for 1 TiB). A fixed size
# keeps the cost of a partial read the same whatever the table size. Zarr grows
# its chunks mainly to limit the number of files for very large arrays; for
# tables up to tens of GiB both give similar file counts, and sharding is the
# better answer beyond that: the chunks of dense and sparse matrices are grouped
# into shards of about _STORED_SHARD_BYTES.
#
# The docstrings of the public table writers (write_table and the functions
# that refer to it), docs/development/storage.md, and the example of
# DistributionAggregator.aggregate_stats_lazy, which writes its array with
# dask.array.to_zarr, state this value as 4 MiB; update them if it changes.
_STORED_CHUNK_BYTES = 4 * 1024 * 1024
# _STORED_SHARD_BYTES sets the shards of the matrices Harpy writes to Zarr v3
# stores while AnnData's auto_shard_zarr_v3 setting is on, its default: as many
# whole stored chunks as fit in this many bytes for a dense matrix, and for each
# array of a sparse one _STORED_SHARD_BYTES // _STORED_CHUNK_BYTES chunks, at most
# this many bytes for types up to 8 bytes. A shard is the unit Zarr writes and
# stores as one object, so its size trades the memory of a write against the
# number of files. A write holds at least one shard, uncompressed while it is
# encoded, and a matrix needs one file per shard. At 128 MiB, a write needs no
# more memory than a block of Dask's default size, and a GiB of matrix takes 8
# files instead of the 256 of its 4 MiB chunks. Like _STORED_CHUNK_BYTES, it is
# fixed, so that the layout does not depend on the Dask settings of whoever wrote
# the store. It equals Dask's default array.chunk-size, so that default "auto"
# blocks of a dense matrix are exactly one shard; that is a convenience the
# rounding does not depend on, and a test checks that the two still agree. The
# docstring of write_table and docs/development/storage.md state this value as
# 128 MiB; update them if it changes.
_STORED_SHARD_BYTES = 128 * 1024 * 1024


# AnnData >= 0.13 keeps X in memory as layers[None], while on disk and in component paths it is X.
# These two functions are the only translation between the two; see docs/development/storage.md,
# "X in memory and on disk".
def _matrix_components(adata: AnnData) -> Iterator[tuple[tuple[str, ...], object]]:
    """Yield each entry of the matrix mappings of ``adata`` with its component path.

    In memory, AnnData stores ``X`` as ``layers[None]``; on disk and in component
    paths it is ``X``. That entry is yielded as ``("X",)``, every other one as
    ``(slot, key)``.
    """
    for slot in _MATRIX_MAPPINGS:
        for key, value in getattr(adata, slot).items():
            yield ("X",) if (slot, key) == ("layers", None) else (slot, key), value


def _memory_path(path: tuple[str, ...]) -> tuple[str | None, ...]:
    """Return where a component path is in memory: ``("layers", None)`` for ``("X",)``, any other path as it is.

    The inverse of ``_matrix_components``: on disk and in component paths ``X`` is
    ``X``, while AnnData stores it in memory as ``layers[None]``.
    """
    return ("layers", None) if path == ("X",) else path


def _validate_sparse_chunks(value: _SparseChunks) -> _SparseChunks:
    return _validate_chunks(value, name="sparse_chunks", modes=("auto",))


def _validate_dense_chunks(value: _DenseChunks) -> _DenseChunks:
    return _validate_chunks(value, name="dense_chunks", modes=("auto", "storage"))


def _validate_chunks(value: object, *, name: str, modes: tuple[str, ...]) -> str | int:
    """Accept one of the named modes or a positive integer, including NumPy integers."""
    allowed = " or ".join([*(repr(mode) for mode in modes), "a positive integer"])
    if isinstance(value, str):
        if value not in modes:
            raise ValueError(f"{name} must be {allowed}.")
        return value
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be {allowed}.")
    if value < 1:
        raise ValueError(f"{name} must be {allowed}.")
    return int(value)


class _MissingAnnDataElement(KeyError):
    """A logical path is absent, as distinct from an error decoding its value."""


def _read_backed_table(group: zarr.Group) -> AnnData:
    """Reopen a table with Zarr arrays and AnnData sparse-dataset handles.

    Internal installation callers retain these handles rather than Dask
    arrays. Use the permanent table path: matrices depend on that location.
    """
    return _read_anndata_table(group, mode="backed")


def _read_anndata_table(
    group: zarr.Group,
    *,
    mode: _ReadMode,
    sparse_chunks: _SparseChunks = "auto",
    dense_chunks: _DenseChunks = "auto",
) -> AnnData:
    """Read a complete AnnData table using the component reader ``_read_anndata_element``.

    ``obs`` and ``var`` are always read eagerly as pandas DataFrames; ``uns``
    is also loaded into memory, including any arrays it contains.

    ``X`` and array-valued entries in ``layers``, ``obsm``, ``varm``, ``obsp``
    and ``varp`` follow ``mode``: ``lazy`` builds Dask arrays without reading
    matrix values, ``backed`` retains Zarr arrays or sparse-dataset handles,
    and ``eager`` loads them into memory. DataFrame-valued entries are always
    eager. Unsupported lazy matrix encodings raise rather than falling back
    to an eager read. ``sparse_chunks`` and ``dense_chunks`` set the lazy block
    layout, as described for ``_decode_anndata_element``.

    When present, ``raw`` follows the same policy: its ``var`` is eager,
    while its ``X`` and ``varm`` follow the requested matrix-reading mode.
    """
    if group.attrs.get("encoding-type") != "anndata" or group.attrs.get("encoding-version") != "0.1.0":
        raise ValueError(f"Unsupported AnnData table encoding at {group.name!r}.")
    chunk_options = {"sparse_chunks": sparse_chunks, "dense_chunks": dense_chunks}
    values = {slot: _read_anndata_element(group, (slot,), mode="eager") for slot in ("obs", "var")}
    values.update(
        {
            slot: _read_anndata_element(group, (slot,), mode=mode, **chunk_options)
            for slot in ("X", "uns", *_MATRIX_MAPPINGS)
            if slot in group
        }
    )
    uns = values.get("uns", {})
    if not isinstance(uns, Mapping):
        raise ValueError("AnnData Zarr component 'uns' must decode to a mapping.")
    uns = dict(uns)
    # AnnData decodes lists as arrays; SpatialData expects a list of regions.
    spatialdata_attrs = uns.get(TableModel.ATTRS_KEY)
    if isinstance(spatialdata_attrs, Mapping):
        spatialdata_attrs = dict(spatialdata_attrs)
        region = spatialdata_attrs.get(TableModel.REGION_KEY)
        if isinstance(region, np.ndarray):
            spatialdata_attrs[TableModel.REGION_KEY] = region.tolist()
        uns[TableModel.ATTRS_KEY] = spatialdata_attrs
    values["uns"] = uns
    if "raw" in group:
        raw = group["raw"]
        if raw.attrs.get("encoding-type") == "null":
            # An existing raw entry can encode None rather than contain raw data.
            # read_elem decodes this explicit absence back to None.
            values["raw"] = read_elem(raw)
        elif raw.attrs.get("encoding-type") == "raw" and raw.attrs.get("encoding-version") == "0.1.0":
            # raw.X can retain genes removed from the main table, so read its
            # own var and varm rather than reuse the main table's feature annotations.
            values["raw"] = {
                slot: _read_anndata_element(group, ("raw", slot), mode=mode, **chunk_options)
                for slot in ("X", "var", "varm")
                if slot in raw
            }
        else:
            raise ValueError(f"Unsupported AnnData raw encoding at {raw.name!r}.")
    return AnnData(**values)


def _read_backed_element(element: zarr.Array | zarr.Group) -> object:
    """Decode one AnnData element while preserving array storage backing.

    Dense arrays remain ``zarr.Array`` objects and encoded CSR/CSC matrices
    become AnnData sparse-dataset handles. Mappings are decoded recursively
    with the same policy; pandas dataframes are loaded into memory. The policy
    depends on the stored encoding rather than its AnnData slot, so it also
    applies to array-valued ``layers``, ``obsm``, ``varm``, ``obsp`` and
    ``varp`` entries.
    """
    return _decode_anndata_element(element, mode="backed")


def _decode_anndata_element(
    element: zarr.Array | zarr.Group,
    *,
    mode: _ReadMode,
    sparse_chunks: _SparseChunks = "auto",
    dense_chunks: _DenseChunks = "auto",
) -> object:
    """Decode an AnnData element eagerly, lazily, or as a storage-backed handle.

    Mappings are decoded entry by entry using the same mode and chunk settings.

    Parameters
    ----------
    element
        Encoded Zarr array or group.
    mode
        ``"lazy"`` builds Dask arrays, ``"backed"`` returns Zarr arrays or
        sparse-dataset handles, and ``"eager"`` loads values into memory.
    sparse_chunks
        Lazy CSR/CSC blocks keep the uncompressed axis whole. ``"auto"`` chooses
        the rows (CSR) or columns (CSC) per block so that a block holds about
        Dask's ``array.chunk-size`` bytes, using only array metadata (see
        ``_sparse_block_length``); an integer gives rows per CSR block or columns
        per CSC block directly.
    dense_chunks
        ``"auto"`` sizes rows from ``array.chunk-size`` and an integer requests
        a number of rows; both give blocks that span all axes after the first,
        aligned with the stored layout (see ``_dense_lazy_chunks``).
        ``"storage"`` gives one block per stored shard, or per stored chunk
        when the array is not sharded; string arrays are read that way in any
        case.

    Both settings are validated in every mode, but only used in lazy mode.

    Raises
    ------
    TypeError
        If ``sparse_chunks`` or ``dense_chunks`` is neither a supported mode
        name nor an integer.
    ValueError
        If ``sparse_chunks`` or ``dense_chunks`` is an unsupported mode name or
        an integer below 1. Also if a CSR/CSC element has an unsupported or
        missing encoding version, regardless of the requested mode, or
        lazy/backed mode does not support the element's encoding or version.
    """
    # Reject unknown settings here rather than silently treating them as "auto".
    sparse_chunks = _validate_sparse_chunks(sparse_chunks)
    dense_chunks = _validate_dense_chunks(dense_chunks)
    encoding = element.attrs.get("encoding-type")
    version = element.attrs.get("encoding-version")
    if encoding in {"csr_matrix", "csc_matrix"}:
        # This is the on-disk sparse format, not the AnnData package version.
        # Unknown formats must not bypass Harpy's sparse chunking policy.
        if version != "0.1.0":
            raise ValueError(f"Unsupported {encoding} encoding version {version!r}; expected '0.1.0'.")
    # Preserve the requested reading mode and chunk settings for matrices
    # inside mappings, including nested mappings.
    if encoding == "dict" and version == "0.1.0":
        return {
            key: _decode_anndata_element(
                element[key], mode=mode, sparse_chunks=sparse_chunks, dense_chunks=dense_chunks
            )
            for key in element.keys()
        }
    if mode == "eager":
        return read_elem(element)
    if encoding in {"dataframe", "null"}:
        return read_elem(element)

    # Harpy defines the supported matrix formats for both lazy and backed reads.
    is_dense = isinstance(element, zarr.Array) and encoding in {"array", "string-array"} and version == "0.2.0"
    is_sparse = isinstance(element, zarr.Group) and encoding in {"csr_matrix", "csc_matrix"}
    if not (is_dense or is_sparse):
        raise ValueError(f"Unsupported AnnData encoding {encoding!r} (version {version!r}) for mode={mode!r}.")
    if mode == "backed":
        if is_dense:
            return element
        # Return a storage-backed handle; values are read on indexing or to_memory().
        return sparse_dataset(element)
    if is_sparse:
        compressed_axis = 0 if encoding == "csr_matrix" else 1
        # Harpy owns the sparse block size, independently of AnnData's defaults.
        # Keep the other axis whole.
        length = _sparse_block_length(element, compressed_axis=compressed_axis, sparse_chunks=sparse_chunks)
        chunks = (length, -1) if compressed_axis == 0 else (-1, length)
        return _register_lazy_read(read_elem_lazy(element, chunks=chunks), element)
    # String sizes cannot be derived from the dtype, so string arrays are read in
    # their stored layout: one block per shard, or per chunk when unsharded.
    if encoding == "string-array":
        chunks = _stored_blocks(element)
    else:
        chunks = _dense_lazy_chunks(element, dense_chunks=dense_chunks)
    # The blocks are always passed explicitly, except for 0-d arrays: what
    # AnnData does with chunks=None depends on its version (stored chunks up to
    # 0.13.4, shards from 0.13.5).
    return _register_lazy_read(read_elem_lazy(element, chunks=chunks), element)


# The stored element that each lazily read matrix reads, keyed by the Dask
# array's name: the resolved path of the element on disk (_element_identity).
# A Dask operation that changes the graph gives a new name, while copies,
# pickling, persist() and a rechunk to the same chunks keep it; so an array
# whose name is registered is a read that has not been changed since. The
# name is derived from what will be computed (read this element, with these
# chunks), not from the values: after the stored element is overwritten, a new
# read gets the same name. So a registered name means the array is still an
# untouched read of that element, with no operation applied since: not that its
# values equal what is stored now. The registry is a catalogue of read
# fingerprints, not a snapshot of a table: reads only add entries, and it never
# records which AnnData an array belongs to. See _lazy_read_source for how the
# registry is filled, left alone and consulted.
_LAZY_READS: dict[str, Path] = {}


def _register_lazy_read(array: da.Array, element: zarr.Array | zarr.Group) -> da.Array:
    """Record the stored element that a lazily read array reads, then return the array.

    Only reads from a ``LocalStore`` are registered: the element's path on disk
    identifies it. Reads from other stores, in memory or remote, are not, so
    they count as changed. Every lazy read is registered, also the writers'
    reads of staged components, whose paths never match a user's arrays.
    Entries are small, and repeated reads reuse the same names.
    """
    identity = _element_identity(element)
    if identity is not None:
        _LAZY_READS[array.name] = identity
    return array


def _element_identity(node: zarr.Array | zarr.Group) -> Path | None:
    """Return the identity of a stored element: its resolved path on disk.

    The same element gets the same identity wherever its store was opened: at
    the SpatialData root, the table, or the element itself, through a relative
    path or a symlink. A store root and the element's path in that store would
    not; they depend on the folder the store was opened at.

    ``None`` for elements in stores other than a ``LocalStore``, which have no
    path on disk.
    """
    if not isinstance(node.store, LocalStore):
        return None
    return (Path(node.store.root) / node.path).resolve()


def _lazy_read_source(value: object) -> Path | None:
    """Return the stored element a lazily read matrix still reads, or ``None``.

    The element is identified by its resolved path on disk
    (``_element_identity``). ``None`` means the value is not a Dask array, or
    not one that a lazy read created and nothing has changed since: a derived
    array, a read from a store other than a ``LocalStore``, or an array built
    outside Harpy's readers under another name.

    Examples
    --------
    The registry is filled when a matrix is read lazily, left alone while it
    is processed, and consulted only when the table is written back::

        adata = read_table(store, table_name="counts", mode="lazy")
            # registry: "make_dask_chunk-51e8…" -> sdata.zarr/tables/counts/X
            #           "make_dask_chunk-77aa…" -> sdata.zarr/tables/counts/layers/counts

        sc.pp.normalize_total(adata)
        sc.pp.log1p(adata)
            # adata.X is a new Dask array with a new name, such as "log1p-9c3d…";
            # the registry is not touched

        _lazy_read_source(adata.X)                 # None: derived, so changed
        _lazy_read_source(adata.layers["counts"])  # sdata.zarr/tables/counts/layers/counts

    The caller compares the result with the identity of the component's own
    element in the target store: only a read of exactly that element counts as
    unchanged. A registered read assigned elsewhere, for example
    ``adata.layers["copy"] = adata.layers["counts"]``, is a read of another
    element, so it is written.
    """
    if not isinstance(value, da.Array):
        return None
    return _LAZY_READS.get(value.name)


def _chunk_size_target() -> int:
    """Return Dask's ``array.chunk-size`` setting in bytes, the target of ``"auto"`` blocks."""
    return parse_bytes(dask.config.get("array.chunk-size"))


def _blocks_per_compute() -> int:
    """Return how many blocks of a Dask sparse matrix ``_write_sparse_in_units`` computes at once.

    The number of threads of Dask's local scheduler: its ``num_workers``
    setting, or else the CPU count, as the threaded scheduler chooses them.
    Computing that many blocks per ``dask.compute`` call keeps about one block
    per thread in memory, as ``dask.array.store`` does for dense matrices. With
    a distributed scheduler, it is the client's count, an approximation.
    """
    return max(int(dask.config.get("num_workers", None) or CPU_COUNT), 1)


def _sparse_block_length(element: zarr.Group, *, compressed_axis: int, sparse_chunks: _SparseChunks) -> int:
    """Return rows per lazy CSR block, or columns per lazy CSC block.

    ``"auto"`` divides the memory target by the bytes per row (CSR) or column
    (CSC)::

        average non-zero values × (itemsize of data + itemsize of indices)
        + itemsize of indptr

    The average is the length of ``data`` divided by the length of the
    compressed axis, so only array metadata is read.

    Terms used below:

    - *block*: one piece of the returned Dask array, computed by one task
      (Dask calls these chunks);
    - *stored chunk*: a separately compressed piece of a Zarr array on disk,
      which Zarr decompresses whole;
    - *shard*: a group of whole stored chunks that Zarr v3 stores as one
      object, with an index of where each chunk sits.

    Unlike dense arrays, sparse matrices have no stored chunk grid along rows
    to align with: ``data`` and ``indices`` are chunked by non-zero values, and
    rows hold different numbers of them, so block boundaries fall at arbitrary
    positions inside stored chunks, and inside shards. Only the edge chunks of
    a block are shared with its neighbours and decompressed twice. Shards add
    little: a block reads only the chunks it needs, through the index of each
    shard it touches, one small read per shard. That stays cheap while blocks
    are much larger than stored chunks. Harpy's own writes store at most
    ``_STORED_CHUNK_BYTES`` per chunk of each array
    (``_choose_sparse_stored_chunks``), far below ``"auto"`` blocks of about
    ``array.chunk-size``. Stores written with much larger chunks make each
    block decompress more than it uses, which slows reads but does not change
    results.
    """
    # The caller has validated sparse_chunks: "auto" or a positive int.
    if sparse_chunks != "auto":
        return sparse_chunks
    # An empty compressed axis, a CSR matrix without rows or a CSC matrix without columns,
    # reaches this point too: _auto_sparse_block_length returns 1 for it instead of dividing
    # by the axis length.
    data = element["data"]
    return _auto_sparse_block_length(
        int(element.attrs["shape"][compressed_axis]),
        int(data.shape[0]),
        entry_bytes=data.dtype.itemsize + element["indices"].dtype.itemsize,
        indptr_itemsize=element["indptr"].dtype.itemsize,
    )


def _auto_sparse_block_length(
    length: int, nnz: int, *, entry_bytes: int, indptr_itemsize: int, max_length: int | None = None
) -> int:
    """Return rows (CSR) or columns (CSC) per block of about ``array.chunk-size`` bytes.

    Shared by lazy reads (``_sparse_block_length``, from stored metadata) and
    the regional writer (``_block_length``, from an in-memory matrix or a
    dataset handle's metadata).

    Parameters
    ----------
    length
        Length of the compressed axis over which the ``nnz`` non-zero values
        are spread; gives the average bytes per row (CSR) or column (CSC).
    nnz
        Number of non-zero values.
    entry_bytes
        Itemsize of ``data`` plus that of ``indices``.
    indptr_itemsize
        Itemsize of ``indptr``, one entry per row (CSR) or column (CSC).
    max_length
        Upper limit of the result, by default ``length``. The regional writer
        passes the full table's rows for a new CSR entry, which it sizes from
        the rows of its input only (see ``_block_length``).
    """
    max_length = length if max_length is None else max_length
    if nnz == 0 or length == 0:
        # Only the row pointers remain, so one block is small.
        return max(max_length, 1)
    bytes_per_line = nnz / length * entry_bytes + indptr_itemsize
    return min(max(int(_chunk_size_target() // bytes_per_line), 1), max_length)


def _stored_blocks(element: zarr.Array) -> tuple[int, ...]:
    """Return the unit Zarr writes as one object: the shard, or the chunk when the array is not sharded.

    ``element.shards`` is ``None`` for Zarr v2 arrays and for Zarr v3 arrays
    without shards; ``element.chunks`` then gives the stored chunks.
    """
    return tuple(int(size) for size in (element.shards or element.chunks))


def _dense_lazy_chunks(element: zarr.Array, *, dense_chunks: _DenseChunks) -> tuple[int, ...] | None:
    """Return the lazy block layout (Dask chunks) of a dense array, or None for a 0-d array.

    At a glance::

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

    Why step 2 rounds to the stored layout:

    - Whole stored (inner) chunks: Zarr decompresses a chunk whole, even to
      read part of it. A block boundary inside a chunk would make two tasks
      read and decompress that chunk; with chunks larger than Harpy's 4 MiB,
      as other tools may write, that is costly.
    - Whole shards: Zarr writes a shard whole. When a matrix is read lazily and
      written back into Harpy's layout (the regional writer, or ``write_table``
      on a lazily read table), blocks of whole shards are written as they are.
      Blocks that end inside a shard must first be split and merged, and each
      write block then holds pieces of two read blocks in memory.
    - Never above the request: rounding only goes down, to the largest stored
      unit that fits in the requested rows, so a block holds at most the
      requested rows (for ``"auto"``, what fits in ``array.chunk-size``),
      unless a single stored (inner) chunk is larger. This is why ``"auto"``
      does not simply give whole shards: in stores written by other tools, a
      shard can be far larger than ``array.chunk-size``.

    ``"storage"`` gives one block per stored shard, or per stored chunk when
    the array is not sharded (``_stored_blocks``): the unit Zarr writes as one
    object. Its size is whatever the writer of the store chose, and in stores
    written by other tools a shard may split the columns.

    ``"auto"`` and an integer give blocks that span all axes after the first,
    because the lazy code paths of :mod:`scanpy` (e.g. PCA and QC metrics) and
    the input check of :mod:`rapids_singlecell` require a single block along
    the columns (``X.numblocks[1] == 1``), while stored chunks, such as
    AnnData's defaults, often split the columns. Their number of rows is
    decided in two steps:

    1. The requested rows: for ``"auto"``, the rows that fit in Dask's
       ``array.chunk-size``; for an integer, the integer itself.
    2. The rounding: the requested rows are rounded down to a whole number of
       stored units, at least one, and cut at the array's rows. ``"auto"``
       rounds to whole shards when the requested rows hold at least one
       shard, and to whole stored chunks otherwise. An integer always rounds
       to whole stored chunks, so the result stays within one chunk of the
       request.

    For example, with 8,000-byte rows, stored (inner) chunks of 524 rows
    (4 MiB) and shards of 16,768 rows (32 chunks, 128 MiB), ``"auto"`` with an
    ``array.chunk-size`` of 200 MiB requests 26,214 rows and rounds them down
    to one shard: 16,768 rows. ``dense_chunks=30_000`` rounds down to 57 whole
    chunks: 29,868 rows. Drawn to scale, 14 characters per 128 MiB shard; the
    dashed line is the 200 MiB that ``"auto"`` requests, before it is rounded
    down to whole shards. The last row shows the write blocks of Harpy's
    writer when the matrix is written back::

        shards, 128 MiB each      |   shard 0   |   shard 1   |   shard 2   |   shard 3   |
        "auto": 200 MiB requested |- - - - - - - - - - -|
          rounded down to shards  |   block 0   |   block 1   |   block 2   |   block 3   |
        dense_chunks=30_000       |        block 0         |        block 1         |
        write blocks              |   write 0   |   write 1   |   write 2   |   write 3   |

    With ``"auto"``, the read blocks are the write blocks, so each shard is
    written once, as it was read. With the integer, write 1 takes the end of
    block 0 and the start of block 1, so both stay in memory until it is
    written. An integer that is a whole number of shards, such as
    ``dense_chunks=33_536``, is written as read.

    Below one shard, a block of whole shards would exceed the request, so
    ``"auto"`` aligns with the next smaller stored unit instead: whole stored
    (inner) chunks. With an ``array.chunk-size`` of 90 MiB, it requests
    11,796 rows, 22.5 chunks, and rounds them down to 22 chunks: 11,528 rows.
    Drawn to scale, 2 characters per 4 MiB chunk::

        shards, 128 MiB each      |                            shard 0                            |      shard 1
        chunks, 4 MiB each        | | | | | | | | | | | | | | | | | | | | | | | | | | | | | | | | | | | | | | | | |
        "auto": 90 MiB requested  |- - - - - - - - - - - - - - - - - - - - - - |
          rounded down to chunks  |                  block 0                  |              block 1
        write blocks              |                            write 0                            |      write 1

    The blocks then stay near the target but no longer line up with the
    shards, so the writer splits and merges them into whole shards: write 0
    takes all of block 0 and the first 5,240 rows of block 1, which become the
    last 10 inner chunks of shard 0.

    ``element.chunks`` reports the inner chunks of a sharded array, which Zarr
    reads individually through the shard's index.
    """
    # The caller has validated dense_chunks: "auto", "storage" or a positive int.
    if element.ndim == 0:
        return None
    if dense_chunks == "storage":
        return _stored_blocks(element)
    n_rows = int(element.shape[0])
    unit_rows = int(element.chunks[0])
    if dense_chunks == "auto":
        bytes_per_row = element.dtype.itemsize * prod(element.shape[1:])
        if bytes_per_row == 0:
            # Without columns, the whole array is metadata-sized: read one block.
            return (max(n_rows, 1), *(-1,) * (element.ndim - 1))
        requested_rows = _chunk_size_target() // bytes_per_row
        # Compare with the array's rows too: a shard capped at the array can be
        # longer than the array, and a target that holds the whole array should
        # give one block, not whole chunks.
        if element.shards is not None and requested_rows >= min(int(element.shards[0]), n_rows):
            unit_rows = int(element.shards[0])
    else:
        requested_rows = dense_chunks
    rows = max(requested_rows // unit_rows, 1) * unit_rows
    return (min(rows, max(n_rows, 1)), *(-1,) * (element.ndim - 1))


def _matrix_format(value: object, *, label: str) -> str:
    """Inspect supported numeric matrix metadata without computing or decoding values."""
    meta = value._meta if isinstance(value, da.Array) else value
    if isinstance(meta, zarr.Array) and meta.attrs.get("encoding-type") is None:
        # _lazy_matrix() splits storage-backed values with the readers' decoder,
        # which needs AnnData encoding; see the trade-off explained there.
        raise TypeError(
            f"{label} is a zarr.Array without AnnData encoding; wrap it with "
            "dask.array.from_zarr to supply it as a lazy array."
        )
    if isinstance(meta, (np.ndarray, zarr.Array)):
        matrix_format = "dense"
    elif sparse.issparse(meta) and meta.format in {"csr", "csc"}:
        matrix_format = meta.format
    elif isinstance(meta, (CSRDataset, CSCDataset)) and isinstance(meta.group, zarr.Group):
        matrix_format = meta.format
    else:
        raise TypeError(f"{label} must be a dense, CSR or CSC matrix; None and DataFrames are not supported.")
    shape = value.shape
    if len(shape) != 2 or any(not isinstance(size, Integral) or size < 0 for size in shape):
        raise ValueError(f"{label} requires a known two-dimensional shape.")
    if np.dtype(value.dtype).kind not in "biufc":
        raise TypeError(f"{label} must have a numeric dtype.")
    if isinstance(value, da.Array) and any(
        not isinstance(size, Integral) for chunks in value.chunks for size in chunks
    ):
        raise ValueError(f"{label} requires known chunk sizes.")
    return matrix_format


def _lazy_matrix(
    value: object, matrix_format: str, *, sparse_chunks: _SparseChunks, dense_chunks: _DenseChunks
) -> da.Array:
    """Return a matrix as a Dask array, split into blocks by the settings unless it is one already.

    The only place where the regional writer turns values into Dask arrays,
    for the existing matrix (opened from the store or attached) and the
    regional input alike.

    - Dask arrays keep their blocks, which whoever built them chose.
    - Storage-backed values, an AnnData-encoded ``zarr.Array`` or a CSR/CSC
      dataset handle, go through the readers' decoder, so they are split as
      ``read_table`` splits them.
    - In-memory values have no stored chunks; ``_block_length`` sizes their
      blocks. Dense and CSR blocks span all columns, CSC blocks all rows.
    """
    if isinstance(value, da.Array):
        return value
    if isinstance(value, (zarr.Array, CSRDataset, CSCDataset)):
        # Trade-off: the decoder requires AnnData encoding, so _matrix_format()
        # rejects a plain zarr.Array and asks the caller to wrap it in
        # da.from_zarr, which then keeps the caller's blocks. Accepting plain
        # arrays here would need a second copy of the readers' dense chunk rules.
        element = value if isinstance(value, zarr.Array) else value.group
        return _decode_anndata_element(element, mode="lazy", sparse_chunks=sparse_chunks, dense_chunks=dense_chunks)
    blocked_axis = 1 if matrix_format == "csc" else 0
    block_length = _block_length(
        value,
        matrix_format,
        blocked_axis_length=value.shape[blocked_axis],
        sparse_chunks=sparse_chunks,
        dense_chunks=dense_chunks,
    )
    chunks = (-1, block_length) if matrix_format == "csc" else (block_length, -1)
    return da.from_array(value, chunks=chunks, asarray=False)


def _block_length(
    value: object,
    matrix_format: str,
    *,
    blocked_axis_length: int,
    sparse_chunks: _SparseChunks,
    dense_chunks: _DenseChunks,
) -> int | str:
    """Return rows (dense, CSR) or columns (CSC) per block of a matrix without stored chunks.

    Used for in-memory values, and for new entries, which are sized from the
    input that fills them. The readers' helpers (``_dense_lazy_chunks``,
    ``_sparse_block_length``) take a stored array instead.

    For a new CSR entry, the result is min(array.chunk-size ÷ bytes per row,
    blocked_axis_length): the bytes per row come from the input's rows only,
    the limit from the whole entry (see blocked_axis_length). Why the bytes
    per row come from the input's rows only:

    A block is a range of consecutive rows (dense, CSR) or columns (CSC),
    computed by one Dask task and held in memory whole. The aim is blocks of
    about Dask's ``array.chunk-size``, so the bytes per row must be estimated.

    A new CSR entry holds the input's non-zero values in the selected rows and
    nothing in the others. Its bytes per row are therefore estimated from the
    input's rows only, not averaged over the table: the selected rows are the
    densest the entry has, and they are often consecutive, for example one
    sample. Its blocks still split all rows of the table. Example: a new entry
    for sample A in a table of 10 samples of 1 M cells, with 50 values per row
    of 8 bytes (float32 data and int32 index), 4 bytes of ``indptr`` per row,
    and an ``array.chunk-size`` of 128 MiB::

        table rows   0 ──────── 1M ───────────────────────────────── 10M
                     [ sample A: 50 values/row ][ other samples: 0 values/row ]

        averaged over the table: 5 values × 8 + 4 = 44 bytes per row
            -> 3,050,402 rows per block. The first block holds all of A's
               rows (404 bytes each) and 2 M empty rows: about 393 MiB,
               three times the target.
        from A's rows only:     50 values × 8 + 4 = 404 bytes per row
            -> 332,222 rows per block. Blocks over A hold about 128 MiB,
               blocks over the other samples only their row pointers.

    Dense rows all have the same size, filled or not, and CSC blocks split
    columns, which hold the same values in the input and the new entry, so
    neither needs this distinction.

    Parameters
    ----------
    value
        The matrix to split, or for a new entry its input. Gives the columns,
        dtype and number of non-zero values, and for sparse matrices the rows
        (CSR) or columns (CSC) those values are spread over.
    matrix_format
        ``"dense"``, ``"csr"`` or ``"csc"``.
    blocked_axis_length
        Length of the axis the blocks split, which limits the result: rows for
        dense and CSR, columns for CSC. For a new entry, this is the entry's
        length, not the input's. For dense and CSR that is the table's n_obs
        rows, while the input has only the selected rows. For CSC it is the
        number of columns, the same for both. If it were limited to the input's
        rows, a 5-row input would cut a 10 M-row entry into 2 M blocks of 5 rows.
    sparse_chunks, dense_chunks
        Validated settings, as for the readers. An integer is used directly.
        ``"auto"`` aims at blocks of about Dask's ``array.chunk-size``: dense
        from the bytes per row, sparse from the number of non-zero values, as
        ``_auto_sparse_block_length`` does for stored matrices. ``"storage"``
        has no stored chunks to keep, so it behaves like ``"auto"``.

        Dense rows are then rounded down as ``_dense_lazy_chunks`` rounds
        them, but against the layout Harpy's writer will choose for
        ``blocked_axis_length`` rows, so that, from one shard up, the writer
        writes the blocks as they are.

    Returns
    -------
    A positive number of rows or columns, or ``"auto"`` for a lazy sparse
    value: its number of non-zero values is unknown without computing it, so
    Dask's own ``"auto"`` sizing applies: it picks the rows (or columns) per
    block as if the matrix were dense, from the number of columns × itemsize.
    A computed block stores only its non-zero values, 8 bytes each with
    float32 data and int32 indices, so for a typical sparse matrix, less than
    about half filled, it uses less memory than ``array.chunk-size``.
    """
    if matrix_format == "dense":
        if dense_chunks not in {"auto", "storage"}:
            return dense_chunks
        itemsize = np.dtype(value.dtype).itemsize
        bytes_per_row = itemsize * prod(value.shape[1:])
        if bytes_per_row == 0:
            # Without columns, the whole matrix is metadata-sized: one block.
            return max(blocked_axis_length, 1)
        requested_rows = _chunk_size_target() // bytes_per_row
        # The layout the matrix will be written in, as Harpy's writer chooses it.
        shape = (blocked_axis_length, *value.shape[1:])
        chunks = _choose_dense_stored_chunks(shape, itemsize)
        shards = _choose_dense_stored_shards(chunks, shape, itemsize)
        # As in _dense_lazy_chunks: compare with the matrix's rows too, since a shard
        # capped at the matrix can be longer than the matrix.
        unit_rows = shards[0] if requested_rows >= min(shards[0], blocked_axis_length) else chunks[0]
        rows = max(requested_rows // unit_rows, 1) * unit_rows
        return min(rows, max(blocked_axis_length, 1))
    if sparse_chunks != "auto":
        return sparse_chunks
    if isinstance(value, da.Array):
        return "auto"
    if isinstance(value, (CSRDataset, CSCDataset)):
        # Only reached for a new entry: _lazy_matrix() decodes handles itself. Not
        # _sparse_block_length(): it limits the result to the input's own rows,
        # while a new CSR entry's blocks split all rows of the table.
        data, indices, indptr = (value.group[name] for name in ("data", "indices", "indptr"))
        nnz = data.shape[0]
    else:
        # An in-memory SciPy matrix.
        data, indices, indptr = value.data, value.indices, value.indptr
        nnz = value.nnz
    compressed_axis = 1 if matrix_format == "csc" else 0
    # Bytes per row (CSR) or column (CSC) from the value's own rows or columns,
    # the limit from the axis the blocks split (see the example above).
    return _auto_sparse_block_length(
        value.shape[compressed_axis],
        int(nnz),
        entry_bytes=data.dtype.itemsize + indices.dtype.itemsize,
        indptr_itemsize=indptr.dtype.itemsize,
        max_length=blocked_axis_length,
    )


def _is_matrix_path(path: tuple[str, ...]) -> bool:
    """Return whether a logical AnnData path holds a matrix.

    These are the paths that lazy reads return as matrices: ``X``, the entries
    of ``layers``, ``obsm``, ``varm``, ``obsp`` and ``varp``, and raw's ``X``
    and ``varm`` entries. The matrix can be dense or sparse; the caller checks
    the encoding. Columns of a dataframe-valued ``obsm`` entry are one level
    deeper and are excluded.
    """
    return (
        path in {("X",), ("raw", "X")}
        or (len(path) == 2 and path[0] in _MATRIX_MAPPINGS)
        or (len(path) == 3 and path[:2] == ("raw", "varm"))
    )


def _choose_dense_stored_chunks(shape: tuple[int, ...], itemsize: int) -> tuple[int, ...]:
    """Choose the stored chunk shape for a dense array about to be written.

    The result is passed to Zarr as ``chunks`` when the array is created. Each
    stored chunk spans all axes after the first and holds as many whole rows as
    fit in ``_STORED_CHUNK_BYTES``: at least one row, and at most the array's
    rows.
    """
    n_rows, other_axes = shape[0], shape[1:]
    bytes_per_row = itemsize * prod(other_axes)
    if bytes_per_row == 0:
        # Rows without values: one stored chunk for the whole array, as lazy
        # reads use one block for it.
        rows_per_chunk = n_rows
    else:
        # At least one row, even when a single row exceeds the constant.
        rows_per_chunk = max(_STORED_CHUNK_BYTES // bytes_per_row, 1)
    # At most the array's rows: Zarr stores every chunk at the full chunk
    # shape and fills the part outside the array, so a small array would
    # otherwise get a padded 4 MiB chunk. Sparse matrices have no such cap
    # (_choose_sparse_stored_chunks): for a Dask matrix, AnnData calls the write
    # callback again with its first block, and a cap computed from that block
    # would decide the whole layout.
    rows_per_chunk = min(rows_per_chunk, n_rows)
    # Zarr requires chunk edges of at least 1, also along empty axes, as in
    # its own default.
    return (max(rows_per_chunk, 1), *(max(size, 1) for size in other_axes))


def _choose_dense_stored_shards(chunks: tuple[int, ...], shape: tuple[int, ...], itemsize: int) -> tuple[int, ...]:
    """Choose the shard shape for a dense array about to be written, from its stored chunks.

    The result is passed to Zarr as ``shards`` when the array is created. A
    shard groups whole stored (inner) chunks into one object on disk; Zarr
    requires its shape to be a whole number of chunks along every axis.

    The shard shape is derived from the chunk shape:

    - along the first axis, as many whole chunks as fit in
      ``_STORED_SHARD_BYTES``, at least one, but no more than the array's
      rows need;
    - along all other axes, the chunk's size, so that a shard spans them
      whole, as the chunks do.

    For example, a float32 array with 2,000 columns, so 8,000 bytes per row:

    - given: stored (inner) chunks of 524 rows × 2,000 columns, 4,192,000
      bytes, about 4 MiB (from ``_choose_dense_stored_chunks``);
    - derived: ``_STORED_SHARD_BYTES`` (128 MiB, 134,217,728 bytes) holds
      134,217,728 // 4,192,000 = 32 chunks, so a shard is 32 × 524 = 16,768
      rows × 2,000 columns, about 128 MiB;
    - derived, for an array of only 1,500 rows: its rows need
      ⌈1,500 / 524⌉ = 3 chunks, so its shard is capped at 3 × 524 = 1,572
      rows × 2,000 columns.

    The cap at the rows the array needs keeps the declared shard shape
    matching the array; Zarr stores only the chunks that exist, so it barely
    changes the file. Zarr accepts a shard longer than the array, as when the
    rows need a last, partial chunk.

    Parameters
    ----------
    chunks
        The stored chunk shape, from ``_choose_dense_stored_chunks``.
    shape, itemsize
        The array's shape and the itemsize of its dtype.
    """
    chunk_rows = chunks[0]
    chunk_bytes = itemsize * chunk_rows * prod(shape[1:])
    # Rows without values: one chunk per shard, as for the chunks themselves.
    chunks_per_shard = max(_STORED_SHARD_BYTES // chunk_bytes, 1) if chunk_bytes else 1
    # Not more chunks than the array's rows need, rounded up to a whole chunk.
    chunks_per_shard = min(chunks_per_shard, max(-(-shape[0] // chunk_rows), 1))
    return (chunks_per_shard * chunk_rows, *chunks[1:])


def _choose_sparse_stored_chunks() -> tuple[int]:
    """Choose the stored chunk shape for the arrays of a sparse matrix about to be written.

    AnnData passes one ``chunks`` setting to the ``data``, ``indices`` and
    ``indptr`` arrays of a CSR or CSC matrix, so they share one length:
    ``_STORED_CHUNK_BYTES`` divided by 8 bytes, the width of int64, the widest
    index dtype, and at least one. No array's chunks then exceed
    ``_STORED_CHUNK_BYTES`` for data types up to 8 bytes, and arrays with
    narrower dtypes get proportionally smaller chunks: 2 MiB for float32 data
    or int32 indices, less with AnnData's minimal indices dtype. Dense chunks,
    whose rows have a single dtype, come close to ``_STORED_CHUNK_BYTES``
    instead. Dividing by a smaller itemsize, such as that of float32 data,
    would double the int64 ``indptr`` chunks, which every lazy read block
    decompresses again.

    The length depends on nothing about the matrix and is not capped at its
    size, unlike the dense rule, so that a matrix gets the same layout from
    memory and from Dask. A cap would need the matrix's number of values, the
    length of ``data`` and ``indices``, which for a Dask matrix is unknown until
    all its blocks are computed. A small matrix therefore gets one padded chunk
    per array, which compression makes cheap. ``_choose_sparse_stored_shards``
    groups the chunks into shards by the same rule.
    """
    return (max(_STORED_CHUNK_BYTES // 8, 1),)


def _choose_sparse_stored_shards() -> tuple[int]:
    """Choose the shard shape for the arrays of a sparse matrix about to be written.

    The ``data``, ``indices`` and ``indptr`` arrays share one shard length, as
    they share one chunk length: as many whole stored chunks as
    ``_STORED_SHARD_BYTES`` holds chunks of ``_STORED_CHUNK_BYTES``, and at
    least one. With Harpy's sizes, 4 MiB chunks and 128 MiB shards, that is 32
    chunks of 524,288 entries: 16,777,216 entries, at most 128 MiB per array
    for types up to 8 bytes.

    Zarr requires a shard to be a whole number of chunks, so the length is
    counted in whole chunks. With Harpy's sizes, that equals
    ``_STORED_SHARD_BYTES // 8``; counting chunks also holds for chunk sizes
    that are not a whole number of 8-byte entries, as some tests set them.

    Like the chunk length, the shard length depends on nothing about the
    matrix and is not capped at its size, so that matrices in memory and from
    Dask get the same layout. A small matrix gets one mostly empty shard per
    array, whose index costs a few hundred bytes.
    """
    (chunk_length,) = _choose_sparse_stored_chunks()
    return (chunk_length * max(_STORED_SHARD_BYTES // _STORED_CHUNK_BYTES, 1),)


def _rechunk_to_write_blocks(value: da.Array, *, unit_rows: int) -> da.Array:
    """Rechunk a dense Dask array into write blocks, so that each write unit is written once.

    Terms used below, as in ``docs/development/storage.md``:

    - *write units*: what Zarr writes as one object in the array about to be
      written: its shards, or its stored chunks when it has no shards, of
      ``unit_rows`` rows each;
    - *input blocks*: the blocks of ``value``, whose layout comes from the caller;
    - *write blocks*: the blocks returned here, each written to Zarr in one step.

    AnnData writes Dask arrays with ``dask.array.store``, which holds one lock
    for the whole array and writes one write block at a time. Zarr writes
    whole units: a write block that covers only part of a unit makes Zarr
    read, merge and rewrite that unit, once for every write block that shares
    it. Each write block returned here spans all axes after the first and a
    whole number of units, so each unit lies in exactly one write block and is
    written once, without being read back.

    The number of units per write block is the largest input block's bytes
    divided by a unit's bytes, rounded down and at least one. Only the
    boundaries move: write blocks keep about the memory of the input blocks,
    but hold at least one unit. Zarr compresses the stored chunks of a write
    block in parallel.

    Parameters
    ----------
    value
        The dense Dask array about to be written; its blocks are the input
        blocks.
    unit_rows
        Rows per write unit, along the first axis, of the Zarr array about to
        be created: its shard rows (``_choose_dense_stored_shards``), or its
        stored chunk rows (``_choose_dense_stored_chunks``) when it has no
        shards. It is not read from disk: the array does not exist yet.

    Returns
    -------
    dask.array.Array
        ``value`` rechunked into write blocks, or ``value`` itself when it
        holds no values or its blocks already are write blocks.
    """
    if value.size == 0:
        # No values are written, so there is nothing to align.
        return value
    bytes_per_row = value.dtype.itemsize * prod(value.shape[1:])
    unit_bytes = unit_rows * bytes_per_row
    largest_input_block_bytes = value.dtype.itemsize * prod(max(sizes) for sizes in value.chunks)
    # Units per write block: as many as fit in the largest input block, at least one.
    units_per_write_block = max(largest_input_block_bytes // unit_bytes, 1)
    # Never more rows than the array has.
    rows_per_write_block = min(units_per_write_block * unit_rows, value.shape[0])
    # Dask's rechunk returns the array itself when its chunks already match,
    # so an input already in these write blocks is not rechunked.
    return value.rechunk({0: rows_per_write_block, **dict.fromkeys(range(1, value.ndim), -1)})


def _write_sparse_in_units(
    parent: zarr.Group,
    key: str,
    value: object,
    *,
    dataset_kwargs: Mapping[str, object],
    chunks: tuple[int],
    shards: tuple[int] | None,
) -> None:
    """Write a CSR or CSC matrix so that each write unit of its arrays is written once.

    The write units are the shards of ``data``, ``indices`` and ``indptr``, or
    their stored chunks without shards. AnnData's own writers fall short in
    one of two ways: from Dask, AnnData appends one block at a time, and a
    block that ends inside a unit makes Zarr read that unit back and write it
    again with the next block; from memory, AnnData writes each array whole,
    which makes Zarr encode up to its ``async.concurrency`` units at once.

    AnnData still creates the group: it writes an empty matrix with the same
    format, dtype and minor axis, so the group, its attributes and the three
    arrays, created from ``dataset_kwargs``, ``chunks`` and ``shards``, are
    AnnData's own, including its minimal indices dtype when that setting is
    on. This is deliberate: the encoding, the dtypes and the array settings
    follow AnnData across versions, while Harpy decides only how the arrays are
    written. The empty matrix has the index dtypes AnnData writes for this kind
    of input: ``int64`` for a Dask matrix, which AnnData's Dask writer converts
    them to, and the matrix's own for an in-memory one, which AnnData keeps.

    Harpy then writes the values: a Dask matrix block by block along its
    compressed axis, a batch of blocks per ``dask.compute`` call
    (``_blocks_per_compute``), and an in-memory matrix as one block.
    ``write_whole_units`` holds back each array's values until they fill a
    whole unit, so that each unit is written once and none is read back.

    GPU (CuPy) matrices are copied to the host first, since Zarr writes from
    host memory, as AnnData's own GPU writer does: an in-memory one whole,
    after which it is written as an in-memory SciPy matrix, and a Dask one
    block by block, as each block is computed.
    """
    if isinstance(value, _GPU_SPARSE_TYPES):
        value = value.get()
    matrix_format = value._meta.format if isinstance(value, da.Array) else value.format
    axis = 0 if matrix_format == "csr" else 1
    empty_shape = (0, value.shape[1]) if axis == 0 else (value.shape[0], 0)
    empty = getattr(sparse, f"{matrix_format}_matrix")(empty_shape, dtype=value.dtype)
    if isinstance(value, da.Array):
        indptr_dtype = indices_dtype = np.dtype(np.int64)
    else:
        indptr_dtype, indices_dtype = value.indptr.dtype, value.indices.dtype
    empty.indptr, empty.indices = empty.indptr.astype(indptr_dtype), empty.indices.astype(indices_dtype)
    # AnnData writes the empty matrix, so that the group, its encoding, the dtypes and the
    # array settings are AnnData's (see the docstring); Harpy writes the arrays below.
    # write_elem rather than write_func: write_func is AnnData's writer for the original
    # value's type, Dask or GPU, which cannot write an empty SciPy matrix. As a fresh
    # writer, write_elem does not pass through _write_element_with_layout again.
    write_elem(parent, key, empty, dataset_kwargs={**dataset_kwargs, "chunks": chunks, "shards": shards})

    group = parent[key]
    arrays = {name: group[name] for name in ("data", "indices", "indptr")}
    unit = (shards or chunks)[0]
    written = dict.fromkeys(arrays, 0)
    # Values not yet written, as the pieces the blocks added and their total length:
    # less than one unit per array after each block. indptr starts with the 0 the empty
    # matrix holds. Zarr does not store it, since it equals the fill value
    # (write_empty_chunks is off by default), so indptr's first unit is written once.
    waiting = {"data": [], "indices": [], "indptr": [np.zeros(1, dtype=arrays["indptr"].dtype)]}
    waiting_length = {"data": 0, "indices": 0, "indptr": 1}

    def write_whole_units(name: str, values: np.ndarray, *, last: bool = False) -> None:
        """Add a block's values to what waits for array ``name``, and write its whole units.

        The waiting pieces are joined only once they hold a whole unit, so a
        value is copied at most once while it waits. Each unit is written once,
        in one assignment that starts at a unit boundary; the rest, less than
        one unit, waits for the next block. With ``last``, the rest is written
        too, as the array's last, partial unit.
        """
        waiting[name].append(values)
        waiting_length[name] += len(values)
        if waiting_length[name] < unit and not last:
            # Not a whole unit yet: keep the pieces as they are, without joining them.
            return
        # A whole unit or more, or the last call: join the pieces, once.
        joined = waiting[name][0] if len(waiting[name]) == 1 else np.concatenate(waiting[name])
        n_write = len(joined) if last else len(joined) // unit * unit
        if n_write:
            array, start = arrays[name], written[name]
            array.resize((start + n_write,))
            # One unit per assignment, so that Zarr encodes one unit at a time.
            for first in range(0, n_write, unit):
                stop = min(first + unit, n_write)
                array[start + first : start + stop] = joined[first:stop]
            written[name] += n_write
        # A copy, so that the joined array the rest comes from can be freed.
        rest = joined[n_write:].copy()
        waiting[name], waiting_length[name] = ([rest] if len(rest) else []), len(rest)

    if isinstance(value, da.Array):
        bounds = list(accumulate(value.chunks[axis], initial=0))
        n_blocks, per_compute = len(bounds) - 1, _blocks_per_compute()

        def computed_blocks() -> Iterator[sparse.spmatrix]:
            # Blocks are sliced along the compressed axis as AnnData slices them, so
            # that blocks split along the other axis are joined. A batch of blocks per
            # dask.compute call, so that they are computed in parallel and work they
            # share upstream runs once; the buffer still takes them in order.
            for first in range(0, n_blocks, per_compute):
                batch = []
                for index in range(first, min(first + per_compute, n_blocks)):
                    lines = slice(bounds[index], bounds[index + 1])
                    batch.append(value[(lines, slice(None)) if axis == 0 else (slice(None), lines)])
                for block in dask.compute(*batch):
                    yield block.get() if isinstance(block, _GPU_SPARSE_TYPES) else block

        blocks = computed_blocks()
    else:
        blocks = iter([value])
    entries = 0
    for block in blocks:
        block = block.asformat(matrix_format)
        write_whole_units("data", block.data)
        write_whole_units("indices", block.indices)
        # A block's indptr counts from 0, so offset it by the entries of the blocks before,
        # as AnnData's append does; [1:] drops its leading 0, the previous block's end.
        write_whole_units("indptr", block.indptr[1:].astype(arrays["indptr"].dtype, copy=False) + entries)
        entries += len(block.indices)
    for name, array in arrays.items():
        write_whole_units(name, np.empty(0, dtype=array.dtype), last=True)
    group.attrs["shape"] = [int(size) for size in value.shape]


def _write_element_with_layout(
    write_func,
    parent: zarr.Group,
    key: str,
    value: object,
    *,
    iospec,
    dataset_kwargs: Mapping[str, object],
    root: str,
    logical_path: tuple[str, ...],
) -> None:
    """``write_dispatched`` callback: store matrices in Harpy's stored layout, other elements unchanged.

    AnnData calls it just before writing each element, nested ones included,
    and passes the first four arguments positionally. The encoding alone does
    not identify matrices, because numeric ``obs`` columns and arrays in
    ``uns`` are also encoded as ``array``, and so are lists in ``uns``.

    For a dense matrix, it takes four steps:

    1. ``_choose_dense_stored_chunks`` chooses the stored chunk shape from
       ``_STORED_CHUNK_BYTES``: whole rows along the first axis, all other axes
       whole;
    2. in a Zarr v3 store, while AnnData's ``auto_shard_zarr_v3`` setting is
       on (its default), ``_choose_dense_stored_shards`` chooses the shard
       shape from ``_STORED_SHARD_BYTES``: whole stored chunks. Otherwise the
       matrix gets no shards;
    3. for a Dask value, ``_rechunk_to_write_blocks`` rechunks it into write
       blocks of whole write units: shards, or stored chunks without shards.
       A NumPy or GPU (CuPy) value with shards is written one shard at a
       time: ``write_func`` writes an empty slice, which creates the array and
       its encoding but no values, and Harpy then writes the values, one shard
       at a time, copying a GPU value to the host shard by shard. Written
       whole, it would make Zarr encode up to its ``async.concurrency``
       shards at once;
    4. the chosen shapes go to Zarr as ``chunks`` and ``shards`` (``None``
       without shards) in ``dataset_kwargs``, and ``write_func`` writes the
       value. Passing ``shards`` also keeps AnnData's own automatic sharding
       out.

    In a Zarr v2 store, a dense Dask array outside the matrix paths, written
    without ``chunks`` or ``shards``, gets one Zarr chunk per Dask block and
    ``shards=None``. AnnData 0.14, which dropped Zarr v2 writing, would give it
    shards, which Zarr v2 cannot store.

    For a sparse matrix, in memory or from Dask, ``_choose_sparse_stored_chunks``
    and ``_choose_sparse_stored_shards`` choose one chunk length and one shard
    length for its ``data``, ``indices`` and ``indptr`` arrays, with shards
    again only in Zarr v3 stores while ``auto_shard_zarr_v3`` is on.
    ``_write_sparse_in_units`` then writes the matrix instead of ``write_func``,
    so that each shard, or chunk without shards, is written once. That covers
    SciPy and GPU (CuPy) matrices, in memory or as Dask blocks: the types
    AnnData writes with the CSR and CSC encodings. Any other type raises a
    ``TypeError`` that names it and its path.

    Parameters
    ----------
    write_func
        AnnData's write function for this element, which does the writing.
    parent
        The Zarr group that will contain the element.
    key
        The element's key in ``parent``.
    value
        The in-memory value about to be written, such as a NumPy or Dask
        array, a dataframe or a mapping. It is not on disk yet.
    iospec
        The encoding AnnData will use, such as ``array`` or ``csr_matrix``.
    dataset_kwargs
        Zarr options for creating the arrays; dense and sparse matrices get
        ``chunks``, and dense matrices also ``shards`` (``None`` without
        shards).
    root, logical_path
        The Zarr path where ``_write_anndata_element`` writes its value, and
        that value's logical path. The element's logical path is
        ``logical_path`` followed by the element's position below ``root``.

    Examples
    --------
    Zarr writes whole write units: the shards of a matrix that has them, its
    stored (inner) chunks otherwise (a Zarr v2 store, or
    ``auto_shard_zarr_v3=False``). A write block that covers only part of a
    unit makes Zarr read that unit back, merge in the new values and write it
    again, once for every write block that shares it. The rechunk therefore
    makes every write block a whole number of write units, while keeping
    about the size of the input blocks.

    The examples lower the constants for readability. With
    ``_STORED_CHUNK_BYTES`` at 96 bytes, a 12 × 4 float64 matrix (32-byte
    rows) gets stored (inner) chunks of 96 // 32 = 3 rows with all 4 columns,
    ``chunks=(3, 4)``.

    1. Without shards, the write unit is the stored (inner) chunk. Input
       blocks smaller than one, 2 rows × 2 columns (32 bytes), become write
       blocks of one stored (inner) chunk, ``value.rechunk({0: 3, 1: -1})``::

           row                    0  1  2  3  4  5  6  7  8  9 10 11
           stored (inner) chunks [---0---][---1---][---2---][---3---]   all 4 columns
           input blocks          [----][----][----][----][----][----]   each in 2 column halves
           write blocks          [---0---][---1---][---2---][---3---]   all 4 columns

       Without the rechunk, stored (inner) chunk 1 (rows 3–5) would be
       written four times, by the input blocks of rows 2–3 and 4–5 in both
       column halves, each time read back and merged first.

    2. Without shards, input blocks larger than a stored (inner) chunk,
       7 rows × 4 columns (224 bytes), hold two whole ones (224 // 96 = 2),
       so they become write blocks of 6 rows, ``value.rechunk({0: 6, 1: -1})``::

           row                    0  1  2  3  4  5  6  7  8  9 10 11
           stored (inner) chunks [---0---][---1---][---2---][---3---]   all 4 columns
           input blocks          [---------0---------][------1------]   all 4 columns
           write blocks          [-------0--------][-------1--------]   all 4 columns

       Without the rechunk, the boundary at row 7 would split stored (inner)
       chunk 2 (rows 6–8) between both input blocks, so it would be written
       twice: once with row 6, then read back, merged with rows 7–8 and
       written again. The rechunk moves the boundary down to row 6; the write
       blocks keep about the size of the input blocks. Input blocks of 6 rows
       already are write blocks and are written as they are.

    3. With shards, the write unit is the shard, so aligning with the stored
       (inner) chunks is not enough. With ``_STORED_SHARD_BYTES`` lowered to
       192 bytes, the same matrix gets shards of 2 stored (inner) chunks,
       ``shards=(6, 4)``. Input blocks of one stored (inner) chunk (3 rows)
       already align with the stored (inner) chunks, but still become write
       blocks of one shard, ``value.rechunk({0: 6, 1: -1})``::

           row                    0  1  2  3  4  5  6  7  8  9 10 11
           shards                [-------0--------][-------1--------]   2 stored (inner) chunks each
           stored (inner) chunks [---0---][---1---][---2---][---3---]   all 4 columns
           input blocks          [---0---][---1---][---2---][---3---]   one stored (inner) chunk each
           write blocks          [-------0--------][-------1--------]   one shard each

       Zarr compresses the stored (inner) chunks separately, but writes a
       shard as one object. Without the rechunk, writing input block 1 would
       make Zarr read shard 0 back, which already holds chunk 0, add chunk 1,
       and write the whole shard again. Each shard would be written once per
       input block it holds, and read back before every write but the first.
       With Harpy's 32 stored (inner) chunks per shard and input blocks of
       one, that is 32 writes per shard and about 16 times the bytes. With
       the rechunk, each shard is written once and nothing is read back; the
       price is that a write block holds at least one shard.

    ``_rechunk_to_write_blocks`` documents the rule.
    """
    relative = PurePosixPath(f"{parent.name.rstrip('/')}/{key}").relative_to(root).parts
    is_matrix = _is_matrix_path(logical_path + relative)
    is_dense_matrix = is_matrix and iospec.encoding_type == "array"
    is_sparse_matrix = is_matrix and iospec.encoding_type in {"csr_matrix", "csc_matrix"}
    if is_dense_matrix and getattr(value, "ndim", 0) > 0:
        chunks = _choose_dense_stored_chunks(value.shape, value.dtype.itemsize)
        # Harpy's own shards in Zarr v3 stores while automatic sharding is on, AnnData's
        # default; none otherwise. The shards key is always passed, also as None: that
        # is what keeps AnnData's own automatic sharding out, on every AnnData version.
        shards = (
            _choose_dense_stored_shards(chunks, value.shape, value.dtype.itemsize)
            if parent.metadata.zarr_format == 3 and ad.settings.auto_shard_zarr_v3
            else None
        )
        dataset_kwargs = {**dataset_kwargs, "chunks": chunks, "shards": shards}
        if isinstance(value, da.Array):
            # Write blocks of whole shards, or of whole chunks without shards.
            value = _rechunk_to_write_blocks(value, unit_rows=(shards or chunks)[0])
        elif shards is not None and isinstance(value, np.ndarray | CupyArray):
            # A NumPy array written whole would make Zarr encode up to its
            # async.concurrency shards at once, each held uncompressed and compressed:
            # about 1.7 GiB above the array for 128 MiB shards. Instead, write_func
            # (AnnData's writer) writes an empty slice: it does everything but write
            # the values, creating the array from dataset_kwargs and writing AnnData's
            # encoding attributes (deliberately, so that these stay AnnData's). Harpy
            # then resizes the array and writes the values itself, one whole shard per
            # assignment; NumPy slices are views. Not through Dask: dask.array.from_array
            # copies the array first. A GPU (CuPy) array is copied to the host one shard
            # at a time, since Zarr writes from host memory.
            write_func(parent, key, value[:0], dataset_kwargs=dataset_kwargs)
            array = parent[key]
            array.resize(value.shape)
            for first in range(0, value.shape[0], shards[0]):
                shard = value[first : first + shards[0]]
                array[first : first + shards[0]] = shard.get() if isinstance(shard, CupyArray) else shard
            return
    elif is_sparse_matrix:
        # In-memory and Dask matrices alike, since AnnData gives both the CSR/CSC
        # encoding. Only the type check differs: for a Dask array, it reads the block
        # type from the meta. _write_sparse_in_units handles the rest of the difference:
        # the index dtypes, and computed blocks rather than one block. Accepted are
        # SciPy and CuPy matrices, the types AnnData writes with these encodings.
        blocks = value._meta if isinstance(value, da.Array) else value
        if not (sparse.issparse(blocks) or isinstance(blocks, _GPU_SPARSE_TYPES)):
            kind = f"a Dask array of {type(blocks).__name__}" if isinstance(value, da.Array) else type(value).__name__
            raise TypeError(
                f"Cannot write the sparse matrix at {'/'.join(logical_path + relative)!r}, {kind}: Harpy writes "
                "CSR and CSC matrices from SciPy or CuPy, in memory or as Dask blocks. Convert it to one of these."
            )
        # Harpy's own shards in Zarr v3 stores while automatic sharding is on, as for
        # dense matrices; none otherwise.
        shards = (
            _choose_sparse_stored_shards()
            if parent.metadata.zarr_format == 3 and ad.settings.auto_shard_zarr_v3
            else None
        )
        _write_sparse_in_units(
            parent, key, value, dataset_kwargs=dataset_kwargs, chunks=_choose_sparse_stored_chunks(), shards=shards
        )
        return
    elif (
        parent.metadata.zarr_format == 2
        and isinstance(value, da.Array)
        and not sparse.issparse(value._meta)
        and "chunks" not in dataset_kwargs
        and "shards" not in dataset_kwargs
    ):
        # A dense Dask array outside the matrix paths, in a Zarr v2 store. AnnData >= 0.14,
        # which dropped Zarr v2 writing, gives such an array shards equal to its Dask blocks
        # when neither chunks nor shards is given, and Zarr v2 cannot store shards. Write it
        # as AnnData 0.13.5 did for Zarr v2: one Zarr chunk per Dask block, so that no two
        # tasks write the same chunk.
        dataset_kwargs = {
            **dataset_kwargs,
            "chunks": tuple(max(int(size), 1) for size in value.chunksize),
            "shards": None,
        }
    # Dense matrices arrive here with Harpy's chunks and shards in dataset_kwargs. All
    # other elements, such as obs and var columns, uns values and string arrays, get
    # nothing from Harpy, apart from the Zarr v2 case above: AnnData's defaults apply,
    # including its automatic sharding (auto_shard_zarr_v3, on by default since
    # AnnData 0.13).
    write_func(parent, key, value, dataset_kwargs=dataset_kwargs)


def _write_anndata_element(
    group: zarr.Group,
    path: tuple[str, ...],
    value: object,
    *,
    logical_path: tuple[str, ...],
    create_parents: bool,
) -> None:
    """Write one logical AnnData path through AnnData's encoding registry.

    Callers must explicitly choose whether to create missing parent groups.
    ``create_parents=False`` requires existing parents; ``create_parents=True`` creates
    missing parents as AnnData-encoded mappings, which is useful for building a
    partial hierarchy in an isolated staging store. Keeping path traversal here
    gives full table writers and partial component writers the same encoding
    boundary; safe replacement is provided separately by
    :func:`harpy._storage._publication._publish_staged_paths`.

    ``logical_path`` is the position of ``value`` in the AnnData table, which
    can differ from its staged ``path``: ``()`` for a whole table, ``("raw",)``
    for raw, or a component path such as ``("obsm", "X_pca")`` staged under a
    temporary name. It is required, so that no caller silently gets a layout
    meant for other arrays.

    Matrices, the arrays at matrix paths below ``logical_path``
    (``_is_matrix_path``), get Harpy's stored layout: row-only chunks for
    dense matrices and chunks of one fixed length for sparse ones, grouped
    into shards in Zarr v3 stores. Other elements keep AnnData's defaults.
    ``_write_element_with_layout``, the callback that applies the layout,
    documents the rules and the one exception for Zarr v2 stores.
    """
    parent, key = _resolve_anndata_parent(group, path, create_parents=create_parents)
    callback = partial(
        _write_element_with_layout, root=f"{parent.name.rstrip('/')}/{key}", logical_path=tuple(logical_path)
    )
    write_dispatched(parent, key, _prepare_anndata_value(value), callback=callback)


def _prepare_anndata_value(value: object) -> object:
    """Keep storage-backed matrices chunked and serialization independent of input state."""
    if isinstance(value, Raw):
        # Raw shares its parent's observation axis but serializes only X, var
        # and varm. A shape-only parent avoids copying unrelated table data.
        return Raw(
            AnnData(shape=(value.n_obs, 0)),
            X=_prepare_anndata_value(value.X),
            var=value.var.copy(deep=True),
            varm={key: _prepare_anndata_value(item) for key, item in value.varm.items()},
        )
    if isinstance(value, AnnData):
        # value.layers includes X under the key None (anndata >= 0.13); AnnData sets X from it.
        values = {
            slot: {key: _prepare_anndata_value(item) for key, item in getattr(value, slot).items()}
            for slot in _MATRIX_MAPPINGS
        }
        if value.raw is not None:
            values["raw"] = {
                "X": _prepare_anndata_value(value.raw.X),
                "var": value.raw.var.copy(deep=True),
                "varm": {key: _prepare_anndata_value(item) for key, item in value.raw.varm.items()},
            }
        return AnnData(
            obs=value.obs.copy(deep=True),
            var=value.var.copy(deep=True),
            uns=_prepare_anndata_value(deepcopy(value.uns)),
            **values,
        )
    if isinstance(value, Mapping):
        return {key: _prepare_anndata_value(item) for key, item in value.items()}
    # Writer contract: serialize lazy/backed matrices incrementally, without
    # preliminary whole-matrix materialization or densification, and leave
    # caller-owned inputs unchanged. Storage handles alone do not guarantee
    # chunked writes, so wrap them in Dask to use AnnData's chunked writers.
    # Building these graphs does not materialize the matrix or modify the input.
    if isinstance(value, (CSRDataset, CSCDataset)):
        value = _decode_anndata_element(value.group, mode="lazy")
    elif isinstance(value, zarr.Array):
        # Blocks as lazy reads give them, not da.from_zarr's default of one stored
        # (inner) chunk per block, which would make the writer merge 32 or more read
        # tasks into each shard: "auto" blocks, and one block per stored shard (or
        # chunk) for string arrays, whose sizes the dtype does not give. Outside the
        # matrix paths, such as in uns, these blocks also become the stored layout:
        # AnnData shards a Dask array by its blocks in Zarr v3, and Harpy's writer
        # chunks it by them in Zarr v2.
        if value.attrs.get("encoding-type") == "string-array":
            chunks = _stored_blocks(value)
        else:
            chunks = _dense_lazy_chunks(value, dense_chunks="auto")
        value = da.from_zarr(value, chunks=chunks)
    if isinstance(value, da.Array) and sparse.issparse(value._meta):
        # Dask sparse values outside the matrix paths, such as in uns, still go through
        # AnnData's sparse Dask writer, which assigns int64 indptr/indices arrays to the
        # first computed block. That block may be shared with caller-owned in-memory or
        # persisted data, and our contract forbids modifying those inputs, so copy each
        # block lazily before serialization, not the whole matrix upfront. Harpy's own
        # writer for matrices does not modify blocks; copying all of them keeps one rule.
        return value.map_blocks(_copy_sparse_block, meta=value._meta)
    return value


def _copy_sparse_block(block):
    """Isolate a sparse block from writer-side mutations of its index arrays."""
    return block.copy()


def _read_anndata_element(
    group: zarr.Group,
    component_path: tuple[str, ...],
    *,
    mode: _ReadMode = "backed",
    sparse_chunks: _SparseChunks = "auto",
    dense_chunks: _DenseChunks = "auto",
) -> object:
    """Read an AnnData component by its logical keys, not its storage internals.

    Parameters
    ----------
    group
        Zarr group containing the table's AnnData hierarchy or staged
        components, not the SpatialData root.
    component_path
        Nonempty tuple of keys relative to ``group``, such as ``("X",)``,
        ``("obsm", "embedding")`` or ``("uns", "analysis")``. This is a
        logical component address, not a filesystem path.
    mode
        Matrix representation: ``"lazy"`` returns Dask arrays, ``"backed"``
        returns Zarr arrays or sparse-dataset handles, and ``"eager"`` loads
        values into memory. DataFrames and all values below ``uns`` are
        always eager.
    sparse_chunks, dense_chunks
        Lazy block layout of sparse and dense matrices, as described for
        ``_decode_anndata_element``. Ignored in other modes.

    Raises
    ------
    _MissingAnnDataElement
        If a key is absent anywhere in ``component_path``, including the final
        key. This exception is a subclass of KeyError.
    ValueError
        If the path is empty or traversal encounters an unsupported parent
        container.

    Examples
    --------
    For a stored table with sparse ``X`` and a dictionary at ``uns["analysis"]``:

    .. code-block:: python

        # Follow dictionary keys, as in adata.uns["analysis"]["threshold"].
        threshold = _read_anndata_element(group, ("uns", "analysis", "threshold"))

        # Read the sparse matrix as one logical value.
        matrix = _read_anndata_element(group, ("X",))

        # Raises ValueError: "data" is an internal sparse storage buffer.
        _read_anndata_element(group, ("X", "data"))
    """
    if not component_path:
        raise ValueError("An AnnData element path must not be empty.")
    element = group
    for key_index, key in enumerate(component_path):
        parent_path = component_path[:key_index]
        expected_encoding = "raw" if parent_path == ("raw",) else "dict"
        if not isinstance(element, zarr.Group) or (
            key_index > 0
            and (
                element.attrs.get("encoding-type") != expected_encoding
                or element.attrs.get("encoding-version") != "0.1.0"
            )
        ):
            raise ValueError(f"AnnData element parent {parent_path!r} is not a mapping.")
        try:
            element = element[key]
        except KeyError:
            raise _MissingAnnDataElement(component_path) from None
    if component_path[0] in {"obs", "var", "uns"} or component_path == ("raw", "var"):
        mode = "eager"
    if (len(component_path) == 1 and component_path[0] in _MATRIX_MAPPINGS) or component_path == ("raw", "varm"):
        if element.attrs.get("encoding-type") != "dict" or element.attrs.get("encoding-version") != "0.1.0":
            raise ValueError(f"AnnData component {component_path!r} must be an encoded mapping.")
    return _decode_anndata_element(element, mode=mode, sparse_chunks=sparse_chunks, dense_chunks=dense_chunks)


def _resolve_anndata_parent(
    group: zarr.Group,
    path: tuple[str, ...],
    *,
    create_parents: bool,
) -> tuple[zarr.Group, str]:
    """Resolve where to write a logical AnnData component, without writing its value.

    Parameters
    ----------
    group
        Starting Zarr group, typically a table group or staging root.
    path
        Nonempty tuple of logical component names, relative to group.
    create_parents
        Create missing parents as encoded dictionaries. Otherwise, all parents
        must already exist. When traversing into raw, its container must already
        exist; new raw containers are written as complete Raw values.

    Returns
    -------
    parent : zarr.Group
        The group that will contain the component, not the component itself.
    key : str
        The final name in path, to pass with parent to write_elem. This entry
        need not exist yet.

    Examples
    --------
    For path=("raw", "varm", "loadings"), return group["raw"]["varm"] and
    "loadings" after validating the parents. For path=("X",), return group
    itself and "X", without traversing any parents.
    """
    if not path or any(not isinstance(key, str) or not key for key in path):
        raise ValueError(f"AnnData element path must contain non-empty string keys, found {path!r}.")
    parent = group
    for key_index, key in enumerate(path[:-1]):
        if key not in parent and create_parents:
            write_elem(parent, key, {})
        if key not in parent or not isinstance(parent[key], zarr.Group):
            raise ValueError(f"AnnData element parent path {path[:-1]!r} does not exist as a Zarr group.")
        parent = parent[key]
        # Dataframes and sparse matrices are also Zarr groups. Traverse only
        # logical containers (raw or dictionaries), not their encoding internals
        # such as ("X", "data"). The version describes the on-disk encoding.
        expected_encoding = "raw" if path[: key_index + 1] == ("raw",) else "dict"
        if parent.attrs.get("encoding-type") != expected_encoding or parent.attrs.get("encoding-version") != "0.1.0":
            raise ValueError(f"AnnData element parent {path[: key_index + 1]!r} is not an encoded mapping.")
    return parent, path[-1]


def _write_spatialdata_table_attrs(
    group: zarr.Group,
    *,
    regions: Sequence[str] | None,
    region_key: str | None,
    instance_key: str | None,
) -> None:
    """Write SpatialData's disk-level regions-table contract.

    ``TableModel.parse()`` records the semantic table relationship in
    ``adata.uns["spatialdata_attrs"]``. A SpatialData Zarr store also requires
    attributes on the AnnData group itself so that its reader recognizes the
    group as a regions table. Harpy writes the AnnData components directly in
    its out-of-core table path, so this helper adds that second, on-disk
    representation without calling SpatialData's private writer APIs.

    Parameters
    ----------
    group
        AnnData Zarr group that will become a SpatialData table element.
    regions
        Spatial elements annotated by the table, or None for an unannotated table.
    region_key
        Column in ``adata.obs`` that identifies the spatial element, or None
        for an unannotated table.
    instance_key
        Column in ``adata.obs`` that identifies an instance within that
        element, or None for an unannotated table.
    """
    group.attrs["spatialdata-encoding-type"] = _SPATIALDATA_TABLE_ENCODING_TYPE
    group.attrs["region"] = None if regions is None else list(regions)
    group.attrs["region_key"] = region_key
    group.attrs["instance_key"] = instance_key
    group.attrs["version"] = _SPATIALDATA_TABLE_FORMAT_VERSION

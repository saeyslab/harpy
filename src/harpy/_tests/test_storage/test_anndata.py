import importlib.util
import warnings
from collections import Counter
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import anndata as ad
import dask
import dask.array as da
import numpy as np
import pandas as pd
import pytest
import zarr
from anndata import AnnData, Raw
from anndata.abc import CSRDataset
from anndata.compat import CupyArray, CupyCSCMatrix, CupyCSRMatrix
from anndata.experimental import write_dispatched
from anndata.io import read_elem, write_elem
from dask.system import CPU_COUNT
from dask.utils import parse_bytes
from scipy import sparse
from spatialdata import SpatialData
from spatialdata.models import Labels2DModel, TableModel
from spatialdata.transformations import Identity
from zarr.storage import LocalStore

import harpy._storage._anndata as anndata_storage
from harpy._storage._anndata import (
    _read_anndata_element,
    _read_backed_element,
    _read_backed_table,
    _write_anndata_element,
    _write_spatialdata_table_attrs,
)
from harpy.utils._keys import _INSTANCE_KEY, _REGION_KEY, _SPATIAL


def test_read_backed_table_satisfies_anndata_and_spatialdata_contract(tmp_path):
    table_group = _write_test_regions_table(tmp_path / "table")

    table = _read_backed_table(table_group)

    TableModel.validate(table)
    labels = Labels2DModel.parse(
        np.array([[1, 2]], dtype=np.uint32),
        dims=("y", "x"),
        transformations={"global": Identity()},
    )
    container = SpatialData(labels={"labels": labels}, tables={"table": table})

    assert container.tables["table"] is table
    assert isinstance(table.X, CSRDataset)
    assert isinstance(table.obsm[_SPATIAL], zarr.Array)
    assert isinstance(table.obsm["auxiliary_feature_counts"], CSRDataset)
    assert isinstance(table.obs, pd.DataFrame)
    assert isinstance(table.var, pd.DataFrame)
    assert isinstance(table.uns, dict)
    assert table.uns[TableModel.ATTRS_KEY][TableModel.REGION_KEY] == ["labels"]


def test_write_spatialdata_table_attrs_writes_regions_table_contract(tmp_path):
    group = zarr.open_group(store=str(tmp_path / "table"), mode="w")

    _write_spatialdata_table_attrs(
        group,
        regions=["labels_a", "labels_b"],
        region_key="region",
        instance_key="instance",
    )

    assert dict(group.attrs) == {
        "instance_key": "instance",
        "region": ["labels_a", "labels_b"],
        "region_key": "region",
        "spatialdata-encoding-type": "ngff:regions_table",
        "version": "0.2",
    }


def test_read_backed_element_uses_the_stored_encoding(tmp_path):
    group = zarr.open_group(store=str(tmp_path / "elements.zarr"), mode="w")
    for path, value in {
        ("dense",): np.array([[1.0, 2.0]]),
        ("sparse",): sparse.csr_matrix([[0, 3]], dtype=np.uint32),
        ("frame",): pd.DataFrame({"value": [4]}),
    }.items():
        _write_anndata_element(group, path, value, logical_path=path, create_parents=False)
    _write_anndata_element(
        group,
        ("uns", "registry", "record"),
        {"value": 5},
        logical_path=("uns", "registry", "record"),
        create_parents=True,
    )

    dense = _read_backed_element(group["dense"])
    sparse_matrix = _read_backed_element(group["sparse"])

    assert isinstance(dense, zarr.Array)
    assert isinstance(sparse_matrix, CSRDataset)
    assert np.array_equal(dense[:], [[1.0, 2.0]])
    assert np.array_equal(sparse_matrix.to_memory().toarray(), [[0, 3]])
    assert _read_anndata_element(group, ("frame",)).equals(pd.DataFrame({"value": [4]}))
    assert _read_anndata_element(group, ("uns", "registry", "record")) == {"value": 5}


@pytest.mark.parametrize(
    "mode, dense_type, sparse_type",
    [("lazy", da.Array, da.Array), ("backed", zarr.Array, CSRDataset), ("eager", np.ndarray, sparse.csr_matrix)],
)
def test_mapping_decoder_preserves_matrix_mode(tmp_path, mode, dense_type, sparse_type):
    """Dictionary nesting must preserve the requested matrix mode and chunk settings."""
    group = zarr.open_group(str(tmp_path / "elements.zarr"), mode="w")
    _write_anndata_element(
        group,
        ("mapping",),
        {
            "dense": np.ones((2, 2)),
            "strings": np.array([["a", "b"], ["c", "d"]]),
            "nested": {"sparse": sparse.csr_matrix([[0, 3], [4, 0]]), "dense": np.ones((4, 2))},
        },
        logical_path=("mapping",),
        create_parents=False,
    )

    result = anndata_storage._decode_anndata_element(group["mapping"], mode=mode, sparse_chunks=1, dense_chunks=1)

    assert isinstance(result["dense"], dense_type)
    assert isinstance(result["strings"], dense_type)
    assert isinstance(result["nested"]["sparse"], sparse_type)
    if mode == "lazy":
        assert result["nested"]["sparse"].chunks == ((1, 1), (2,))
        stored_rows = group["mapping/nested/dense"].chunks[0]
        assert result["nested"]["dense"].chunks[0][0] == stored_rows


@pytest.mark.parametrize("mode", ["lazy", "backed", "eager"])
@pytest.mark.parametrize(
    "options, error, message",
    [
        ({"dense_chunks": "stored"}, ValueError, "dense_chunks must be 'auto' or 'storage'"),
        ({"dense_chunks": 1.5}, TypeError, "dense_chunks must be"),
        ({"dense_chunks": 0}, ValueError, "dense_chunks must be"),
        ({"sparse_chunks": "storage"}, ValueError, "sparse_chunks must be 'auto' or a positive integer"),
        ({"sparse_chunks": True}, TypeError, "sparse_chunks must be"),
        ({"sparse_chunks": -1}, ValueError, "sparse_chunks must be"),
    ],
)
def test_decoder_rejects_unknown_chunk_settings(tmp_path, mode, options, error, message):
    """Internal callers cannot fall back to "auto" by passing an unknown setting."""
    group = zarr.open_group(str(tmp_path / "elements.zarr"), mode="w")
    write_elem(group, "dense", np.ones((4, 2)))
    write_elem(group, "sparse", sparse.csr_matrix(np.eye(4)))
    for name in ("dense", "sparse"):
        with pytest.raises(error, match=message):
            anndata_storage._decode_anndata_element(group[name], mode=mode, **options)
        with pytest.raises(error, match=message):
            _read_anndata_element(group, (name,), mode=mode, **options)


def test_dense_lazy_chunks_cover_other_dimensions_empty_columns_strings_and_shards(tmp_path):
    """Row-only "auto" chunks for arrays that are not 2-D, without columns, or sharded; strings in their stored layout.

    The target fits five rows of the 3-D array: two stored chunks of two rows.
    String arrays get one block per shard, or per chunk without shards. The
    sharded array: seven rows fit, which hold one shard of six rows, so its
    blocks are whole shards. test_dense_lazy_chunks_round_auto_to_whole_shards_when_one_fits
    covers targets where whole shards and whole chunks give different blocks.
    The shards are always passed explicitly, so that the layout does not
    depend on AnnData's automatic sharding.
    """
    group = zarr.open_group(str(tmp_path / "elements.zarr"), mode="w", zarr_format=3)
    arrays = {
        "cube": (np.arange(60, dtype=np.float64).reshape(10, 3, 2), {"chunks": (2, 1, 1), "shards": None}),
        "vector": (np.arange(10, dtype=np.float64), {"chunks": (3,), "shards": None}),
        "empty": (np.zeros((10, 0)), {"shards": None}),
        "strings": (np.array([["a", "bb"]] * 10), {"chunks": (2, 1), "shards": None}),
        "sharded_strings": (np.array([["a", "bb"]] * 10), {"chunks": (2, 1), "shards": (4, 2)}),
        "sharded": (np.arange(48, dtype=np.float64).reshape(12, 4), {"chunks": (3, 4), "shards": (6, 4)}),
    }
    for name, (values, dataset_kwargs) in arrays.items():
        write_elem(group, name, values, dataset_kwargs=dataset_kwargs)
    assert group["sharded"].chunks == (3, 4) and group["sharded"].shards == (6, 4)

    with dask.config.set({"array.chunk-size": 5 * 3 * 2 * 8}):
        lazy = {name: anndata_storage._decode_anndata_element(group[name], mode="lazy") for name in arrays}

    assert lazy["cube"].chunks == ((4, 4, 2), (3,), (2,))
    # 240 bytes fit 30 rows of the vector; the result is clamped to its ten rows.
    assert lazy["vector"].chunks == ((10,),)
    assert lazy["empty"].chunks == ((10,), (0,))
    assert lazy["strings"].chunks == ((2,) * 5, (1, 1))
    assert lazy["sharded_strings"].chunks == ((4, 4, 2), (2,))
    # 240 bytes fit seven 32-byte rows, which hold one shard of six rows: whole shards.
    assert lazy["sharded"].chunks == ((6, 6), (4,))
    for name, (values, _) in arrays.items():
        np.testing.assert_array_equal(lazy[name].compute(), values)


@pytest.mark.parametrize(
    "rows, shards, dense_chunks, target_rows, expected_rows",
    [
        # Below one shard of six rows: whole stored chunks of three rows.
        (24, (6, 4), "auto", 5, 3),
        # Eleven rows hold a shard: whole shards of six rows, not three whole chunks of nine rows.
        (24, (6, 4), "auto", 11, 6),
        (24, (6, 4), "auto", 13, 12),
        # An integer keeps rounding down to whole chunks, also above one shard.
        (24, (6, 4), 11, None, 9),
        # A shard longer than the array (27 rows for 25): a target between the
        # array's rows and the shard's gives one block, not whole chunks (24 rows).
        (25, (27, 4), "auto", 26, 25),
    ],
)
def test_dense_lazy_chunks_round_auto_to_whole_shards_when_one_fits(
    tmp_path, rows, shards, dense_chunks, target_rows, expected_rows
):
    """``"auto"`` rounds down to whole shards when its target holds one, otherwise to whole chunks.

    An integer rounds down to whole stored chunks of three rows whatever the shards.
    """
    group = zarr.open_group(str(tmp_path / "elements.zarr"), mode="w", zarr_format=3)
    values = np.arange(rows * 4, dtype=np.float64).reshape(rows, 4)
    write_elem(group, "matrix", values, dataset_kwargs={"chunks": (3, 4), "shards": shards})
    bytes_per_row = values.dtype.itemsize * values.shape[1]
    # The target only matters for "auto".
    with dask.config.set({"array.chunk-size": (target_rows or 1) * bytes_per_row}):
        lazy = anndata_storage._decode_anndata_element(group["matrix"], mode="lazy", dense_chunks=dense_chunks)
    full, rest = divmod(rows, expected_rows)
    assert lazy.chunks == ((expected_rows,) * full + ((rest,) if rest else ()), (4,))
    np.testing.assert_array_equal(lazy.compute(), values)


@pytest.mark.parametrize(
    "shape, expected",
    [
        # 4 MiB holds 20,971 rows of 50 float32 columns.
        ((100_000, 50), (20_971, 50)),
        # A smaller array is one stored chunk of its own rows, not a padded 4 MiB chunk.
        ((10, 50), (10, 50)),
        # A row larger than the constant is a stored chunk on its own.
        ((10, 2_000_000), (1, 2_000_000)),
        # Arrays that are not 2-D are chunked along the first axis only.
        ((2_000_000,), (1_048_576,)),
        ((1_000, 600, 4), (436, 600, 4)),
        # Zarr requires chunk edges of at least 1, also along empty axes.
        ((10, 0), (10, 1)),
        ((0, 5), (1, 5)),
        ((0, 0), (1, 1)),
    ],
)
def test_chosen_dense_stored_chunks_are_row_only_and_valid_for_zarr(shape, expected):
    assert anndata_storage._choose_dense_stored_chunks(shape, np.dtype(np.float32).itemsize) == expected


@pytest.mark.parametrize(
    "shape, expected_chunks, expected_shards",
    [
        # 128 MiB holds 32 stored chunks of 20,971 rows of 50 float32 columns.
        ((2_000_000, 50), (20_971, 50), (671_072, 50)),
        # The 100,000 rows need only 5 chunks: the shard holds 5, ending past the array's last row.
        ((100_000, 50), (20_971, 50), (104_855, 50)),
        # The 10 rows fit in one chunk, so the shard holds that one chunk rather than 32.
        ((10, 50), (10, 50), (10, 50)),
        # One-row chunks of 8 MB: all 10 rows fit in one shard.
        ((10, 2_000_000), (1, 2_000_000), (10, 2_000_000)),
        # A row larger than the shard target is a shard of one chunk of one row.
        ((10, 40_000_000), (1, 40_000_000), (1, 40_000_000)),
        # Arrays that are not 2-D are sharded along the first axis only.
        ((2_000_000,), (1_048_576,), (2_097_152,)),
        ((1_000, 600, 4), (436, 600, 4), (1_308, 600, 4)),
        # Arrays without values or rows get one chunk per shard.
        ((10, 0), (10, 1), (10, 1)),
        ((0, 5), (1, 5), (1, 5)),
        ((0, 0), (1, 1), (1, 1)),
    ],
)
def test_chosen_dense_stored_shards_hold_whole_chunks_and_are_valid_for_zarr(shape, expected_chunks, expected_shards):
    """Shards hold as many whole stored chunks as fit in 128 MiB, at least one and no more than the rows need."""
    itemsize = np.dtype(np.float32).itemsize
    chunks = anndata_storage._choose_dense_stored_chunks(shape, itemsize)
    shards = anndata_storage._choose_dense_stored_shards(chunks, shape, itemsize)
    assert (chunks, shards) == (expected_chunks, expected_shards)
    # Zarr accepts the layout: a shard must be a whole number of chunks along every axis.
    zarr.create_array(store={}, shape=shape, chunks=chunks, shards=shards, dtype=np.float32)


@pytest.mark.parametrize(
    "chunk_bytes, shard_bytes, expected_chunks, expected_shards",
    [
        # Harpy's sizes, 4 MiB and 128 MiB: 32 chunks of 524,288 entries, at most 128 MiB per array.
        (None, None, (524_288,), (16_777_216,)),
        # Chunk bytes that are not a whole number of entries: 4 chunks of 12, not 400 // 8 = 50 entries.
        (100, 400, (12,), (48,)),
        # A shard target below one chunk: one chunk per shard.
        (512, 256, (64,), (64,)),
    ],
)
def test_chosen_sparse_stored_shards_hold_a_fixed_number_of_whole_chunks(
    monkeypatch, chunk_bytes, shard_bytes, expected_chunks, expected_shards
):
    """Sparse shards hold as many whole stored chunks as fit in ``_STORED_SHARD_BYTES``, at least one.

    The length depends on nothing about the matrix, so it is checked without one.
    """
    if chunk_bytes is not None:
        monkeypatch.setattr(anndata_storage, "_STORED_CHUNK_BYTES", chunk_bytes)
        monkeypatch.setattr(anndata_storage, "_STORED_SHARD_BYTES", shard_bytes)
    chunks = anndata_storage._choose_sparse_stored_chunks()
    shards = anndata_storage._choose_sparse_stored_shards()
    assert (chunks, shards) == (expected_chunks, expected_shards)
    # Zarr accepts the layout whatever the array's length, also shorter than one chunk.
    for length in (0, 5, 3 * expected_shards[0] + 1):
        zarr.create_array(store={}, shape=(length,), chunks=chunks, shards=shards, dtype=np.int64)


def test_dask_default_chunk_size_equals_the_stored_shard_size():
    """Default ``"auto"`` blocks are exactly one shard only while Dask's default equals ``_STORED_SHARD_BYTES``.

    The rounding does not depend on it, but the choice of 128 MiB does. Read
    Dask's default, not the current configuration, which tests and users change.
    """
    default = parse_bytes(dask.config.get("array.chunk-size", config=dask.config.merge(*dask.config.defaults)))
    assert default == anndata_storage._STORED_SHARD_BYTES, (
        f"Dask's default array.chunk-size is {default} bytes, while _STORED_SHARD_BYTES is "
        f"{anndata_storage._STORED_SHARD_BYTES} bytes, so default 'auto' blocks are no longer one shard. "
        "Revisit the choice of _STORED_SHARD_BYTES, explained in the comment next to it in harpy/_storage/_anndata.py."
    )


@pytest.mark.parametrize(
    "input_chunks, expected_rows",
    [
        # Input blocks smaller than a stored chunk of three rows: one stored chunk per write block.
        ((2, 2), (3, 3, 3, 3)),
        # Seven-row input blocks hold two whole stored chunks: their boundaries move down to row 6.
        ((7, 4), (6, 6)),
        # Input blocks of whole stored chunks are already write blocks.
        ((6, 4), (6, 6)),
    ],
)
def test_rechunk_to_write_blocks_keeps_the_input_size_in_whole_stored_chunks(input_chunks, expected_rows):
    values = da.from_array(np.arange(48, dtype=np.float64).reshape(12, 4), chunks=input_chunks)

    blocks = anndata_storage._rechunk_to_write_blocks(values, unit_rows=3)

    assert blocks.chunks == (expected_rows, (4,))
    if blocks.chunks == values.chunks:
        assert blocks is values
    np.testing.assert_array_equal(blocks.compute(), values.compute())


def test_rechunk_to_write_blocks_leaves_arrays_without_values_unchanged():
    for values in (da.zeros((0, 4), chunks=(1, 2)), da.zeros((5, 0))):
        assert anndata_storage._rechunk_to_write_blocks(values, unit_rows=1) is values


def _write_layout_test_tables(tmp_path, monkeypatch, zarr_format, *, stored_chunk_bytes, stored_shard_bytes):
    """Write one table through Harpy's writer and once through a plain write_elem.

    ``stored_chunk_bytes`` replaces ``_STORED_CHUNK_BYTES`` for the test, and
    ``stored_shard_bytes`` ``_STORED_SHARD_BYTES``, so that each layout test
    can choose constants that make its checks meaningful. Both are lowered
    together: sparse shards are not capped at the matrix size, so tiny chunks
    in 128 MiB shards would give shards of millions of chunks, with indexes of
    hundreds of MB. Returns Harpy's table group, the reference group and the
    dense matrix values.

    In a Zarr v2 store, the reference is written with AnnData's automatic
    sharding off: AnnData >= 0.14 would give its Dask layer shards, which Zarr
    v2 cannot store. That layer is at a matrix path, which the tests do not
    compare with the reference.
    """
    monkeypatch.setattr(anndata_storage, "_STORED_CHUNK_BYTES", stored_chunk_bytes)
    monkeypatch.setattr(anndata_storage, "_STORED_SHARD_BYTES", stored_shard_bytes)
    n_obs = 30
    values = np.arange(n_obs * 6, dtype=np.float64).reshape(n_obs, 6)
    obs = pd.DataFrame(
        {"score": np.arange(n_obs, dtype=float), "label": pd.Categorical(["a", "b"] * 15)},
        index=[f"c{i}" for i in range(n_obs)],
    )
    var = pd.DataFrame({"mean": np.zeros(6)}, index=[f"g{i}" for i in range(6)])
    table = AnnData(
        X=values,
        obs=obs,
        var=var,
        layers={"lazy": da.from_array(values, chunks=(4, 2)), "sparse": sparse.csr_matrix(values)},
        obsm={
            "embedding": values.copy(),
            "frame": pd.DataFrame({"a": np.arange(n_obs, dtype=float)}, index=obs.index),
            "strings": np.array([["ab"] * 6] * n_obs),
        },
        varm={"loadings": np.ones((6, 6))},
        obsp={"distances": np.ones((n_obs, n_obs))},
        varp={"correlations": np.ones((6, 6))},
        uns={
            "values": np.arange(n_obs * 6, dtype=float),
            "nested": {"matrix": values.copy()},
            # Lists are encoded as array too, but have no shape or dtype, so the
            # write callback must not treat them as matrices.
            "regions": ["cells_a", "cells_b"],
            # A sparse matrix outside the matrix paths keeps AnnData's defaults.
            "sparse": sparse.csr_matrix(values),
        },
    )
    table.raw = AnnData(X=values.copy(), obs=obs, var=var, varm={"loadings": np.ones((6, 6))})
    root = zarr.open_group(str(tmp_path / "elements.zarr"), mode="w", zarr_format=zarr_format)
    _write_anndata_element(root, ("table",), table, logical_path=(), create_parents=False)
    with ad.settings.override(auto_shard_zarr_v3=zarr_format == 3 and ad.settings.auto_shard_zarr_v3):
        write_elem(root, "reference", table)
    return root["table"], root["reference"], values


@pytest.mark.parametrize("zarr_format", [2, 3])
def test_writer_stores_dense_matrices_in_row_only_chunks_and_shards(tmp_path, monkeypatch, zarr_format):
    """Every dense matrix path gets row-only stored chunks and shards from the lowered constants.

    A chunk constant of 100 bytes holds two 48-byte rows of the 6-column
    matrices, 96 bytes. A shard constant of 400 bytes holds four such chunks,
    eight rows, or no more than the rows need. A Zarr v2 store gets no shards.
    Every matrix keeps its values.
    """
    group, _, values = _write_layout_test_tables(
        tmp_path, monkeypatch, zarr_format, stored_chunk_bytes=100, stored_shard_bytes=400
    )

    # Stored chunks and shards per matrix path.
    row_only = {
        "X": ((2, 6), (8, 6)),
        "layers/lazy": ((2, 6), (8, 6)),
        "obsm/embedding": ((2, 6), (8, 6)),
        # Six rows need three chunks, not four.
        "varm/loadings": ((2, 6), (6, 6)),
        # A 240-byte row exceeds the chunk constant, so each stored chunk is one row, and
        # 400 bytes hold one such chunk.
        "obsp/distances": ((1, values.shape[0]), (1, values.shape[0])),
        "varp/correlations": ((2, 6), (6, 6)),
        "raw/X": ((2, 6), (8, 6)),
        "raw/varm/loadings": ((2, 6), (6, 6)),
    }
    for name, (chunks, shards) in row_only.items():
        assert group[name].chunks == chunks, name
        assert group[name].shards == (shards if zarr_format == 3 else None), name
    written = read_elem(group)
    np.testing.assert_array_equal(written.X, values)
    np.testing.assert_array_equal(written.layers["lazy"], values)
    np.testing.assert_array_equal(written.raw.X, values)


@pytest.mark.parametrize("zarr_format", [2, 3])
def test_writer_stores_in_memory_sparse_layer_in_fixed_length_chunks(tmp_path, monkeypatch, zarr_format):
    """An in-memory CSR layer, written as part of a whole table, gets one fixed chunk length.

    The layer's data, indices and indptr all get chunks of 100 // 8 = 12
    entries, fewer than its 179 non-zero values and 31 row pointers, so all
    three arrays are split, unlike AnnData's single default chunk for arrays
    this small. Dask input, one-line first blocks and CSC matrices are tested
    in test_sparse_matrices_get_fixed_chunk_and_shard_lengths_whatever_their_first_block.
    """
    group, _, values = _write_layout_test_tables(
        tmp_path, monkeypatch, zarr_format, stored_chunk_bytes=100, stored_shard_bytes=400
    )

    for name in ("data", "indices", "indptr"):
        assert group[f"layers/sparse/{name}"].chunks == (12,), name
    np.testing.assert_array_equal(read_elem(group["layers/sparse"]).toarray(), values)


@pytest.mark.parametrize("zarr_format", [2, 3])
def test_writer_keeps_anndata_defaults_for_other_arrays(tmp_path, monkeypatch, zarr_format):
    """Arrays that are not matrices at matrix paths are stored as a plain write_elem stores them.

    The encoding alone does not identify matrices: numeric obs and var columns,
    categorical codes, and arrays and lists in uns are also encoded as array.
    Columns of a dataframe-valued obsm entry sit one level deeper than matrix
    entries, string arrays have an encoding of their own, and a sparse matrix
    in uns is not at a matrix path.

    A constant of 8 bytes is smaller than every array checked, so Harpy's
    layout, if wrongly applied, would split each of them and differ from
    AnnData's defaults; the test checks that this holds for every array, with
    the sparse rule for the sparse matrix's arrays and the dense rule for the
    others.
    """
    group, reference, _ = _write_layout_test_tables(
        tmp_path, monkeypatch, zarr_format, stored_chunk_bytes=8, stored_shard_bytes=4 * 8
    )

    sparse_arrays = ("uns/sparse/data", "uns/sparse/indices", "uns/sparse/indptr")
    for name in (
        "obs/score",
        "obs/label/codes",
        "var/mean",
        "obsm/frame/a",
        "obsm/strings",
        "uns/values",
        "uns/nested/matrix",
        "uns/regions",
        *sparse_arrays,
        "raw/var/mean",
    ):
        array = reference[name]
        misapplied = (
            anndata_storage._choose_sparse_stored_chunks()
            if name in sparse_arrays
            else anndata_storage._choose_dense_stored_chunks(array.shape, array.dtype.itemsize)
        )
        # The comparison only catches a misapplied layout if that layout would differ.
        assert misapplied != array.chunks, name
        assert group[name].chunks == array.chunks, name
    assert read_elem(group["uns/regions"]).tolist() == ["cells_a", "cells_b"]


def test_writer_uses_the_logical_path_rather_than_the_staged_name(tmp_path, monkeypatch):
    """Components staged under temporary names are chunked by their logical path."""
    monkeypatch.setattr(anndata_storage, "_STORED_CHUNK_BYTES", 100)
    # Shards of four chunks: sparse shards are not capped at the matrix size.
    monkeypatch.setattr(anndata_storage, "_STORED_SHARD_BYTES", 4 * 100)
    group = zarr.open_group(str(tmp_path / "elements.zarr"), mode="w", zarr_format=3)
    values = np.ones((30, 6))
    components = {
        "component-0": (("obsm", "embedding"), values),
        "component-1": (("uns", "matrix"), values),
        # Arrays that are not 2-D are chunked along the first axis, from 48-byte rows.
        "component-2": (("obsm", "cube"), np.ones((30, 3, 2))),
        "component-3": (("obsm", "vector"), np.ones(30)),
        # Sparse matrices get chunks of 100 // 8 = 12 entries per array.
        "component-4": (("obsm", "sparse"), sparse.csr_matrix(values)),
        "component-5": (("uns", "sparse"), sparse.csr_matrix(values)),
    }
    for name, (logical_path, value) in components.items():
        _write_anndata_element(group, (name,), value, logical_path=logical_path, create_parents=False)
    raw = Raw(AnnData(shape=(30, 0)), X=values, var=pd.DataFrame(index=list("abcdef")), varm={"loadings": values[:6]})
    _write_anndata_element(group, ("raw",), raw, logical_path=("raw",), create_parents=False)
    write_elem(group, "reference", values)

    assert group["component-0"].chunks == (2, 6)
    assert group["component-1"].chunks == group["reference"].chunks
    assert group["component-2"].chunks == (2, 3, 2)
    assert group["component-3"].chunks == (12,)
    assert group["component-4/data"].chunks == (12,)
    assert group["component-5/data"].chunks == (values.size,)
    assert group["raw/X"].chunks == group["raw/varm/loadings"].chunks == (2, 6)


@pytest.mark.parametrize("shape, expected", [((10, 0), (10, 1)), ((0, 5), (1, 5)), ((0, 0), (1, 1))])
@pytest.mark.parametrize("lazy", [False, True])
def test_writer_stores_dense_matrices_without_values(tmp_path, shape, expected, lazy):
    values = np.zeros(shape, dtype=np.float32)
    group = zarr.open_group(str(tmp_path / "elements.zarr"), mode="w", zarr_format=3)

    _write_anndata_element(
        group, ("X",), da.from_array(values) if lazy else values, logical_path=("X",), create_parents=False
    )

    assert group["X"].chunks == expected
    np.testing.assert_array_equal(read_elem(group["X"]), values)


def _is_chunk_key(key):
    """Whether a store key names a stored chunk or shard: ``…/c/0`` in Zarr v3, ``…/0`` or ``…/0.0`` in Zarr v2."""
    return "/c/" in key or key.rsplit("/", 1)[-1].replace(".", "").isdigit()


class _CountingStore(LocalStore):
    """Count writes and reads of stored chunks or shards, not of metadata, in Zarr v2 and v3 stores."""

    def __init__(self, root):
        super().__init__(root)
        self.writes = Counter()
        self.reads = Counter()

    async def set(self, key, value):
        if _is_chunk_key(key):
            self.writes[key] += 1
        return await super().set(key, value)

    async def get(self, key, prototype=None, byte_range=None):
        result = await super().get(key, prototype, byte_range)
        if _is_chunk_key(key) and result is not None:
            self.reads[key] += 1
        return result


@pytest.mark.parametrize("sharded, expected_shards, expected_writes", [(True, (6, 4), [1, 1]), (False, None, [1] * 4)])
def test_misaligned_dask_inputs_write_each_shard_or_chunk_once(
    tmp_path, monkeypatch, sharded, expected_shards, expected_writes
):
    """Input blocks that split columns and shards still write every shard once, unread.

    Stored chunks of 3 rows (96 bytes) in shards of 2 chunks (192 bytes), so the
    12 rows span two shards. Without shards, every stored chunk is written once.
    Zarr writes a shard as one object, so the store counts one write per shard,
    or per chunk without shards. Without the rechunk, AnnData writes the same
    layout with repeated read-modify-write cycles of shared chunks.
    """
    monkeypatch.setattr(anndata_storage, "_STORED_CHUNK_BYTES", 3 * 4 * 8)
    monkeypatch.setattr(anndata_storage, "_STORED_SHARD_BYTES", 2 * 3 * 4 * 8)
    values = np.arange(48, dtype=np.float64).reshape(12, 4)
    lazy = da.from_array(values, chunks=(2, 2))
    store = _CountingStore(tmp_path / "harpy.zarr")
    reference_store = _CountingStore(tmp_path / "reference.zarr")

    with ad.settings.override(auto_shard_zarr_v3=sharded):
        _write_anndata_element(
            zarr.open_group(store=store, mode="w", zarr_format=3),
            ("X",),
            lazy,
            logical_path=("X",),
            create_parents=False,
        )
    write_elem(
        zarr.open_group(store=reference_store, mode="w", zarr_format=3),
        "X",
        lazy,
        dataset_kwargs={"chunks": (3, 4), "shards": None},
    )

    assert sorted(store.writes.values()) == expected_writes and not store.reads
    assert max(reference_store.writes.values()) > 1 and reference_store.reads
    group = zarr.open_group(str(tmp_path / "harpy.zarr"), mode="r")
    assert group["X"].chunks == (3, 4) and group["X"].shards == expected_shards
    np.testing.assert_array_equal(group["X"][...], values)


@pytest.mark.parametrize(
    "shards_per_target",
    [
        # Dask's default: array.chunk-size equals _STORED_SHARD_BYTES.
        1,
        # Between whole shards: 1.5 shards round down to one.
        1.5,
    ],
)
def test_auto_blocks_of_a_sharded_matrix_are_written_back_as_they_are(tmp_path, monkeypatch, shards_per_target):
    """A matrix Harpy wrote, read with ``"auto"``, is written back unchanged.

    Stored chunks of 3 rows (96 bytes) in shards of 2 chunks, 6 rows (192
    bytes). A target of one shard, as with Dask's default
    ``array.chunk-size``, reads one shard per block; a target of 9 rows (288
    bytes, 1.5 shards) rounds down to one shard. Either way the read blocks are
    the write blocks: no rechunk, every shard written once, none read back.
    """
    monkeypatch.setattr(anndata_storage, "_STORED_CHUNK_BYTES", 3 * 4 * 8)
    monkeypatch.setattr(anndata_storage, "_STORED_SHARD_BYTES", 2 * 3 * 4 * 8)
    values = np.arange(96, dtype=np.float64).reshape(24, 4)
    source = zarr.open_group(str(tmp_path / "source.zarr"), mode="w", zarr_format=3)
    with ad.settings.override(auto_shard_zarr_v3=True):
        _write_anndata_element(source, ("X",), values, logical_path=("X",), create_parents=False)
    assert source["X"].chunks == (3, 4) and source["X"].shards == (6, 4)

    with dask.config.set({"array.chunk-size": int(shards_per_target * anndata_storage._STORED_SHARD_BYTES)}):
        lazy = anndata_storage._decode_anndata_element(source["X"], mode="lazy")
    assert lazy.chunks == ((6,) * 4, (4,))
    assert anndata_storage._rechunk_to_write_blocks(lazy, unit_rows=6) is lazy

    store = _CountingStore(tmp_path / "target.zarr")
    with ad.settings.override(auto_shard_zarr_v3=True):
        _write_anndata_element(
            zarr.open_group(store=store, mode="w", zarr_format=3),
            ("X",),
            lazy,
            logical_path=("X",),
            create_parents=False,
        )
    assert sorted(store.writes.values()) == [1] * 4 and not store.reads
    np.testing.assert_array_equal(zarr.open_group(str(tmp_path / "target.zarr"), mode="r")["X"][...], values)


def test_in_memory_dense_matrices_with_shards_are_written_one_shard_at_a_time(tmp_path, monkeypatch):
    """A NumPy matrix with shards is assigned one shard at a time, each shard written once, with AnnData's encoding.

    Written whole, Zarr would encode up to its ``async.concurrency`` shards at
    once. Stored (inner) chunks of 3 rows (96 bytes) in shards of 2 chunks
    (192 bytes): 22 rows give 4 shards, the last one holding 4 rows. AnnData
    first creates the array from an empty slice, an assignment of 0 rows.
    """
    monkeypatch.setattr(anndata_storage, "_STORED_CHUNK_BYTES", 3 * 4 * 8)
    monkeypatch.setattr(anndata_storage, "_STORED_SHARD_BYTES", 2 * 3 * 4 * 8)
    values = np.arange(88, dtype=np.float64).reshape(22, 4)
    assigned_rows = []
    original_setitem = zarr.Array.__setitem__

    def record_assignment(self, selection, value):
        assigned_rows.append(np.shape(value)[0])
        return original_setitem(self, selection, value)

    monkeypatch.setattr(zarr.Array, "__setitem__", record_assignment)
    store = _CountingStore(tmp_path / "harpy.zarr")
    with ad.settings.override(auto_shard_zarr_v3=True):
        _write_anndata_element(
            zarr.open_group(store=store, mode="w", zarr_format=3),
            ("X",),
            values,
            logical_path=("X",),
            create_parents=False,
        )

    assert assigned_rows == [0, 6, 6, 6, 4]
    assert sorted(store.writes.values()) == [1] * 4 and not store.reads
    group = zarr.open_group(str(tmp_path / "harpy.zarr"), mode="r")
    assert group["X"].chunks == (3, 4) and group["X"].shards == (6, 4)
    assert dict(group["X"].attrs) == {"encoding-type": "array", "encoding-version": "0.2.0"}
    np.testing.assert_array_equal(read_elem(group["X"]), values)


@pytest.mark.parametrize("auto_shard", [True, False])
@pytest.mark.parametrize("lazy", [False, True])
def test_automatic_sharding_setting_gives_matrices_harpys_shards(tmp_path, monkeypatch, lazy, auto_shard):
    """With AnnData's automatic sharding on, dense and sparse matrices get Harpy's shards.

    With the setting off, neither gets shards. Automatic sharding is AnnData's
    default since 0.13; the test sets it, so as not to depend on that default.
    """
    # Dense stored chunks of 3 rows × 4 columns (96 bytes), in shards of 2 chunks
    # (192 bytes); sparse stored chunks of 96 // 8 = 12 entries, in shards of
    # 192 // 96 = 2 chunks, 24 entries.
    monkeypatch.setattr(anndata_storage, "_STORED_CHUNK_BYTES", 3 * 4 * 8)
    monkeypatch.setattr(anndata_storage, "_STORED_SHARD_BYTES", 2 * 3 * 4 * 8)
    # AnnData shards only Zarr v3 arrays, and reads the format from the group it writes to.
    group = zarr.open_group(str(tmp_path / "elements.zarr"), mode="w", zarr_format=3)
    values = np.arange(120, dtype=np.float64).reshape(30, 4)
    dense = da.from_array(values, chunks=(7, 2)) if lazy else values
    # 119 stored values, about 10 sparse stored chunks.
    counts = sparse.csr_matrix(values)

    with ad.settings.override(auto_shard_zarr_v3=auto_shard):
        _write_anndata_element(group, ("X",), dense, logical_path=("X",), create_parents=False)
        _write_anndata_element(group, ("counts",), counts, logical_path=("layers", "counts"), create_parents=False)

    assert group["X"].chunks == (3, 4) and group["X"].shards == ((6, 4) if auto_shard else None)
    np.testing.assert_array_equal(group["X"][...], values)
    data = group["counts"]["data"]
    assert data.chunks == (12,) and data.shards == ((24,) if auto_shard else None)
    np.testing.assert_array_equal(data[...], counts.data)


@pytest.mark.parametrize("kind", ["dask", "backed"])
def test_dense_dask_arrays_outside_matrix_paths_are_written_to_zarr_v2_in_dask_blocks(tmp_path, kind):
    """In a Zarr v2 store, a dense Dask array outside the matrix paths gets one Zarr chunk per Dask block.

    AnnData >= 0.14 would give it shards equal to its Dask blocks, which Zarr v2
    cannot store, so the write would fail. A backed ``zarr.Array`` is wrapped in
    Dask before it is written, so it goes the same way.
    """
    values = np.arange(60, dtype=np.float64).reshape(12, 5)
    if kind == "dask":
        value = da.from_array(values, chunks=(4, 5))
    else:
        source = zarr.open_group(str(tmp_path / "source.zarr"), mode="w", zarr_format=3)
        value = source.create_array("values", shape=values.shape, dtype=values.dtype, chunks=(3, 5))
        value[...] = values
    # The Dask blocks that reach the writer.
    expected_chunks = tuple(anndata_storage._prepare_anndata_value(value).chunksize)
    group = zarr.open_group(str(tmp_path / "elements.zarr"), mode="w", zarr_format=2)

    _write_anndata_element(group, ("uns", "values"), value, logical_path=("uns", "values"), create_parents=True)

    written = group["uns/values"]
    assert written.chunks == expected_chunks and written.shards is None
    np.testing.assert_array_equal(written[...], values)


@pytest.mark.parametrize(
    "dtype, shards, expected",
    [
        # Numeric: "auto" blocks spanning all columns, 9 rows rounded down to one shard of 6.
        (np.float64, (6, 2), ((6,) * 4, (4,))),
        # Numeric without shards: 9 rows are three whole stored chunks of 3 rows.
        (np.float64, None, ((9, 9, 6), (4,))),
        # Strings: one block per stored shard, which splits the columns as the shards do.
        (str, (12, 2), ((12, 12), (2, 2))),
    ],
)
def test_backed_arrays_are_wrapped_in_dask_in_the_blocks_lazy_reads_give(tmp_path, dtype, shards, expected):
    """A backed ``zarr.Array`` reaches the writer in lazy read blocks, not one stored (inner) chunk per block.

    ``da.from_zarr``'s default of one stored chunk per block would make the
    writer merge many read tasks into each shard. As in lazy reads, string
    arrays (AnnData's ``string-array`` encoding), whose sizes the dtype does
    not give, get one block per stored shard (``_stored_blocks``); other
    arrays get ``"auto"`` blocks (``_dense_lazy_chunks``), here for a target
    of 9 rows of 4 float64 columns (288 bytes). The stored chunks are 3 rows ×
    2 columns.
    """
    group = zarr.open_group(str(tmp_path / "source.zarr"), mode="w", zarr_format=3)
    write_elem(
        group,
        "values",
        np.arange(96).reshape(24, 4).astype(dtype),
        dataset_kwargs={"chunks": (3, 2), "shards": shards},
    )
    source = group["values"]
    assert source.attrs["encoding-type"] == ("string-array" if dtype is str else "array")

    with dask.config.set({"array.chunk-size": 9 * 4 * 8}):
        prepared = anndata_storage._prepare_anndata_value(source)

    assert prepared.chunks == expected
    np.testing.assert_array_equal(prepared.compute(), source[...])


@pytest.mark.parametrize("lazy", [False, True])
def test_sparse_stored_chunks_have_the_fixed_length_of_the_real_constant(tmp_path, lazy):
    """With the real constant, every array of a sparse matrix is written in chunks of 524,288 entries.

    The other sparse layout tests lower the constant; this one checks the real
    value, 4 MiB divided by 8 bytes, so that each chunk holds at most 4 MiB. It
    writes the same CSR matrix from memory and from Dask.
    """
    matrix = sparse.random(20_000, 1_000, density=0.1, format="csr", dtype=np.float32, random_state=0)
    value = matrix
    if lazy:
        value = da.from_array(
            matrix, chunks=(2_000, -1), asarray=False, meta=sparse.csr_matrix((0, 0), dtype=np.float32)
        )
    group = zarr.open_group(str(tmp_path / "elements.zarr"), mode="w", zarr_format=3)

    _write_anndata_element(group, ("X",), value, logical_path=("X",), create_parents=False)

    for name in ("data", "indices", "indptr"):
        array = group[f"X/{name}"]
        assert array.chunks == (524_288,), name
        assert array.chunks[0] * array.dtype.itemsize <= 4 * 1024 * 1024, name
    # Zarr's chunks give the shape of one stored chunk: the 2,000,000 non-zero
    # values take four chunks of 524,288 entries, the last one partly filled.
    assert group["X/data"].nchunks == 4
    assert (read_elem(group["X"]) != matrix).nnz == 0


def _sparse_matrix_input(matrix, kind):
    """Wrap a CSR or CSC matrix as in-memory or Dask input with a given first block along its compressed axis."""
    if kind == "memory":
        return matrix
    axis = 0 if matrix.format == "csr" else 1
    meta = getattr(sparse, f"{matrix.format}_matrix")((0, 0), dtype=matrix.dtype)

    def blocks(start, stop, size):
        part = matrix[start:stop] if axis == 0 else matrix[:, start:stop]
        chunks = (size, -1) if axis == 0 else (-1, size)
        return da.from_array(part, chunks=chunks, asarray=False, meta=meta)

    length = matrix.shape[axis]
    if kind == "dask":
        return blocks(0, length, 10)
    # A first block of one line, either with or without non-zero values.
    first = blocks(0, 1, 1)
    return da.concatenate([first, blocks(1, length, 10)], axis=axis)


@pytest.mark.parametrize("matrix_format", ["csr", "csc"])
@pytest.mark.parametrize("kind", ["memory", "dask", "dask_tiny_first_block", "dask_empty_first_block"])
def test_sparse_matrices_get_fixed_chunk_and_shard_lengths_whatever_their_first_block(
    tmp_path, monkeypatch, matrix_format, kind
):
    """CSR and CSC matrices get the same chunks and shards from memory and from Dask, whatever their first block.

    Harpy creates the arrays from an empty matrix, with lengths that depend on
    nothing about the matrix (_choose_sparse_stored_chunks and
    _choose_sparse_stored_shards). This test fails if they ever come to depend
    on it, for example through a cap at its size, because a first block of one
    line, with or without non-zero values, would then decide the layout of the
    whole matrix, as it decides the automatic shards of AnnData's own Dask
    writer.

    A constant of 512 bytes gives 64 entries per chunk: more than the arrays of
    a one-line first block hold, so a length computed from that block would
    differ. Shards of four chunks hold 256 entries, fewer than the whole
    matrix's non-zero values, so its data and indices span several shards.
    """
    monkeypatch.setattr(anndata_storage, "_STORED_CHUNK_BYTES", 512)
    # Shards of four chunks: sparse shards are not capped at the matrix size.
    monkeypatch.setattr(anndata_storage, "_STORED_SHARD_BYTES", 4 * 512)
    rng = np.random.default_rng(0)
    values = rng.random((40, 30)) * (rng.random((40, 30)) < 0.3)
    if kind == "dask_empty_first_block":
        values[0, :] = 0
        values[:, 0] = 0
    else:
        values[0, 0] = 1.0
    matrix = getattr(sparse, f"{matrix_format}_matrix")(values)
    group = zarr.open_group(str(tmp_path / "elements.zarr"), mode="w", zarr_format=3)

    _write_anndata_element(group, ("X",), _sparse_matrix_input(matrix, kind), logical_path=("X",), create_parents=False)

    assert matrix.nnz > 4 * 64
    for name in ("data", "indices", "indptr"):
        assert group[f"X/{name}"].chunks == (512 // 8,), name
        assert group[f"X/{name}"].shards == (4 * 512 // 8,), name
    np.testing.assert_array_equal(read_elem(group["X"]).toarray(), values)


@pytest.mark.parametrize("values", [np.eye(3), np.zeros((3, 4))], ids=["small", "without_values"])
def test_small_sparse_matrices_get_the_same_uncapped_chunk_length(tmp_path, monkeypatch, values):
    """A sparse matrix shorter than one chunk is not capped at its size: one padded chunk per array."""
    monkeypatch.setattr(anndata_storage, "_STORED_CHUNK_BYTES", 64)
    # Shards of four chunks: sparse shards are not capped at the matrix size.
    monkeypatch.setattr(anndata_storage, "_STORED_SHARD_BYTES", 4 * 64)
    group = zarr.open_group(str(tmp_path / "elements.zarr"), mode="w", zarr_format=3)

    _write_anndata_element(group, ("X",), sparse.csr_matrix(values), logical_path=("X",), create_parents=False)

    for name in ("data", "indices", "indptr"):
        assert group[f"X/{name}"].chunks == (64 // 8,), name
    np.testing.assert_array_equal(read_elem(group["X"]).toarray(), values)


def _lower_sparse_layout(monkeypatch):
    """Sparse chunks of 96 // 8 = 12 entries, in shards of four chunks, 48 entries."""
    monkeypatch.setattr(anndata_storage, "_STORED_CHUNK_BYTES", 96)
    monkeypatch.setattr(anndata_storage, "_STORED_SHARD_BYTES", 4 * 96)


def _sparse_test_matrix(matrix_format):
    """A 60 × 60 float32 CSR or CSC matrix with 387 values, 9 shards of 48 entries, and int32 indices.

    It is square, so that rows (CSR) and columns (CSC) hold about as many values:
    blocks of 4 lines hold 18 to 36, fewer than a shard, and blocks of 25 lines
    152 to 173, more than three shards, in both formats.
    """
    rng = np.random.default_rng(0)
    values = (rng.random((60, 60)) * (rng.random((60, 60)) < 0.1)).astype(np.float32)
    return getattr(sparse, f"{matrix_format}_matrix")(values)


def _dask_sparse(matrix, lines, other=-1):
    """A Dask array of ``matrix`` in blocks of ``lines`` rows (CSR) or columns (CSC).

    Along the other axis, the blocks are ``other`` long, the whole axis by default.
    """
    meta = type(matrix)((0, 0), dtype=matrix.dtype)
    chunks = (lines, other) if matrix.format == "csr" else (other, lines)
    return da.from_array(matrix, chunks=chunks, asarray=False, meta=meta)


@pytest.mark.parametrize("matrix_format", ["csr", "csc"])
@pytest.mark.parametrize(
    "lines, zarr_format, auto_shard, unit",
    [
        # In memory: one block, written one shard at a time.
        (None, 3, True, 48),
        # Dask blocks smaller than a shard, and larger than three.
        (4, 3, True, 48),
        (25, 3, True, 48),
        # Without shards, the stored chunk is the unit: Zarr v2, or automatic sharding off.
        (4, 2, True, 12),
        (4, 3, False, 12),
    ],
)
def test_sparse_matrices_write_each_shard_or_chunk_once(
    tmp_path, monkeypatch, matrix_format, lines, zarr_format, auto_shard, unit
):
    """Each shard of data, indices and indptr, or each chunk without shards, is written once and none is read back.

    The blocks end inside shards, which AnnData's own writer would read back and
    write again with the next block. Harpy holds back each array's values until
    they fill a whole unit, so ``data`` takes as many stored objects as its 387
    values need, each written once.
    """
    _lower_sparse_layout(monkeypatch)
    matrix = _sparse_test_matrix(matrix_format)
    value = matrix if lines is None else _dask_sparse(matrix, lines)
    store = _CountingStore(tmp_path / "harpy.zarr")

    with ad.settings.override(auto_shard_zarr_v3=auto_shard):
        group = zarr.open_group(store=store, mode="w", zarr_format=zarr_format)
        _write_anndata_element(group, ("X",), value, logical_path=("X",), create_parents=False)

    assert set(store.writes.values()) == {1} and not store.reads
    assert sum("/data/" in key for key in store.writes) == -(-matrix.nnz // unit)
    written = zarr.open_group(str(tmp_path / "harpy.zarr"), mode="r")["X"]
    for name in ("data", "indices", "indptr"):
        assert written[name].chunks == (12,), name
        assert written[name].shards == ((48,) if unit == 48 else None), name
    assert (read_elem(written) != matrix).nnz == 0


@pytest.mark.parametrize("min_indices_dtype", [False, True])
@pytest.mark.parametrize("kind", ["memory", "dask"])
@pytest.mark.parametrize("matrix_format", ["csr", "csc"])
def test_sparse_matrices_get_the_values_attributes_and_dtypes_anndata_writes(
    tmp_path, monkeypatch, matrix_format, kind, min_indices_dtype
):
    """Values, group attributes and dtypes equal those AnnData's own writer gives the same input.

    AnnData creates the group from an empty matrix with the index dtypes AnnData
    writes for that input: the matrix's own int32 from memory, int64 from Dask, or
    with the minimal-indices setting the smallest that holds the 60 columns or rows,
    uint8.
    """
    _lower_sparse_layout(monkeypatch)
    matrix = _sparse_test_matrix(matrix_format)
    value = matrix if kind == "memory" else _dask_sparse(matrix, 4)
    group = zarr.open_group(str(tmp_path / "harpy.zarr"), mode="w", zarr_format=3)
    reference = zarr.open_group(str(tmp_path / "reference.zarr"), mode="w", zarr_format=3)

    with ad.settings.override(auto_shard_zarr_v3=True, write_csr_csc_indices_with_min_possible_dtype=min_indices_dtype):
        _write_anndata_element(group, ("X",), value, logical_path=("X",), create_parents=False)
        write_elem(reference, "X", value)

    assert dict(group["X"].attrs) == dict(reference["X"].attrs)
    for name in ("data", "indices", "indptr"):
        assert group[f"X/{name}"].dtype == reference[f"X/{name}"].dtype, name
    expected_indices = np.uint8 if min_indices_dtype else (np.int32 if kind == "memory" else np.int64)
    assert group["X/indices"].dtype == expected_indices
    assert (read_elem(group["X"]) != matrix).nnz == 0


@pytest.mark.parametrize("matrix_format", ["csr", "csc"])
@pytest.mark.parametrize(
    "case, kind",
    [
        ("no_values", "memory"),
        ("no_values", "dask"),
        ("no_lines", "memory"),
        ("no_lines", "dask"),
        ("first_block_without_values", "dask"),
        ("single_block", "dask"),
        ("blocks_split_along_the_other_axis", "dask"),
    ],
)
def test_sparse_writer_edge_cases_keep_the_values_and_the_shape(tmp_path, monkeypatch, matrix_format, case, kind):
    """Edge cases of the sparse writer keep the values, the shape and Harpy's layout.

    ``no_lines`` has no rows (CSR) or columns (CSC); ``first_block_without_values``
    starts with a block of 4 empty lines; blocks split along the other axis are
    joined, as AnnData joins them. The cases about blocks need Dask input; the
    others are also written from memory, as one block.
    """
    _lower_sparse_layout(monkeypatch)
    values = _sparse_test_matrix(matrix_format).toarray()
    if case == "no_values":
        values[:] = 0
    elif case == "no_lines":
        values = values[:0] if matrix_format == "csr" else values[:, :0]
    elif case == "first_block_without_values":
        if matrix_format == "csr":
            values[:4] = 0
        else:
            values[:, :4] = 0
    matrix = getattr(sparse, f"{matrix_format}_matrix")(values)
    lines, other = {"single_block": (-1, -1), "blocks_split_along_the_other_axis": (4, 20)}.get(case, (4, -1))
    value = matrix if kind == "memory" else _dask_sparse(matrix, lines, other)
    group = zarr.open_group(str(tmp_path / "harpy.zarr"), mode="w", zarr_format=3)

    with ad.settings.override(auto_shard_zarr_v3=True):
        _write_anndata_element(group, ("X",), value, logical_path=("X",), create_parents=False)

    assert tuple(group["X"].attrs["shape"]) == values.shape
    for name in ("data", "indices", "indptr"):
        assert group[f"X/{name}"].chunks == (12,) and group[f"X/{name}"].shards == (48,), name
    np.testing.assert_array_equal(read_elem(group["X"]).toarray(), values)


@pytest.mark.parametrize("kind", ["memory", "dask"])
@pytest.mark.parametrize("matrix_format", ["csr", "csc"])
def test_sparse_arrays_that_fill_whole_units_leave_no_rest(tmp_path, monkeypatch, matrix_format, kind):
    """Arrays whose length is an exact multiple of a unit are written in whole units, with no rest at the end.

    47 lines give an indptr of 48 entries, exactly one shard, and 96 values give
    data and indices of exactly two shards: each shard is written once, and
    nothing is left over for the last call.
    """
    _lower_sparse_layout(monkeypatch)
    values = np.zeros((47, 60), dtype=np.float32)
    values[:, :2] = 1.0
    values[0, 2:4] = 2.0
    if matrix_format == "csc":
        values = values.T.copy()
    matrix = getattr(sparse, f"{matrix_format}_matrix")(values)
    value = matrix if kind == "memory" else _dask_sparse(matrix, 4)
    store = _CountingStore(tmp_path / "harpy.zarr")

    with ad.settings.override(auto_shard_zarr_v3=True):
        group = zarr.open_group(store=store, mode="w", zarr_format=3)
        _write_anndata_element(group, ("X",), value, logical_path=("X",), create_parents=False)

    assert matrix.nnz == 96
    written = zarr.open_group(str(tmp_path / "harpy.zarr"), mode="r")["X"]
    assert written["data"].shape == (96,) and written["indptr"].shape == (48,)
    assert set(store.writes.values()) == {1} and not store.reads
    assert sum("/data/" in key for key in store.writes) == 2 and sum("/indptr/" in key for key in store.writes) == 1
    np.testing.assert_array_equal(read_elem(written).toarray(), values)


@pytest.mark.parametrize("kind", ["memory", "dask"])
@pytest.mark.parametrize("array_type", ["csr_array", "csc_array"])
def test_scipy_sparse_arrays_are_written_like_sparse_matrices(tmp_path, monkeypatch, array_type, kind):
    """SciPy's sparse arrays get Harpy's layout and AnnData's encoding, as sparse matrices do."""
    _lower_sparse_layout(monkeypatch)
    matrix = getattr(sparse, array_type)(_sparse_test_matrix(array_type[:3]))
    value = matrix if kind == "memory" else _dask_sparse(matrix, 4)
    group = zarr.open_group(str(tmp_path / "harpy.zarr"), mode="w", zarr_format=3)
    reference = zarr.open_group(str(tmp_path / "reference.zarr"), mode="w", zarr_format=3)

    with ad.settings.override(auto_shard_zarr_v3=True):
        _write_anndata_element(group, ("X",), value, logical_path=("X",), create_parents=False)
        write_elem(reference, "X", value)

    assert dict(group["X"].attrs) == dict(reference["X"].attrs)
    for name in ("data", "indices", "indptr"):
        assert group[f"X/{name}"].chunks == (12,) and group[f"X/{name}"].shards == (48,), name
        assert group[f"X/{name}"].dtype == reference[f"X/{name}"].dtype, name
    assert (read_elem(group["X"]) != matrix).nnz == 0


def test_sparse_matrices_of_anndata_views_are_written_like_sparse_matrices(tmp_path, monkeypatch):
    """The sparse matrices of a view, SciPy subclasses that AnnData slices, get Harpy's layout and the view's values."""
    _lower_sparse_layout(monkeypatch)
    table = AnnData(X=_sparse_test_matrix("csr"), layers={"counts": _sparse_test_matrix("csc")})
    view = table[::2]
    group = zarr.open_group(str(tmp_path / "harpy.zarr"), mode="w", zarr_format=3)

    with ad.settings.override(auto_shard_zarr_v3=True):
        _write_anndata_element(group, ("table",), view, logical_path=(), create_parents=False)

    for path, expected in (("X", view.X), ("layers/counts", view.layers["counts"])):
        assert group[f"table/{path}/data"].chunks == (12,) and group[f"table/{path}/data"].shards == (48,), path
        assert (read_elem(group[f"table/{path}"]) != expected).nnz == 0, path


def test_blocks_per_compute_is_the_number_of_threads_of_dasks_local_scheduler():
    """Dask's num_workers setting when it is set, otherwise the CPU count, as Dask's threaded scheduler chooses."""
    with dask.config.set(num_workers=3):
        assert anndata_storage._blocks_per_compute() == 3
    with dask.config.set(num_workers=None):
        assert anndata_storage._blocks_per_compute() == CPU_COUNT


@pytest.mark.parametrize("kind", ["memory", "dask"])
def test_incoming_dataset_kwargs_reach_the_sparse_arrays(tmp_path, monkeypatch, kind):
    """A compressor passed to the writer reaches data, indices and indptr, next to Harpy's chunks and shards."""
    _lower_sparse_layout(monkeypatch)
    matrix = _sparse_test_matrix("csr")
    value = matrix if kind == "memory" else _dask_sparse(matrix, 4)
    group = zarr.open_group(str(tmp_path / "harpy.zarr"), mode="w", zarr_format=3)
    callback = partial(anndata_storage._write_element_with_layout, root="/", logical_path=())

    with ad.settings.override(auto_shard_zarr_v3=True):
        write_dispatched(
            group, "X", value, callback=callback, dataset_kwargs={"compressors": zarr.codecs.GzipCodec(level=1)}
        )

    for name in ("data", "indices", "indptr"):
        (compressor,) = group[f"X/{name}"].compressors
        assert isinstance(compressor, zarr.codecs.GzipCodec) and compressor.level == 1, name
        assert group[f"X/{name}"].chunks == (12,) and group[f"X/{name}"].shards == (48,), name
    assert (read_elem(group["X"]) != matrix).nnz == 0


@pytest.mark.parametrize("per_compute, expected_generations", [(1, 8), (2, 6), (100, 6)])
def test_dask_sparse_blocks_are_computed_in_batches_and_written_in_order(
    tmp_path, monkeypatch, per_compute, expected_generations
):
    """Blocks are computed a batch at a time and written in order: each shard once, shared work once per batch.

    The matrix is built from 6 base blocks of 10 rows, rechunked into 4 blocks of
    15 rows: blocks 0 and 1 share base block 1, and blocks 2 and 3 share base block
    4. One block per compute call generates those two base blocks twice, 8
    generations in all; batches of 2 blocks, and a single batch, generate each base
    block once. Every batch size writes the same values, each shard once.
    """
    _lower_sparse_layout(monkeypatch)
    monkeypatch.setattr(anndata_storage, "_blocks_per_compute", lambda: per_compute)
    matrix = _sparse_test_matrix("csr")
    generations = []

    def base_block(block_info=None):
        (index, _) = block_info[None]["chunk-location"]
        generations.append(index)
        return matrix[10 * index : 10 * (index + 1)]

    meta = sparse.csr_matrix((0, 0), dtype=matrix.dtype)
    base = da.map_blocks(base_block, chunks=((10,) * 6, (60,)), dtype=matrix.dtype, meta=meta)
    value = base.rechunk({0: 15})
    store = _CountingStore(tmp_path / "harpy.zarr")

    with ad.settings.override(auto_shard_zarr_v3=True):
        group = zarr.open_group(store=store, mode="w", zarr_format=3)
        _write_anndata_element(group, ("X",), value, logical_path=("X",), create_parents=False)

    assert len(generations) == expected_generations
    assert set(store.writes.values()) == {1} and not store.reads
    assert (read_elem(zarr.open_group(str(tmp_path / "harpy.zarr"), mode="r")["X"]) != matrix).nnz == 0


def test_sparse_inputs_stay_unchanged(tmp_path, monkeypatch):
    """The writer leaves the caller's matrices unchanged: in memory, persisted Dask blocks, and a Dask matrix in uns.

    AnnData's own Dask writer converts the first computed block's indices to int64
    in place. Harpy's writer does not, and the matrix in uns, which still goes
    through AnnData's writer, gets copied blocks first, so the persisted blocks the
    caller still holds keep their int32 indices and values.
    """
    _lower_sparse_layout(monkeypatch)
    matrix = _sparse_test_matrix("csr")
    in_memory = matrix.copy()
    persisted = _dask_sparse(matrix.copy(), 4).persist()
    blocks = list(dict(persisted.dask).values())
    before = [block.copy() for block in blocks]
    table = AnnData(X=in_memory, layers={"lazy": persisted}, uns={"lazy": persisted})
    group = zarr.open_group(str(tmp_path / "harpy.zarr"), mode="w", zarr_format=3)

    with ad.settings.override(auto_shard_zarr_v3=True):
        _write_anndata_element(group, ("table",), table, logical_path=(), create_parents=False)

    assert in_memory.indices.dtype == np.int32 and (in_memory != matrix).nnz == 0
    for block, copy in zip(blocks, before, strict=True):
        assert block.indptr.dtype == copy.indptr.dtype and block.indices.dtype == copy.indices.dtype
        assert (block != copy).nnz == 0
    written = read_elem(group["table"])
    assert (written.layers["lazy"] != matrix).nnz == 0 and (written.uns["lazy"] != matrix).nnz == 0


# Stand-ins replace AnnData's placeholder CuPy types, which exist only without CuPy.
_WITHOUT_CUPY = pytest.mark.skipif(
    importlib.util.find_spec("cupy") is not None, reason="stand-ins need AnnData's placeholder CuPy types"
)


def _gpu_sparse_stand_in(matrix):
    """An instance of AnnData's placeholder CuPy type for ``matrix``, whose ``.get()`` returns it, as CuPy's does."""
    stand_in = (CupyCSRMatrix if matrix.format == "csr" else CupyCSCMatrix)()
    stand_in.format, stand_in.shape, stand_in.dtype = matrix.format, matrix.shape, matrix.dtype
    stand_in.get = lambda: matrix
    return stand_in


@_WITHOUT_CUPY
@pytest.mark.parametrize("matrix_format", ["csr", "csc"])
def test_gpu_sparse_matrices_are_written_like_in_memory_ones(tmp_path, monkeypatch, matrix_format):
    """A GPU (CuPy) sparse matrix is copied to the host, then written as an in-memory SciPy matrix.

    It gets Harpy's chunks and shards, each shard written once, and the values,
    attributes and dtypes of AnnData's own GPU writer, which also copies to the host.
    """
    _lower_sparse_layout(monkeypatch)
    matrix = _sparse_test_matrix(matrix_format)
    store = _CountingStore(tmp_path / "harpy.zarr")
    reference = zarr.open_group(str(tmp_path / "reference.zarr"), mode="w", zarr_format=3)

    with ad.settings.override(auto_shard_zarr_v3=True):
        group = zarr.open_group(store=store, mode="w", zarr_format=3)
        _write_anndata_element(group, ("X",), _gpu_sparse_stand_in(matrix), logical_path=("X",), create_parents=False)
        write_elem(reference, "X", _gpu_sparse_stand_in(matrix))

    assert set(store.writes.values()) == {1} and not store.reads
    written = zarr.open_group(str(tmp_path / "harpy.zarr"), mode="r")["X"]
    assert dict(written.attrs) == dict(reference["X"].attrs)
    for name in ("data", "indices", "indptr"):
        assert written[name].chunks == (12,) and written[name].shards == (48,), name
        assert written[name].dtype == reference[f"X/{name}"].dtype, name
    assert (read_elem(written) != matrix).nnz == 0


@_WITHOUT_CUPY
def test_gpu_dense_matrices_are_copied_to_the_host_one_shard_at_a_time(tmp_path, monkeypatch):
    """A GPU (CuPy) dense matrix with shards is copied to the host and written one shard at a time.

    Stored chunks of 3 rows (96 bytes) in shards of 2 chunks (192 bytes): 22 rows
    give 4 shards, the last one holding 4 rows. AnnData's GPU writer first copies
    the empty slice, an assignment of 0 rows.
    """
    monkeypatch.setattr(anndata_storage, "_STORED_CHUNK_BYTES", 3 * 4 * 8)
    monkeypatch.setattr(anndata_storage, "_STORED_SHARD_BYTES", 2 * 3 * 4 * 8)
    values = np.arange(88, dtype=np.float64).reshape(22, 4)
    copied_rows = []

    def gpu_stand_in(array):
        stand_in = CupyArray()
        stand_in.shape, stand_in.dtype, stand_in.ndim, stand_in.host = array.shape, array.dtype, array.ndim, array

        def get():
            copied_rows.append(array.shape[0])
            return array

        stand_in.get = get
        return stand_in

    monkeypatch.setattr(CupyArray, "__getitem__", lambda self, index: gpu_stand_in(self.host[index]), raising=False)
    store = _CountingStore(tmp_path / "harpy.zarr")

    with ad.settings.override(auto_shard_zarr_v3=True):
        group = zarr.open_group(store=store, mode="w", zarr_format=3)
        _write_anndata_element(group, ("X",), gpu_stand_in(values), logical_path=("X",), create_parents=False)

    assert copied_rows == [0, 6, 6, 6, 4]
    assert sorted(store.writes.values()) == [1] * 4 and not store.reads
    written = zarr.open_group(str(tmp_path / "harpy.zarr"), mode="r")["X"]
    assert written.chunks == (3, 4) and written.shards == (6, 4)
    assert dict(written.attrs) == {"encoding-type": "array", "encoding-version": "0.2.0"}
    np.testing.assert_array_equal(written[...], values)


@pytest.mark.parametrize(
    "value, kind",
    [
        (object(), "object"),
        # The blocks decide for a Dask array: here dense NumPy blocks.
        (da.zeros((4, 4), chunks=2), "a Dask array of ndarray"),
    ],
)
def test_sparse_matrices_of_other_types_raise_with_their_path(tmp_path, value, kind):
    """A value with a CSR/CSC encoding at a matrix path that is neither SciPy nor CuPy raises, naming it and its path.

    The callback is called directly, with a CSR encoding AnnData would not give
    these values, so that both wordings of the error are reached: an in-memory
    value, and a Dask array whose blocks are of another type.
    """
    group = zarr.open_group(str(tmp_path / "harpy.zarr"), mode="w", zarr_format=3)

    with pytest.raises(TypeError, match=rf"Cannot write the sparse matrix at 'layers/counts', {kind}: Harpy writes"):
        anndata_storage._write_element_with_layout(
            None,
            group,
            "counts",
            value,
            iospec=SimpleNamespace(encoding_type="csr_matrix"),
            dataset_kwargs={},
            root="/",
            logical_path=("layers",),
        )


@pytest.mark.parametrize("mode", ["lazy", "backed"])
def test_lazy_and_backed_reads_reject_eager_only_encoding(tmp_path, monkeypatch, mode):
    """Harpy rejects structured arrays before dispatch, even if AnnData can decode them."""
    group = zarr.open_group(str(tmp_path / "elements.zarr"), mode="w", zarr_format=2)
    values = np.array([(1.0, 2.0)], dtype=[("a", "f8"), ("b", "f8")])
    component_path = ("obsm", "structured")
    _write_anndata_element(group, component_path, values, logical_path=component_path, create_parents=True)
    np.testing.assert_array_equal(_read_anndata_element(group, component_path, mode="eager"), values)

    def unexpected_decode(*args, **kwargs):
        pytest.fail("An unsupported matrix encoding must not reach an AnnData decoder.")

    for name in ("read_elem", "read_elem_lazy", "sparse_dataset"):
        monkeypatch.setattr(anndata_storage, name, unexpected_decode)
    with pytest.raises(ValueError, match=f"rec-array.*{mode}"):
        _read_anndata_element(group, component_path, mode=mode)


@pytest.mark.parametrize("mode", ["lazy", "backed"])
@pytest.mark.parametrize("version", ["0.3.0", None])
def test_dense_encoding_version_is_checked_before_decoding(tmp_path, monkeypatch, mode, version):
    """Harpy rejects unknown or missing dense versions before asking AnnData to read."""
    group = zarr.open_group(str(tmp_path / "elements.zarr"), mode="w")
    _write_anndata_element(group, ("X",), np.ones((2, 2)), logical_path=("X",), create_parents=False)
    if version is None:
        del group["X"].attrs["encoding-version"]
    else:
        group["X"].attrs["encoding-version"] = version

    def unexpected_decode(*args, **kwargs):
        pytest.fail("An unsupported dense encoding must not reach an AnnData decoder.")

    for name in ("read_elem", "read_elem_lazy", "sparse_dataset"):
        monkeypatch.setattr(anndata_storage, name, unexpected_decode)
    with pytest.raises(ValueError, match=f"array.*{version}.*{mode}"):
        _read_anndata_element(group, ("X",), mode=mode)


@pytest.mark.parametrize("mode", ["lazy", "eager", "backed"])
@pytest.mark.parametrize("matrix_kind", ["csr", "csc"])
@pytest.mark.parametrize("version", ["0.2.0", None])
def test_sparse_encoding_version_is_checked_before_decoding(tmp_path, monkeypatch, mode, matrix_kind, version):
    """Unknown or missing sparse versions fail in Harpy, regardless of AnnData support."""
    group = zarr.open_group(str(tmp_path / "table.zarr"), mode="w")
    matrix = getattr(sparse, f"{matrix_kind}_matrix")([[0, 3]], dtype=np.uint32)
    _write_anndata_element(group, ("X",), matrix, logical_path=("X",), create_parents=False)
    if version is None:
        del group["X"].attrs["encoding-version"]
    else:
        group["X"].attrs["encoding-version"] = version

    def unexpected_decode(*args, **kwargs):
        pytest.fail("An unsupported sparse encoding must not reach an AnnData decoder.")

    for name in ("read_elem", "read_elem_lazy", "sparse_dataset"):
        monkeypatch.setattr(anndata_storage, name, unexpected_decode)

    with pytest.raises(ValueError, match=f"Unsupported {matrix_kind}_matrix encoding version {version!r}; expected"):
        _read_anndata_element(group, ("X",), mode=mode)


def _write_test_regions_table(path: Path) -> zarr.Group:
    obs = pd.DataFrame(
        {
            _REGION_KEY: pd.Categorical(["labels", "labels"]),
            _INSTANCE_KEY: np.array([1, 2], dtype=np.uint32),
        },
        index=pd.Index(["labels_1", "labels_2"], name="observation"),
    )
    var = pd.DataFrame(index=pd.Index(["GeneA", "GeneB"], name="gene"))
    table = TableModel.parse(
        AnnData(
            X=sparse.csr_matrix(np.array([[1, 0], [0, 2]], dtype=np.uint32)),
            obs=obs,
            var=var,
            obsm={
                _SPATIAL: np.array([[0.0, 0.0], [1.0, 0.0]]),
                "auxiliary_feature_counts": sparse.csr_matrix(np.array([[0, 3], [4, 0]], dtype=np.uint32)),
            },
        ),
        region=["labels"],
        region_key=_REGION_KEY,
        instance_key=_INSTANCE_KEY,
    )
    table.write_zarr(path)
    group = zarr.open_group(store=str(path), mode="r+", use_consolidated=False)
    _write_spatialdata_table_attrs(
        group,
        regions=["labels"],
        region_key=_REGION_KEY,
        instance_key=_INSTANCE_KEY,
    )
    return group


def test_anndata_reads_x_from_the_key_none_of_an_assigned_layers_mapping():
    """Pin the AnnData behaviour that harpy relies on when it installs a layers mapping.

    _memory_change in harpy.table.io._components removes X by assigning None under the
    key None, because a layers mapping that has no key None at all keeps the current X.
    If this test fails, AnnData changed how it handles X in layers: revisit _memory_change
    and "X in memory and on disk" in docs/development/storage.md.
    """
    counts = np.zeros((3, 2))
    adata = AnnData(np.ones((3, 2)), layers={"counts": counts})
    new_x = np.full((3, 2), 2.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        # The key None holds X: a matrix sets X, and None drops it, without a warning.
        adata.layers = {None: new_x, "counts": counts}
        assert adata.X is new_x
        adata.layers = {None: None, "counts": counts}
        assert adata.X is None and None not in adata.layers

    # Without the key None, the current X is kept, with a FutureWarning.
    adata.X = new_x
    with pytest.warns(FutureWarning, match="without a `None` key"):
        adata.layers = {"counts": counts}
    assert adata.X is new_x

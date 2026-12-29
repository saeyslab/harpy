from copy import deepcopy

import dask.array as da
import numpy as np
import pandas as pd
import pytest
import zarr
from anndata import AnnData
from anndata.io import write_elem
from dask.callbacks import Callback
from scipy import sparse
from spatialdata import SpatialData
from spatialdata.models import Image2DModel, Labels2DModel, TableModel
from zarr.storage import LocalStore

import harpy.table._add_feature_matrix as feature_writer
import harpy.table.io._components_by_region as regional_adapter
import harpy.table.io._write as table_writer
from harpy._tests.test_table.test_io.test_read import _assert_value
from harpy._tests.test_table.test_io.test_write import _store_bytes
from harpy.table._add_feature_matrix import add_feature_matrix
from harpy.table.io import read_table


@pytest.fixture
def feature_sdata(tmp_path):
    """Small interleaved A/B table, with identical instance IDs in different regions.

    Stored rows: B1, A2, B2, A1, B3, A3. Label areas in A are 3, 2, 1,
    so calculating A must write [2, 3, 1] into table rows [1, 3, 5].
    The malformed unrelated table detects accidental whole-store table reads.
    """

    def make(*, backed=True, zarr_format=3, existing=True, mode="lazy", metadata_key="feature_matrices"):
        labels = {
            "A": Labels2DModel.parse(np.array([[1, 1, 1], [2, 2, 3]], dtype=np.uint32)),
            "B": Labels2DModel.parse(np.array([[1, 2, 2], [2, 3, 3]], dtype=np.uint32)),
        }
        table = TableModel.parse(
            AnnData(
                X=sparse.csr_matrix(np.arange(12).reshape(6, 2)),
                obs=pd.DataFrame(
                    {"sample": pd.Categorical(["B", "A", "B", "A", "B", "A"]), "object_id": [1, 2, 2, 1, 3, 3]},
                    index=[f"cell{i}" for i in range(6)],
                ),
                layers={"counts": np.arange(12).reshape(6, 2)},
                obsm={"unrelated": np.ones((6, 2))},
                uns={"unrelated": {"value": 7}},
            ),
            region=["A", "B"],
            region_key="sample",
            instance_key="object_id",
        )
        if existing:
            table.obsm["features"] = np.arange(10, 16, dtype=np.float64).reshape(6, 1)
            table.uns[metadata_key] = {
                "features": {
                    "feature_columns": ["area"],
                    "schema_version": 2,
                    "source_kind": "harpy_add_feature_matrix",
                    "source_channels": None,
                    "features": ["area"],
                    "nan_policy": None,
                    "regions": {
                        "A": {"image_element": None, "coordinate_system": "old_A"},
                        "B": {"image_element": None, "coordinate_system": "old_B"},
                    },
                    "extra": "keep",
                }
            }
        path = tmp_path / "sdata.zarr"
        if backed:
            root = zarr.open_group(str(path), mode="w", zarr_format=zarr_format)
            root.attrs["spatialdata_attrs"] = {"version": "0.2"}
            write_elem(root.require_group("tables"), "counts", table)
            root["tables"].create_group("unrelated").attrs["encoding-type"] = "unsupported"
            zarr.consolidate_metadata(str(path))
            table = read_table(path, table_name="counts", mode=mode)
        sdata = SpatialData(labels=labels, tables={"counts": table})
        if backed:
            sdata.path = path
        return sdata

    return make


@pytest.mark.parametrize("backed", [False, True])
@pytest.mark.parametrize("existing", [False, True])
def test_regional_feature_update_uses_expected_source(feature_sdata, monkeypatch, backed, existing):
    """Update A's interleaved rows while retaining B from the correct source.

    Local measurements and source descriptions differ from storage: retain local
    B values when unbacked and stored B values when backed. New entries fill B
    with NaN. Unbacked, the attached Dask matrix keeps the merge deferred, while a
    new entry, merged from in-memory features alone, is computed. Guard only the
    update phase, so that feature calculation can complete.
    """
    sdata = feature_sdata(backed=backed, existing=existing)
    table = sdata.tables["counts"]
    local_values = np.arange(110, 116, dtype=float).reshape(6, 1)
    if existing:
        table.obsm["features"] = da.from_array(local_values, chunks=(2, 1))
        table.uns["feature_matrices"]["features"]["regions"] = {
            "A": {"image_element": None, "coordinate_system": "local_A"},
            "B": {"image_element": None, "coordinate_system": "local_B"},
        }
    deferred = not backed and existing
    original_adapter = feature_writer.add_table_components_by_region

    def unexpected_compute(*args, **kwargs):
        pytest.fail("The unbacked adapter must attach a merge with a Dask matrix without computing it.")

    def guarded_update(sdata, **kwargs):
        # Feature calculation may execute Dask tasks; only the subsequent
        # unbacked merge with the attached Dask matrix is guarded against computation.
        with Callback(start=unexpected_compute if deferred else None):
            return original_adapter(sdata, **kwargs)

    monkeypatch.setattr(feature_writer, "add_table_components_by_region", guarded_update)
    add_feature_matrix(
        sdata,
        "A",
        None,
        table_name="counts",
        feature_key="features",
        features=["area"],
        overwrite_feature_key=backed and existing,
    )
    table = sdata.tables["counts"]
    if existing:
        expected = np.arange(10, 16, dtype=float).reshape(6, 1) if backed else local_values.copy()
    else:
        expected = np.full((6, 1), np.nan)
    expected[[1, 3, 5], 0] = [2, 3, 1]
    features = table.obsm["features"]
    if backed or existing:
        assert isinstance(features, da.Array)
        features = features.compute()
    else:
        assert isinstance(features, np.ndarray)
    np.testing.assert_array_equal(features, expected)
    metadata = table.uns["feature_matrices"]["features"]
    assert _coordinate_systems(metadata) == (
        {"A": "global", "B": "old_B" if backed else "local_B"} if existing else {"A": "global"}
    )
    assert list(metadata["feature_columns"]) == ["area"]


def _coordinate_systems(metadata) -> dict:
    """Return the coordinate system of each region in the metadata of add_feature_matrix."""
    return {region: entry["coordinate_system"] for region, entry in metadata["regions"].items()}


@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize("mode", ["lazy", "backed"])
def test_backed_update_preserves_other_regions_and_unrelated_data(feature_sdata, monkeypatch, existing, mode):
    """Update A in stored row order without reading/writing X or other matrices.

    New matrices fill B with NaN; existing matrices keep B's stored values and
    source description. Only the two updated entries are refreshed in memory,
    preserving unrelated local changes and matrix references.
    Regional-writer tests cover the storage-format combinations separately.
    """
    sdata = feature_sdata(existing=existing, mode=mode, metadata_key="custom_features")
    table = sdata.tables["counts"]
    previous_x, previous_other = table.X, table.obsm["unrelated"]
    table.obs["local_note"] = "unsaved"
    table.uns["unrelated"]["value"] = 99
    table.uns.setdefault("custom_features", {})["other"] = {"local_note": "unsaved"}
    previous_metadata = table.uns["custom_features"]
    previous_metadata_values = deepcopy(previous_metadata)
    original_bytes = _store_bytes(sdata.path)
    original_get, original_partial = LocalStore.get, LocalStore.get_partial_values
    original_set, original_delete = LocalStore.set, LocalStore.delete
    original_write = table_writer._write_anndata_element
    original_read = feature_writer._read_anndata_element
    staging = False

    def check_read(key):
        if key.rsplit("/", 1)[-1] in {"zarr.json", ".zarray", ".zattrs", ".zgroup"}:
            return
        assert not key.startswith(("tables/counts/X/", "tables/counts/layers/", "tables/counts/obsm/unrelated/")), key
        if key.startswith("tables/counts/obsm/features/"):
            assert staging, "The existing matrix was materialized before serialization."

    async def guarded_get(self, key, *args, **kwargs):
        check_read(key)
        return await original_get(self, key, *args, **kwargs)

    async def guarded_partial(self, prototype, key_ranges):
        key_ranges = list(key_ranges)
        for key, _ in key_ranges:
            check_read(key)
        return await original_partial(self, prototype, key_ranges)

    async def guarded_set(self, key, *args, **kwargs):
        assert not key.startswith(("tables/counts/X/", "tables/counts/layers/", "tables/counts/obsm/unrelated/")), key
        return await original_set(self, key, *args, **kwargs)

    async def guarded_delete(self, key, *args, **kwargs):
        assert not key.startswith(("tables/counts/X/", "tables/counts/layers/", "tables/counts/obsm/unrelated/")), key
        return await original_delete(self, key, *args, **kwargs)

    def write_staged(*args, **kwargs):
        nonlocal staging
        staging = True
        return original_write(*args, **kwargs)

    def read_feature_component(group, path, **kwargs):
        result = original_read(group, path, **kwargs)
        if path == ("obsm", "features") and not staging:
            # Preparation needs only existence and dtype, not a second lazy graph.
            assert isinstance(result, zarr.Array)
        return result

    with monkeypatch.context() as patch:
        # Guard Zarr access, including reads outside Dask. Existing feature
        # values may be read only once the shared writer starts serialization.
        patch.setattr(LocalStore, "get", guarded_get)
        patch.setattr(LocalStore, "get_partial_values", guarded_partial)
        patch.setattr(LocalStore, "set", guarded_set)
        patch.setattr(LocalStore, "delete", guarded_delete)
        patch.setattr(table_writer, "_write_anndata_element", write_staged)
        patch.setattr(feature_writer, "_read_anndata_element", read_feature_component)
        add_feature_matrix(
            sdata,
            "A",
            None,
            table_name="counts",
            feature_key="features",
            features=["area"],
            feature_matrices_key="custom_features",
            overwrite_feature_key=existing,
        )

    expected = np.arange(10, 16, dtype=float).reshape(6, 1) if existing else np.full((6, 1), np.nan)
    expected[[1, 3, 5], 0] = [2, 3, 1]
    assert sdata.tables["counts"] is table
    assert table.X is previous_x and table.obsm["unrelated"] is previous_other
    assert isinstance(table.obsm["features"], da.Array)
    np.testing.assert_array_equal(table.obsm["features"].compute(), expected)
    _assert_value(previous_metadata, previous_metadata_values)
    assert table.obs["local_note"].tolist() == ["unsaved"] * 6
    assert table.uns["unrelated"]["value"] == 99
    assert table.uns["custom_features"]["other"] == {"local_note": "unsaved"}
    metadata = table.uns["custom_features"]["features"]
    assert _coordinate_systems(metadata) == ({"A": "global", "B": "old_B"} if existing else {"A": "global"})
    if existing:
        assert metadata["extra"] == "keep"
    reopened = read_table(sdata.path, table_name="counts", mode="eager")
    np.testing.assert_array_equal(reopened.obsm["features"], expected)
    _assert_value(reopened.uns["custom_features"]["features"], metadata)
    assert "local_note" not in reopened.obs and "other" not in reopened.uns["custom_features"]
    assert reopened.uns["unrelated"]["value"] == 7
    after = _store_bytes(sdata.path)
    # The whole affected matrix may be rewritten; unrelated payloads and their
    # metadata must remain byte-for-byte unchanged (root consolidation may change).
    for path, contents in original_bytes.items():
        if not path.startswith(
            ("tables/counts/obsm/features/", "tables/counts/uns/custom_features/features/")
        ) and path not in {"zarr.json", ".zmetadata"}:
            assert after[path] == contents, path


@pytest.mark.parametrize("overwrite", [False, True])
def test_unbacked_regional_updates_preserve_values_and_sources_without_writing(feature_sdata, monkeypatch, overwrite):
    sdata = feature_sdata(backed=False, existing=False)

    def unexpected_write(*args, **kwargs):
        pytest.fail("An unbacked update must not write to disk.")

    monkeypatch.setattr(regional_adapter, "_write_table_components_by_region_operation", unexpected_write)
    for region in ["B", "A"]:
        add_feature_matrix(
            sdata,
            region,
            None,
            table_name="counts",
            feature_key="features",
            features=["area"],
            overwrite_feature_key=overwrite,
        )
    table = sdata.tables["counts"]
    # In-memory features give an in-memory matrix, so the second update does not build on a lazy merge.
    assert isinstance(table.obsm["features"], np.ndarray)
    np.testing.assert_array_equal(table.obsm["features"][:, 0], [1, 2, 3, 3, 2, 1])
    assert table.uns["feature_matrices"]["features"]["regions"] == {
        "A": {"image_element": None, "coordinate_system": "global"},
        "B": {"image_element": None, "coordinate_system": "global"},
    }


@pytest.mark.parametrize("backed", [False, True])
@pytest.mark.parametrize(
    ("reason", "message"),
    [
        ("columns", "compatible schema"),
        ("column_order", "compatible schema"),
        ("missing_metadata", "compatible schema"),
        ("version_1", r"compatible schema.*remove_table_components"),
    ],
)
def test_rejected_feature_updates_leave_matrix_and_metadata_unchanged(feature_sdata, backed, reason, message):
    sdata = feature_sdata(backed=backed)
    table = sdata.tables["counts"]
    features = ["area"]
    if reason == "columns":
        table.uns["feature_matrices"]["features"]["feature_columns"] = ["different_feature"]
    elif reason == "column_order":
        table.uns["feature_matrices"]["features"]["feature_columns"] = ["perimeter", "area"]
        table.obsm["features"] = np.zeros((6, 2))
        features = ["area", "perimeter"]
    elif reason == "version_1":
        # Metadata as Harpy 0.5 wrote it: schema version 1, with parallel lists in place of regions.
        record = table.uns["feature_matrices"]["features"]
        del record["regions"]
        record.update(
            schema_version=1, source_label=["A", "B"], source_image=[None, None], coordinate_system=["old_A", "old_B"]
        )
    else:
        del table.uns["feature_matrices"]["features"]
    if backed:
        root = zarr.open_group(str(sdata.path), mode="r+", use_consolidated=False)
        write_elem(root["tables/counts/uns"], "feature_matrices", table.uns["feature_matrices"])
        if reason == "column_order":
            write_elem(root["tables/counts/obsm"], "features", table.obsm["features"])
    previous_matrix, previous_metadata = table.obsm["features"], table.uns["feature_matrices"]
    before = _store_bytes(sdata.path) if backed else None
    with pytest.raises(ValueError, match=message):
        add_feature_matrix(
            sdata,
            "A",
            None,
            table_name="counts",
            feature_key="features",
            features=features,
            overwrite_feature_key=backed,
        )
    assert table.obsm["features"] is previous_matrix
    assert table.uns["feature_matrices"] is previous_metadata
    if backed:
        assert _store_bytes(sdata.path) == before


def _with_images(sdata):
    """Add a float32 image of two channels per region, with a NaN pixel in instance 1 of A in channel ``c1``."""
    for region in ("A", "B"):
        values = np.arange(12, dtype=np.float32).reshape(2, 2, 3)
        if region == "A":
            values[1, 0, 0] = np.nan
        sdata.images[f"image_{region}"] = Image2DModel.parse(values, dims=("c", "y", "x"), c_coords=["c0", "c1"])
    return sdata


def _update_intensity_features(sdata, region, *, features=("median", "q0.9"), **kwargs):
    image_name = None if features == ("area",) else f"image_{region}"
    options = {"table_name": "counts", "feature_key": "features", "overwrite_feature_key": True}
    return add_feature_matrix(sdata, region, image_name, features=features, **options, **kwargs)


@pytest.mark.parametrize("backed", [False, True])
def test_update_of_distribution_features(feature_sdata, backed):
    """Regions computed one after the other, with the same quantiles and nan_policy, in one matrix."""
    sdata = _with_images(feature_sdata(backed=backed, existing=False))
    for region in ("A", "B"):
        _update_intensity_features(sdata, region, nan_policy="omit")

    # Rows B1, A2, B2, A1, B3, A3; columns median c0, c1 and q0.9 c0, c1. Values of c0 in A: 0, 1, 2 for
    # instance 1, 3, 4 for 2, and 5 for 3; in B: 0 for 1, 1 to 3 for 2, and 4, 5 for 3. c1 adds 6, and in A
    # the first pixel of instance 1 is NaN there, so its values are 7 and 8.
    expected = [
        [0, 6, 0, 6],
        [3.5, 9.5, 3.9, 9.9],
        [2, 8, 2.8, 8.8],
        [1, 7.5, 1.8, 7.9],
        [4.5, 10.5, 4.9, 10.9],
        [5, 11, 5, 11],
    ]
    table = read_table(sdata.path, table_name="counts", mode="eager") if backed else sdata.tables["counts"]
    np.testing.assert_allclose(np.asarray(table.obsm["features"]), expected, rtol=1e-6)
    metadata = table.uns["feature_matrices"]["features"]
    assert list(metadata["feature_columns"]) == ["median__c0", "median__c1", "q0.9__c0", "q0.9__c1"]
    assert list(metadata["features"]) == ["median", "q0.9"]
    assert metadata["nan_policy"] == "omit"
    assert set(metadata["regions"]) == {"A", "B"}


@pytest.mark.parametrize("backed", [False, True])
@pytest.mark.parametrize(
    ("reason", "message"),
    [
        ("other_policy", r"compatible schema.*'nan_policy' is 'omit' and 'propagate' is requested.*nan_policy='omit'"),
        ("missing_policy", r"compatible schema.*no field 'nan_policy'.*earlier version.*remove_table_components"),
        ("missing_policy_of_morphology", r"compatible schema.*no field 'nan_policy'.*earlier version"),
        ("no_intensity_features", r"compatible schema.*identical feature columns"),
        ("other_quantiles", r"compatible schema.*identical feature columns"),
    ],
)
def test_updates_with_another_nan_policy_or_quantiles_are_rejected(feature_sdata, monkeypatch, backed, reason, message):
    """The matrix and its metadata stay as they were; the policy is compared before any calculation."""
    morphology = reason == "missing_policy_of_morphology"
    sdata = _with_images(feature_sdata(backed=backed, existing=morphology))
    features = ("area",) if morphology else ("median", "q0.9")
    if not morphology:
        _update_intensity_features(sdata, "A", features=features, nan_policy="omit")
    table = sdata.tables["counts"]
    if reason.startswith("missing_policy"):
        del table.uns["feature_matrices"]["features"]["nan_policy"]
        if backed:
            root = zarr.open_group(str(sdata.path), mode="r+", use_consolidated=False)
            write_elem(root["tables/counts/uns"], "feature_matrices", table.uns["feature_matrices"])
    if reason == "other_quantiles":
        features = ("median", "q0.95")
    elif reason == "no_intensity_features":
        features = ("area",)
    if reason != "other_quantiles":  # the columns are compared after the calculation, as they need the channels

        def unexpected_calculation(*args, **kwargs):
            pytest.fail("The policy must be compared before the calculation.")

        monkeypatch.setattr(feature_writer, "_compute_pair_feature_frame", unexpected_calculation)

    previous_matrix, previous_metadata = table.obsm["features"], deepcopy(table.uns["feature_matrices"])
    before = _store_bytes(sdata.path) if backed else None
    with pytest.raises(ValueError, match=message):
        _update_intensity_features(
            sdata, "B", features=features, nan_policy="omit" if reason == "other_quantiles" else "propagate"
        )
    assert table.obsm["features"] is previous_matrix
    _assert_value(table.uns["feature_matrices"], previous_metadata)
    if backed:
        assert _store_bytes(sdata.path) == before


@pytest.mark.parametrize("location", ["disk_only", "memory_only", "both"])
def test_feature_overwrite_requires_permission_for_stored_entries_only(feature_sdata, location):
    """overwrite_feature_key concerns the store: an entry present only in memory is replaced without it."""
    sdata = feature_sdata(existing=location != "memory_only")
    table = sdata.tables["counts"]
    if location == "disk_only":
        del table.obsm["features"]
        del table.uns["feature_matrices"]
    elif location == "memory_only":
        table.obsm["features"] = np.ones((6, 1))
    before = _store_bytes(sdata.path)
    options = {"table_name": "counts", "feature_key": "features", "features": ["area"]}
    if location != "memory_only":
        with pytest.raises(ValueError, match="overwrite_feature_key=True"):
            add_feature_matrix(sdata, "A", None, **options)
        assert _store_bytes(sdata.path) == before
        return
    add_feature_matrix(sdata, "A", None, **options)
    # A's areas 2, 3 and 1 go to table rows 1, 3 and 5. The entry is new in the
    # store, so the other rows get the NaN fill.
    expected = np.full((6, 1), np.nan)
    expected[[1, 3, 5], 0] = [2, 3, 1]
    np.testing.assert_array_equal(read_table(sdata.path, table_name="counts", mode="eager").obsm["features"], expected)
    np.testing.assert_array_equal(table.obsm["features"].compute(), expected)


def test_new_feature_table_replaces_a_table_attached_but_never_saved(feature_sdata):
    """overwrite_output_table concerns the store: a table present only in memory is replaced without it."""
    sdata = feature_sdata()
    unsaved = read_table(sdata.path, table_name="counts", mode="eager")
    sdata.tables["unsaved"] = unsaved
    add_feature_matrix(sdata, "A", None, output_table_name="unsaved", feature_key="features", features=["area"])
    assert sdata.tables["unsaved"] is not unsaved
    stored = read_table(sdata.path, table_name="unsaved", mode="eager")
    np.testing.assert_array_equal(stored.obsm["features"], [[3], [2], [1]])


@pytest.mark.parametrize("backed", [False, True])
@pytest.mark.parametrize(
    ("representation", "message"),
    [
        ("dataframe", "DataFrame"),
        ("csr", "dense feature matrix"),
        ("csc", "dense feature matrix"),
        ("shape", "shape"),
        ("dtype", "safely cast"),
    ],
)
def test_incompatible_feature_matrix_is_rejected_without_payload_reads(
    feature_sdata, monkeypatch, backed, representation, message
):
    """Feature-matrix compatibility is checked in both storage modes.

    Each invalid representation, shape or dtype must fail without changing
    existing entries. Backed checks inspect matrix metadata without reading
    payload values, including when rejecting DataFrames and sparse formats.
    """
    sdata = feature_sdata(backed=backed)
    table = sdata.tables["counts"]
    matrix = np.ones((6, 1))
    if representation == "dataframe":
        replacement = pd.DataFrame(matrix, index=table.obs_names, columns=["area"])
    elif representation == "csr":
        replacement = sparse.csr_matrix(matrix)
    elif representation == "csc":
        replacement = sparse.csc_matrix(matrix)
    elif representation == "shape":
        replacement = np.ones((6, 2))
    else:
        replacement = matrix.astype(np.float32)
    if backed:
        root = zarr.open_group(str(sdata.path), mode="r+", use_consolidated=False)
        write_elem(root["tables/counts/obsm"], "features", replacement)
    else:
        table.obsm["features"] = replacement
    previous_matrix, previous_metadata = table.obsm["features"], table.uns["feature_matrices"]
    before = _store_bytes(sdata.path) if backed else None
    original_get = LocalStore.get

    async def guarded_get(self, key, *args, **kwargs):
        if key.startswith("tables/counts/obsm/features/"):
            assert key.rsplit("/", 1)[-1] in {"zarr.json", ".zarray", ".zattrs", ".zgroup"}, key
        return await original_get(self, key, *args, **kwargs)

    monkeypatch.setattr(LocalStore, "get", guarded_get)
    with pytest.raises((TypeError, ValueError), match=message):
        add_feature_matrix(
            sdata, "A", None, table_name="counts", feature_key="features", features=["area"], overwrite_feature_key=True
        )
    assert table.obsm["features"] is previous_matrix
    assert table.uns["feature_matrices"] is previous_metadata
    if backed:
        assert _store_bytes(sdata.path) == before


@pytest.mark.parametrize("backed", [False, True])
def test_feature_update_keeps_the_existing_matrix_dtype(feature_sdata, backed):
    """An update writes in the existing matrix's dtype, not that of the calculated float64 values.

    For backed updates, the stored matrix is authoritative even when the local
    matrix still has an older dtype.
    """
    sdata = feature_sdata(backed=backed)
    table = sdata.tables["counts"]
    existing = np.arange(10, 16, dtype=np.complex128).reshape(6, 1) + 2j
    if backed:
        root = zarr.open_group(str(sdata.path), mode="r+", use_consolidated=False)
        write_elem(root["tables/counts/obsm"], "features", existing)
    else:
        table.obsm["features"] = existing

    add_feature_matrix(
        sdata, "A", None, table_name="counts", feature_key="features", features=["area"], overwrite_feature_key=True
    )

    assert table.obsm["features"].dtype == np.dtype("complex128")
    expected = existing.copy()
    expected[[1, 3, 5], 0] = [2, 3, 1]
    result = table.obsm["features"]
    # Unbacked, the in-memory matrix and features give a computed result.
    assert isinstance(result, da.Array if backed else np.ndarray)
    np.testing.assert_array_equal(result.compute() if backed else result, expected)


def test_backed_update_rejects_reordered_unselected_observations(feature_sdata):
    """Even unchanged B rows must agree: the installed matrix covers the full table."""
    sdata = feature_sdata()
    table = sdata.tables["counts"]
    table.obs = table.obs.iloc[[2, 1, 0, 3, 4, 5]].copy()
    before = _store_bytes(sdata.path)
    with pytest.raises(ValueError, match="In-memory observation"):
        add_feature_matrix(
            sdata, "A", None, table_name="counts", feature_key="features", features=["area"], overwrite_feature_key=True
        )
    assert _store_bytes(sdata.path) == before


@pytest.mark.parametrize("backed", [False, True])
@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("missing_table", "does not exist in sdata.tables"),
        ("missing_annotation", "must have SpatialData annotation"),
        ("duplicate_unselected_identity", "region/instance pairs must be non-null and unique"),
        ("missing_labels", "does not exist in sdata.labels"),
        ("unobserved_labels", "has no observations in table"),
    ],
)
def test_invalid_feature_table_or_selection_fails_before_calculation(feature_sdata, monkeypatch, backed, case, message):
    """Both storage modes validate the whole table and the requested label sources.

    A valid A/B table cannot accept an A/C request merely because C exists in
    sdata.labels or in unused categories. Duplicate identities also fail when
    they occur in B, outside the selected region A. No calculation or mutation
    should occur after any of these representative invalid requests; detailed
    shared-validator cases are covered by the regional-writer tests.
    """
    sdata = feature_sdata(backed=backed)
    table = sdata.tables["counts"]
    labels = ["A"]
    if case == "missing_table":
        del sdata.tables["counts"]
    elif case == "missing_annotation":
        del table.uns[TableModel.ATTRS_KEY]
    elif case == "duplicate_unselected_identity":
        table.obs.loc["cell4", "object_id"] = 1
    elif case == "missing_labels":
        del sdata.labels["A"]
    else:
        sdata.labels["C"] = sdata.labels["A"]
        table.obs["sample"] = table.obs["sample"].cat.add_categories(["C"])
        labels = ["A", "C"]

    previous_matrix = table.obsm["features"]
    previous_x = table.X
    previous_obs, previous_uns = table.obs.copy(deep=True), deepcopy(table.uns)
    before = _store_bytes(sdata.path) if backed else None

    def unexpected_calculation(*args, **kwargs):
        pytest.fail("Invalid feature requests must fail before raster computation.")

    monkeypatch.setattr(feature_writer, "_compute_pair_feature_frame", unexpected_calculation)
    with pytest.raises(ValueError, match=message):
        add_feature_matrix(
            sdata,
            labels,
            None,
            table_name="counts",
            feature_key="features",
            features=["area"],
            overwrite_feature_key=True,
        )
    assert sdata.tables.get("counts") is (None if case == "missing_table" else table)
    assert table.obsm["features"] is previous_matrix and table.X is previous_x
    pd.testing.assert_frame_equal(table.obs, previous_obs)
    _assert_value(table.uns, previous_uns)
    if backed:
        assert _store_bytes(sdata.path) == before


@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize(
    ("backed", "failure"), [(False, "installation"), (True, "staging"), (True, "installation"), (True, "finalization")]
)
def test_failed_feature_update_restores_disk_and_attached_entries(
    feature_sdata, monkeypatch, existing, backed, failure
):
    """Both component writes and attachment belong to one rollback window.

    Fail after installing the components in either mode, or after staging or
    consolidation when backed. Restore the exact original attached references
    (or remove newly created entries) and, when backed, the original store bytes.
    Regional-writer tests cover the broader storage-failure combinations.
    """
    sdata = feature_sdata(backed=backed, existing=existing)
    table = sdata.tables["counts"]
    previous_matrix = table.obsm.get("features")
    previous_metadata = table.uns.get("feature_matrices")
    before = _store_bytes(sdata.path) if backed else None
    original_write = table_writer._write_anndata_element
    original_install = regional_adapter._install_memory_updates
    original_consolidate = zarr.consolidate_metadata

    def failed_write(group, path, *args, **kwargs):
        original_write(group, path, *args, **kwargs)
        if path == ("component-1",):
            raise RuntimeError("staging failure")

    def failed_install(table, updates):
        original_install(table, updates)
        raise RuntimeError("installation failure")

    def failed_consolidate(*args, **kwargs):
        original_consolidate(*args, **kwargs)
        raise RuntimeError("finalization failure")

    if failure == "staging":
        monkeypatch.setattr(table_writer, "_write_anndata_element", failed_write)
    elif failure == "installation":
        monkeypatch.setattr(regional_adapter, "_install_memory_updates", failed_install)
    else:
        monkeypatch.setattr(zarr, "consolidate_metadata", failed_consolidate)
    with pytest.raises(RuntimeError, match=failure):
        add_feature_matrix(
            sdata,
            "A",
            None,
            table_name="counts",
            feature_key="features",
            features=["area"],
            overwrite_feature_key=existing,
        )
    if backed:
        assert _store_bytes(sdata.path) == before
        assert not list(sdata.path.parent.glob(f".{sdata.path.name}.harpy-*"))
    assert sdata.tables["counts"] is table
    assert table.obsm.get("features") is previous_matrix
    assert table.uns.get("feature_matrices") is previous_metadata


@pytest.mark.parametrize("zarr_format", [2, 3])
@pytest.mark.parametrize("replace", [False, True])
def test_new_feature_table_publishes_complete_result_and_attaches_lazily(feature_sdata, zarr_format, replace):
    sdata = feature_sdata(zarr_format=zarr_format)
    output = "counts" if replace else "new"
    add_feature_matrix(
        sdata,
        ["A", "B"],
        None,
        output_table_name=output,
        feature_key="features",
        features=["area"],
        overwrite_output_table=replace,
    )
    attached = sdata.tables[output]
    assert attached.X is None and isinstance(attached.obsm["features"], da.Array)
    np.testing.assert_array_equal(attached.obsm["features"].compute()[:, 0], [3, 2, 1, 1, 3, 2])
    reopened = read_table(sdata.path, table_name=output, mode="eager")
    _assert_value(reopened.uns, attached.uns)
    np.testing.assert_array_equal(reopened.obsm["features"], attached.obsm["features"].compute())
    if replace:
        assert "unrelated" not in reopened.obsm and not reopened.layers
    assert (
        zarr.open_group(str(sdata.path), mode="r", use_consolidated=True)[f"tables/{output}"].metadata.zarr_format
        == zarr_format
    )


@pytest.mark.parametrize(("backed", "loaded"), [(False, True), (True, True), (True, False)])
@pytest.mark.parametrize("overwrite", [False, True])
def test_new_feature_table_replacement_follows_storage_mode(feature_sdata, monkeypatch, backed, loaded, overwrite):
    """Unbacked replacement ignores the flag; backed replacement requires it, even if unloaded."""
    sdata = feature_sdata(backed=backed)
    previous = sdata.tables["counts"]
    if not loaded:
        del sdata.tables["counts"]
    before = _store_bytes(sdata.path) if backed else None

    def unexpected_regional_update(*args, **kwargs):
        pytest.fail("New-table creation must not use the regional adapter.")

    monkeypatch.setattr(feature_writer, "add_table_components_by_region", unexpected_regional_update)
    options = {
        "output_table_name": "counts",
        "feature_key": "features",
        "features": ["area"],
        "overwrite_output_table": overwrite,
    }
    if backed and not overwrite:
        with pytest.raises((ValueError, FileExistsError), match="overwrite"):
            add_feature_matrix(sdata, "A", None, **options)
        assert sdata.tables.get("counts") is (previous if loaded else None)
        assert _store_bytes(sdata.path) == before
    else:
        result = add_feature_matrix(sdata, "A", None, **options)
        assert result is sdata
        replacement = sdata.tables["counts"]
        assert replacement is not previous and replacement.X is None
        values = replacement.obsm["features"]
        assert isinstance(values, da.Array if backed else np.ndarray)
        np.testing.assert_array_equal(values.compute() if backed else values, [[3], [2], [1]])


@pytest.mark.parametrize("backed", [False, True])
@pytest.mark.parametrize("replace", [False, True])
@pytest.mark.parametrize("failure", ["calculation", "validation"])
def test_new_feature_table_is_not_published_before_preparation_succeeds(
    feature_sdata, monkeypatch, backed, replace, failure
):
    """Failed calculation or duplicate calculated identities must leave any previous table intact."""
    sdata = feature_sdata(backed=backed)
    previous = sdata.tables["counts"]
    before = _store_bytes(sdata.path) if backed else None

    def failed_calculation(*args, **kwargs):
        if failure == "calculation":
            raise RuntimeError("calculation failure")
        # Calculation returns ambiguous identities; subsequent alignment validation rejects them.
        return pd.DataFrame({"sample": ["A", "A"], "object_id": [1, 1], "area": [3.0, 3.0]}), ["area"], None

    monkeypatch.setattr(feature_writer, "_compute_pair_feature_frame", failed_calculation)
    with pytest.raises(
        RuntimeError if failure == "calculation" else ValueError,
        match="calculation failure" if failure == "calculation" else "duplicate",
    ):
        add_feature_matrix(
            sdata,
            "A",
            None,
            output_table_name="counts" if replace else "new",
            feature_key="features",
            features=["area"],
            overwrite_output_table=backed and replace,
        )
    assert sdata.tables["counts"] is previous
    assert "new" not in sdata.tables
    if backed:
        assert _store_bytes(sdata.path) == before

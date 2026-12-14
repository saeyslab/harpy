"""Regional component updates with selective installation into an attached table."""

from __future__ import annotations

from collections.abc import Mapping

import dask.array as da
import numpy as np
import pandas as pd
from scipy import sparse
from spatialdata import SpatialData
from spatialdata.models import TableModel

from harpy._storage._anndata import (
    _DenseChunks,
    _matrix_format,
    _read_anndata_element,
    _SparseChunks,
    _validate_dense_chunks,
    _validate_sparse_chunks,
)
from harpy.table.io._components import (
    _check_in_memory_versus_storage_axes,
    _component_update_destination,
    _install_memory_updates,
    _memory_component,
    _prepare_memory_updates,
)
from harpy.table.io._read import ComponentPath
from harpy.table.io._write_by_region import (
    _prepare_regional_matrix,
    _regional_row_positions,
    _validate_regional_request,
    _write_table_components_by_region_operation,
)
from harpy.table.io._write_validation import _validate_spatialdata_attrs_unchanged


def add_table_components_by_region(
    sdata: SpatialData,
    *,
    table_name: str,
    components: Mapping[ComponentPath, object],
    obs_identity: pd.DataFrame,
    fill_values: Mapping[ComponentPath, object] | None = None,
    sparse_chunks: _SparseChunks = "auto",
    dense_chunks: _DenseChunks = "auto",
    overwrite: bool = False,
) -> SpatialData:
    """Update regional `.obsm` measurements in SpatialData and, when backed, its store.

    Keep the same AnnData object and change only requested components, preserving
    unrelated local annotations and matrix references. Unselected observations
    retain their measurements from the destination matrix::

        SpatialData mode    Destination used for merging    Installed result
        Backed              Stored matrix                   Lazy reopened matrix
        Unbacked            Attached matrix                 Computed matrix, or lazy merge (see Notes)

    Parameters
    ----------
    sdata
        SpatialData to update. Its path determines whether changes are persisted,
        independently of matrix representations or AnnData.isbacked.
    table_name
        Existing SpatialData-annotated table attached to sdata, also required in
        storage when backed. AnnData views and HDF5-backed destinations are rejected.
    components
        Nonempty mapping containing individual ``("obsm", key)`` matrices and
        optional whole-value ``uns`` replacements. For example,
        ``{("obsm", "morphology"): regional_features}``. Every matrix contains
        only the rows described by obs_identity, in matching order.

        Supports numeric two-dimensional dense, CSR and CSC matrices, in memory,
        lazy or Zarr-backed. DataFrame matrices and None matrix values are rejected.
        Zarr-backed matrices, supplied or attached, must be AnnData-encoded, such
        as those of a table read with ``mode="backed"``. A plain ``zarr.Array`` is
        rejected; wrap it with ``dask.array.from_zarr`` to supply it as a lazy
        array, which keeps its blocks.
        Existing destinations require matching formats, unchanged column counts
        and safe casts into their dtype. No dense/CSR/CSC conversion occurs.
        Prepare accompanying scientific metadata for the complete resulting
        matrix, including retained observations; metadata is not merged by region.
    obs_identity
        Nonempty region/instance dataframe describing every submitted matrix's
        rows, for example ``adata.obs.loc[selected, [region_key, instance_key]]``.
        Use exactly the destination's two identity columns, with categorical
        regions. May cover a subset of the table, but must include every observation
        of each selected region exactly once, in destination-table order, including
        interleaved regions. Actual values select regions, not unused categories.
        The index is ignored; no automatic row reordering occurs.
    fill_values
        For example, ``{("obsm", "morphology"): np.nan}`` fills unselected rows
        of a new dense matrix. Required only for new matrices with unselected rows;
        fills are ignored for existing entries. Scalars must be dtype-compatible,
        and sparse matrices allow only zero fills. Keys must name submitted matrices.
    sparse_chunks, dense_chunks
        Block layout of the lazy merge, with the values and meaning of
        :func:`harpy.table.io.read_table`, both ``"auto"`` by default. They
        apply to:

        - matrices backed by Zarr: the stored matrix when sdata is backed, an
          attached matrix backed by Zarr, and supplied matrices backed by
          Zarr, all read as ``read_table`` reads them;
        - values without a stored layout, which Harpy splits into blocks
          itself: matrices in memory, attached or supplied, and new matrices
          for only some regions. For dense values, ``"auto"`` rounds against
          the layout Harpy writes, so that from one shard up the blocks are
          written without rechunking; ``"storage"`` behaves like ``"auto"``;
          an integer is used as it is.

        Dask arrays keep their blocks, both supplied and attached. Attached CSR
        matrices with split column blocks, or CSC matrices with split row
        blocks, use a lazily rechunked working array; their original blocks are
        unchanged. These settings control computation, not the stored chunks or
        shards.
    overwrite
        Allow replacing targets that exist in the store. Ignored for unbacked
        SpatialData; validation still applies. It only concerns the store: a
        target present only in memory, never saved, is replaced without it, as
        for unbacked SpatialData.

    Returns
    -------
    spatialdata.SpatialData
        The supplied sdata, with requested components updated in its existing table.

    Notes
    -----
    Backed updates require the complete attached observation identities and order
    to match storage, including unselected regions. Storage supplies retained
    measurements, not unsaved local replacements of the requested matrix. A target
    present only in memory is new on disk and follows the new-entry-fill rules.

    For unbacked SpatialData, selected rows use the supplied measurements;
    unselected rows retain the attached measurements, or receive the specified
    fill for a new entry. Nothing is written to disk.

    - When the supplied matrix and the attached one are both in memory, as NumPy
      arrays or SciPy CSR or CSC matrices, the merge is computed and attached in
      the same form. Computing reads nothing from storage, and the attached
      matrix holds only the current values, however often it is updated.
    - Otherwise, when either is a Dask array, which may read from storage, is
      backed by Zarr or is memory-mapped, the merge is attached as a lazy Dask
      array, without executing it, so that storage-backed values are not read
      merely to attach them. A later update then builds on this lazy merge and
      keeps its supplied values in memory: to avoid a growing chain of merges,
      compute the matrix between repeated updates.

    Inputs are not modified, but may be shared: this is not an immutable-snapshot
    or deep-copy API.

    Backed updates stage complete affected matrices in chunks and reopen only
    requested components, with lazy matrices and eager metadata. Installation runs
    inside the shared rollback window. Handled failures restore stored data and
    affected in-memory references. External aliases are not refreshed; callers own
    dirty/stale tracking. No crash recovery or concurrent-access isolation is provided.

    See Also
    --------
    harpy.table.io.write_table_components_by_region : Update regional measurements on disk only.
    harpy.table.io.add_table_components : Replace complete components in an attached table.

    Examples
    --------
    .. code-block:: python

        adata = sdata.tables["cell_features"]
        selected = adata.obs["region"].eq("cells_sample_a")
        hp.tb.io.add_table_components_by_region(
            sdata, table_name="cell_features",
            components={
                ("obsm", "morphology"): regional_features,
                ("uns", "feature_matrices", "morphology"): updated_metadata,
            },
            obs_identity=adata.obs.loc[selected, ["region", "instance_id"]],
            fill_values={("obsm", "morphology"): np.nan},
            overwrite=True,
        )
    """
    paths = _validate_regional_request(components, fill_values=fill_values, overwrite=overwrite)
    # overwrite only concerns the store, where the writer checks it: a component
    # present only in memory is replaced without it, as for unbacked SpatialData.
    sparse_chunks = _validate_sparse_chunks(sparse_chunks)
    dense_chunks = _validate_dense_chunks(dense_chunks)
    table, group = _component_update_destination(sdata, table_name=table_name)
    spatialdata_attrs = table.uns.get(TableModel.ATTRS_KEY)
    if not isinstance(spatialdata_attrs, Mapping):
        raise ValueError("Regional updates require a SpatialData-annotated table.")
    _validate_spatialdata_attrs_unchanged(spatialdata_attrs, components)
    for path in paths:
        # Check in-memory parents; their values are not the merge source for a
        # backed update.
        _memory_component(table, path)

    if group is not None:
        # Backed SpatialData: group is the destination table in the Zarr store.
        # Installation assigns the complete matrix by row position, so even
        # observations outside the submitted regions must match storage.
        _check_in_memory_versus_storage_axes(
            table=table,
            group=group,
            indices={"obs": table.obs.index},
            stored_new_raw_var=None,
        )
    else:
        # Unbacked SpatialData: use the attached table's observations because
        # there is no backing store from which to read the destination identities.
        table_row_positions = _regional_row_positions(table.obs, spatialdata_attrs, obs_identity)
        replacements = dict(components)
        for path in paths:
            if path[0] != "obsm":
                continue
            existing = None
            if path[1] in table.obsm:
                existing = table.obsm[path[1]]
                _matrix_format(existing, label=f"Attached component {path!r}")
            merged = _prepare_regional_matrix(
                path,
                components[path],
                existing=existing,
                table_row_positions=table_row_positions,
                n_obs=table.n_obs,
                fill_values=fill_values,
                sparse_chunks=sparse_chunks,
                dense_chunks=dense_chunks,
            )
            if _in_memory_matrix(components[path]) and (existing is None or _in_memory_matrix(existing)):
                # Computing reads nothing from storage. A lazy merge would build on the
                # attached matrix, so repeated updates would chain merges that keep the
                # supplied values of every earlier update in memory.
                merged = _computed_matrix(merged, _matrix_format(components[path], label=f"Component {path!r}"))
            replacements[path] = merged
        # Unlike full updates in _update_table_components(), we do not call
        # _validate_component_values_against_memory() here: regional preparation
        # already validates identities and matrix compatibility, and SpatialData
        # annotation protection ran above.

    previous = {slot: getattr(table, f"_{slot}") for slot in {path[0] for path in paths}}
    try:
        if group is None:
            updates = _prepare_memory_updates(table, replacements, (), new_raw_var=None)
            _install_memory_updates(table, updates)
        else:
            with _write_table_components_by_region_operation(
                sdata.path,
                table_name=table_name,
                components=components,
                obs_identity=obs_identity,
                fill_values=fill_values,
                sparse_chunks=sparse_chunks,
                dense_chunks=dense_chunks,
                overwrite=overwrite,
            ) as published:
                # Serialization is complete (same pattern as in _update_table_components()).
                # Reopen requested components from permanent paths and attach them inside
                # _write_table_operation()'s rollback window, kept open by the regional operation.
                # Its nested _publish_staged_paths() context retains disk backups until
                # this with-body and metadata consolidation succeed. On failure, that
                # context restores disk components; the except block below restores
                # the previous in-memory slot objects.
                reopened = {path: _read_anndata_element(published, path, mode="lazy") for path in paths}
                updates = _prepare_memory_updates(table, reopened, (), new_raw_var=None)
                _install_memory_updates(table, updates)
    except BaseException:
        for slot, value in previous.items():
            setattr(table, f"_{slot}", value)
        raise
    return sdata


def _in_memory_matrix(value: object) -> bool:
    """Return whether a matrix is a NumPy array or a SciPy CSR/CSC matrix, whose computation reads no storage.

    Dask arrays count as possibly storage-backed, as their sources cannot be
    told apart in general, and so do Zarr arrays, sparse dataset handles and
    memory-mapped arrays.
    """
    if isinstance(value, np.ndarray):
        return not isinstance(value, np.memmap)
    return sparse.issparse(value) and value.format in {"csr", "csc"}


def _computed_matrix(merged: da.Array, matrix_format: str) -> np.ndarray | sparse.spmatrix | sparse.sparray:
    """Compute a lazy merge into a NumPy array, or a SciPy matrix of the merge's sparse format."""
    result = merged.compute()
    # Dask joins sparse blocks with scipy.sparse.vstack or hstack, which may return another format.
    return result if matrix_format == "dense" else result.asformat(matrix_format)

import numpy as np
import pandas as pd
from loguru import logger as log
from pandas.testing import assert_index_equal
from spatialdata import SpatialData
from spatialdata.models import TableModel

from harpy.table._table import ProcessTable, _load_into_memory
from harpy.table.cell_clustering._utils import _get_mapping
from harpy.table.io._add_table import add_table
from harpy.utils._keys import _CELLSIZE_KEY, _RAW_COUNTS_KEY, ClusteringKey


def weighted_channel_expression(
    sdata: SpatialData,
    cell_clustering_table_name: str,
    table_name_pixel_cluster_intensity: str,
    output_table_name: str,
    clustering_key: ClusteringKey = ClusteringKey._METACLUSTERING_KEY,
    instance_size_key: str = _CELLSIZE_KEY,
    raw_counts_key: str = _RAW_COUNTS_KEY,
    overwrite: bool = False,
    # specify whether the metaclustering or SOM clustering labels element of pixel clustering results was used as input for harpy.tb.flowsom, i.e. key that was used for pixel clustering
) -> SpatialData:
    """
    Calculation of weighted channel expression in the context of cell clustering.

    Calculates the average channel expression (via `table_name_pixel_cluster_intensity`) for each cell weighted by pixel SOM/META cluster count (via `cell_clustering_table_name`).
    Values are normalized by the size of the cell.

    Average marker expression for each cell weighted by pixel cluster count is added to `sdata.tables[output_table_name].obs`.
    Mean over the obtained cell clusters (both SOM and meta clusters) of the average marker expression for each cell weighted by pixel cluster count is added to `sdata.tables[output_table_name].uns`.

    This function should be run after running `harpy.tb.flowsom` and `harpy.tb.cluster_intensity`.

    Parameters
    ----------
    sdata
        The input SpatialData object containing the necessary data tables.
    cell_clustering_table_name
        The name of the table element in `sdata` where FlowSOM cell clustering results are stored (obtained via 'harpy.tb.flowsom').
        This table element should contain the cell cluster labels derived from the FlowSOM clustering algorithm and the non-normalized pixel cluster counts in `.layers[raw_counts_key]`, as obtained after running `harpy.tb.flowsom`.
    table_name_pixel_cluster_intensity
        The name of the table element in `sdata` containing pixel cluster intensity values as obtained by running `harpy.tb.cluster_intensity`.
        These intensities are used to calculate the weighted expression of each channel for the cell clusters.
    output_table_name
        The name of the output table element in `sdata` where the results of the weighted channel expression computation will be stored.
    clustering_key
        Specifies the key that was used for pixel clustering, indicating whether metaclustering or SOM clustering labels were used as input for flowsom cell clustering (`harpy.tb.flowsom`).
    instance_size_key
        The key in the `.obs` attribute of the :class:`~anndata.AnnData` table at slot 'cell_clustering_table_name' that holds the size of the instances.
    raw_counts_key
        The name of the :class:`~anndata.AnnData` layer, at slot 'cell_clustering_table_name' of `sdata`, where the non-preprocessed counts are stored, see :func:`~harpy.tb.flowsom`.
    overwrite
        If True, overwrites any existing data in the `output_table_name` if it already exists.

    Returns
    -------
    The updated `sdata` object with the results of the weighted channel expression added to the specified `output_table_name`.

    Notes
    -----
    The function loads both tables into memory: the matrices of a lazy or storage-backed table, such as one
    that Harpy attaches after writing to a backed `SpatialData`, are read in full.

    See Also
    --------
    harpy.tb.cell_clustering_preprocess : prepares data for cell clustering.
    harpy.tb.flowsom : flowsom cell clustering
    harpy.tb.cluster_intensity : calculates average intensity SOM/meta cluster (pixel clusters).
    """
    # subset over all labels elements in 'cell_clustering_table_name'
    _labels_name = sdata[cell_clustering_table_name].uns[TableModel.ATTRS_KEY][
        TableModel.REGION_KEY
    ]  # this is always a list
    process_table_clustering = ProcessTable(
        sdata, labels_name=_labels_name, table_name=cell_clustering_table_name
    )  # get all of the labels elements, to keep API not too complex, do not allow subsetting labels elements
    adata_cell_clustering = _load_into_memory(process_table_clustering._get_adata(), cell_clustering_table_name)
    missing_keys = [
        key
        for key in [ClusteringKey._CLUSTERING_KEY.value, ClusteringKey._METACLUSTERING_KEY.value]
        if key not in adata_cell_clustering.obs
    ]
    assert not missing_keys, (
        "Please first run 'harpy.tb.flosom' before running this function. "
        f"Missing keys in '.obs' of table element '{cell_clustering_table_name}' are: {', '.join(missing_keys)}."
    )
    index_columns = adata_cell_clustering.to_df().columns.astype(int)
    index_columns.name = None

    cell_counts_matrix = adata_cell_clustering.layers[raw_counts_key]

    process_table_intensity = ProcessTable(sdata, labels_name=None, table_name=table_name_pixel_cluster_intensity)
    adata_cluster_intensity = _load_into_memory(
        process_table_intensity._get_adata(), table_name_pixel_cluster_intensity
    )

    if clustering_key.value == ClusteringKey._METACLUSTERING_KEY.value:
        df_intensity = adata_cluster_intensity.uns[clustering_key.value].copy()
        df_intensity = df_intensity.set_index(clustering_key.value)
        df_intensity.index = df_intensity.index.astype(int)
    elif clustering_key.value == ClusteringKey._CLUSTERING_KEY.value:
        df_intensity = adata_cluster_intensity.to_df().copy()
        df_intensity[clustering_key.value] = adata_cluster_intensity.obs[process_table_intensity.instance_key]
        df_intensity = df_intensity.set_index(clustering_key.value)
    else:
        raise ValueError(
            f"'clustering_key' should either be {ClusteringKey._METACLUSTERING_KEY} or {ClusteringKey._CLUSTERING_KEY}."
        )

    assert df_intensity.shape[0] == cell_counts_matrix.shape[1], (
        f"Average intensities for {clustering_key} provided via table '{table_name_pixel_cluster_intensity}' should contain as many rows as there are columns in table '{cell_clustering_table_name}'."
    )
    df_intensity.index.name = None
    assert_index_equal(df_intensity.index.sort_values(), index_columns.sort_values())
    df_intensity = df_intensity.reindex(index_columns)

    data = np.matmul(cell_counts_matrix, df_intensity.values) / adata_cell_clustering.obs[
        instance_size_key
    ].values.reshape(-1, 1)
    df = pd.DataFrame(data)
    df.columns = adata_cluster_intensity.var_names
    df.index = adata_cell_clustering.obs_names

    _keys = [ClusteringKey._CLUSTERING_KEY.value, ClusteringKey._METACLUSTERING_KEY.value]

    mapping = _get_mapping(adata_cell_clustering, keys=_keys)

    for _key in _keys:
        df_cluster_mean = df.assign(cluster=adata_cell_clustering.obs[_key]).groupby("cluster", observed=False).mean()
        df_cluster_mean.index.name = _key
        if _key == ClusteringKey._CLUSTERING_KEY.value:
            # add the mapping of clusters to metaclusters to the df_cluster_mean dataframe
            df_cluster_mean = pd.merge(df_cluster_mean, mapping, how="left", left_index=True, right_index=True)
        _uns_name = f"{_key}_{adata_cluster_intensity.var_names.name}"
        log.info(
            f"Adding mean over obtained cell clusters '({_key})' of the average marker expression for each cell weighted by pixel cluster count to '.uns[ '{_uns_name}' ]' of table element '{output_table_name}'"
        )
        adata_cell_clustering.uns[_uns_name] = df_cluster_mean

    log.info(
        f"Adding average marker expression for each cell weighted by pixel cluster count to '.obs' of table element '{output_table_name}'"
    )
    adata_cell_clustering.obs = pd.concat([adata_cell_clustering.obs, df], axis=1)

    sdata = add_table(
        sdata,
        adata=adata_cell_clustering,
        output_table_name=output_table_name,
        region=process_table_clustering.labels_name,
        instance_key=process_table_clustering.instance_key,
        region_key=process_table_clustering.region_key,
        overwrite=overwrite,
    )

    return sdata

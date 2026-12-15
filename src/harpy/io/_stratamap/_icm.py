"""
Read the clusters and UMAP that DRAGEN computed for a StrataMap sample.

They are in the archive ``<prefix>_ICM.tar.gz``, which is an import package for Illumina Connected
Multiomics (ICM).

For the cell-binned and for the grid-binned counts, DRAGEN filters the cells or bins, then
normalizes the counts and runs a PCA, Leiden clustering and a UMAP of the cells or bins it kept.
The filter keeps those with more than ``effective_umi_threshold`` UMIs and less than
``mt_threshold`` % mitochondrial UMIs. The others have no cluster and no UMAP position.

The archive names its files after DRAGEN's count folders ``<prefix>_<name>/``, not after the
tables that `stratamap()` makes of them. For each clustered folder (``<name>`` is ``cell_binned``
or ``grid_binned_<N>um``), it holds:

- ``<prefix>_<name>_clustered.row.annotation``: a TSV with the columns ``Cell symbol`` (the
  barcode), ``Leiden`` (the cluster, an integer from 0), ``UMAP1`` and ``UMAP2``. It has one row
  per cell or bin that passed the filter, sorted by barcode as text, not in the order of
  ``barcodes.tsv.gz``;
- ``<prefix>_<name>_tertiary_args.json``: the parameters of the filter, clustering and UMAP.

The archive is one gzip stream, so a file in it can only be reached by decompressing all files
before it. These include a copy of the registered OME-TIFF, which makes up most of the archive
(several GB).
"""

import io
import json
import tarfile
from pathlib import Path, PurePosixPath

import anndata as ad
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv

_CLUSTERS_SUFFIX = "_clustered.row.annotation"
_ARGS_SUFFIX = "_tertiary_args.json"
# Prefixed with 'dragen', so that the tables can also hold clusters and UMAPs of our own.
_DRAGEN_LEIDEN_KEY = "dragen_leiden"
_DRAGEN_UMAP_KEY = "X_dragen_umap"
_DRAGEN_UNS_KEY = "dragen"


def read_icm_clusters(path: Path, prefix: str, names: list[str]) -> dict[str, tuple[pd.DataFrame, dict]]:
    """
    Read DRAGEN's clusters and UMAP of some count folders from the ICM archive `path`.

    The count folders are ``<prefix>_<name>/``, for each DRAGEN name in `names` (e.g.
    ``cell_binned``, not the table name ``cell``).

    Returns for each name its ``clustered.row.annotation``, indexed by barcode, and its
    ``tertiary_args.json``.
    """
    wanted = {  # file name in the archive -> (name, suffix)
        f"{prefix}_{name}{suffix}": (name, suffix) for name in names for suffix in (_CLUSTERS_SUFFIX, _ARGS_SUFFIX)
    }
    contents = {}  # (name, suffix) -> bytes
    # Read the archive as a stream ("r|gz"), in one pass. Looking files up by name (getmember)
    # would scan the whole archive first, and decompress it again from the start for each file.
    with tarfile.open(path, mode="r|gz") as tar:
        for member in tar:
            key = wanted.get(PurePosixPath(member.name).name)
            if key is not None and member.isfile():
                contents[key] = tar.extractfile(member).read()
                if len(contents) == len(wanted):
                    break
    missing = [file_name for file_name, key in wanted.items() if key not in contents]
    if missing:
        raise FileNotFoundError(f"Missing {missing} in {path}")
    return {
        name: (
            _parse_clusters(contents[name, _CLUSTERS_SUFFIX], f"{prefix}_{name}{_CLUSTERS_SUFFIX}"),
            json.loads(contents[name, _ARGS_SUFFIX]),
        )
        for name in names
    }


def _parse_clusters(data: bytes, name: str) -> pd.DataFrame:
    """Parse a ``clustered.row.annotation`` TSV into columns Leiden, UMAP1, UMAP2 by barcode."""
    column_types = {
        "Cell symbol": pa.string(),
        "Leiden": pa.int32(),
        "UMAP1": pa.float64(),
        "UMAP2": pa.float64(),
    }
    clusters = (
        pacsv.read_csv(
            io.BytesIO(data),
            parse_options=pacsv.ParseOptions(delimiter="\t", quote_char=False),
            convert_options=pacsv.ConvertOptions(column_types=column_types, include_columns=list(column_types)),
        )
        .to_pandas()
        .set_index("Cell symbol")
    )
    if not clusters.index.is_unique:
        raise ValueError(f"The barcodes in {name} are not unique")
    return clusters


def add_clusters(adata: ad.AnnData, clusters: pd.DataFrame, args: dict) -> None:
    """
    Add DRAGEN's clusters and UMAP of the cells or bins of `adata` to `adata`.

    `clusters` and `args` are as read by `read_icm_clusters`. They go to ``.obs["dragen_leiden"]``,
    ``.obsm["X_dragen_umap"]`` and ``.uns["dragen"]["tertiary_args"]``.

    The clusters are the categories "0", "1", ... in numerical order. The cells or bins that
    DRAGEN filtered out have a missing cluster and a UMAP position of NaN.
    """
    rows = adata.obs_names.get_indexer(clusters.index)
    if (rows < 0).any():
        raise ValueError(f"{np.count_nonzero(rows < 0)} of the barcodes clustered by DRAGEN are not in the table")
    cluster_ids, codes = np.unique(clusters["Leiden"].to_numpy(), return_inverse=True)
    leiden = np.full(adata.n_obs, -1)  # code -1 is a missing category
    leiden[rows] = codes
    adata.obs[_DRAGEN_LEIDEN_KEY] = pd.Categorical.from_codes(leiden, categories=cluster_ids.astype(str))
    umap = np.full((adata.n_obs, 2), np.nan)
    umap[rows] = clusters[["UMAP1", "UMAP2"]].to_numpy()
    adata.obsm[_DRAGEN_UMAP_KEY] = umap
    adata.uns[_DRAGEN_UNS_KEY] = {"tertiary_args": args}

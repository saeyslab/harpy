"""Tests of `harpy.io._stratamap._icm`: DRAGEN's clusters and UMAP in the ICM archive."""

import json

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from harpy._tests.test_io.test_stratamap.synthetic import write_icm
from harpy.io._stratamap._icm import add_clusters, read_icm_clusters

PREFIX = "P"
FOLDER = f"{PREFIX}_ICM"
# The real files have no "Extra" column; it shows that only the needed columns are read.
CELL_CLUSTERS = "Cell symbol\tLeiden\tUMAP1\tUMAP2\tExtra\ncell10:1:1\t1\t0.5\t-1.25\tx\ncell2:2:2\t0\t3.0\t4.0\ty\n"
BIN_CLUSTERS = "Cell symbol\tLeiden\tUMAP1\tUMAP2\nbin8:4:4\t0\t1.0\t2.0\n"


def _archive(tmp_path, members: dict[str, str]):
    path = tmp_path / f"{PREFIX}_ICM.tar.gz"
    write_icm(path, FOLDER, {f"{FOLDER}/{name}": data.encode() for name, data in members.items()})
    return path


def _members(**extra):
    return {
        "P_registered.ome.tiff": "not a TIFF",
        "P_cell_binned_clustered.row.annotation": CELL_CLUSTERS,
        "P_cell_binned_tertiary_args.json": json.dumps({"n_pcs": 50}),
        "P_grid_binned_8um_clustered.row.annotation": BIN_CLUSTERS,
        "P_grid_binned_8um_tertiary_args.json": json.dumps({"n_pcs": 30}),
        **extra,
    }


def test_read_icm_clusters(tmp_path):
    path = _archive(tmp_path, _members())
    clusters = read_icm_clusters(path, PREFIX, ["cell_binned", "grid_binned_8um"])
    assert list(clusters) == ["cell_binned", "grid_binned_8um"]
    cells, args = clusters["cell_binned"]
    assert list(cells.index) == ["cell10:1:1", "cell2:2:2"]
    assert list(cells.columns) == ["Leiden", "UMAP1", "UMAP2"]
    np.testing.assert_array_equal(cells["Leiden"], [1, 0])
    np.testing.assert_array_equal(cells[["UMAP1", "UMAP2"]], [[0.5, -1.25], [3.0, 4.0]])
    assert args == {"n_pcs": 50}
    assert clusters["grid_binned_8um"][1] == {"n_pcs": 30}


def test_read_icm_clusters_of_some_tables(tmp_path):
    path = _archive(tmp_path, _members())
    assert list(read_icm_clusters(path, PREFIX, ["grid_binned_8um"])) == ["grid_binned_8um"]


def test_read_icm_clusters_missing(tmp_path):
    members = _members()
    del members["P_grid_binned_8um_tertiary_args.json"]
    path = _archive(tmp_path, members)
    with pytest.raises(FileNotFoundError, match="P_grid_binned_8um_tertiary_args.json"):
        read_icm_clusters(path, PREFIX, ["cell_binned", "grid_binned_8um"])


def test_read_icm_clusters_duplicate_barcodes(tmp_path):
    members = _members()
    members["P_grid_binned_8um_clustered.row.annotation"] = BIN_CLUSTERS + "bin8:4:4\t1\t0\t0\n"
    path = _archive(tmp_path, members)
    with pytest.raises(ValueError, match="are not unique"):
        read_icm_clusters(path, PREFIX, ["grid_binned_8um"])


def _clusters(barcodes, leiden) -> pd.DataFrame:
    n = len(barcodes)
    return pd.DataFrame(
        {"Leiden": leiden, "UMAP1": np.arange(n, dtype=float), "UMAP2": -np.arange(n, dtype=float)},
        index=pd.Index(barcodes, name="Cell symbol"),
    )


def test_add_clusters():
    adata = ad.AnnData(obs=pd.DataFrame(index=[f"bin8:{i}:0" for i in range(13)]))
    # 12 of the 13 bins are clustered, into clusters 0, ..., 11, listed in reverse order.
    barcodes = [f"bin8:{i}:0" for i in range(12, 0, -1)]
    add_clusters(adata, _clusters(barcodes, np.arange(12)), {"n_pcs": 50})

    leiden = adata.obs["dragen_leiden"]
    assert list(leiden.cat.categories) == [str(i) for i in range(12)]  # in numeric order
    assert pd.isna(leiden.iloc[0])
    assert list(leiden.iloc[1:]) == [str(i) for i in range(11, -1, -1)]
    umap = adata.obsm["X_dragen_umap"]
    assert np.isnan(umap[0]).all()
    np.testing.assert_array_equal(umap[1:, 0], np.arange(11, -1, -1))
    np.testing.assert_array_equal(umap[1:, 1], -np.arange(11, -1, -1))
    assert adata.uns["dragen"] == {"tertiary_args": {"n_pcs": 50}}


def test_add_clusters_of_unknown_barcodes():
    adata = ad.AnnData(obs=pd.DataFrame(index=["cell1:0:0", "cell2:0:0"]))
    with pytest.raises(ValueError, match="1 of the barcodes clustered by DRAGEN are not in"):
        add_clusters(adata, _clusters(["cell1:0:0", "cell3:0:0"], [0, 1]), {})

"""Tests of `harpy.io._stratamap._counts`: reading DRAGEN matrix folders and the spot-to-cell key."""

import gzip

import numpy as np
import pandas as pd
import pytest

from harpy.io._stratamap._counts import parse_cell_ids, read_cell_key, read_counts

BARCODES = ["SBC:10.5:20.25", "SBC:11:30", "SBC:12.125:40"]
FEATURES = [
    "ENSG01\tA\tGene Expression",
    "ENSG02\tU6\tGene Expression",
    "ENSG03\tU6\tGene Expression",
    "ENSG04\tSNORD116-1\tGene Expression",
]
HEADER = "%%MatrixMarket matrix coordinate integer general\n%\n"
# genes x barcodes, 1-based
MATRIX = HEADER + "4 3 4\n1 1 2\n3 1 1\n2 2 5\n4 3 1\n"


def _write_gz(path, text: str) -> None:
    with gzip.open(path, "wt") as f:
        f.write(text)


def _write_folder(folder, barcodes=BARCODES, features=FEATURES, matrix=MATRIX):
    folder.mkdir()
    _write_gz(folder / "barcodes.tsv.gz", "".join(f"{b}\n" for b in barcodes))
    _write_gz(folder / "features.tsv.gz", "".join(f"{f}\n" for f in features))
    _write_gz(folder / "matrix.mtx.gz", matrix)
    return folder


def test_read_counts(tmp_path):
    adata = read_counts(_write_folder(tmp_path / "x_raw"))
    assert list(adata.obs_names) == BARCODES
    # The barcodes are '<tag>:<y>:<x>'.
    np.testing.assert_array_equal(adata.obsm["spatial"], [[20.25, 10.5], [30, 11], [40, 12.125]])
    assert adata.X.dtype == np.int32  # so that sums over the counts are exact
    np.testing.assert_array_equal(adata.X.toarray(), [[2, 0, 1, 0], [0, 5, 0, 0], [0, 0, 0, 1]])
    assert list(adata.var_names) == ["A", "U6", "U6~1", "SNORD116-1"]
    assert list(adata.var["gene_ids"]) == ["ENSG01", "ENSG02", "ENSG03", "ENSG04"]
    assert isinstance(adata.var["feature_types"].dtype, pd.CategoricalDtype)


@pytest.mark.parametrize(
    "files, match",
    [
        ({"barcodes": ["SBC:10.5", "SBC:11:30", "SBC:12:40"]}, "of the form '<tag>:<y>:<x>'"),
        pytest.param(
            {"barcodes": ["SBC:1:1", "SBC:1:1", "SBC:2:2"]},
            "are not unique",
            marks=pytest.mark.filterwarnings("ignore:Observation names are not unique"),
        ),
        ({"matrix": "%%MatrixMarket matrix array integer general\n4 3\n"}, "not a MatrixMarket"),
        (
            {"matrix": MATRIX.replace("coordinate integer", "coordinate real")},
            "does not hold integer counts",
        ),
        ({"matrix": HEADER + "4 2 1\n1 1 2\n"}, r"is 4 x 2, expected 4 x 3"),
        ({"matrix": HEADER + "4 3 5\n1 1 2\n3 1 1\n2 2 5\n4 3 1\n"}, "the header says 5"),
    ],
    ids=["barcode_format", "duplicate_barcodes", "not_coordinate", "not_integer", "shape", "nnz"],
)
def test_read_counts_errors(tmp_path, files, match):
    with pytest.raises(ValueError, match=match):
        read_counts(_write_folder(tmp_path / "x_raw", **files))


def test_parse_cell_ids():
    ids = parse_cell_ids(pd.Index(["cell2:1:2", "cell100:3:4", "cell10:5:6"]))
    assert ids.dtype == np.uint32
    np.testing.assert_array_equal(ids, [2, 100, 10])


@pytest.mark.parametrize("barcode", ["bin8:1:2", "cellX:1:2", "cell12"])
def test_parse_cell_ids_errors(barcode):
    with pytest.raises(ValueError, match="cell<ID>"):
        parse_cell_ids(pd.Index(["cell1:1:1", barcode]))


SPOTS = pd.Index(["SBC:1:1", "SBC:2:2", "SBC:3:3", "SBC:4:4"])


def _write_key(folder, rows: list[str]):
    folder.mkdir()
    _write_gz(folder / "cellbin_raw_key.csv.gz", "cell_tag,barcode\n" + "".join(rows))
    return folder


def test_read_cell_key(tmp_path):
    folder = _write_key(
        tmp_path / "x_cell_binned",
        ["cell10:5:5,SBC:1:1\n", "cell2:6:6,SBC:3:3\n", "cell10:5:5,SBC:2:2\n"],
    )
    cell_ids = read_cell_key(folder, SPOTS)
    assert cell_ids.dtype == np.uint32
    np.testing.assert_array_equal(cell_ids, [10, 10, 2, 0])


def test_read_cell_key_unknown_spot(tmp_path):
    folder = _write_key(tmp_path / "x_cell_binned", ["cell10:5:5,SBC:1:1\n", "cell2:6:6,SBC:9:9\n"])
    with pytest.raises(ValueError, match="1 spots in .* are not among the spot barcodes"):
        read_cell_key(folder, SPOTS)


def test_read_cell_key_spot_in_two_cells(tmp_path):
    folder = _write_key(tmp_path / "x_cell_binned", ["cell10:5:5,SBC:1:1\n", "cell2:6:6,SBC:1:1\n"])
    with pytest.raises(ValueError, match="assigns some spots to more than one cell"):
        read_cell_key(folder, SPOTS)

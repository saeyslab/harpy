"""
Read the counts of a StrataMap experiment.

The counts are in the DRAGEN folders ``<prefix>_raw/`` (spots), ``<prefix>_cell_binned/`` (cells)
and ``<prefix>_grid_binned_<N>um/`` (N µm bins).

The three gzipped files are parsed with pyarrow, which is much faster than ``scipy.io.mmread``
for a large ``matrix.mtx.gz``. The matrix is stored as genes x barcodes and is transposed into
an AnnData table of barcodes x genes.

Barcodes have the form ``<tag>:<y>:<x>`` in slide µm: the first number is the vertical coordinate.
They are ``SBC:<y>:<x>`` for spots, ``cell<ID>:<y>:<x>`` for cells and ``bin<N>:<y>:<x>`` for bins.
"""

import gzip
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
from scipy import sparse

_BARCODES_FILE = "barcodes.tsv.gz"
_FEATURES_FILE = "features.tsv.gz"
_MATRIX_FILE = "matrix.mtx.gz"
_CELL_KEY_FILE = "cellbin_raw_key.csv.gz"


def _read_tsv_gz(path: Path, column_names: list[str]) -> pa.Table:
    """Read a gzipped TSV file without header as string columns."""
    return pacsv.read_csv(
        path,
        read_options=pacsv.ReadOptions(column_names=column_names),
        parse_options=pacsv.ParseOptions(delimiter="\t", quote_char=False),
        convert_options=pacsv.ConvertOptions(column_types=dict.fromkeys(column_names, pa.string())),
    )


def _read_matrix(path: Path, shape: tuple[int, int]) -> sparse.csc_matrix:
    """
    Read a gzipped MatrixMarket file of genes x barcodes (1-based indices).

    Returns a CSC matrix of barcodes x genes with int32 counts. `shape` is (n_barcodes, n_genes).

    The counts stay integers, as in the file, so that sums over them are exact.
    """
    with gzip.open(path, "rt") as f:
        header = []
        for line in f:
            header.append(line)
            if not line.startswith("%"):
                break
    if not header[0].startswith("%%MatrixMarket matrix coordinate"):
        raise ValueError(f"{path} is not a MatrixMarket coordinate file")
    if header[0].split()[3:4] != ["integer"]:
        raise ValueError(f"{path} does not hold integer counts: {header[0].strip()}")
    n_genes, n_barcodes, nnz = (int(v) for v in header[-1].split())
    if (n_barcodes, n_genes) != shape:
        raise ValueError(f"{path} is {n_genes} x {n_barcodes}, expected {shape[1]} x {shape[0]}")

    entries = pacsv.read_csv(
        path,
        read_options=pacsv.ReadOptions(
            column_names=["gene", "barcode", "count"],
            skip_rows=len(header),
            block_size=1 << 26,  # 2^26 = 64 MB
        ),
        parse_options=pacsv.ParseOptions(delimiter=" "),
        convert_options=pacsv.ConvertOptions(
            column_types={"gene": pa.int32(), "barcode": pa.int32(), "count": pa.int32()}
        ),
    )
    if entries.num_rows != nnz:
        raise ValueError(f"{path} has {entries.num_rows} entries, the header says {nnz}")
    gene = entries.column("gene").to_numpy() - 1
    barcode = entries.column("barcode").to_numpy() - 1
    count = entries.column("count").to_numpy()
    return sparse.csc_matrix((count, (barcode, gene)), shape=shape)


def read_counts(folder: Path) -> ad.AnnData:
    """
    Read the counts in a DRAGEN matrix folder, e.g. '<prefix>_raw/', into an AnnData object.

    The barcodes are the obs names, and their positions (x, y) in slide µm are in
    ``.obsm["spatial"]``. The gene symbols are the var names, with ``~<n>`` appended to the
    duplicates (``U6``, ``U6~1``, ``U6~2``, ...), and the unique gene ids are in ``.var["gene_ids"]``.
    """
    barcodes = _read_tsv_gz(folder / _BARCODES_FILE, ["barcode"]).column("barcode")
    parts = pc.split_pattern(barcodes, ":")
    if not pc.all(pc.equal(pc.list_value_length(parts), 3)).as_py():
        raise ValueError(f"Expected barcodes of the form '<tag>:<y>:<x>' in {folder}")
    y = pc.cast(pc.list_element(parts, 1), pa.float64()).to_numpy()
    x = pc.cast(pc.list_element(parts, 2), pa.float64()).to_numpy()

    features = _read_tsv_gz(folder / _FEATURES_FILE, ["gene_ids", "gene_symbol", "feature_types"]).to_pandas()
    var = features[["gene_ids", "feature_types"]].astype({"feature_types": "category"})
    # The gene symbols are not unique (only the gene_ids are), so suffix the duplicates like
    # var_names_make_unique() does, but with "~" instead of "-": a second "U6" becomes "U6~1" for example.
    # Many symbols end in "-<n>" themselves (e.g. "SNORD116-1" ... "SNORD116-30" in hg38), so "-"
    # would make the suffixes ambiguous. Gene symbols normally contain no "~": none of the human
    # and mouse symbols in the reference genomes we checked does.
    var.index = ad.utils.make_index_unique(pd.Index(features["gene_symbol"].to_numpy()), join="~")

    adata = ad.AnnData(
        X=_read_matrix(folder / _MATRIX_FILE, shape=(len(barcodes), len(var))),
        obs=pd.DataFrame(index=pd.Index(barcodes.to_numpy())),
        var=var,
    )
    if not adata.obs_names.is_unique:
        raise ValueError(f"The barcodes in {folder} are not unique")
    adata.obsm["spatial"] = np.column_stack([x, y])
    return adata


def parse_cell_ids(barcodes: pd.Index | pa.Array | pa.ChunkedArray) -> np.ndarray:
    """
    Return the cell ids of cell barcodes 'cell<ID>:<y>:<x>', as uint32.

    The ids are the ``cell_id`` of the contour CSVs.
    """
    ids = pc.struct_field(pc.extract_regex(pa.array(barcodes), r"^cell(?P<id>[0-9]+):"), "id")
    if ids.null_count > 0:
        raise ValueError("Expected cell barcodes of the form 'cell<ID>:<y>:<x>'")
    return pc.cast(ids, pa.uint32()).to_numpy()


def read_cell_key(cell_dir: Path, spot_barcodes: pd.Index) -> np.ndarray:
    """
    Read DRAGEN's assignment of spots to cells, in '<prefix>_cell_binned/cellbin_raw_key.csv.gz'.

    Returns the cell id of each spot in `spot_barcodes`, or 0 for spots that are in no cell.
    Aggregating the spot counts over this assignment gives exactly the cell-binned counts.

    The cellbin_raw_key.csv.gz file looks like this:

        cell_tag,barcode
        cell12:1503:2210,SBC:1500.25:2208.731
        cell7:1498:2240,SBC:1500.262:2243.05
        cell31:1506:2187,SBC:1500.27:2186.904
        ...
    """
    path = cell_dir / _CELL_KEY_FILE
    key = pacsv.read_csv(
        path,
        convert_options=pacsv.ConvertOptions(column_types={"cell_tag": pa.string(), "barcode": pa.string()}),
    )
    spot = pc.index_in(key.column("barcode"), value_set=pa.array(spot_barcodes))
    if spot.null_count > 0:
        raise ValueError(f"{spot.null_count} spots in {path} are not among the spot barcodes")
    spot = spot.to_numpy()
    if np.bincount(spot, minlength=len(spot_barcodes)).max() > 1:
        raise ValueError(f"{path} assigns some spots to more than one cell")

    # The key has one row per spot in a cell (millions in a whole sample), but only one distinct
    # cell tag per cell, so each tag repeats as often as its cell has spots (~100). Running the
    # regex in parse_cell_ids on every row would be wasteful. Instead, dictionary-encode the column:
    # this splits it into `dictionary` (each distinct tag once) and `indices` (per row, the position
    # of its tag in `dictionary`). We parse only the dictionary into cell ids, then index that
    # small array with `indices` to get the cell id of every row. Finally we scatter those ids to the
    # positions of the rows' spots in `spot_barcodes`; spots in no cell keep id 0.
    cell_tags = pc.dictionary_encode(key.column("cell_tag").combine_chunks())
    cell_ids = np.zeros(len(spot_barcodes), dtype=np.uint32)
    cell_ids[spot] = parse_cell_ids(cell_tags.dictionary)[cell_tags.indices.to_numpy()]
    return cell_ids

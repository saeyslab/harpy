"""
Write a small synthetic StrataMap sample: a DRAGEN output folder with every file that
`harpy.io.stratamap()` reads, in the formats of DRAGEN's StrataMap output, together with the
ground truth that the reader must recover from it.

The sample covers 64 x 56 µm of a slide. Its geometry is chosen so that mistakes show:

- the images do not start at the slide origin, but at (3366.55, 3000.99) µm as in a real sample,
  so a missing translation shows;
- the images are not square, so swapped x and y show;
- the full-resolution image has pixels of 0.172 µm, so its pixels are not aligned to the 1 µm grid.

The counts are consistent, as in DRAGEN: the cell-binned and grid-binned counts are the sums of the
spot counts over DRAGEN's assignment of spots to cells and over the bins. The sample has the
quirks of the real data that the reader must handle:

- duplicate gene symbols (``U6`` three times), and symbols that end in ``-<n>``;
- cell ids whose order as text differs from their numeric order (2, 3, 10, 11, 20, 100), with the
  cell and bin barcodes sorted as text, as in DRAGEN;
- one degenerate cell contour and two degenerate nucleus contours: 0.4 µm wide diamonds around a
  point of the 1 µm grid (0.08 µm²), which are missing from the rasterized labels;
- spots in no cell, and spots assigned to the degenerate cell although they lie outside it;
- cells and bins that DRAGEN filtered out before clustering, and so have no cluster;
- 12 clusters for the 8 µm bins, whose order as text ("10" < "2") differs from their numeric order;
- bin sizes 8 and 16 µm, whose order as text differs from their numeric order;
- an ICM archive in which the clusters come after a copy of the OME-TIFF.

Not written, because the reader does not read them: the bin keys ``bin<N>_raw_key.csv.gz``, the
BAM files, and the other files of the ICM archive.
"""

import dataclasses
import gzip
import io
import json
import tarfile
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd
import shapely
import tifffile

PREFIX = "0000TEST_sample1"
LEFT, TOP = 3366.55, 3000.99  # µm, the top-left corner of the images on the slide
FULL_PIXEL_SIZE = 0.172  # µm, of the full-resolution H&E image
SHAPE_1UM = (56, 64)  # (y, x) of the 1 µm images
FULL_SHAPE = tuple(round(n / FULL_PIXEL_SIZE) for n in SHAPE_1UM)  # (326, 372)
N_PYRAMID_LEVELS = 7  # like DRAGEN's OME-TIFF; the reader reads only the full resolution
CELL_EXPANSION_UM = 5  # in the file name '<prefix>_Expanded_5um_cell_contour_coords.csv'
BIN_SIZES = (8, 16)
SPOT_SPACING = 1.5  # µm, of the jittered lattice of the spots
SPOT_JITTER = 0.25  # µm, so neighbouring spots are at least 1 µm apart

# features.tsv.gz with human and mouse genes. The gene ids are made up.
GENE_IDS = [
    "ENSG00000000001.1",
    "ENSG00000000002.3",
    "ENSG00000000003.1",
    "ENSG00000000004.2",
    "ENSG00000000005.1",
    "ENSMUSG00000000006.15",
    "ENSG00000000007.1",
    "ENSG00000000008.1",
    "ENSMUSG00000000009.6",
]
GENE_SYMBOLS = ["DDX11L1", "U6", "SNORD116-1", "U6", "MT-CO1", "Actb", "SNORD116-2", "U6", "Xkr4"]
# Mean UMI count per spot of each gene.
GENE_MEANS = np.array([0.4, 0.15, 0.05, 0.1, 0.3, 0.5, 0.05, 0.08, 0.2])
MATRIX_HEADER = "%%MatrixMarket matrix coordinate integer general\n%\n"

# Leiden clusters per clustered table.
N_CLUSTERS = {"cell_binned": 3, "grid_binned_8um": 12, "grid_binned_16um": 5}

OME_NS = "http://www.openmicroscopy.org/Schemas/OME/2016-06"
FULL_IMAGE_ID = "Image:RegImage_20x_pyramid"
TISSUE_MASK_ID = "Image:TissueMask_1um"
IMAGE_1UM_ID = "Image:RegImage_1um"


def _octagon(x0: float, y0: float, x1: float, y1: float) -> list[tuple[float, float]]:
    """A rectangle on the 1 µm grid with 0.2 µm corner cuts, like DRAGEN's contours."""
    c = 0.2
    return [
        (x0 + c, y0), (x1 - c, y0), (x1, y0 + c), (x1, y1 - c),
        (x1 - c, y1), (x0 + c, y1), (x0, y1 - c), (x0, y0 + c),
    ]  # fmt: skip


def _diamond(x: float, y: float) -> list[tuple[float, float]]:
    """A degenerate contour: a 0.4 µm wide diamond around a point of the 1 µm grid (0.08 µm²)."""
    r = 0.2
    return [(x - r, y), (x, y - r), (x + r, y), (x, y + r)]


# Cell id -> (cell contour, nucleus contour), in µm from the top-left corner of the images.
# The cells do not overlap, and each nucleus lies inside its cell. hp.im.rasterize clips the
# contours at the borders of its chunks, which start at the rounded top-left corner of all contours
# (here (4, 4) for the cells and (9, 8) for the nuclei). A degenerate contour on a chunk border gets
# pixels in the labels (see test_contour_labels_do_not_depend_on_chunks), so the degenerate contours
# are placed where no border passes for the chunk size of the tests (CHUNKS = 48 in helpers.py).
CONTOURS = {
    2: (_octagon(4, 4, 18, 16), _octagon(9, 8, 13, 12)),
    10: (_octagon(20, 4, 36, 18), _octagon(26, 9, 30, 13)),
    3: (_octagon(40, 6, 58, 20), _octagon(47, 11, 52, 15)),
    100: (_octagon(6, 24, 22, 40), _octagon(12, 30, 16, 34)),
    11: (_octagon(28, 26, 44, 44), _diamond(36, 35)),  # degenerate nucleus
    20: (_diamond(55, 34), _diamond(55, 34)),  # degenerate cell and nucleus
}
N_SPOTS_OF_DEGENERATE_CELL = 2  # the spots nearest to it


@dataclasses.dataclass
class Counts:
    """The content of a DRAGEN matrix folder, such as '<prefix>_raw/'."""

    barcodes: list[str]  # in the order of barcodes.tsv.gz
    xy: np.ndarray  # (x, y) in slide µm, as encoded in the barcodes '<tag>:<y>:<x>'
    X: np.ndarray  # barcodes x genes, dense


@dataclasses.dataclass
class Clusters:
    """DRAGEN's clusters and UMAP of a table, in the ICM archive."""

    table: pd.DataFrame  # clustered.row.annotation: Leiden, UMAP1, UMAP2, indexed by barcode
    args: dict  # tertiary_args.json


@dataclasses.dataclass
class SyntheticSample:
    """A synthetic DRAGEN output folder, and the ground truth that it encodes."""

    path: Path  # the DRAGEN output folder of the sample
    prefix: str
    full_image: np.ndarray  # (y, x, rgb), uint8
    image_1um: np.ndarray  # (y, x, rgb), uint8
    tissue_mask: np.ndarray  # (y, x), 0 / 255
    annotations: dict[str, dict]  # the map annotations of the OME-XML, as the reader decodes them
    tables: dict[str, Counts]  # by DRAGEN folder '<prefix>_<name>/': 'raw', 'cell_binned', ...
    spot_cell: np.ndarray  # DRAGEN's cell id of each spot (row of 'raw'), 0 for none
    cells: dict[int, shapely.Polygon]  # cell contours in slide µm, by cell id
    nuclei: dict[int, shapely.Polygon]  # nucleus contours in slide µm, by cell id
    clusters: dict[str, Clusters]  # by DRAGEN name: 'cell_binned', 'grid_binned_<N>um'

    @property
    def tiff(self) -> Path:
        return self.path / f"{self.prefix}_registered.ome.tiff"

    @property
    def raw_dir(self) -> Path:
        return self.path / f"{self.prefix}_raw"

    @property
    def cell_dir(self) -> Path:
        return self.path / f"{self.prefix}_cell_binned"

    def grid_dir(self, bin_size: int) -> Path:
        return self.path / f"{self.prefix}_grid_binned_{bin_size}um"

    @property
    def cell_contours(self) -> Path:
        return self.path / f"{self.prefix}_Expanded_{CELL_EXPANSION_UM}um_cell_contour_coords.csv"

    @property
    def nucleus_contours(self) -> Path:
        return self.path / f"{self.prefix}_nuclei_contour_coords.csv"

    @property
    def icm(self) -> Path:
        return self.path / f"{self.prefix}_ICM.tar.gz"


def make_sample(root: Path, prefix: str = PREFIX, seed: int = 0) -> SyntheticSample:
    """Write a synthetic DRAGEN output folder ``root / prefix``, and return its ground truth."""
    rng = np.random.default_rng(seed)
    path = root / prefix
    path.mkdir(parents=True)

    full_image = rng.integers(0, 256, (*FULL_SHAPE, 3), dtype=np.uint8)
    image_1um = rng.integers(0, 256, (*SHAPE_1UM, 3), dtype=np.uint8)
    tissue_mask = np.zeros(SHAPE_1UM, dtype=np.uint8)
    tissue_mask[1:55, 2:63] = 255
    annotations = {
        "RegisteringData": {
            "GlobalPos_top": f"{TOP}",
            "GlobalPos_left": f"{LEFT}",
            "SlideID": prefix.split("_")[0],
            "SampleID": prefix,
            "SpalVersion": "2.1.4",
        },
        "ExportMetrics": {"rot_estimate": -0.98, "affine_transformation": [1.0, 0.0, 74.3]},
        "ActivityTrace": {"mask": {"source": "auto", "buffer_size": 0}},
    }
    tiff = path / f"{prefix}_registered.ome.tiff"
    write_ome_tiff(tiff, full_image, image_1um, tissue_mask, annotations)

    def to_slide(vertices: list[tuple[float, float]]) -> list[tuple[float, float]]:
        return [(LEFT + x, TOP + y) for x, y in vertices]

    cells = write_contours(
        path / f"{prefix}_Expanded_{CELL_EXPANSION_UM}um_cell_contour_coords.csv",
        {cell_id: to_slide(cell) for cell_id, (cell, _) in CONTOURS.items()},
    )
    nuclei = write_contours(
        path / f"{prefix}_nuclei_contour_coords.csv",
        {cell_id: to_slide(nucleus) for cell_id, (_, nucleus) in CONTOURS.items()},
    )

    raw = _spots(rng, tissue_mask)
    spot_cell = _assign_spots(raw.xy, cells)
    tables = {"raw": raw, "cell_binned": _cell_counts(raw, spot_cell, cells)}
    for bin_size in BIN_SIZES:
        tables[f"grid_binned_{bin_size}um"] = _bin_counts(raw, bin_size)
    for name, counts in tables.items():
        write_counts(path / f"{prefix}_{name}", counts)
    _write_cell_key(path / f"{prefix}_cell_binned", raw.barcodes, spot_cell, tables["cell_binned"])

    clusters = {name: _clusters(rng, tables[name], n) for name, n in N_CLUSTERS.items()}
    folder = f"{prefix}_ICM"
    members = {f"{folder}/{tiff.name}": tiff.read_bytes()}  # first, as in DRAGEN's archive
    for name, table_clusters in clusters.items():
        members[f"{folder}/{prefix}_{name}_clustered.row.annotation"] = _clusters_tsv(table_clusters.table)
        members[f"{folder}/{prefix}_{name}_tertiary_args.json"] = json.dumps(table_clusters.args, indent=2).encode()
    write_icm(path / f"{prefix}_ICM.tar.gz", folder, members)

    return SyntheticSample(
        path=path,
        prefix=prefix,
        full_image=full_image,
        image_1um=image_1um,
        tissue_mask=tissue_mask,
        annotations=annotations,
        tables=tables,
        spot_cell=spot_cell,
        cells=cells,
        nuclei=nuclei,
        clusters=clusters,
    )


def _format(value: float) -> str:
    """Format a position in a barcode like DRAGEN: at most 3 decimals, without trailing zeros."""
    return f"{value:.3f}".rstrip("0").rstrip(".")


def _parse_barcode_xy(barcodes: list[str]) -> np.ndarray:
    """The positions (x, y) encoded in barcodes '<tag>:<y>:<x>'."""
    return np.array([[float(b.split(":")[2]), float(b.split(":")[1])] for b in barcodes])


def _text_sorted(barcodes: list[str], xy: np.ndarray, X: np.ndarray) -> Counts:
    """Counts with the barcodes sorted as text, as DRAGEN writes the cells and bins."""
    order = np.argsort(np.array(barcodes, dtype=object), kind="stable")
    return Counts([barcodes[i] for i in order], xy[order], X[order])


def _spots(rng: np.random.Generator, tissue_mask: np.ndarray) -> Counts:
    """
    Spots on a jittered lattice within the tissue, sorted by y and x as in DRAGEN, with random
    counts. Every spot has at least one UMI.
    """
    height, width = SHAPE_1UM
    gx, gy = np.meshgrid(
        np.arange(SPOT_SPACING / 2, width, SPOT_SPACING),
        np.arange(SPOT_SPACING / 2, height, SPOT_SPACING),
    )
    offsets = np.column_stack([gx.ravel(), gy.ravel()])
    offsets += rng.uniform(-SPOT_JITTER, SPOT_JITTER, offsets.shape)
    col, row = np.floor(offsets).astype(int).T
    offsets = offsets[tissue_mask[row, col] > 0]

    barcodes = [f"SBC:{_format(TOP + y)}:{_format(LEFT + x)}" for x, y in offsets]
    xy = _parse_barcode_xy(barcodes)
    order = np.lexsort((xy[:, 0], xy[:, 1]))
    barcodes, xy = [barcodes[i] for i in order], xy[order]

    X = rng.poisson(GENE_MEANS, size=(len(barcodes), len(GENE_MEANS)))
    empty = np.flatnonzero(X.sum(axis=1) == 0)
    X[empty, rng.integers(0, len(GENE_MEANS), len(empty))] = 1
    return Counts(barcodes, xy, X)


def _assign_spots(xy: np.ndarray, cells: dict[int, shapely.Polygon]) -> np.ndarray:
    """
    DRAGEN's assignment of spots to cells: the spots inside a cell's contour, and the spots nearest
    to a degenerate cell. Returns the cell id of each spot, 0 for none.
    """
    spot_cell = np.zeros(len(xy), dtype=np.uint32)
    for cell_id, polygon in cells.items():
        if polygon.area >= 1:
            spot_cell[shapely.contains_xy(polygon, xy[:, 0], xy[:, 1])] = cell_id
    for cell_id, polygon in cells.items():
        if polygon.area < 1:
            centre = np.array(polygon.centroid.coords[0])
            distance = np.linalg.norm(xy - centre, axis=1)
            distance[spot_cell > 0] = np.inf
            spot_cell[np.argsort(distance)[:N_SPOTS_OF_DEGENERATE_CELL]] = cell_id
    return spot_cell


def _cell_counts(spots: Counts, spot_cell: np.ndarray, cells: dict[int, shapely.Polygon]) -> Counts:
    """The cell-binned counts: barcodes 'cell<ID>:<y>:<x>' at the rounded cell centroids."""
    ids = list(cells)
    centroids = np.array([cells[cell_id].centroid.coords[0] for cell_id in ids])
    barcodes = [f"cell{cell_id}:{round(y)}:{round(x)}" for cell_id, (x, y) in zip(ids, centroids, strict=True)]
    X = np.stack([spots.X[spot_cell == cell_id].sum(axis=0) for cell_id in ids])
    return _text_sorted(barcodes, _parse_barcode_xy(barcodes), X)


def _bin_counts(spots: Counts, bin_size: int) -> Counts:
    """
    The grid-binned counts: barcodes 'bin<N>:<y>:<x>' at the centres of the bins of N µm that are
    aligned to multiples of N µm and hold at least one spot.
    """
    centres = np.floor(spots.xy / bin_size) * bin_size + bin_size / 2
    centres, inverse = np.unique(centres, axis=0, return_inverse=True)
    X = np.zeros((len(centres), spots.X.shape[1]), dtype=spots.X.dtype)
    np.add.at(X, inverse.ravel(), spots.X)
    barcodes = [f"bin{bin_size}:{_format(y)}:{_format(x)}" for x, y in centres]
    return _text_sorted(barcodes, _parse_barcode_xy(barcodes), X)


def _clusters(rng: np.random.Generator, counts: Counts, n_clusters: int) -> Clusters:
    """
    Random clusters 0, ..., n_clusters - 1 and UMAP positions of the cells or bins that pass
    DRAGEN's filter: more UMIs than the second smallest number of UMIs.
    """
    totals = counts.X.sum(axis=1)
    threshold = int(np.sort(totals)[1])
    kept = np.flatnonzero(totals > threshold)
    umap = rng.normal(scale=5, size=(len(kept), 2))
    table = pd.DataFrame(
        {
            "Leiden": rng.permutation(np.arange(len(kept)) % n_clusters),
            "UMAP1": umap[:, 0],
            "UMAP2": umap[:, 1],
        },
        index=pd.Index([counts.barcodes[i] for i in kept], name="Cell symbol"),
    ).sort_index()  # as text, as in DRAGEN
    args = {
        "mt_threshold": 40,
        "umi_count_threshold": 100,
        "umi_percentile_threshold": 5,
        "effective_umi_threshold": threshold,
        "top_n_genes": 3000,
        "n_pcs": 50,
        "n_neighbors": 15,
        "leiden_resolution": 1,
        "umap_min_dist": 0.5,
        "differential_expression": False,
    }
    return Clusters(table, args)


def _clusters_tsv(table: pd.DataFrame) -> bytes:
    """A clustered.row.annotation file. The UMAP positions are written with all their digits."""
    lines = ["Cell symbol\tLeiden\tUMAP1\tUMAP2"]
    lines += [f"{row.Index}\t{row.Leiden}\t{float(row.UMAP1)!r}\t{float(row.UMAP2)!r}" for row in table.itertuples()]
    return ("\n".join(lines) + "\n").encode()


def write_counts(
    folder: Path,
    counts: Counts,
    gene_ids: list[str] = GENE_IDS,
    gene_symbols: list[str] = GENE_SYMBOLS,
) -> None:
    """Write a DRAGEN matrix folder: barcodes.tsv.gz, features.tsv.gz and matrix.mtx.gz."""
    folder.mkdir()
    with gzip.open(folder / "barcodes.tsv.gz", "wt") as f:
        f.writelines(f"{barcode}\n" for barcode in counts.barcodes)
    with gzip.open(folder / "features.tsv.gz", "wt") as f:
        f.writelines(
            f"{gene_id}\t{symbol}\tGene Expression\n" for gene_id, symbol in zip(gene_ids, gene_symbols, strict=True)
        )
    # Stored as genes x barcodes, 1-based, ordered by barcode and then by gene, as in DRAGEN.
    barcode, gene = np.nonzero(counts.X)
    with gzip.open(folder / "matrix.mtx.gz", "wt") as f:
        f.write(MATRIX_HEADER)
        f.write(f"{counts.X.shape[1]} {counts.X.shape[0]} {len(barcode)}\n")
        f.writelines(f"{g + 1} {b + 1} {counts.X[b, g]}\n" for b, g in zip(barcode, gene, strict=True))


def _write_cell_key(folder: Path, spot_barcodes: list[str], spot_cell: np.ndarray, cell_counts: Counts) -> None:
    """Write cellbin_raw_key.csv.gz: the cell barcode of each spot in a cell, in spot order."""
    cell_barcode = {int(b.split(":")[0].removeprefix("cell")): b for b in cell_counts.barcodes}
    with gzip.open(folder / "cellbin_raw_key.csv.gz", "wt") as f:
        f.write("cell_tag,barcode\n")
        f.writelines(
            f"{cell_barcode[int(cell_id)]},{barcode}\n"
            for barcode, cell_id in zip(spot_barcodes, spot_cell, strict=True)
            if cell_id > 0
        )


def write_contours(path: Path, contours: dict[int, list[tuple[float, float]]]) -> dict[int, shapely.Polygon]:
    """
    Write a DRAGEN contour CSV, ordered by cell id, with the first vertex of each polygon repeated
    at its end and the coordinates in µm with 2 decimals. Returns the polygons as written.
    """
    lines = ["cell_id,vertex_x,vertex_y"]
    polygons = {}
    for cell_id in sorted(contours):
        vertices = [(f"{x:.2f}", f"{y:.2f}") for x, y in contours[cell_id]]
        vertices.append(vertices[0])
        lines += [f"{cell_id},{x},{y}" for x, y in vertices]
        polygons[cell_id] = shapely.Polygon([(float(x), float(y)) for x, y in vertices])
    path.write_text("\n".join(lines) + "\n")
    return polygons


def write_ome_tiff(
    path: Path,
    full_image: np.ndarray,
    image_1um: np.ndarray,
    tissue_mask: np.ndarray,
    annotations: dict[str, dict],
    full_image_id: str = FULL_IMAGE_ID,
) -> None:
    """
    Write a registered OME-TIFF like DRAGEN's: the full-resolution H&E image (y, x, rgb) with its
    pyramid in SubIFDs, the tissue mask and the H&E image at 1 µm/px, each tiled and compressed,
    with the OME-XML of DRAGEN. Annotations whose values are not strings are written as JSON.
    """

    def image_xml(index: int, image_id: str, image: np.ndarray, pixel_size_nm: float) -> str:
        n_channels = image.shape[2] if image.ndim == 3 else 1
        return (
            f'<Image ID="{image_id}"><Pixels ID="Pixels:{index}" DimensionOrder="XYCZT" '
            f'Type="uint8" SizeX="{image.shape[1]}" SizeY="{image.shape[0]}" SizeZ="1" '
            f'SizeC="{n_channels}" SizeT="1" PhysicalSizeX="{pixel_size_nm}" '
            f'PhysicalSizeXUnit="nm" PhysicalSizeY="{pixel_size_nm}" PhysicalSizeYUnit="nm" '
            f'PhysicalSizeZ="1.0"><Channel ID="Channel:{index}" SamplesPerPixel="{n_channels}"/>'
            f'<TiffData IFD="{index}" FirstZ="0" FirstT="0" FirstC="0" PlaneCount="1"/>'
            "</Pixels></Image>"
        )

    def annotation_xml(name: str, values: dict) -> str:
        if all(isinstance(v, str) for v in values.values()):
            entries = "".join(f'<M K="{k}">{escape(v)}</M>' for k, v in values.items())
        else:
            entries = f'<M K="json">{escape(json.dumps(values))}</M>'
        return f'<MapAnnotation ID="Annotation:{name}"><Value>{entries}</Value></MapAnnotation>'

    xml = (
        f'<?xml version="1.0" encoding="UTF-8"?><OME xmlns="{OME_NS}">'
        + image_xml(0, full_image_id, full_image, FULL_PIXEL_SIZE * 1000)
        + image_xml(1, TISSUE_MASK_ID, tissue_mask, 1000.0)
        + image_xml(2, IMAGE_1UM_ID, image_1um, 1000.0)
        + "<StructuredAnnotations>"
        + "".join(annotation_xml(name, values) for name, values in annotations.items())
        + "</StructuredAnnotations></OME>"
    )
    options = {"tile": (64, 64), "compression": "zlib", "metadata": None}
    with tifffile.TiffWriter(path, ome=False) as tif:
        tif.write(
            full_image,
            photometric="rgb",
            subifds=N_PYRAMID_LEVELS - 1,
            description=xml,
            **options,
        )
        for level in range(1, N_PYRAMID_LEVELS):
            step = 2**level
            tif.write(full_image[::step, ::step], photometric="rgb", subfiletype=1, **options)
        tif.write(tissue_mask, photometric="minisblack", **options)
        tif.write(image_1um, photometric="rgb", **options)


def write_icm(path: Path, folder: str, members: dict[str, bytes]) -> None:
    """Write an ICM archive: a gzipped tar with the folder `folder` and the files `members`."""
    with tarfile.open(path, "w:gz") as tar:
        directory = tarfile.TarInfo(folder)
        directory.type = tarfile.DIRTYPE
        directory.mode = 0o755
        tar.addfile(directory)
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))

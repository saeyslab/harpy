"""Tests of `stratamap()` on the synthetic sample, read in memory with the default options."""

import numpy as np
import pandas as pd
import pytest
import shapely
from scipy.spatial import KDTree
from spatialdata.transformations import Identity, get_transformation

import harpy as hp
from harpy._tests.test_io.test_stratamap.helpers import (
    CHUNKS,
    DATASET_ID,
    MICRON,
    affine,
    bin_table_name,
    dragen_name,
    element_names,
    expected_element_names,
    pixel_centres,
    pixel_of,
    pixels_to_slide,
    read,
    scales,
    shapes_in_slide_um,
    to_slide,
    values,
)
from harpy._tests.test_io.test_stratamap.synthetic import (
    BIN_SIZES,
    FULL_PIXEL_SIZE,
    FULL_SHAPE,
    GENE_IDS,
    LEFT,
    SHAPE_1UM,
    TOP,
)
from harpy.io._stratamap._coordinates import _MICRON_COORDINATE_SYSTEM

D = DATASET_ID
BIN_TABLES = [bin_table_name(bin_size) for bin_size in BIN_SIZES]
TABLES = ["spot", "cell", *BIN_TABLES]
CLUSTERED_TABLES = ["cell", *BIN_TABLES]
# The gene symbols of synthetic.GENE_SYMBOLS, with "~<n>" appended to the duplicates.
VAR_NAMES = ["DDX11L1", "U6", "SNORD116-1", "U6~1", "MT-CO1", "Actb", "SNORD116-2", "U6~2", "Xkr4"]
SPOT_RADIUS = 0.275  # the default


def _cell_ids(barcodes) -> list[int]:
    return [int(b.split(":")[0].removeprefix("cell")) for b in barcodes]


def test_elements(sdata):
    assert element_names(sdata) == expected_element_names(BIN_SIZES)


def test_bin_tables_sort_by_size(sdata):
    # The synthetic sample has 8 and 16 µm bins: "16" sorts before "8" as text, "016" after "008".
    assert sorted(name for name in sdata.tables if name.startswith("square_")) == [
        "square_008um",
        "square_016um",
    ]


def _spatial_elements(sdata):
    for elements in (sdata.images, sdata.labels, sdata.shapes, sdata.points):
        yield from elements.items()


def test_coordinate_systems(sdata):
    assert _MICRON_COORDINATE_SYSTEM.format(dataset_id=D) == MICRON
    assert sorted(sdata.coordinate_systems) == [D, MICRON]
    for name, element in _spatial_elements(sdata):
        assert set(get_transformation(element, get_all=True)) == {D, MICRON}, name


def test_pixel_coordinate_system(sdata):
    # D has the pixels of the full-resolution image, with its origin at the image's top-left
    # corner, for every element.
    pixels_to_slide_matrix = np.array([[FULL_PIXEL_SIZE, 0, LEFT], [0, FULL_PIXEL_SIZE, TOP], [0, 0, 1]])
    for name, element in _spatial_elements(sdata):
        np.testing.assert_allclose(pixels_to_slide_matrix @ affine(element, D), affine(element, MICRON), err_msg=name)


def test_shapes_and_points_are_stored_in_pixels(sdata):
    # As in Harpy's Xenium and MERSCOPE readers. Harpy's points functions need the Identity.
    for elements in (sdata.shapes, sdata.points):
        for name, element in elements.items():
            assert get_transformation(element, to_coordinate_system=D) == Identity(), name


@pytest.mark.parametrize(
    "name, coordinate_system",
    [
        ("full_image", D),
        ("spot_labels", D),
        ("1um_image", MICRON),
        ("tissue_mask", MICRON),
        ("cell_labels", MICRON),
        ("nucleus_labels", MICRON),
    ],
)
def test_images_and_labels_with_a_translation(sdata, name, coordinate_system):
    # Harpy's image functions need images and labels whose transformation is a translation, and
    # check that exactly, without a tolerance.
    matrix = affine(sdata[f"{D}_{name}"], coordinate_system)
    np.testing.assert_array_equal(matrix[:2, :2], np.eye(2))
    if coordinate_system == D:
        assert get_transformation(sdata[f"{D}_{name}"], to_coordinate_system=D) == Identity()


def test_harpy_metadata(sdata):
    # Only the pixel coordinate system has metadata: Harpy allows an element a transformation to
    # at most one coordinate system with metadata.
    metadata = sdata.attrs["harpy"]
    assert set(metadata) == {"metadata_version", "provenance", "coordinate_systems"}
    assert metadata["metadata_version"] == 1
    assert metadata["provenance"] == {"reader": "stratamap", "reader_version": hp.__version__}
    assert list(metadata["coordinate_systems"]) == [D]
    record = metadata["coordinate_systems"][D]
    assert record["sample_id"] == D
    assert record["microns_per_unit"] == pytest.approx(FULL_PIXEL_SIZE)
    # The reader keeps all its metadata under attrs["harpy"].
    assert set(sdata.attrs) == {"harpy"}


def test_harpy_validates_the_metadata(sdata):
    hp.validate_coordinate_system_metadata(sdata)
    for name, _ in _spatial_elements(sdata):
        assert hp.get_element_coordinate_system(sdata, name) == D, name


def test_harpy_metadata_gives_the_pixel_size_of_every_element(sdata):
    # microns_per_unit of D times the scale of each element's transformation to D, without the µm
    # coordinate system.
    expected = {
        f"{D}_full_image": FULL_PIXEL_SIZE,
        f"{D}_spot_labels": FULL_PIXEL_SIZE,
        f"{D}_1um_image": 1.0,
        f"{D}_tissue_mask": 1.0,
        f"{D}_cell_labels": 1.0,
        f"{D}_nucleus_labels": 1.0,
        **{f"{D}_{bin_table_name(bin_size)}_labels": float(bin_size) for bin_size in BIN_SIZES},
    }
    assert set(expected) == {*sdata.images, *sdata.labels}
    for name, size in expected.items():
        assert hp.get_element_microns_per_pixel(sdata, name) == pytest.approx({"y": size, "x": size}), name


@pytest.mark.parametrize(
    "name, attr, pixel_size",
    [("full_image", "full_image", FULL_PIXEL_SIZE), ("1um_image", "image_1um", 1.0)],
)
def test_images(sdata, sample, name, attr, pixel_size):
    # test_pyramid.py checks the pyramids.
    image = sdata.images[f"{D}_{name}"]
    expected = getattr(sample, attr)
    np.testing.assert_array_equal(values(image), expected.transpose(2, 0, 1))
    assert list(scales(image)[0].coords["c"].values) == ["r", "g", "b"]
    height, width = expected.shape[:2]
    np.testing.assert_allclose(
        to_slide(image, [[0, 0], [width, height]]),
        [[LEFT, TOP], [LEFT + width * pixel_size, TOP + height * pixel_size]],
    )


def test_tissue_mask(sdata, sample):
    mask = sdata.labels[f"{D}_tissue_mask"]
    np.testing.assert_array_equal(values(mask), (sample.tissue_mask > 0).astype(np.uint8))
    assert len(scales(mask)) == 1
    height, width = SHAPE_1UM
    np.testing.assert_allclose(to_slide(mask, [[0, 0], [width, height]]), [[LEFT, TOP], [LEFT + width, TOP + height]])


def test_chunks(sdata):
    for elements in (sdata.images, sdata.labels):
        for name, element in elements.items():
            data = scales(element)[0].data
            assert data.chunksize[-2:] == tuple(min(CHUNKS, n) for n in data.shape[-2:]), name


@pytest.mark.parametrize("table_name", TABLES)
def test_counts(sdata, sample, table_name):
    table = sdata.tables[table_name]
    truth = sample.tables[dragen_name(table_name)]
    assert list(table.obs_names) == truth.barcodes
    assert table.X.dtype == np.int32
    np.testing.assert_array_equal(table.X.toarray(), truth.X)
    # In pixels of the coordinate system D.
    np.testing.assert_allclose(pixels_to_slide(table.obsm["spatial"]), truth.xy)
    assert list(table.var_names) == VAR_NAMES
    assert list(table.var["gene_ids"]) == GENE_IDS
    assert (table.var["feature_types"] == "Gene Expression").all()


@pytest.mark.parametrize("table_name", TABLES)
def test_tables_annotate_their_labels(sdata, table_name):
    table = sdata.tables[table_name]
    labels_name = f"{D}_{table_name}_labels"
    attrs = table.uns["spatialdata_attrs"]
    assert attrs["region_key"] == "fov_labels"
    assert attrs["instance_key"] == "cell_ID"
    assert list(np.atleast_1d(attrs["region"])) == [labels_name]
    assert (table.obs["fov_labels"] == labels_name).all()
    assert table.obs["cell_ID"].is_unique


def test_shapes_index_is_named_after_the_instance_key(sdata):
    for name, shapes in sdata.shapes.items():
        assert shapes.index.name == "cell_ID", name


@pytest.mark.parametrize("table_name", ["spot", *BIN_TABLES])
def test_instance_ids_of_spots_and_bins(sdata, table_name):
    table = sdata.tables[table_name]
    np.testing.assert_array_equal(table.obs["cell_ID"], np.arange(1, table.n_obs + 1))


def test_spots_assigned_to_cells(sdata, sample):
    np.testing.assert_array_equal(sdata.tables["spot"].obs["cell"], sample.spot_cell)


def test_spot_shapes(sdata, sample):
    shapes = sdata.shapes[f"{D}_spot"]
    xy = sample.tables["raw"].xy
    np.testing.assert_array_equal(shapes.index, np.arange(1, len(xy) + 1))
    np.testing.assert_allclose(to_slide(shapes, np.column_stack([shapes.geometry.x, shapes.geometry.y])), xy)
    # The radius is in pixels, like the centres.
    np.testing.assert_allclose(shapes["radius"] * FULL_PIXEL_SIZE, SPOT_RADIUS)


def test_spot_points(sdata, sample):
    points = sdata.points[f"{D}_transcripts"]
    df = points.compute()
    # One point per UMI, at the position of its spot, in spot order and within a spot in gene order.
    raw = sample.tables["raw"]
    spot, gene = np.nonzero(raw.X)
    n_umis = raw.X[spot, gene]
    spot, gene = np.repeat(spot, n_umis), np.repeat(gene, n_umis)
    assert list(df.columns) == ["x", "y", "gene", "spot_ID"]
    np.testing.assert_array_equal(df.index, np.arange(raw.X.sum()))
    np.testing.assert_allclose(to_slide(points, df[["x", "y"]].to_numpy()), raw.xy[spot])
    assert df["x"].dtype == np.float64
    assert list(df["gene"].cat.categories) == VAR_NAMES
    np.testing.assert_array_equal(df["gene"].cat.codes, gene)
    assert df["spot_ID"].dtype == np.uint32
    np.testing.assert_array_equal(df["spot_ID"], spot + 1)


def test_spot_points_add_up_to_the_spot_counts(sdata):
    spots = sdata.tables["spot"]
    df = sdata.points[f"{D}_transcripts"].compute()
    counts = pd.crosstab(df["spot_ID"], df["gene"], dropna=False)
    counts = counts.reindex(index=spots.obs["cell_ID"], columns=spots.var_names, fill_value=0)
    np.testing.assert_array_equal(counts.to_numpy(), spots.X.toarray())


def test_spot_labels(sdata, sample):
    labels = sdata.labels[f"{D}_spot_labels"]
    arr = values(labels)
    xy = sample.tables["raw"].xy
    assert arr.shape == FULL_SHAPE
    # Spot k labels the pixel it lies in with k + 1.
    np.testing.assert_array_equal(arr[pixel_of(labels, xy)], np.arange(1, len(xy) + 1))
    # A pixel is labelled with a spot if and only if its centre is within the spot radius of it.
    row, col, centres = pixel_centres(labels, arr.shape)
    label = arr[row, col]
    distance, _ = KDTree(xy).query(centres)
    labelled = label > 0
    assert (distance[labelled] <= SPOT_RADIUS).all()
    assert (distance[~labelled] > SPOT_RADIUS).all()
    np.testing.assert_allclose(np.linalg.norm(centres[labelled] - xy[label[labelled] - 1], axis=1), distance[labelled])


def test_cell_table(sdata, sample):
    cells = sdata.tables["cell"]
    ids = _cell_ids(cells.obs_names)
    np.testing.assert_array_equal(cells.obs["cell_ID"], ids)
    for kind, polygons in [("cell", sample.cells), ("nucleus", sample.nuclei)]:
        area = np.array([polygons[cell_id].area for cell_id in ids])
        np.testing.assert_allclose(cells.obs[f"{kind}_area"], area)
        np.testing.assert_array_equal(cells.obs[f"degenerate_{kind}_contour"], area < 1)
    # The degenerate contours of the synthetic sample.
    assert set(cells.obs["cell_ID"][cells.obs["degenerate_cell_contour"]]) == {20}
    assert set(cells.obs["cell_ID"][cells.obs["degenerate_nucleus_contour"]]) == {11, 20}


@pytest.mark.parametrize("name, attr", [("cell", "cells"), ("nucleus", "nuclei")])
def test_contour_shapes(sdata, sample, name, attr):
    shapes = sdata.shapes[f"{D}_{name}"]
    polygons = getattr(sample, attr)
    assert sorted(shapes.index) == sorted(polygons)
    for cell_id, polygon in shapes_in_slide_um(shapes).items():
        assert polygon.equals_exact(polygons[cell_id], tolerance=1e-9), cell_id


@pytest.mark.parametrize("name, attr", [("cell", "cells"), ("nucleus", "nuclei")])
def test_contour_labels(sdata, sample, name, attr):
    labels = sdata.labels[f"{D}_{name}_labels"]
    arr = values(labels)
    polygons = getattr(sample, attr)
    assert arr.shape == SHAPE_1UM
    # Each pixel whose centre lies inside a contour has its cell id, and all other pixels are 0.
    # So the degenerate contours, which hold no pixel centre, are missing.
    row, col, centres = pixel_centres(labels, arr.shape)
    expected = np.zeros(arr.shape, dtype=arr.dtype)
    for cell_id, polygon in polygons.items():
        inside = shapely.contains_xy(polygon, centres[:, 0], centres[:, 1])
        expected[row[inside], col[inside]] = cell_id
    np.testing.assert_array_equal(arr, expected)
    non_degenerate = {cell_id for cell_id, polygon in polygons.items() if polygon.area >= 1}
    assert set(np.unique(arr)) == {0} | non_degenerate


def test_missing_contours_warn(read_warnings):
    messages = sorted(str(w.message) for w in read_warnings if "contours in" in str(w.message))
    assert messages == [
        f"1 of the 6 contours in '{D}_cell' are missing from '{D}_cell_labels'. "
        "1 contours are smaller than one pixel (1.0 µm²).",
        f"2 of the 6 contours in '{D}_nucleus' are missing from '{D}_nucleus_labels'. "
        "2 contours are smaller than one pixel (1.0 µm²).",
    ]
    # The warnings point at the caller of stratamap(): read() in helpers.py.
    for w in read_warnings:
        if "contours in" in str(w.message):
            assert w.category is UserWarning
            assert w.filename == read.__code__.co_filename


def test_no_other_warnings(read_warnings):
    assert [str(w.message) for w in read_warnings if "contours in" not in str(w.message)] == []


@pytest.mark.parametrize("bin_size", BIN_SIZES)
def test_bins(sdata, sample, bin_size):
    table_name = bin_table_name(bin_size)
    centres = sample.tables[dragen_name(table_name)].xy
    n_bins = len(centres)
    shapes = sdata.shapes[f"{D}_{table_name}"]
    np.testing.assert_array_equal(shapes.index, np.arange(1, n_bins + 1))
    half = bin_size / 2
    np.testing.assert_allclose(shapes_in_slide_um(shapes).bounds, np.column_stack([centres - half, centres + half]))

    labels = sdata.labels[f"{D}_{table_name}_labels"]
    arr = values(labels)
    assert len(scales(labels)) == 1
    assert np.count_nonzero(arr) == n_bins
    # Bin k labels the pixel at its centre with k + 1, and that pixel covers the bin exactly.
    row, col = pixel_of(labels, centres)
    np.testing.assert_array_equal(arr[row, col], np.arange(1, n_bins + 1))
    np.testing.assert_allclose(to_slide(labels, np.column_stack([col, row])), centres - half)
    np.testing.assert_allclose(to_slide(labels, np.column_stack([col + 1, row + 1])), centres + half)


@pytest.mark.parametrize("table_name", CLUSTERED_TABLES)
def test_clusters(sdata, sample, table_name):
    table = sdata.tables[table_name]
    truth = sample.clusters[dragen_name(table_name)]
    clustered = table.obs_names.isin(truth.table.index)
    assert (~clustered).sum() >= 2  # DRAGEN filtered out some cells or bins before clustering

    leiden = table.obs["dragen_leiden"]
    n_clusters = truth.table["Leiden"].max() + 1
    assert list(leiden.cat.categories) == [str(i) for i in range(n_clusters)]
    assert leiden[~clustered].isna().all()
    expected = truth.table["Leiden"].astype(str).loc[table.obs_names[clustered]]
    np.testing.assert_array_equal(leiden[clustered].astype(str), expected)

    umap = table.obsm["X_dragen_umap"]
    assert np.isnan(umap[~clustered]).all()
    expected = truth.table.loc[table.obs_names[clustered], ["UMAP1", "UMAP2"]]
    np.testing.assert_array_equal(umap[clustered], expected)

    assert table.uns["dragen"] == {"tertiary_args": truth.args}


def test_clusters_in_numeric_order(sdata):
    # More than 10 clusters, so that their order as text would differ.
    categories = list(sdata.tables["square_008um"].obs["dragen_leiden"].cat.categories)
    assert categories == [str(i) for i in range(12)]


def test_spots_have_no_clusters(sdata):
    spots = sdata.tables["spot"]
    assert "dragen_leiden" not in spots.obs
    assert "X_dragen_umap" not in spots.obsm
    assert "dragen" not in spots.uns


def test_attrs(sdata, sample):
    record = sdata.attrs["harpy"]["coordinate_systems"][D]
    assert set(record) == {"sample_id", "microns_per_unit", "dragen_prefix", "ome_annotations"}
    assert record["dragen_prefix"] == sample.prefix
    assert record["ome_annotations"] == sample.annotations

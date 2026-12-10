"""Helpers shared by the tests of `harpy.io.stratamap()`."""

import geopandas as gpd
import numpy as np
import xarray as xr
from spatialdata import SpatialData
from spatialdata.transformations import get_transformation

from harpy._tests.test_io.test_stratamap.synthetic import FULL_PIXEL_SIZE, LEFT, TOP, SyntheticSample
from harpy.io._stratamap import stratamap

DATASET_ID = "sample1"
MICRON = f"{DATASET_ID}_micron"  # the µm coordinate system
# Smaller than the images, so that images and labels have several chunks, and the labels are
# computed block by block. See synthetic.CONTOURS for how it relates to the contours.
CHUNKS = 48


def read(sample: SyntheticSample, **kwargs) -> SpatialData:
    """Read the synthetic sample with `stratamap()`."""
    return stratamap(sample.path, dataset_id=DATASET_ID, chunks=CHUNKS, **kwargs)


def element_names(sdata: SpatialData) -> dict[str, set[str]]:
    return {
        "images": set(sdata.images),
        "labels": set(sdata.labels),
        "shapes": set(sdata.shapes),
        "points": set(sdata.points),
        "tables": set(sdata.tables),
    }


def expected_element_names(
    bin_sizes: tuple[int, ...],
    *,
    spot_table: bool = True,
    transcripts: bool = True,
    cell_table: bool = True,
    cell_boundaries: bool = True,
    nucleus_boundaries: bool = True,
    bin_table: bool = True,
) -> dict[str, set[str]]:
    """
    The names of the elements that `stratamap()` makes, with `spot_table` and `cell_boundaries`
    as applied.
    """
    d = DATASET_ID
    names = {
        "images": {f"{d}_full_image", f"{d}_1um_image"},
        "labels": {f"{d}_tissue_mask"},
        "shapes": set(),
        "points": set(),
        "tables": set(),
    }

    def add(table: str, with_table: bool = True) -> None:
        names["shapes"].add(f"{d}_{table}")
        names["labels"].add(f"{d}_{table}_labels")
        if with_table:
            names["tables"].add(table)

    if spot_table:
        add("spot")
    if transcripts:
        names["points"].add(f"{d}_transcripts")
    if cell_boundaries:
        add("cell", with_table=cell_table)
    if nucleus_boundaries:
        add("nucleus", with_table=False)
    if bin_table:
        for bin_size in bin_sizes:
            add(bin_table_name(bin_size))
    return names


def bin_table_name(bin_size: int) -> str:
    """The name of the table of the bins of `bin_size` µm, e.g. 'square_008um'."""
    return f"square_{bin_size:03}um"


def dragen_name(table_name: str) -> str:
    """
    The DRAGEN name of the counts of the table `table_name`: the folder '<prefix>_<name>/', by
    which the synthetic sample keys its counts and clusters.
    """
    if table_name.startswith("square_"):
        return f"grid_binned_{int(table_name.removeprefix('square_').removesuffix('um'))}um"
    return {"spot": "raw", "cell": "cell_binned"}[table_name]


def scales(element: xr.DataArray | xr.DataTree) -> list[xr.DataArray]:
    """The scales of an image or labels element, from full resolution down."""
    if isinstance(element, xr.DataTree):
        return [element[f"scale{i}"].image for i in range(len(element.children))]
    return [element]


def values(element: xr.DataArray | xr.DataTree) -> np.ndarray:
    """The full-resolution data of an image or labels element."""
    return scales(element)[0].values


def affine(element, coordinate_system: str = MICRON) -> np.ndarray:
    """The 3 x 3 affine matrix (x, y) of the transformation of `element` to `coordinate_system`."""
    return get_transformation(element, to_coordinate_system=coordinate_system).to_affine_matrix(
        input_axes=("x", "y"), output_axes=("x", "y")
    )


def pixels_to_slide(xy: np.ndarray) -> np.ndarray:
    """
    Map points (x, y) from the pixel coordinate system DATASET_ID to slide µm: it has the pixels
    of the full-resolution image, with its origin at the top-left corner of the image.
    """
    return np.asarray(xy, dtype=float) * FULL_PIXEL_SIZE + [LEFT, TOP]


def shapes_in_slide_um(shapes: gpd.GeoDataFrame) -> gpd.GeoSeries:
    """The geometries of a shapes element, mapped to slide µm by its transformation."""
    (a, b, xoff), (d, e, yoff) = affine(shapes)[:2]
    return shapes.geometry.affine_transform([a, b, d, e, xoff, yoff])


def to_slide(element, xy: np.ndarray) -> np.ndarray:
    """Map points (x, y) from the intrinsic coordinates of `element` to slide µm."""
    matrix = affine(element)
    xy = np.asarray(xy, dtype=float)
    return xy @ matrix[:2, :2].T + matrix[:2, 2]


def to_intrinsic(element, xy: np.ndarray) -> np.ndarray:
    """Map points (x, y) from slide µm to the intrinsic coordinates of `element`."""
    matrix = affine(element)
    xy = np.asarray(xy, dtype=float)
    return (xy - matrix[:2, 2]) @ np.linalg.inv(matrix[:2, :2]).T


def pixel_of(element, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The (row, col) of the pixels of `element` in which the points (x, y) in slide µm lie."""
    col, row = np.floor(to_intrinsic(element, xy)).astype(int).T
    return row, col


def pixel_centres(element, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The row, col and centre (x, y) in slide µm of all pixels of an element of `shape` (y, x)."""
    row, col = np.indices(shape).reshape(2, -1)
    return row, col, to_slide(element, np.column_stack([col + 0.5, row + 0.5]))

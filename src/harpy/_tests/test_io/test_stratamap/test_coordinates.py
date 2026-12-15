"""Tests of `harpy.io._stratamap._coordinates`: the pixel and µm coordinate systems of a sample."""

import geopandas as gpd
import numpy as np
import pytest
import shapely
from spatialdata.transformations import Identity, Scale, Sequence, Translation

from harpy.io._stratamap._coordinates import CoordinateSystems

LEFT, TOP = 3366.55, 3000.99
PIXEL_SIZE = 0.25  # µm, of the full-resolution image; a power of 2, so that results are exact
CS = CoordinateSystems("s1", PIXEL_SIZE, LEFT, TOP)


def _apply(transformation, xy):
    matrix = transformation.to_affine_matrix(input_axes=("x", "y"), output_axes=("x", "y"))
    return np.asarray(xy, dtype=float) @ matrix[:2, :2].T + matrix[:2, 2]


def test_names():
    assert CS.dataset_id == "s1"
    assert CS.micron == "s1_micron"


def test_of_full_image():
    cs = CoordinateSystems.of_full_image("s1", {"x": PIXEL_SIZE, "y": PIXEL_SIZE}, LEFT, TOP)
    assert cs == CS


def test_of_full_image_needs_square_pixels():
    with pytest.raises(ValueError, match="needs square pixels"):
        CoordinateSystems.of_full_image("s1", {"x": 0.25, "y": 0.5}, LEFT, TOP)


def test_full_image():
    # Identity to the pixel coordinate system, as Harpy's image functions need.
    transformations = CS.raster_transformations({"x": PIXEL_SIZE, "y": PIXEL_SIZE}, (LEFT, TOP))
    assert transformations["s1"] == Identity()
    assert isinstance(transformations["s1_micron"], Sequence)
    # Pixel (x, y) = (20, 40) is 5 µm to the right of and 10 µm below the top-left corner.
    np.testing.assert_allclose(
        _apply(transformations["s1_micron"], [[0, 0], [20, 40]]),
        [[LEFT, TOP], [LEFT + 5, TOP + 10]],
    )


def test_1um_image():
    # A translation to the µm coordinate system, as Harpy's image functions need.
    transformations = CS.raster_transformations({"x": 1.0, "y": 1.0}, (LEFT, TOP))
    assert isinstance(transformations["s1_micron"], Translation)
    np.testing.assert_allclose(
        _apply(transformations["s1_micron"], [[0, 0], [2, 3]]),
        [[LEFT, TOP], [LEFT + 2, TOP + 3]],
    )
    # The same corner as the full-resolution image, so only a scale to the pixel coordinate system.
    assert isinstance(transformations["s1"], Scale)
    np.testing.assert_array_equal(_apply(transformations["s1"], [[0, 0], [2, 3]]), [[0, 0], [8, 12]])


def test_grid_with_another_corner():
    # Bins of 8 µm, with the corner of the grid at a multiple of 8 µm, not at (LEFT, TOP).
    transformations = CS.raster_transformations({"x": 8, "y": 8}, (3368.0, 3000.0))
    for coordinate_system in ("s1", "s1_micron"):
        assert isinstance(transformations[coordinate_system], Sequence)
    corners = [[0, 0], [1, 0], [3, 3]]
    expected_um = [[3368, 3000], [3376, 3000], [3392, 3024]]
    np.testing.assert_allclose(_apply(transformations["s1_micron"], corners), expected_um)
    np.testing.assert_allclose(_apply(transformations["s1"], corners), CS.to_pixels(expected_um))


def test_vectors():
    transformations = CS.vector_transformations()
    assert transformations["s1"] == Identity()
    np.testing.assert_allclose(
        _apply(transformations["s1_micron"], [[0, 0], [20, 40]]),
        [[LEFT, TOP], [LEFT + 5, TOP + 10]],
    )


def test_to_pixels():
    xy_um = np.array([[LEFT, TOP], [LEFT + 5, TOP + 10], [LEFT - 1, TOP + 0.5]])
    xy = CS.to_pixels(xy_um)
    np.testing.assert_allclose(xy, [[0, 0], [20, 40], [-4, 2]])
    # The inverse of the transformation of vectors to µm.
    np.testing.assert_allclose(_apply(CS.vector_transformations()["s1_micron"], xy), xy_um)


def test_geometries_to_pixels():
    shapes = gpd.GeoDataFrame(
        {"value": [1, 2]},
        geometry=[shapely.box(LEFT, TOP, LEFT + 5, TOP + 10), shapely.Point(LEFT + 1, TOP + 2)],
        index=[7, 9],
    )
    in_pixels = CS.geometries_to_pixels(shapes)
    np.testing.assert_allclose(in_pixels.geometry.bounds, [[0, 0, 20, 40], [4, 8, 4, 8]])
    np.testing.assert_array_equal(in_pixels.index, [7, 9])
    np.testing.assert_array_equal(in_pixels["value"], [1, 2])
    # The input is not changed.
    np.testing.assert_allclose(shapes.geometry.bounds.iloc[0], [LEFT, TOP, LEFT + 5, TOP + 10])


def test_harpy_metadata():
    assert CS.harpy_metadata() == {"sample_id": "s1", "microns_per_unit": PIXEL_SIZE}

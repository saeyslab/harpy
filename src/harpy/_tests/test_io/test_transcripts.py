import numpy as np
import pytest
from spatialdata import SpatialData, read_zarr
from spatialdata.transformations import Affine, Identity, Scale, get_transformation

from harpy import SpatialBounds
from harpy.io._transcripts import read_transcripts


@pytest.mark.parametrize("backed", [False, True])
def test_read_transcripts(path_transcripts, backed, tmp_path):
    sdata = SpatialData()
    if backed:
        sdata.write(tmp_path / "sdata.zarr")
        sdata = read_zarr(sdata.path)

    pixel_size = 0.138

    to_coordinate_system = "a1_1_pixel"
    to_micron_coordinate_system = "a1_1_micron"
    output_points_name = "transcripts_a1_1"

    sdata = read_transcripts(
        sdata,
        path_count_matrix=path_transcripts,
        column_x=0,
        column_y=1,
        column_gene=3,
        delimiter="\t",
        header=None,
        output_points_name=output_points_name,
        to_coordinate_system=to_coordinate_system,
        to_micron_coordinate_system=to_micron_coordinate_system,
        pixel_size=pixel_size,  # size of pixels in micron
        transform_matrix=None,  # transcripts are already in pixels, and registered with the images
        overwrite=True,
    )

    assert output_points_name in sdata.points

    assert Identity() == get_transformation(sdata.points[output_points_name], to_coordinate_system=to_coordinate_system)
    # check correct transformation is defined on the spatial element
    affine_matrix = Scale(axes=("x", "y"), scale=[pixel_size, pixel_size]).to_affine_matrix(
        input_axes=("x", "y"), output_axes=("x", "y")
    )
    assert np.array_equal(
        affine_matrix,
        get_transformation(
            sdata.points[output_points_name], to_coordinate_system=to_micron_coordinate_system
        ).to_affine_matrix(input_axes=("x", "y"), output_axes=("x", "y")),
    )


@pytest.mark.parametrize("backed", [False, True])
def test_read_transcripts_transform_matrix(path_transcripts, backed, tmp_path):
    sdata = SpatialData()
    if backed:
        sdata.write(tmp_path / "sdata.zarr")
        sdata = read_zarr(sdata.path)

    pixel_size = 0.138

    to_coordinate_system = "a1_1_pixel"
    to_micron_coordinate_system = "a1_1_micron"
    output_points_name = "transcripts_a1_1"

    transform_matrix = np.array([[1 / pixel_size, 0, 0], [0, 1 / pixel_size, 0], [0, 0, 1]])
    # Note: transform_matrix is a dummy matrix, the transcripts are already in pixels

    sdata = read_transcripts(
        sdata,
        path_count_matrix=path_transcripts,
        column_x=0,
        column_y=1,
        column_gene=3,
        delimiter="\t",
        header=None,
        output_points_name=output_points_name,
        to_coordinate_system=to_coordinate_system,
        to_micron_coordinate_system=to_micron_coordinate_system,
        pixel_size=None,
        transform_matrix=transform_matrix,  # do the dummy transform from 'micron' to 'pixels'
        overwrite=True,
    )

    assert output_points_name in sdata.points
    assert Identity() == get_transformation(sdata.points[output_points_name], to_coordinate_system=to_coordinate_system)
    affine_matrix = (
        Affine(matrix=transform_matrix, input_axes=("x", "y"), output_axes=("x", "y"))
        .inverse()
        .to_affine_matrix(input_axes=("x", "y"), output_axes=("x", "y"))
    )
    assert np.array_equal(
        affine_matrix,
        get_transformation(
            sdata.points[output_points_name], to_coordinate_system=to_micron_coordinate_system
        ).to_affine_matrix(input_axes=("x", "y"), output_axes=("x", "y")),
    )


def _read_transcripts_in_pixels(path_transcripts, crd=None) -> SpatialData:
    return read_transcripts(
        SpatialData(),
        path_count_matrix=path_transcripts,
        column_x=0,
        column_y=1,
        column_gene=3,
        delimiter="\t",
        header=None,
        output_points_name="transcripts",
        to_coordinate_system="pixel",
        transform_matrix=None,  # transcripts are already in pixels
        crd=crd,
        overwrite=True,
    )


def test_read_transcripts_crops_the_same_with_spatial_bounds_as_with_a_tuple(path_transcripts):
    points = _read_transcripts_in_pixels(path_transcripts).points["transcripts"].compute()
    # A region around the middle of the transcripts.
    x_min, x_max = points["x"].quantile([0.25, 0.75])
    y_min, y_max = points["y"].quantile([0.25, 0.75])
    expected = points[(points["x"] >= x_min) & (points["x"] < x_max)]
    expected = expected[(expected["y"] >= y_min) & (expected["y"] < y_max)]

    from_tuple = _read_transcripts_in_pixels(path_transcripts, crd=(x_min, x_max, y_min, y_max))
    from_bounds = _read_transcripts_in_pixels(path_transcripts, crd=SpatialBounds(x=(x_min, x_max), y=(y_min, y_max)))

    from_tuple = from_tuple.points["transcripts"].compute()
    from_bounds = from_bounds.points["transcripts"].compute()
    assert 0 < len(from_bounds) == len(expected) < len(points)
    assert from_bounds.equals(from_tuple)


def test_read_transcripts_rejects_z_bounds_in_crd(path_transcripts):
    with pytest.raises(ValueError, match=r"but harpy\.io\.read_transcripts applies x and y bounds only"):
        _read_transcripts_in_pixels(path_transcripts, crd=SpatialBounds(x=(0, 10), y=(0, 10), z=(0, 1)))


@pytest.mark.parametrize("backed", [False, True])
def test_read_transcripts_raises(path_transcripts, backed, tmp_path):
    sdata = SpatialData()
    if backed:
        sdata.write(tmp_path / "sdata.zarr")
        sdata = read_zarr(sdata.path)

    pixel_size = 0.138

    to_coordinate_system = "a1_1_pixel"
    to_micron_coordinate_system = "a1_1_micron"
    output_points_name = "transcripts_a1_1"

    transform_matrix = np.array([[1 / pixel_size, 0, 0], [0, 1 / pixel_size, 0], [0, 0, 1]])
    # Note: transform_matrix is a dummy matrix, the transcripts are already in pixels

    with pytest.raises(
        ValueError,
        match="The transform matrix from micron to pixels is not equal to the identity matrix, which implies transcripts are in micron coordinates",
    ):
        sdata = read_transcripts(
            sdata,
            path_count_matrix=path_transcripts,
            column_x=0,
            column_y=1,
            column_gene=3,
            delimiter="\t",
            header=None,
            output_points_name=output_points_name,
            to_coordinate_system=to_coordinate_system,
            to_micron_coordinate_system=to_micron_coordinate_system,
            pixel_size=pixel_size,  # both pixel size and transform matrix specified
            transform_matrix=transform_matrix,
            overwrite=True,
        )

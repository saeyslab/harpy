import numpy as np
import pandas as pd
import pytest
from spatialdata.models import PointsModel
from spatialdata.transformations import get_transformation

from harpy import SpatialBounds
from harpy.image._transcripts import transcript_density


def test_transcript_density_widens_non_integer_bounds_to_whole_pixels(sdata_blobs):
    # x 10.5..60.5 touches the pixels x = 10..60, and y 30.2..70.7 the pixels y = 30..70. The region must be at
    # least 21 pixels wide, the overlap of the Gaussian blur.
    sdata_blobs = transcript_density(
        sdata_blobs,
        image_name="blobs_image",
        points_name="blobs_points",
        output_image_name="blobs_points_density",
        crd=SpatialBounds(x=(10.5, 60.5), y=(30.2, 70.7)),
        overwrite=True,
    )

    density = sdata_blobs["blobs_points_density"]
    assert density.shape == (1, 41, 51)
    translation = get_transformation(density, to_coordinate_system="global")
    assert np.array_equal(translation.translation, [10, 30])


def test_transcript_density_rejects_crd_outside_the_image(sdata_blobs):
    with pytest.raises(ValueError, match=r"does not overlap image element 'blobs_image', which spans x 0\.\.512"):
        transcript_density(
            sdata_blobs,
            image_name="blobs_image",
            points_name="blobs_points",
            output_image_name="blobs_points_density",
            crd=SpatialBounds(x=(1000, 1100), y=(1000, 1100)),
            overwrite=True,
        )

    assert "blobs_points_density" not in sdata_blobs.images


def test_transcripts(sdata_blobs):
    sdata_blobs = transcript_density(
        sdata_blobs,
        image_name="blobs_image",
        points_name="blobs_points",
        output_image_name="blobs_points_density",
        overwrite=True,
    )
    assert "blobs_points_density" in [*sdata_blobs.images]


def test_transcript_density_does_not_change_the_points(sdata_blobs):
    points = pd.DataFrame({"x": [10.25, 20.5, 30.75], "y": [40.75, 50.5, 60.25], "z": [0.5, 1.5, 1.25]})
    sdata_blobs["transcripts"] = PointsModel.parse(points)

    sdata_blobs = transcript_density(
        sdata_blobs,
        image_name="blobs_image",
        points_name="transcripts",
        name_z="z",
        z_index=1,
        output_image_name="transcripts_density",
    )

    pd.testing.assert_frame_equal(sdata_blobs["transcripts"].compute()[["x", "y", "z"]], points)

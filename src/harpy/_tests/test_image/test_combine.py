import dask.array as da
import numpy as np
import pytest
from spatialdata import SpatialData
from spatialdata.models import Image2DModel
from spatialdata.transformations import Translation

from harpy import SpatialBounds
from harpy.image._combine import combine


@pytest.mark.parametrize("crd", [(0, 10, 0, 10), SpatialBounds(x=(0, 10), y=(0, 10))], ids=["tuple", "SpatialBounds"])
def test_combine_rejects_crd_outside_the_image(crd: tuple[int, int, int, int] | SpatialBounds) -> None:
    # An image of 40 x 30 pixels, translated to x = 100..140 and y = 50..80.
    image = Image2DModel.parse(
        da.ones((2, 30, 40), dtype=np.uint8),
        dims=("c", "y", "x"),
        transformations={"global": Translation([100, 50], axes=("x", "y"))},
    )
    sdata = SpatialData(images={"image": image})

    with pytest.raises(
        ValueError, match=r"does not overlap image element 'image', which spans x 100\.\.140 and y 50\.\.80"
    ):
        combine(sdata, image_name="image", output_image_name="combined", nuc_channels=[0, 1], crd=crd)

    assert "combined" not in sdata.images


def test_combine(sdata_multi_c_no_backed: SpatialData):
    sdata_multi_c_no_backed = combine(
        sdata_multi_c_no_backed,
        image_name="raw_image",
        output_image_name="combine",
        nuc_channels=[15, 14],
        mem_channels=[0, 6, 11],
        overwrite=True,
    )

    assert "combine" in sdata_multi_c_no_backed.images
    assert isinstance(sdata_multi_c_no_backed, SpatialData)

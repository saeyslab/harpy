import dask.array as da
import numpy as np
import pytest
from spatialdata import SpatialData
from spatialdata.models import Image2DModel

from harpy import SpatialBounds
from harpy.image._contrast import enhance_contrast


def _small_image_sdata() -> SpatialData:
    """One channel of 30 x 40 pixels."""
    image = Image2DModel.parse(da.arange(30 * 40, dtype=np.uint16).reshape(1, 30, 40), dims=("c", "y", "x"))
    return SpatialData(images={"image": image})


def test_enhance_contrast_crops_to_spatial_bounds() -> None:
    sdata = enhance_contrast(
        _small_image_sdata(),
        image_name="image",
        output_image_name="clahe",
        depth=2,
        crd=SpatialBounds(x=(10, 30), y=(5, 20)),
    )

    assert sdata["clahe"].shape == (1, 15, 20)


def test_enhance_contrast_rejects_z_bounds_in_crd() -> None:
    with pytest.raises(ValueError, match=r"but harpy\.im\.enhance_contrast applies x and y bounds only"):
        enhance_contrast(
            _small_image_sdata(),
            image_name="image",
            output_image_name="clahe",
            crd=SpatialBounds(x=(10, 30), y=(5, 20), z=(0, 1)),
        )


def test_enhance_contrast(sdata_multi_c_no_backed: SpatialData):
    """
    Test enhance_contrast on 3D image with 2 channels.
    """
    sdata_multi_c_no_backed = enhance_contrast(
        sdata_multi_c_no_backed,
        image_name="combine_z_16bit",
        output_image_name="preprocessed_contrast",
        chunks=(1, 1, 200, 200),
        overwrite=True,
    )

    assert "preprocessed_contrast" in sdata_multi_c_no_backed.images
    assert isinstance(sdata_multi_c_no_backed, SpatialData)

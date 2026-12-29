import dask.array as da
import numpy as np
import pytest
from spatialdata import SpatialData
from spatialdata.models import Image2DModel

from harpy import SpatialBounds
from harpy.image._filters import gaussian_filtering, min_max_filtering


def _small_image_sdata() -> SpatialData:
    """One channel of 30 x 40 pixels."""
    image = Image2DModel.parse(da.arange(30 * 40, dtype=np.uint16).reshape(1, 30, 40), dims=("c", "y", "x"))
    return SpatialData(images={"image": image})


_FILTERINGS = [
    (min_max_filtering, "min_max_filtering", {"size_min_max_filter": 3}),
    (gaussian_filtering, "gaussian_filtering", {"sigma": 1}),
]


@pytest.mark.parametrize(("filtering", "name", "kwargs"), _FILTERINGS, ids=[name for _, name, _ in _FILTERINGS])
def test_filtering_crops_to_spatial_bounds(filtering, name: str, kwargs: dict) -> None:
    sdata = filtering(
        _small_image_sdata(),
        image_name="image",
        output_image_name="filtered",
        crd=SpatialBounds(x=(10, 30), y=(5, 20)),
        **kwargs,
    )

    assert sdata["filtered"].shape == (1, 15, 20)


@pytest.mark.parametrize(("filtering", "name", "kwargs"), _FILTERINGS, ids=[name for _, name, _ in _FILTERINGS])
def test_filtering_rejects_z_bounds_in_crd(filtering, name: str, kwargs: dict) -> None:
    with pytest.raises(ValueError, match=rf"but harpy\.im\.{name} applies x and y bounds only"):
        filtering(
            _small_image_sdata(),
            image_name="image",
            output_image_name="filtered",
            crd=SpatialBounds(x=(10, 30), y=(5, 20), z=(0, 1)),
            **kwargs,
        )


def test_min_max_filtering(sdata_multi_c_no_backed: SpatialData):
    """
    Test min max filtering on 3D image with 2 channels.
    """
    sdata_multi_c_no_backed = min_max_filtering(
        sdata_multi_c_no_backed,
        image_name="combine_z",
        output_image_name="preprocessed_min_max",
        overwrite=True,
    )

    assert "preprocessed_min_max" in sdata_multi_c_no_backed.images
    assert isinstance(sdata_multi_c_no_backed, SpatialData)


def test_gaussian_filtering(sdata_multi_c_no_backed: SpatialData):
    """
    Test gaussian filtering on 3D image with 2 channels.
    """
    sdata_multi_c_no_backed = gaussian_filtering(
        sdata_multi_c_no_backed,
        image_name="combine_z",
        output_image_name="preprocessed_gaussian",
        overwrite=True,
    )

    assert "preprocessed_gaussian" in sdata_multi_c_no_backed.images
    assert isinstance(sdata_multi_c_no_backed, SpatialData)

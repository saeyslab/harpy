import dask.array as da
import numpy as np
import pytest
from spatialdata import SpatialData
from spatialdata.models import Image2DModel

from harpy import SpatialBounds
from harpy.image._tiling import tiling_correction


def _tiled_image_sdata() -> SpatialData:
    """One channel of 8 x 8 pixels: four tiles of 4 x 4 pixels."""
    image = Image2DModel.parse(da.ones((1, 8, 8), dtype=np.uint16), dims=("c", "y", "x"))
    return SpatialData(images={"image": image})


# The crd checks run before the tiles are corrected, so these tests need neither basicpy nor squidpy.


def test_tiling_correction_rejects_crd_outside_the_image() -> None:
    sdata = _tiled_image_sdata()

    with pytest.raises(ValueError, match=r"does not overlap image element 'image', which spans x 0\.\.8 and y 0\.\.8"):
        tiling_correction(sdata, image_name="image", tile_size=4, crd=SpatialBounds(x=(100, 200), y=(100, 200)))

    assert "tiling_correction" not in sdata.images


def test_tiling_correction_rejects_z_bounds_in_crd() -> None:
    with pytest.raises(ValueError, match=r"but harpy\.im\.tiling_correction applies x and y bounds only"):
        tiling_correction(
            _tiled_image_sdata(), image_name="image", tile_size=4, crd=SpatialBounds(x=(0, 4), y=(0, 4), z=(0, 1))
        )

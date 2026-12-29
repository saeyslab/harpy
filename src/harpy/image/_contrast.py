from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from loguru import logger as log
from numpy.typing import NDArray
from spatialdata import SpatialData
from spatialdata.models.models import ScaleFactors_t

from harpy._spatial_bounds import SpatialBounds, _normalize_xy_spatial_bounds
from harpy.image._image import _get_spatial_element
from harpy.image._map import map_image

try:
    import cv2

    _ = cv2
except ImportError:
    log.warning("'OpenCV (cv2)' not installed, to use 'harpy.im.enhance_contrast' please install this library.")


def enhance_contrast(
    sdata: SpatialData,
    image_name: str | None = None,
    contrast_clip: float | list[float] = 3.5,
    chunks: str | tuple[int, ...] | int | None = 10000,
    depth: tuple[int, ...] | dict[int, int] | int = 3000,
    output_image_name: str = "clahe",
    crd: SpatialBounds | tuple[float, float, float, float] | None = None,
    to_coordinate_system: str = "global",
    scale_factors: ScaleFactors_t | None = None,
    overwrite: bool = False,
):
    """
    Enhance the contrast of an image in a SpatialData object.

    Contrast Limited Adaptive Histogram Equalization (CLAHE) is used.
    Compatibility with image elements that have either two or three spatial dimensions (c, (z), y, x).

    Parameters
    ----------
    sdata
        The SpatialData object containing the image to enhance.
    image_name
        The image element in `sdata` on which the enhance_contrast function will be applied.
        If not provided, the last image element in `sdata` is used.
    contrast_clip
        The clip limit for the CLAHE algorithm. Higher values result in stronger contrast enhancement
        but also stronger noise amplification.
        If provided as a list, the length must match the number of channels,
        as the parameter will be used to process the different channels.
    chunks
        Specification for rechunking the data before applying the function.
    depth
        The overlapping depth used in `dask.array.map_overlap`.
        If specified as a tuple or dict, it contains the depth used in 'y' and 'x' dimension.
    output_image_name
        The name of the image element where the enhanced image will be stored.
        The default value is "clahe".
    crd
        The region of the image to be processed, in `to_coordinate_system`, as :class:`harpy.SpatialBounds`,
        for example `hp.SpatialBounds(x=(x_min, x_max), y=(y_min, y_max))`. A tuple (x_min, x_max, y_min, y_max)
        is also accepted.
    to_coordinate_system
        The coordinate system to which the `crd` is specified. Ignored if `crd` is None.
    scale_factors
        Scale factors to apply for multiscale.
    overwrite
        If True overwrites the element if it already exists.

    Returns
    -------
    An updated `sdata` object with the contrast-enhanced image added as a new image element.

    Raises
    ------
    ValueError
        If the dimensions in `image_name` of `sdata` is not equal to (c,(z),y,x)
    ValueError
        If `crd` has z bounds, invalid bounds, or does not overlap `image_name`.

    Notes
    -----
    CLAHE is applied to each channel and z-stack (if the image is 3D) of the image separately.
    """

    def _apply_clahe(image: NDArray, contrast_clip: float = 3.5) -> NDArray:
        # input c, z , y, x
        # output c, z, y, x
        # squeeze dimension, and then put it back

        image_dim = image.ndim

        if image_dim == 3:
            if image.shape[0] == 1:
                image = np.squeeze(image, axis=0)
            else:
                raise ValueError("_apply_clahe only accepts c dimension equal to 1.")
        elif image_dim == 4:
            if image.shape[0] == 1 and image.shape[1] == 1:
                image = np.squeeze(image, axis=(0, 1))
            else:
                raise ValueError("_apply_clahe only accepts c and z dimension equal to 1.")
        else:
            raise ValueError("Please provide numpy array containing c,(z),y and x dimension.")

        clahe = cv2.createCLAHE(clipLimit=contrast_clip, tileGridSize=(8, 8))

        # if image.dtype != np.uint16:
        #    image = cv2.normalize(image, None, 0, np.iinfo(np.uint16).max, cv2.NORM_MINMAX).astype(np.uint16)

        image = clahe.apply(image)

        if image_dim == 3:
            image = image[None, ...]
        else:
            image = image[None, None, ...]

        return image

    if image_name is None:
        image_name = [*sdata.images][-1]
        log.warning(
            f"No image element specified. "
            f"Applying image processing on the last image element '{image_name}' of the provided SpatialData object."
        )

    se = _get_spatial_element(sdata, image_name)

    supported_dtypes = ["uint8", "uint16"]
    if se.dtype not in supported_dtypes:
        raise ValueError(
            f"Contrast enhancing via 'cv2.createCLAHE' is only supported for arrays of dtype '{supported_dtypes}', "
            f"while array is of dtype '{se.dtype}'. Please consider converting to one of these data types first."
        )

    if isinstance(contrast_clip, Iterable):
        assert len(contrast_clip) == len(se.c.data), (
            f"If 'contrast_clip' is provided as a list, it should match the number of channels in '{se}' ({len(se.c.data)})"
        )
        fn_kwargs = {key: {"contrast_clip": value} for (key, value) in zip(se.c.data, contrast_clip, strict=True)}
    else:
        fn_kwargs = {"contrast_clip": contrast_clip}

    sdata = map_image(
        sdata,
        image_name=image_name,
        output_image_name=output_image_name,
        func=_apply_clahe,
        fn_kwargs=fn_kwargs,
        chunks=chunks,
        blockwise=True,
        crd=_normalize_xy_spatial_bounds(crd, function="harpy.im.enhance_contrast"),
        to_coordinate_system=to_coordinate_system,
        scale_factors=scale_factors,
        overwrite=overwrite,
        depth=depth,
    )

    return sdata

from __future__ import annotations

from collections.abc import Iterable

import dask.array as da
import numpy as np
from dask.array import Array
from dask_image.ndfilters import gaussian_filter, maximum_filter, minimum_filter
from loguru import logger as log
from spatialdata import SpatialData
from spatialdata.models.models import ScaleFactors_t

from harpy._spatial_bounds import SpatialBounds, _normalize_xy_spatial_bounds
from harpy.image._map import _get_spatial_element, map_image


def min_max_filtering(
    sdata: SpatialData,
    image_name: str | None = None,
    size_min_max_filter: int | list[int] = 85,
    chunks: str | tuple[int, ...] | int | None = None,
    output_image_name: str = "min_max_filtered",
    crd: SpatialBounds | tuple[float, float, float, float] | None = None,
    to_coordinate_system: str = "global",
    scale_factors: ScaleFactors_t | None = None,
    overwrite: bool = False,
) -> SpatialData:
    """
    Apply min max filtering to an image in a SpatialData object using dask (using `dask_image.ndfilters.maximum_filter` and `dask_image.ndfilters.minimum_filter`).

    The size of the filter can be provided
    either as an integer or a list of integers corresponding to each channel.
    Compatibility with image elements that have either two or three spatial dimensions.

    Parameters
    ----------
    sdata
        Spatial data object containing the images to be processed.
    image_name
        The image element in `sdata` to run min_max_filtering on. If not provided, the last image element in `sdata` is used.
    size_min_max_filter
        Size of the min_max filter. If provided as a list, the length
        must match the number of channels.
    chunks
        Specification for rechunking the data before applying the function.
    output_image_name
        The name of the output element. Defaults to "min_max_filtered".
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
    The `sdata` object with the min max filtered image added.

    Raises
    ------
    ValueError
        If `size_min_max_filter` is a list and its length does not match the number of channels.
    ValueError
        If `crd` has z bounds, invalid bounds, or does not overlap `image_name`.

    Examples
    --------
    Apply min max filtering with a single size:

    >>> sdata = min_max_filtering(sdata, size_min_max_filtering=50)

    Apply min max filtering with different sizes for each channel:

    >>> sdata = min_max_filtering(sdata, size_min_max_filtering=[30, 50, 70])
    """

    def _apply_min_max_filter(image: Array, size_min_max_filter: int = 85) -> Array:
        def _to_odd(size_min_max_filter):
            if not isinstance(size_min_max_filter, int):
                log.warning(
                    "Non-integer value received for size_min_max_filter; it will be rounded to the nearest integer."
                )
                size_min_max_filter = int(np.round(size_min_max_filter))
            if size_min_max_filter % 2 == 0:
                log.warning(
                    f"Provided value for min max filter size is even ('{size_min_max_filter}'). "
                    f"To prevent unexpected output, we set min max filter to '{size_min_max_filter + 1}'."
                )
                return size_min_max_filter + 1
            else:
                return size_min_max_filter

        size_min_max_filter = _to_odd(size_min_max_filter)

        image_dim = image.ndim
        if image_dim == 3:
            if image.shape[0] == 1:
                image = da.squeeze(image, axis=0)
            else:
                raise ValueError("_apply_min_max_filtering only accepts c dimension equal to 1.")
        elif image_dim == 4:
            if image.shape[0] == 1 and image.shape[1] == 1:
                image = da.squeeze(image, axis=(0, 1))
            else:
                raise ValueError("_apply_min_max_filtering only accepts c and z dimension equal to 1.")
        else:
            raise ValueError("Please provide dask array containing c,(z),y and x dimension.")

        # Apply the minimum filter
        minimum_t = minimum_filter(image, size_min_max_filter)

        # Apply the maximum filter
        max_of_min_t = maximum_filter(minimum_t, size_min_max_filter)

        image = image - max_of_min_t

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

    if isinstance(size_min_max_filter, Iterable):
        assert len(size_min_max_filter) == len(se.c.data), (
            f"If 'size_min_max_filter' is provided as a list, it should match the number of channels in '{se}' ({len(se.c.data)})"
        )
        fn_kwargs = {
            key: {"size_min_max_filter": value}
            for (key, value) in zip(
                se.c.data,
                size_min_max_filter,
                strict=True,
            )
        }
    else:
        fn_kwargs = {"size_min_max_filter": size_min_max_filter}

    sdata = map_image(
        sdata,
        image_name=image_name,
        output_image_name=output_image_name,
        func=_apply_min_max_filter,
        fn_kwargs=fn_kwargs,
        chunks=chunks,
        blockwise=False,
        crd=_normalize_xy_spatial_bounds(crd, function="harpy.im.min_max_filtering"),
        to_coordinate_system=to_coordinate_system,
        scale_factors=scale_factors,
        overwrite=overwrite,
    )

    return sdata


def gaussian_filtering(
    sdata: SpatialData,
    image_name: str | None = None,
    sigma: int | list[int] = 6,
    chunks: str | tuple[int, ...] | int | None = None,
    output_image_name: str = "gaussian_filtered",
    crd: SpatialBounds | tuple[float, float, float, float] | None = None,
    to_coordinate_system: str = "global",
    scale_factors: ScaleFactors_t | None = None,
    overwrite: bool = False,
) -> SpatialData:
    """
    Apply Gaussian filtering to an image in a SpatialData object using dask.

    The sigma value can be provided, either as an integer or a list of integers corresponding to each channel.
    Compatibility with image elements that have either two or three spatial dimensions.
    See `scipy.ndimage.filters.gaussian_filter` for more info

    Parameters
    ----------
    sdata
        Spatial data object containing the images to be processed.
    image_name
        The image element in `sdata` to run min_max_filtering on. If not provided, the last image element in `sdata` is used.
    sigma
        Standard deviation for Gaussian kernel. If provided as a list, the length
        must match the number of channels.
    chunks
        Specification for rechunking the data before applying the function.
    output_image_name
        The name of the output element. Defaults to "gaussian_filtered".
    crd
        The region of the image to be processed, in `to_coordinate_system`, as :class:`harpy.SpatialBounds`,
        for example `hp.SpatialBounds(x=(x_min, x_max), y=(y_min, y_max))`. A tuple (x_min, x_max, y_min, y_max)
        is also accepted.
    to_coordinate_system
        The coordinate system to which the `crd` is specified. Ignored if `crd` is None.
    scale_factors
        Scale factors to apply for multiscale.
    overwrite: bool
        If True overwrites the element if it already exists.

    Returns
    -------
    The `sdata` object with the Gaussian filtered image added.

    Raises
    ------
    ValueError
        If `sigma` is a list and its length does not match the number of channels.
    ValueError
        If `crd` has z bounds, invalid bounds, or does not overlap `image_name`.

    Examples
    --------
    Apply Gaussian filtering with a single sigma for all channels:

    >>> sdata = gaussian_filtering(sdata, sigma=8)

    Apply gaussian filtering with different sigmas for each channel:

    >>> sdata = min_max_filtering(sdata, sigma=[6, 0, 4])

    Set `sigma` to zero to copy the channel (i.e. no Gaussian filter).
    """

    def _apply_gaussian_filter(image: Array, sigma: int) -> Array:
        # provide sigma==0 to copy the image (i.e. no gaussian filter)
        image_dim = image.ndim
        if image_dim == 3:
            if image.shape[0] == 1:
                image = da.squeeze(image, axis=0)
            else:
                raise ValueError("_apply_min_max_filtering only accepts c dimension equal to 1.")
        elif image_dim == 4:
            if image.shape[0] == 1 and image.shape[1] == 1:
                image = da.squeeze(image, axis=(0, 1))
            else:
                raise ValueError("_apply_min_max_filtering only accepts c and z dimension equal to 1.")
        else:
            raise ValueError("Please provide numpy array containing c,(z),y and x dimension.")
        image = gaussian_filter(image, sigma=sigma)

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

    if isinstance(sigma, Iterable):
        assert len(sigma) == len(se.c.data), (
            f"If 'sigma' is provided as a list, it should match the number of channels in '{se}' ({len(se.c.data)})"
        )
        fn_kwargs = {key: {"sigma": value} for (key, value) in zip(se.c.data, sigma, strict=True)}
    else:
        fn_kwargs = {"sigma": sigma}

    sdata = map_image(
        sdata,
        image_name=image_name,
        output_image_name=output_image_name,
        func=_apply_gaussian_filter,
        fn_kwargs=fn_kwargs,
        chunks=chunks,
        blockwise=False,
        crd=_normalize_xy_spatial_bounds(crd, function="harpy.im.gaussian_filtering"),
        to_coordinate_system=to_coordinate_system,
        scale_factors=scale_factors,
        overwrite=overwrite,
    )

    return sdata

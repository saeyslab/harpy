from __future__ import annotations

from collections.abc import Iterable

import dask.array as da
import numpy as np
from spatialdata import SpatialData
from spatialdata.models.models import ScaleFactors_t
from spatialdata.transformations import get_transformation

from harpy.image._image import _get_spatial_element, add_image
from harpy.image._map import map_image
from harpy.image._percentile import _percentile


def normalize(
    sdata: SpatialData,
    image_name: str,
    output_image_name: str,
    p_min: float | list[float] = 5.0,
    p_max: float | list[float] = 95.0,
    eps: float = 1e-20,
    scale_factors: ScaleFactors_t | None = None,
    overwrite: bool = False,
) -> SpatialData:
    """
    Normalize the intensity of an image element in a SpatialData object using specified percentiles.

    The normalization can be applied globally or individually to each channel, depending on whether `p_min` and `p_max`
    are provided as single values or as lists. This allows for flexible intensity scaling across multiple channels.

    The percentiles are exact, as :func:`numpy.percentile` with its default linear method, and taken over the pixel
    values that are not zero and not NaN; see :func:`harpy.im.percentile`. With single values, they are taken over all
    channels together; with lists, per channel, and per z-slice of a z-stack. They are computed when ``normalize`` is
    called, while the normalized image stays lazy.

    Parameters
    ----------
    sdata
        SpatialData object.
    image_name
        The image element in `sdata` to normalize.
    output_image_name
        The name of the output element where the normalized image will be stored.
    p_min
        The lower percentile for normalization. If provided as a list, the length
        must match the number of channels.
    p_max
        The upper percentile for normalization. If provided as a list, the length
        must match the number of channels.
    eps
        A small value added to the denominator to avoid division by zero.
    scale_factors
        Scale factors to apply for multiscale.
    overwrite
        If True, overwrites the element if it already exists.

    Returns
    -------
    The `sdata` object with the normalized image added.

    Raises
    ------
    ValueError
        If only one of `p_min` and `p_max` is a list, or if their lists do not have one value per channel.

    Examples
    --------
    Normalize all channels together, between the 5th and 95th percentiles of their pixel values:

    .. code-block:: python

        import harpy as hp

        sdata = hp.datasets.pixie_example()

        sdata = hp.im.normalize(
            sdata,
            image_name="raw_image_fov0",
            output_image_name="raw_image_fov0_normalized",
            p_min=5,
            p_max=95,
        )

    Normalize each channel between its own percentiles, with one value per channel:

    .. code-block:: python

        n_channels = len(hp.im.get_dataarray(sdata, element_name="raw_image_fov0").c)

        sdata = hp.im.normalize(
            sdata,
            image_name="raw_image_fov0",
            output_image_name="raw_image_fov0_normalized",
            p_min=[1] * n_channels,
            p_max=[99] * n_channels,
            overwrite=True,
        )
    """
    se = _get_spatial_element(sdata, image_name)

    per_channel = isinstance(p_min, Iterable)
    if per_channel != isinstance(p_max, Iterable):
        raise ValueError(
            "'p_min' and 'p_max' must both be single values, or both lists with one value per channel; found "
            f"{type(p_min).__name__} and {type(p_max).__name__}."
        )
    # With lists, each channel is normalized between its own percentiles.
    if per_channel:
        p_min, p_max = list(p_min), list(p_max)
        n_channels = len(se.c.data)
        if not len(p_min) == len(p_max) == n_channels:
            raise ValueError(
                f"'p_min' and 'p_max' have {len(p_min)} and {len(p_max)} values, but image element '{image_name}' has "
                f"{n_channels} channels: give one value per channel."
            )
        fn_kwargs = {
            key: {"p_min": p_min_value, "p_max": p_max_value, "eps": eps}
            for (key, p_min_value, p_max_value) in zip(se.c.data, p_min, p_max, strict=True)
        }
        sdata = map_image(
            sdata,
            image_name=image_name,
            output_image_name=output_image_name,
            func=_normalize,
            fn_kwargs=fn_kwargs,
            blockwise=False,
            scale_factors=scale_factors,
            overwrite=overwrite,
        )

    else:
        arr = _normalize(se.data, p_min=p_min, p_max=p_max, eps=eps)
        sdata = add_image(
            sdata,
            arr=arr,
            output_image_name=output_image_name,
            transformations=get_transformation(se, get_all=True),
            scale_factors=scale_factors,
            c_coords=se.c.data,
            overwrite=overwrite,
        )

    return sdata


def _normalize(arr: da.Array, p_min: float, p_max: float, eps: float = 1e-20, dtype=np.float32) -> da.Array:
    """Scale ``arr`` to [0, 1] between its ``p_min`` and ``p_max`` percentiles, clipping the values outside.

    The percentiles, of the values that are not zero and not NaN, are computed at once, both in the same passes, and
    cast to ``dtype``; the normalization itself stays lazy.
    """
    mi, ma = _percentile([arr], [p_min, p_max])[0].astype(dtype)
    eps = np.asarray(eps, dtype=dtype)

    arr = (arr - mi) / (ma - mi + eps)

    return da.clip(arr, 0, 1)


def _nonzero_nonnan_percentile(
    array: da.Array, q: float, internal_method: str = "tdigest", dtype=np.float32
) -> da.Array:
    """Computes the percentile of a dask array excluding all zeros and nans."""
    array = array.ravel()
    non_zero_non_nan_mask = (array != 0) & (~da.isnan(array))

    array = da.compress(non_zero_non_nan_mask, array)

    result = da.percentile(array, q=q, internal_method=internal_method).astype(dtype)
    # Dask returns a 0-D array for scalar q in newer versions and a length-1
    # array in older versions; support both without indexing errors.
    if result.ndim == 0:
        return result
    return result[0]


def _nonzero_nonnan_percentile_axis_0(arr: da.Array, q: float, internal_method: str = "tdigest", dtype=np.float32):
    results_percentile = []
    for i in range(arr.shape[0]):
        arr_percentile = _nonzero_nonnan_percentile(arr[i], q=q, internal_method=internal_method, dtype=dtype)
        results_percentile.append(arr_percentile)
    return da.stack(results_percentile, axis=0)

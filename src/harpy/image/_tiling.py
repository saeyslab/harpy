from __future__ import annotations

import dask.array as da
import numpy as np
from loguru import logger as log
from spatialdata import SpatialData
from spatialdata.models.models import ScaleFactors_t
from spatialdata.transformations import Translation, get_transformation

from harpy._spatial_bounds import SpatialBounds, _normalize_xy_spatial_bounds
from harpy.image._image import (
    _get_spatial_element,
    _get_translation,
    _raise_crd_outside_element,
    _substract_translation_crd,
    add_image,
)

try:
    import jax.numpy as jnp
    from basicpy import BaSiC
except ImportError:
    log.warning(
        "'jax' or 'basicpy' not installed, to use 'harpy.im.tiling_correction', please install these libraries."
    )

try:
    import cv2
except ImportError:
    log.warning("'OpenCV (cv2)' not installed, to use 'harpy.im.tiling_correction' please install this library.")

try:
    import squidpy as sq
except ImportError:
    log.warning("'squidpy' not installed, to use 'harpy.im.tiling_correction' please install this library.")


def tiling_correction(
    sdata: SpatialData,
    image_name: str | None = None,
    tile_size: int = 2144,
    crd: SpatialBounds | tuple[float, float, float, float] | None = None,
    to_coordinate_system: str = "global",
    scale_factors: ScaleFactors_t | None = None,
    output_image_name: str = "tiling_correction",
    overwrite: bool = False,
) -> tuple[SpatialData, list[np.ndarray]]:
    """
    Function corrects for the tiling effect that occurs in some image data (e.g. resolve data).

    The illumination within the tiles is adjusted, afterwards the tiles are connected as a whole image by inpainting the lines between the tiles.

    Parameters
    ----------
    sdata
        The SpatialData object containing the image data to correct.
    image_name
        The image element in `sdata` to be corrected for tiling effects. If not provided, the last image element in `sdata` is used.
    tile_size
        The size of the tiles in the image.
    crd
        The region of the image to correct, in `to_coordinate_system`, as :class:`harpy.SpatialBounds`, for
        example `hp.SpatialBounds(x=(x_min, x_max), y=(y_min, y_max))`. A tuple (x_min, x_max, y_min, y_max) is
        also accepted. The region is clipped to the image and rounded down to whole pixels.
    to_coordinate_system
        The coordinate system to which the `crd` is specified. Ignored if `crd` is None.
        If a `crd` is specified, only the coordinate system defined here will be kept in `output_image_name`.
    scale_factors
        Scale factors to apply for multiscale.
    output_image_name
        Name of the image element where the corrected image will be stored in the `sdata` object.
    overwrite
        If True overwrites the element if it already exists.

    Returns
    -------
    Updated `sdata` object containing the corrected image and a list of flatfield arrays with length equal to the number of channels.

    Raises
    ------
    ValueError
        If the image element does not contain exactly 2 spatial dimensions.
    ValueError
        If the dimensions of the image element are not multiples of the given tile size.
    ValueError
        If `crd` has z bounds, invalid bounds, or does not overlap `image_name`.

    Notes
    -----
    The function integrates the BaSiC algorithm for illumination correction and uses OpenCV's inpainting
    to stitch tiles together. It manages the pre- and post-processing of data, translation of coordinates,
    and addition of corrected image results back to the `sdata` object.
    """
    if image_name is None:
        image_name = [*sdata.images][-1]
        log.warning(
            f"No image element specified. "
            f"Applying image processing on the last image element '{image_name}' of the provided SpatialData object."
        )

    se = _get_spatial_element(sdata, element_name=image_name)

    if se.dims != ("c", "y", "x"):
        raise ValueError(
            "Tiling correction is only supported for images with 2 spatial dimensions, "
            f"while provided image element ({image_name}) has dimensions {se.ndim}."
        )

    if se.sizes["x"] % tile_size or se.sizes["y"] % tile_size:
        raise ValueError(
            f"Spatial Dimension of image element '{image_name}' ({se.shape}) on which to run the "
            f"tilingCorrection is not a multiple of the given tile size ({tile_size})."
        )

    # crd is specified on original uncropped pixel coordinates
    # need to substract possible translation, because we use crd to crop imagecontainer, which does not take
    # translation into account
    if crd is not None:
        bounds = _normalize_xy_spatial_bounds(crd, function="harpy.im.tiling_correction")
        crd = _substract_translation_crd(
            spatial_image=se, crd=bounds.as_tuple(), to_coordinate_system=to_coordinate_system
        )
        if crd is None:
            _raise_crd_outside_element(bounds, se, to_coordinate_system=to_coordinate_system, element_name=image_name)
        tx, ty = _get_translation(se, to_coordinate_system=to_coordinate_system)

    result_list = []
    flatfields = []

    for channel in se.c.data:
        channel_idx = list(se.c.data).index(channel)
        ic = sq.im.ImageContainer(se.isel(c=channel_idx), layer=image_name)

        # Create the tiles
        tiles = ic.generate_equal_crops(size=tile_size, as_array=image_name)
        tiles = np.array([tile + 1 if ~np.any(tile) else tile for tile in tiles])
        black = np.array([1 if ~np.any(tile - 1) else 0 for tile in tiles])

        # create the masks for inpainting
        i_mask = (
            np.block(
                [
                    list(tiles[i : i + (ic.shape[1] // tile_size)])
                    for i in range(0, len(tiles), ic.shape[1] // tile_size)
                ]
            ).astype(np.uint16)
            == 0
        )

        basic = BaSiC(smoothness_flatfield=1)
        basic.fit(tiles)
        if jnp.isnan(basic._reweight_score).item():
            log.warning(
                f"Basicpy model used for illumination correction for channel '{channel}' did not converge. "
                "Illumination correction will be skipped. Continuing with inpainting. Please consider using a larger image ( more tiles )."
            )
            flatfields.append(None)
            tiles_corrected = tiles
        else:
            flatfields.append(basic.flatfield)
            tiles_corrected = basic.transform(tiles)

        tiles_corrected = np.array(
            [tiles[number] if black[number] == 1 else tile for number, tile in enumerate(tiles_corrected)]
        )

        # Stitch the tiles back together
        i_new = np.block(
            [
                list(tiles_corrected[i : i + (ic.shape[1] // tile_size)])
                for i in range(0, len(tiles_corrected), ic.shape[1] // tile_size)
            ]
        ).astype(np.uint16)

        ic = sq.im.ImageContainer(i_new, layer=image_name)

        ic.add_img(
            i_mask.astype(np.uint8),
            layer="mask_black_lines",
        )

        if crd is not None:
            x0 = crd[0]
            x_size = crd[1] - crd[0]
            y0 = crd[2]
            y_size = crd[3] - crd[2]
            ic = ic.crop_corner(y=y0, x=x0, size=(y_size, x_size))

        # Perform inpainting
        ic.apply(
            {"0": cv2.inpaint},
            layer=image_name,
            drop=False,
            channel=0,
            new_layer=output_image_name,
            copy=False,
            # chunks=10,
            fn_kwargs={
                "inpaintMask": ic.data.mask_black_lines.squeeze().to_numpy(),
                "inpaintRadius": 55,
                "flags": cv2.INPAINT_NS,
            },
        )

        # result for each channel
        result_list.append(ic[output_image_name].data)

    # make one dask array of shape (c,y,x)
    result = da.concatenate(result_list, axis=-1).transpose(3, 0, 1, 2).squeeze(-1)

    if crd is not None:
        tx = tx + crd[0]
        ty = ty + crd[2]

        translation = Translation([tx, ty], axes=("x", "y"))

    else:
        translation = None
        transformations = get_transformation(se, get_all=True)

    sdata = add_image(
        sdata,
        arr=result,
        output_image_name=output_image_name,
        chunks=result.chunksize,
        transformations={to_coordinate_system: translation} if translation is not None else transformations,
        scale_factors=scale_factors,
        c_coords=se.c.data,
        overwrite=overwrite,
    )

    return sdata, flatfields

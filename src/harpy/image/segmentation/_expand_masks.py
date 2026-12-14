from __future__ import annotations

from numpy.typing import NDArray
from skimage.segmentation import expand_labels as skimage_expand_labels
from spatialdata import SpatialData
from spatialdata.models.models import ScaleFactors_t

from harpy.image._image import _get_spatial_element
from harpy.image.segmentation._map import map_labels


def expand_labels(
    sdata: SpatialData,
    labels_name: str,
    distance: int = 10,
    chunks: str | int | tuple[int, int] | None = None,
    output_labels_name: str | None = None,
    output_shapes_name: str | None = None,
    scale_factors: ScaleFactors_t | None = None,
    overwrite: bool = False,
) -> SpatialData:
    """
    Expand cells in the labels element `labels_name` using `skimage.segmentation.expand_labels`.

    Parameters
    ----------
    sdata
        The SpatialData object containing the labels element to be expanded.
    labels_name
        The name of the labels element to be expanded.
    distance
        distance passed to skimage.segmentation.expand_labels.
    chunks
        The chunk size in `y` and `x` for the Dask computation, or "auto" to let Dask choose it. If None, the
        chunks of `labels_name` are used. Chunks must be at least `distance` pixels in `y` and `x`.
    output_labels_name
        The name of the output labels element where results will be stored. This must be specified.
    output_shapes_name
        The name for the new shapes element generated from the expanded labels element. If None, no shapes
        element is created. Default is None.
    scale_factors
        Scale factors to apply for multiscale.
    overwrite
        If True, overwrites `output_labels_name` and `output_shapes_name` if they already exist in `sdata`.

    Returns
    -------
    The modified SpatialData object with the expanded labels element.

    Raises
    ------
    ValueError
        If the chunks are smaller than `distance` pixels in `y` or `x`.

    Notes
    -----
    The function works with Dask arrays and can handle large datasets that don't fit into memory.

    Each chunk is expanded together with `distance` pixels of its neighbouring chunks. These hold every
    label that can grow into the chunk, so the result is the same as expanding the whole labels element at
    once. Expanded labels keep their ids, so the chunks need no linking.

    Examples
    --------
    >>> sdata = expand_labels(
            sdata,
            labels_name='segmentation_mask',
            distance=10,
            chunks=(1024, 1024),
            output_labels_name='segmentation_mask_expanded',
            output_shapes_name='segmentation_mask_expanded_boundaries',
            overwrite=True,
        )
    """
    _check_chunks_hold_distance(sdata, labels_name=labels_name, chunks=chunks, distance=distance)

    sdata = map_labels(
        sdata,
        labels_name=[labels_name],
        func=_expand_cells,
        # A label can grow at most `distance` pixels, so with `distance` pixels of its neighbours, a chunk sees every
        # label that can grow into it. Labels keep their ids across chunks, so the overlap is trimmed off without
        # linking the chunks.
        depth=distance,
        chunks=chunks,
        output_labels_name=output_labels_name,
        output_shapes_name=output_shapes_name,
        scale_factors=scale_factors,
        overwrite=overwrite,
        relabel_chunks=False,
        trim=True,
        distance=distance,
    )

    return sdata


def _check_chunks_hold_distance(
    sdata: SpatialData,
    labels_name: str,
    chunks: str | int | tuple[int, int] | None,
    distance: int,
) -> None:
    """Raise if a chunk is smaller than `distance` in `y` or `x`, so that it can not load `distance` pixels of its neighbours.

    `map_labels` would instead shrink the depth to a quarter of the chunk size, and the expansion would no longer be
    the same as expanding the whole labels element at once.
    """
    x_label = _get_spatial_element(sdata, element_name=labels_name).data
    if chunks is not None:
        if not isinstance(chunks, int | str):
            # `chunks` holds `y` and `x`; keep the `z` dimension of 3D labels in one chunk, as `map_labels` does.
            chunks = (*x_label.shape[:-2], *chunks)
        x_label = x_label.rechunk(chunks)
    chunk_size_y, chunk_size_x = x_label.chunksize[-2:]
    if distance > min(chunk_size_y, chunk_size_x):
        raise ValueError(
            f"harpy.im.expand_labels expands each chunk together with `distance` ({distance}) pixels of its "
            f"neighbouring chunks, so chunks must be at least {distance} pixels in y and x, but the chunks of labels "
            f"element '{labels_name}' are {chunk_size_y} x {chunk_size_x} pixels (y x). Pass `chunks` of at least "
            f"{distance} pixels in y and x."
        )


def _expand_cells(
    x_label: NDArray,
    distance: int,
) -> NDArray:
    # input and output is numpy array of shape (z,y,x)

    assert x_label.ndim == 3
    x_label = skimage_expand_labels(x_label, distance=distance)

    return x_label

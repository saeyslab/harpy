from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Any

import dask.array as da
import numpy as np
from dask.array import Array
from loguru import logger as log
from numpy.typing import NDArray
from spatialdata import SpatialData
from spatialdata.models.models import ScaleFactors_t
from spatialdata.transformations import Translation, get_transformation

from harpy._storage._workspace import _checkpoint, _staging_workspace
from harpy.image._image import (
    _get_spatial_element,
    add_labels,
)
from harpy.image.segmentation._utils import (
    _SEG_DTYPE,
    _add_depth_to_chunks_size,
    _check_boundary,
    _link_labels,
    _rechunk_overlap,
)
from harpy.shape._shape import add_shapes


def map_labels(
    sdata: SpatialData,
    func: Callable[..., NDArray | Array],
    labels_name: list[str] | str,
    output_labels_name: str | None = None,
    output_shapes_name: str | None = None,
    depth: tuple[int, int] | int = 100,
    chunks: str | int | tuple[int, int] | None = None,
    scale_factors: ScaleFactors_t | None = None,
    overwrite: bool = False,
    relabel_chunks: bool = True,
    trim: bool = False,  # set to True if you do not expect chunking effects from func, e.g. func is a filter on size, or on shape of individual labels.
    iou_depth: tuple[int, int] | int = 2,
    iou_threshold: float = 0.7,
    **kwargs: Any,  # keyword arguments to be passed to func
) -> SpatialData:
    """Apply a function to one or more labels elements chunk by chunk, and add the result as a labels element.

    Each chunk of the labels elements in ``labels_name`` is passed to ``func``
    together with ``depth`` pixels of its neighbouring chunks, so that Dask can
    process labels elements that do not fit into memory. The labels that
    ``func`` returns are then combined across chunks in one of two ways:

    - ``trim=False``: the overlap is cut back to ``iou_depth`` pixels on each
      side of a chunk border, and labels of neighbouring chunks whose
      intersection over union in that strip is at least ``iou_threshold`` are
      linked into one label, which takes the smallest id among them.
    - ``trim=True``: the overlap is cut off, and the chunks are not linked.

    With ``relabel_chunks=True``, the ids that ``func`` returns need to be
    unique only within a chunk, such as the ids ``1..n`` of a segmentation
    model: each id is made unique across chunks before the chunks are
    combined. With ``relabel_chunks=False``, ``func`` must return ids that are
    unique across chunks, for example by keeping the ids of its input.

    Parameters
    ----------
    sdata
        SpatialData object containing the labels elements in ``labels_name``.
        If it is backed by a store, the store must be local; see Notes.
    func
        Function applied to each chunk. It receives one NumPy array per labels
        element in ``labels_name``, as positional arguments in that order, each
        of shape ``(z, y, x)`` and including the overlap of ``depth`` pixels;
        ``z`` has size 1 for 2D labels. It also receives ``**kwargs``, and
        returns one labels array of the same shape.
    labels_name
        Labels element, or list of labels elements, to pass to ``func``. They
        must have the same shape and the same transformations.
    output_labels_name
        Name of the labels element to write the result to. Required.
    output_shapes_name
        Name of the shapes element to write the polygons of the resulting
        labels to. If ``None``, no shapes element is written.
    depth
        Number of pixels that each chunk loads from its neighbouring chunks
        before ``func`` is applied: an int for ``y`` and ``x``, or a tuple
        ``(y, x)``. With ``trim=False``, set it larger than the diameter of the
        objects, so that neighbouring chunks agree on the objects that cross
        their border. It must be at least ``iou_depth``. If it exceeds the chunk
        size, it is reduced to a quarter of the chunk size.
    chunks
        Chunk size in ``y`` and ``x`` to rechunk the labels elements to before
        ``func`` is applied: an int for both, a tuple ``(y, x)``, or ``"auto"``.
        If ``None``, the chunks of the labels elements are kept.
    scale_factors
        Scale factors for a multiscale output labels element. If ``None``, a
        single scale is written.
    overwrite
        Whether existing ``output_labels_name`` and ``output_shapes_name``
        elements may be replaced.
    relabel_chunks
        Whether to make the ids that ``func`` returns unique across chunks,
        before the chunks are combined. Use ``True`` when ``func`` numbers
        objects per chunk, and ``False`` when it keeps ids that are unique
        across chunks.
    trim
        Whether to cut off the overlap without linking the chunks. Use ``True``
        only when each chunk, given ``depth`` pixels of its neighbours, labels
        its own pixels as ``func`` would label the whole labels element, and
        with ``relabel_chunks=False``: objects that cross a chunk border are
        not joined.
    iou_depth
        Width, in pixels, of the strip on each side of a chunk border in which
        the labels of neighbouring chunks are compared for linking: an int for
        ``y`` and ``x``, or a tuple ``(y, x)``. Ignored if ``trim=True``.
    iou_threshold
        Minimum intersection over union, in that strip, for two labels of
        neighbouring chunks to be linked. Ignored if ``trim=True``.
    **kwargs
        Keyword arguments passed to ``func``.

    Returns
    -------
    spatialdata.SpatialData
        The supplied ``sdata``, with the labels element ``output_labels_name``
        and, if given, the shapes element ``output_shapes_name``.

    Raises
    ------
    ValueError
        If ``output_labels_name`` is ``None``; if a labels element in
        ``labels_name`` is not in ``sdata``; if ``iou_depth`` is larger than
        ``depth`` while ``trim=False``; if ``sdata`` is backed by a remote
        store, because intermediate results are written beside the store; or
        if ``sdata`` is backed and already holds an output element, without
        ``overwrite=True``.

    Notes
    -----
    With ``trim=False``, the result of ``func`` is computed once before the
    chunks are linked: if ``sdata`` is backed, into a temporary folder beside
    its store, ``.<store name>.harpy-map_labels-<token>``, which is removed
    afterwards, also after a failure; otherwise in memory.

    With ``relabel_chunks=True``, the ids of the result encode the chunk they
    come from, so they are not consecutive.

    See Also
    --------
    harpy.im.expand_labels : Expand labels, with ``trim=True`` and ``relabel_chunks=False``.
    harpy.im.align_labels : Give the labels of one labels element the ids of another, with linking.
    harpy.im.segment : Segment an image element chunk by chunk, with the same linking.
    """
    fn_kwargs = kwargs

    labels_name = (
        list(labels_name) if isinstance(labels_name, Iterable) and not isinstance(labels_name, str) else [labels_name]
    )

    if output_labels_name is None:
        raise ValueError("Please specify a name for the output element.")

    # first do the precondition.
    def _get_labels_elements(sdata: SpatialData, labels_name: list[str]) -> tuple[list[Array], Translation]:
        """
        Get labels elements.

        Process multiple labels elements and return the label data (list of dask arrays)
        and the translation associated with the dask arrays.
        """
        # sanity check
        for element_name in labels_name:
            if element_name not in [*sdata.labels]:
                raise ValueError(
                    f"Labels element '{element_name}' not found in available labels elements '{[*sdata.labels]}' of sdata."
                )
        labels_data = []

        # Initial checks for the first labels element to set a reference for comparison
        first_se = _get_spatial_element(sdata, element_name=labels_name[0])
        first_x_label = first_se.data
        first_transformations = get_transformation(first_se, get_all=True)

        for element_name in labels_name:
            se = _get_spatial_element(sdata, element_name=element_name)
            x_label = se.data
            transformations = get_transformation(se, get_all=True)

            # Ensure the shape is the same as the first labels element
            assert x_label.shape == first_x_label.shape, (
                f"Only arrays with same shape are currently supported, "
                f"but labels element with name {element_name} has shape {x_label.shape}, "
                f"while the first labels element has shape {first_x_label.shape}"
            )

            # Ensure the translation is the same as the first labels element
            assert transformations == first_transformations, (
                f"Provided labels elements '{labels_name}' should all have the same transformations defined on them."
            )

            labels_data.append(x_label)

        return labels_data, first_transformations

    labels_arrays, transformations = _get_labels_elements(sdata, labels_name=labels_name)

    # kwargs to be passed to map_overlap/map_blocks
    kwargs = {}
    kwargs.setdefault("depth", depth)
    kwargs.setdefault("chunks", chunks)
    kwargs.setdefault("iou_depth", iou_depth)
    kwargs.setdefault("iou_threshold", iou_threshold)

    # Writing the labels still reads the intermediate results, so the workspace must outlive `add_labels`.
    with _staging_workspace(sdata, function="harpy.im.map_labels") as workspace:
        # labels_arrays is a list of dask arrays
        # do some processing on the labels
        array = _combine_dask_arrays(
            labels_arrays,
            relabel_chunks=relabel_chunks,
            trim=trim,
            func=func,
            workspace=workspace,
            fn_kwargs=fn_kwargs,
            **kwargs,
        )

        sdata = add_labels(
            sdata,
            array,
            output_labels_name=output_labels_name,
            chunks=chunks,
            transformations=transformations,
            scale_factors=scale_factors,
            overwrite=overwrite,
        )

    # only calculate shapes element if it is specified
    if output_shapes_name is not None:
        se_labels = _get_spatial_element(sdata, element_name=output_labels_name)

        # convert the labels to polygons and add them as shapes element to sdata
        sdata = add_shapes(
            sdata,
            input=se_labels.data,
            output_shapes_name=output_shapes_name,
            transformations=transformations,
            overwrite=overwrite,
        )

    return sdata


def _combine_dask_arrays(
    labels_arrays: Iterable[Array],
    relabel_chunks: bool,
    trim: bool,
    func: Callable[..., NDArray],
    workspace: Path | None,
    fn_kwargs: Mapping[str, Any] = MappingProxyType({}),  # keyword arguments to be passed to func
    **kwargs: Any,  # keyword arguments to be passed to map_overlap/map_blocks
) -> Array:
    # combines a list of dask arrays

    if not labels_arrays:
        raise ValueError("No arrays provided")

    # Check for consistent shapes
    first_shape = labels_arrays[0].shape
    for x_label in labels_arrays:
        assert x_label.shape == first_shape, "Only arrays with same shape are currently supported."

    chunks = kwargs.pop("chunks", None)
    depth = kwargs.pop("depth", 100)
    iou_depth = kwargs.pop("iou_depth", 2)
    iou_threshold = kwargs.pop("iou_threshold", 0.7)
    boundary = kwargs.pop("boundary", "reflect")

    # First make dimension uniform (z,y,x).
    _to_squeeze = False
    _labels_arrays = []
    for x_label in labels_arrays:
        if x_label.ndim == 2:
            _to_squeeze = True
            _labels_arrays.append(x_label[None, ...])
        else:
            _labels_arrays.append(x_label)

    _x_label = _labels_arrays[0]

    def _fix_depth(_depth):
        if isinstance(_depth, int):
            _depth = {0: 0, 1: _depth, 2: _depth}
        else:
            assert len(_depth) == _x_label.ndim - 1, "Please (only) provide depth for ( 'y', 'x')."
            # set depth for every dimension
            _depth = {0: 0, 1: _depth[0], 2: _depth[1]}
        return _depth

    depth = _fix_depth(depth)
    if not trim:
        iou_depth = _fix_depth(iou_depth)

    if chunks is not None:
        if not isinstance(chunks, int | str):
            assert len(chunks) == _x_label.ndim - 1, "Please (only) provide chunks for ( 'y', 'x')."
            chunks = (_x_label.shape[0], chunks[0], chunks[1])

    _check_boundary(boundary)

    rechunked_arrays = []
    for i, x_label in enumerate(_labels_arrays):
        #  rechunk so that we ensure minimum chunksize, in order to control output_chunks sizes.
        x_label = _rechunk_overlap(x_label, depth=depth, chunks=chunks)
        assert x_label.numblocks[0] == 1, (
            f"Expected the number of blocks in the Z-dimension to be `1`, found `{x_label.numblocks[0]}`."
        )

        if i == 0:
            # output_chunks can be derived from any rechunked x_label in labels_arrays
            output_chunks = _add_depth_to_chunks_size(x_label.chunks, depth)
            # else:
            #    output_chunks = x_label.chunks

        rechunked_arrays.append(x_label)

    # num_blocks is same for all arrays
    num_blocks = rechunked_arrays[0].numblocks
    shift = int(np.prod(num_blocks[0] * num_blocks[1] * num_blocks[2]) - 1).bit_length()

    x_labels = da.map_overlap(
        lambda *arrays, block_id=None, **kw: _process_masks(
            *arrays, block_id=block_id, **kw
        ),  # Unpack and pass all arrays to _process_masks
        *rechunked_arrays,  # Unpack the list of Dask arrays as individual arguments
        dtype=_SEG_DTYPE,
        trim=trim,  # we do not trim, but we clean up and merge in subsequent steps.
        allow_rechunk=False,  # already dealed with correcting for case where depth > chunksize
        chunks=output_chunks,  # e.g. ((7,) ,(1024+60, 1024+60, 452+60), (1024+60, 1024+60, 452+60), ),
        depth=depth,
        boundary=boundary,
        num_blocks=num_blocks,
        shift=shift,
        relabel_chunks=relabel_chunks,
        _func=func,  # _func will be passed to _process_masks
        fn_kwargs=fn_kwargs,  # keyword arguments to be passed to func
        **kwargs,  # additional kwargs passed to map_overlap
    )

    # x_labels = x_labels.rechunk(x_labels.chunksize)
    # return x_labels.squeeze(0)

    if not trim:
        # Compute the labels once: on disk in the workspace if sdata is backed, to reduce memory, else in memory.
        x_labels = _checkpoint(x_labels, workspace, name="labels")

        log.info("Linking labels across chunks.")

        iou_depth = da.overlap.coerce_depth(len(depth), iou_depth)

        if any(iou_depth[ax] > depth[ax] for ax in depth.keys()):
            raise ValueError(f"iou_depth {iou_depth} > depth {depth}")

        trim_depth = {k: depth[k] - iou_depth[k] for k in depth.keys()}

        x_labels = da.overlap.trim_internal(x_labels, trim_depth, boundary=boundary)
        x_labels = _link_labels(
            x_labels,
            iou_depth,
            iou_threshold=iou_threshold,
        )

        x_labels = da.overlap.trim_internal(x_labels, iou_depth, boundary=boundary)

    x_labels = x_labels.rechunk(x_labels.chunksize)

    # squeeze if a trivial dimension was added.
    if _to_squeeze:
        x_labels = x_labels.squeeze(0)

    return x_labels


def _process_masks(
    *arrays: NDArray,
    block_id: tuple[int, ...],
    num_blocks: tuple[int, ...],
    shift: int,
    relabel_chunks: bool,
    _func: Callable,
    fn_kwargs: Mapping[str, Any] = MappingProxyType({}),
):
    if len(num_blocks) == 3:
        if num_blocks[0] != 1:
            raise ValueError(f"Expected the number of blocks in the Z-dimension to be `1`, found `{num_blocks[0]}`.")
        block_num = block_id[0] * (num_blocks[1] * num_blocks[2]) + block_id[1] * (num_blocks[2]) + block_id[2]

    else:
        raise ValueError(f"Expected `3` dimensional chunks, found `{len(num_blocks)}`.")

    x_label = _func(*arrays, **fn_kwargs)

    if relabel_chunks:
        mask: NDArray = x_label > 0
        x_label[mask] = (x_label[mask] << shift) | block_num

    else:
        pass
        # log.warning(
        #    f"Chunks are not relabeled. "
        #    f"Please make sure that provided Callable {_func} returns unique labels across chunks, otherwise collisions can be expected."
        # )

    return x_label

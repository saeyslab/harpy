from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Mapping
from copy import deepcopy
from pathlib import Path
from types import MappingProxyType
from typing import Any

import dask.array as da
import numpy as np
from dask.array import Array
from loguru import logger as log
from numpy.typing import NDArray
from spatialdata import SpatialData, bounding_box_query
from spatialdata.models._utils import MappingToCoordinateSystem_t
from spatialdata.models.models import ScaleFactors_t
from spatialdata.transformations import get_transformation
from xarray import DataArray

from harpy._storage._workspace import _checkpoint, _staging_workspace
from harpy.image._image import (
    _fix_dimensions,
    _get_spatial_element,
    add_labels,
)
from harpy.image.segmentation._align_masks import align_labels
from harpy.image.segmentation._utils import (
    _SEG_DTYPE,
    _add_depth_to_chunks_size,
    _check_boundary,
    _clean_up_masks,
    _link_labels,
    _merge_masks,
    _rechunk_overlap,
    _substract_depth_from_chunks_size,
)
from harpy.image.segmentation.segmentation_models._cellpose import cellpose_callable as _model
from harpy.shape._shape import add_shapes


def segment(
    sdata: SpatialData,
    image_name: str,
    image_channels: int | str | Iterable[int | str] | None = None,
    model: Callable[..., NDArray] = _model,
    output_labels_name: str | list[str] = "segmentation_mask",
    output_shapes_name: str | list[str] | None = "segmentation_mask_boundaries",
    labels_name_align: str | None = None,
    depth: tuple[int, int] | int = 100,
    chunks: str | int | tuple[int, int] | None = None,
    boundary: str = "reflect",
    trim: bool = False,
    iou: bool = True,
    iou_depth: tuple[int, int] | int = 2,
    iou_threshold: float = 0.7,
    crd: tuple[int, int, int, int] | None = None,
    to_coordinate_system: str = "global",
    scale_factors: ScaleFactors_t | None = None,
    overwrite: bool = False,
    **kwargs: Any,
) -> SpatialData:
    """
    Segment images using a provided model and add segmentation results (labels element and shapes element) to the SpatialData object.

    Parameters
    ----------
    sdata
        The SpatialData object containing the image element to segment.
    image_name
        The image element in `sdata` to be segmented.
    image_channels
        Channel coordinate or coordinates from `image_name` to pass to the segmentation model. The requested order is
        preserved. Selection is lazy and does not create an intermediate image. If `None`, all image channels are used.
        This is distinct from a model-specific `channels` keyword supplied through `**kwargs`.
    model
        The segmentation model function used to process the images.
        Callable should take as input numpy arrays of dimension `(z,y,x,c)` and return labels of dimension `(z,y,x,c)`. It can have an arbitrary number of other parameters.
    output_labels_name
        Name of the labels element in which segmentation results will be stored in `sdata`.
        Can be a list of strings, if `model` returns multi channel mask.
        If provided as a list, its length should match the `c` dimension of the output of `model`.
    output_shapes_name
        Name of the shapes element where boundaries obtained output_labels_name will be stored. If set to None, shapes won't be stored.
        Can be a list of strings, if `model` returns multi channel mask.
        If provided as a list, its length should match the `c` dimension of the output of `model`.
    labels_name_align
        Name of the labels element in `output_labels_name` to align to if `model` retuns multi channel mask.
    depth
        The depth in `y` and x dimension. The depth parameter is passed to `dask.array.map_overlap`. If trim is set to `False`,
        it's recommended to set the depth to a value greater than twice the estimated diameter of the cells/nulcei.
    chunks
        Chunk sizes for processing. Can be a string, integer or tuple of integers. If chunks is a `tuple`,
        they  contain the chunk size that will be used in `y` and `x` dimension. Chunking in `z` or `c` dimension is not supported.
    boundary
        Boundary parameter passed to `dask.array.map_overlap`.
    trim
        If set to `True`, overlapping regions will be processed using the `squidpy` algorithm.
        If set to `False`, the `harpy` algorithm will be employed instead. For dense cell distributions,
        we recommend setting trim to `False`.
    iou
        If set to `True`, will try to harmonize labels across chunks using a label adjacency graph with an iou threshold (see `harpy.image.segmentation.utils._link_labels`). If set to `False`, conflicts will be resolved using an algorithm that only retains masks with the center in the chunk.
        Setting `iou` to `False` gives good results if there is reasonable agreement of the predicted labels across adjacent chunks.
    iou_depth
        iou depth used for harmonizing labels across chunks. Note that if `labels_name_align` is specified, `iou_depth` will also be used for harmonizing labels between different chunks.
    iou_threshold
        iou threshold used for harmonizing labels across chunks. Note that if `labels_name_align` is specified, `iou_threshold` will also be used for harmonizing labels between different chunks.
    crd
        The coordinates specifying the region of the image to be segmented. Defines the bounds `(x_min, x_max, y_min, y_max)`.
    to_coordinate_system
        The coordinate system to which the `crd` is specified. Ignored if `crd` is None.
    scale_factors
        Scale factors to apply for multiscale.
    overwrite
        If `True`, overwrites the existing output elements if they exist. Otherwise, raises an error if they exist.
    **kwargs
        Additional keyword arguments passed to the provided `model`.

    Returns
    -------
    Updated `sdata` object containing the segmentation results.

    Raises
    ------
    TypeError
        If the provided `model` is not a callable.
    ValueError
        If `sdata` is backed by a remote store. Intermediate results are written beside the store, which requires a
        local store.

    Example
    --------
    .. code-block:: python

        import os
        import harpy as hp

        from spatialdata import read_zarr
        from dask.distributed import LocalCluster, Client

        cluster = LocalCluster(
            n_workers=1,
            threads_per_worker=1,
        )
        client = Client(cluster)

        print(client.dashboard_link)

        sdata = hp.datasets.resolve_example()

        # Write to a Zarr store for optimal performance
        sdata.write(
            os.path.join(os.environ.get("TMPDIR"), "sdata.zarr"),
            overwrite=True,
        )
        sdata = read_zarr(sdata.path)

        sdata = hp.im.segment(
            sdata,
            image_name="raw_image",
            crd=[1000, 2000, 3000, 4000],  # only segment a crop
            output_labels_name="segmentation_mask_computed",
            output_shapes_name=None,
            model=hp.im.cellpose_callable,
            # Keyword arguments passed to the model
            flow_threshold=0.8,
        )

        client.close()

        hp.pl.plot_sdata(
            sdata,
            image_name="raw_image",
            labels_name="segmentation_mask_computed",
            crd=[1000, 2000, 3000, 4000],
        )
    """
    fn_kwargs = kwargs

    if not callable(model):
        raise TypeError(f"Expected `model` to be a callable, found `{type(model)}`.")

    # kwargs to be passed to map_overlap/map_blocks
    kwargs = {}
    kwargs.setdefault("depth", depth)
    kwargs.setdefault("boundary", boundary)
    kwargs.setdefault("chunks", chunks)
    kwargs.setdefault("trim", trim)
    kwargs.setdefault("iou", iou)
    kwargs.setdefault("iou_depth", iou_depth)
    kwargs.setdefault("iou_threshold", iou_threshold)

    segmentation_model = SegmentationModelStains(model)

    sdata = segmentation_model._segment_element(
        sdata,
        image_name=image_name,
        output_labels_name=output_labels_name,
        output_shapes_name=output_shapes_name,
        labels_name_align=labels_name_align,
        crd=crd,
        to_coordinate_system=to_coordinate_system,
        scale_factors=scale_factors,
        overwrite=overwrite,
        image_channels=image_channels,
        fn_kwargs=fn_kwargs,
        **kwargs,
    )
    return sdata


class SegmentationModel(ABC):
    def __init__(self, model: Callable[..., NDArray]):
        self._model = model

    @abstractmethod
    def _segment_element(
        self,
        sdata: SpatialData,
        *args,
        **kwargs,
    ) -> SpatialData:
        pass

    def _precondition_output_element_names(
        self, output_labels_name: str | list[str] | None, output_shapes_name: str | list[str] | None
    ) -> tuple[list[str] | None, list[str] | None]:
        def _fix_name(name: str | Iterable[str]):
            return list(name) if isinstance(name, Iterable) and not isinstance(name, str) else [name]

        if output_labels_name is not None:
            output_labels_name = _fix_name(output_labels_name)

        if output_shapes_name is not None:
            output_shapes_name = _fix_name(output_shapes_name)

        if output_labels_name is not None and output_shapes_name is not None:
            assert len(output_labels_name) == len(output_shapes_name), (
                "It 'output_labels_name' or 'output_shapes_name' is provided as a list, they should be of the same length."
            )

        return output_labels_name, output_shapes_name

    def _precondition(self, se: DataArray, kwargs: dict[Any, Any]) -> tuple[Array, dict[Any, Any]]:
        # take dask array and put channel dimension last,
        # so we have ( z, y, x, c ), also do some checks on depth and chunks

        if se.data.ndim == 4:
            assert se.dims == (
                "c",
                "z",
                "y",
                "x",
            ), "dimension should be in order: ('c', 'z' , 'y', 'x')."
            # transpose x, so channel dimension is last
            x = _fix_dimensions(se.data, dims=se.dims, target_dims=("z", "y", "x", "c"))

        elif se.data.ndim == 3:
            assert se.dims == (
                "c",
                "y",
                "x",
            ), "dimension should be in order: ('c', 'y', 'x')."
            # transpose x, so channel dimension is last
            x = _fix_dimensions(se.data, dims=se.dims, target_dims=("y", "x", "c"))
            # add trivial z dimension.
            x = x[None, ...]
        else:
            raise ValueError("Only 3D and 4D arrays are supported, i.e. (c, (z), y, x).")

        def _fix_depth(kwargs: dict, key: str) -> dict:
            if key in kwargs:
                depth = kwargs[key]
                if isinstance(depth, int):
                    kwargs[key] = {0: 0, 1: depth, 2: depth, 3: 0}
                else:
                    assert len(depth) == x.ndim - 2, f"Please (only) provide '{key}' for ( 'y', 'x')."
                    # set depth for every dimension
                    kwargs[key] = {0: 0, 1: depth[0], 2: depth[1], 3: 0}
            return kwargs

        kwargs = _fix_depth(kwargs, key="depth")
        kwargs = _fix_depth(kwargs, key="iou_depth")

        if "chunks" in kwargs:
            chunks = kwargs["chunks"]
            if chunks is not None:
                if not isinstance(chunks, int | str):
                    assert len(chunks) == x.ndim - 2, "Please (only) provide chunks for ( 'y', 'x')."
                    chunks = (x.shape[0], chunks[0], chunks[1], x.shape[-1])
                    kwargs["chunks"] = chunks
                elif isinstance(chunks, int):
                    chunks = (x.shape[0], chunks, chunks, x.shape[-1])
                    kwargs["chunks"] = chunks
            else:
                if x.chunksize[0] != x.shape[0] or x.chunksize[-1] != x.shape[-1]:
                    log.info(
                        "Provided array is chunked in 'z' and/or 'c' dimension. Will rechunk in 'z' and/or 'c' dimension."
                    )
                    kwargs["chunks"] = (x.shape[0], x.chunksize[1], x.chunksize[2], x.shape[-1])

        return x, kwargs

    def _add_to_sdata(
        self,
        sdata: SpatialData,
        x_labels: Array,  # z,y,x,c
        output_labels_name: list[str],
        output_shapes_name: list[str] | None,
        labels_name_align: str | None = None,
        transformations: MappingToCoordinateSystem_t | None = None,
        scale_factors: ScaleFactors_t | None = None,
        overwrite: bool = False,
        **kwargs: Any,
    ) -> SpatialData:
        # x_labels c dimension should be equal to the number of labels elements specified.
        # note that this assert will never fail due to how chunks parameter works in map_overlap.
        # i.e. we set chunks=(,...(len( output_labels_name ),).
        assert x_labels.shape[-1] == len(output_labels_name), (
            f"Expected {len(output_labels_name)} segmentation masks (based on 'output_labels_name'), "
            f"but got {x_labels.shape[-1]} masks from the segmentation model."
        )
        # squeeze the z-dim if it is 1 (i.e. case where you did not do 3D segmentation),
        # otherwise 2D labels element would be saved as 3D
        if x_labels.shape[0] == 1:
            x_labels = x_labels.squeeze(0)

        # now iterate over x_labels and add to sdata
        for c_index in range(x_labels.shape[-1]):
            _x_labels = x_labels[..., c_index]
            _output_labels_name = output_labels_name[c_index]
            # do not write to multiscale if we have to align afterwards, would be waste of write operations.
            if labels_name_align is not None and _output_labels_name != labels_name_align:
                _scale_factors = None
            else:
                _scale_factors = scale_factors
            sdata = add_labels(
                sdata,
                arr=_x_labels,
                output_labels_name=_output_labels_name,
                chunks=_x_labels.chunksize,
                transformations=transformations,
                scale_factors=_scale_factors,
                overwrite=overwrite,
            )

        # align the labels elements if labels_name_align is specified, and if there is more than one labels element.
        if labels_name_align is not None and len(output_labels_name) > 1:
            log.info(f"Aligning labels elements: {output_labels_name}")
            depth = kwargs["depth"]
            iou_depth = kwargs["iou_depth"]
            chunks = kwargs["chunks"]

            for _output_labels_name in output_labels_name:
                if _output_labels_name == labels_name_align:
                    # we do not need to align labels_name_align with labels_name_align
                    continue
                sdata = align_labels(
                    sdata,
                    labels_name_1=_output_labels_name,
                    labels_name_2=labels_name_align,
                    depth=(
                        depth[1],
                        depth[2],
                    ),
                    chunks=chunks
                    if isinstance(chunks, str | type(None))
                    else (chunks[1], chunks[2]),  # get this from kwargs. Make a copy of kwargs before it is popped
                    iou_depth=(iou_depth[1], iou_depth[2]),
                    iou_threshold=kwargs["iou_threshold"],
                    output_labels_name=_output_labels_name,
                    output_shapes_name=None,
                    scale_factors=scale_factors,
                    overwrite=True,
                )

        # only calculate shapes element if it is specified
        if output_shapes_name is not None:
            for i, _output_labels_name in enumerate(output_labels_name):
                se_labels = _get_spatial_element(sdata, element_name=_output_labels_name)
                _output_shapes_name = output_shapes_name[i]
                # convert the labels to polygons and add them as shapes element to sdata
                sdata = add_shapes(
                    sdata,
                    input=se_labels.data,
                    output_shapes_name=_output_shapes_name,
                    transformations=transformations,
                    overwrite=overwrite,
                )

        return sdata

    def _segment(
        self,
        x: Array,  # array with dimension z,y,x,c
        workspace: Path | None,
        c_dim_output_labels: int,
        fn_kwargs: Mapping[str, Any] = MappingProxyType({}),
        **kwargs: Any,  # keyword arguments to be passed to map_overlap/map_blocks
    ) -> Array:  # array with dimension z,y,x,c
        assert x.ndim == 4, "Please provide a 4D array (('z', 'y', 'x', 'c'))."
        chunks = kwargs.pop("chunks", None)
        depth = kwargs.pop("depth", {0: 0, 1: 100, 2: 100, 3: 0})
        iou_depth = kwargs.pop("iou_depth", {0: 0, 1: 2, 2: 2, 3: 0})
        for _depth in [depth, iou_depth]:
            assert len(_depth) == 4, "Please provide depth for (('z', 'y', 'x', 'c'))"
            assert _depth[0] == 0, "Depth not equal to 0 for 'z' dimension is not supported"
            assert _depth[3] == 0, "Depth not equal to 0 for 'c' dimension is not supported"
        boundary = kwargs.pop("boundary", "reflect")
        trim = kwargs.pop("trim", False)
        iou = kwargs.pop("iou", True)
        iou_threshold = kwargs.pop("iou_threshold", 0.7)

        if not trim and depth[1] == 0 or depth[2] == 0:
            log.warning("Depth equal to zero not supported with trim==False, setting trim to True.")
            trim = True

        _check_boundary(boundary)

        # make depth uniform (dict with depth for z,y and x)
        # + rechunk so that we ensure minimum chunksize, in order to control output_chunks sizes.
        x = _rechunk_overlap(
            x,
            depth=depth,
            chunks=chunks,
        )

        # remove trivial depth==0 for c dimension
        depth.pop(3)
        iou_depth.pop(3)

        output_chunks = _add_depth_to_chunks_size(x.chunks, depth)
        #  size of output chunks in channel dimension is c_dim_output_labels, because we do not allow chunking in that dimension
        output_chunks = output_chunks[:-1] + ((c_dim_output_labels,),)

        # shift added to results of every chunk (i.e. if shift is 4, then 0 0 0 0 will be added to every label).
        # These 0's are then filled in with block_id number. This way labels are unique accross the different chunks.
        # not that if x.numblocks.bit_length() would be close to 16 bit, and each chunks has labels up to 16 bits,
        # this could lead to collisions.
        # ignore channel dim (num_blocks[3]), because num_blocks[3]==1, because we do not allow chunking in c dimension.
        num_blocks = x.numblocks
        shift = int(np.prod(num_blocks[0] * num_blocks[1] * num_blocks[2]) - 1).bit_length()

        x_labels = da.map_overlap(
            self._segment_chunk,
            x,
            dtype=_SEG_DTYPE,
            num_blocks=num_blocks,
            shift=shift,
            trim=trim,
            allow_rechunk=False,  # already dealed with correcting for case where depth > chunksize
            chunks=output_chunks,  # e.g. ((7,) ,(1024+60, 1024+60, 452+60), (1024+60, 1024+60, 452+60), (1,) ),
            depth=depth,
            boundary=boundary,
            fn_kwargs=fn_kwargs,
            **kwargs,
        )

        # Compute the segmentation once: on disk in the workspace if sdata is backed, to reduce memory, else in memory.
        x_labels = _checkpoint(x_labels, workspace, name="labels")

        # we support multi channel labels element
        _all_labels = []
        for c_index in range(x_labels.shape[-1]):
            _x_labels = x_labels[..., c_index]
            # if trim==True --> use squidpy's way of handling neighbouring blocks
            if trim:
                from dask_image.ndmeasure._utils._label import (
                    connected_components_delayed,
                    label_adjacency_graph,
                    relabel_blocks,
                )

                # max because labels are not continuous (and won't be continuous)
                label_groups = label_adjacency_graph(_x_labels, None, _x_labels.max())
                new_labeling = connected_components_delayed(label_groups)
                _x_labels = relabel_blocks(_x_labels, new_labeling)
                _x_labels = _x_labels.rechunk(_x_labels.chunksize)

            elif iou:
                iou_depth = da.overlap.coerce_depth(len(depth), iou_depth)

                if any(iou_depth[ax] > depth[ax] for ax in depth.keys()):
                    raise ValueError(f"iou_depth {iou_depth} > depth {depth}")

                trim_depth = {k: depth[k] - iou_depth[k] for k in depth.keys()}
                _x_labels = da.overlap.trim_internal(_x_labels, trim_depth, boundary=boundary)
                _x_labels = _link_labels(
                    _x_labels,
                    iou_depth,
                    iou_threshold=iou_threshold,
                )

                _x_labels = da.overlap.trim_internal(_x_labels, iou_depth, boundary=boundary)

                _x_labels = _x_labels.rechunk(_x_labels.chunksize)

            else:
                _x_labels = da.map_blocks(
                    _clean_up_masks,
                    _x_labels,
                    dtype=_SEG_DTYPE,
                    depth=depth,
                    **kwargs,
                )

                output_chunks = _substract_depth_from_chunks_size(_x_labels.chunks, depth=depth)

                _x_labels = da.map_overlap(
                    _merge_masks,
                    _x_labels,
                    dtype=_SEG_DTYPE,
                    num_blocks=_x_labels.numblocks,
                    trim=False,
                    allow_rechunk=False,  # already dealed with correcting for case where depth > chunksize
                    chunks=output_chunks,  # e.g. ((7,) ,(1024, 1024, 452), (1024, 1024, 452),)
                    depth=depth,
                    boundary="reflect",
                    _depth=depth,
                )

                _x_labels = _x_labels.rechunk(_x_labels.chunksize)

            _all_labels.append(_x_labels)

        # returns a dask array containing labels with dimension (z,y,x,c)
        x_labels = da.stack(_all_labels, axis=-1)

        log.info("Linking labels across chunks.")

        # Compute the linked labels once. Writing a labels element to a backed store computes it twice: ome-zarr
        # reads the whole array for its label metadata before writing it, so the linking would be solved twice.
        x_labels = _checkpoint(x_labels, workspace, name="labels_linked")

        return x_labels

    def _segment_chunk(
        self,
        block: NDArray,
        block_id: tuple[int, ...],
        num_blocks: tuple[int, ...],
        shift: int,
        fn_kwargs: Mapping[str, Any] = MappingProxyType({}),
        **kwargs,
    ) -> NDArray:
        """Method should be implemented in each subclass to handle the segmentation logic on each chunk"""
        if len(num_blocks) == 4:
            if num_blocks[0] != 1:
                raise ValueError(
                    f"Expected the number of blocks in the Z-dimension to be `1`, found `{num_blocks[0]}`."
                )
            if num_blocks[-1] != 1:
                raise ValueError(
                    f"Expected the number of blocks in the c-dimension to be `1`, found `{num_blocks[-1]}`."
                )

            # note: ignore num_blocks[3]==1 and block_id[3]==0, because we assume there is not chunking in c dimension
            # actually also not in z dimension, so we could remove block_id[0] (always 0)
            block_num = block_id[0] * (num_blocks[1] * num_blocks[2]) + block_id[1] * (num_blocks[2]) + block_id[2]

        else:
            raise ValueError(f"Expected `4` dimensional chunks, found `{len(num_blocks)}`.")

        labels = self._custom_segment_chunk(block, block_id, fn_kwargs=fn_kwargs, **kwargs)

        mask: NDArray = labels > 0
        labels[mask] = (labels[mask] << shift) | block_num

        return labels

    @abstractmethod
    def _custom_segment_chunk(
        self,
        block: NDArray,
        block_id: tuple[int, ...],
        fn_kwargs: Mapping[str, Any],
        **kwargs,
    ) -> NDArray:
        """
        Implement the unique part of _segment_chunk in each subclass.

        Takes as input a numpy array (('z', 'y', 'x', 'c')),
        and returns a numpy array containing predicted labels (('z', 'y', 'x', 'c')), with c-dimension==1
        """
        pass


class SegmentationModelStains(SegmentationModel):
    def __init__(
        self,
        model: Callable[..., NDArray],
    ):
        self._model = model

    def _segment_element(
        self,
        sdata: SpatialData,
        image_name: str,
        image_channels: int | str | Iterable[int | str] | None = None,
        output_labels_name: str | list[str] = "segmentation_mask",
        output_shapes_name: str | list[str] | None = "segmentation_mask_boundaries",
        labels_name_align: str | None = None,
        crd: tuple[int, int, int, int] | None = None,
        to_coordinate_system: str = "global",
        scale_factors: ScaleFactors_t | None = None,
        overwrite: bool = False,
        fn_kwargs: Mapping[str, Any] = MappingProxyType({}),
        **kwargs: Any,
    ) -> SpatialData:
        output_labels_name, output_shapes_name = self._precondition_output_element_names(
            output_labels_name, output_shapes_name
        )
        if labels_name_align is not None and labels_name_align not in output_labels_name:
            raise ValueError(
                f"'labels_name_align' ('{labels_name_align}') should be one of the values in 'output_labels_name' ({output_labels_name})."
            )
        c_dim_output_labels = len(output_labels_name)

        se = _get_spatial_element(sdata, element_name=image_name)
        if image_channels is not None:
            selected_channels = (
                list(image_channels)
                if isinstance(image_channels, Iterable) and not isinstance(image_channels, str)
                else [image_channels]
            )
            if not selected_channels:
                raise ValueError("'image_channels' must contain at least one channel.")

            available_channels = list(se.coords["c"].values)
            missing_channels = [channel for channel in selected_channels if channel not in available_channels]
            if missing_channels:
                raise ValueError(
                    f"Image channels {missing_channels} were not found in image element '{image_name}'. "
                    f"Available channels are {available_channels}."
                )
            se = se.sel(c=selected_channels)

        se_crop = None
        if crd is not None:
            se_crop = bounding_box_query(
                se,
                axes=["x", "y"],
                min_coordinate=[crd[0], crd[2]],
                max_coordinate=[crd[1], crd[3]],
                target_coordinate_system=to_coordinate_system,
            )
            if se_crop is not None:
                se = se_crop
            else:
                log.warning(
                    f"Cropped spatial element using crd '{crd}' is None. Falling back to processing on full dataset."
                )

        x, kwargs = self._precondition(se, kwargs)

        # rechunk to ensure we do not have irregular chunksize after taking a crop
        if se_crop is not None:
            x = x.rechunk(x.chunksize)

        # Writing the labels still reads the intermediate results, so the workspace must outlive `_add_to_sdata`.
        with _staging_workspace(sdata, function="harpy.im.segment") as workspace:
            x_labels = self._segment(
                x,
                workspace=workspace,
                c_dim_output_labels=c_dim_output_labels,
                fn_kwargs=fn_kwargs,
                **deepcopy(kwargs),
            )

            sdata = self._add_to_sdata(
                sdata,
                x_labels,
                output_labels_name=output_labels_name,
                output_shapes_name=output_shapes_name,
                labels_name_align=labels_name_align,
                transformations=get_transformation(se, get_all=True),
                scale_factors=scale_factors,
                overwrite=overwrite,
                **kwargs,
            )

        return sdata

    def _custom_segment_chunk(
        self,
        block: NDArray,
        block_id: tuple[int, ...],
        fn_kwargs: Mapping[str, Any] = MappingProxyType({}),
        **kwargs,
    ) -> NDArray:
        labels = self._model(block, **fn_kwargs).astype(_SEG_DTYPE)
        return labels

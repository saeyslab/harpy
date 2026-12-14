from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import dask.array as da
import numpy as np
from loguru import logger as log
from spatialdata import SpatialData, read_zarr
from spatialdata import bounding_box_query as bounding_box_query_spatialdata
from spatialdata.models import TableModel
from spatialdata.transformations import get_transformation

from harpy._spatial_bounds import SpatialBounds, _xy_crd_tuple
from harpy.image._image import add_labels, get_dataarray
from harpy.table.io._add_table import add_table


def bounding_box_query(
    sdata: SpatialData,
    labels_name: str | Iterable[str],
    to_coordinate_system: str | Iterable[str] | None,
    crd: SpatialBounds
    | tuple[float, float, float, float]
    | Iterable[SpatialBounds | tuple[float, float, float, float] | None]
    | None,
    copy_image: bool = True,
    copy_shapes: bool = True,
    copy_points: bool = True,
    output: str | Path | None = None,
) -> SpatialData:
    """
    Query the labels elements of a SpatialData object and the corresponding instances it annotates in `sdata.tables` via a bounding box query.

    Parameters
    ----------
    sdata
        The SpatialData object to query.
    labels_name
        The labels element(s) to query, which can be a single string or an iterable of strings.
    to_coordinate_system
        The coordinate system(s) to which the query provided via `crd` is defined. If `None`, will use 'global'.
    crd
        Bounding box, as :class:`harpy.SpatialBounds`, for example `hp.SpatialBounds(x=(x_min, x_max), y=(y_min, y_max))`,
        or as a tuple (x_min, x_max, y_min, y_max); or an iterable of these, one per labels element in `labels_name`,
        in which an item can be `None`. z bounds are not supported.
        Setting `crd` to `None` can be useful if you want to filter elements in table elements that are annotated by specific labels elements.
        E.g. setting `labels_name="labels_a"` and `crd=None` will result in AnnData objects in `sdata.tables` containing only instances annotated by `"labels_a"`.
    copy_image
        Whether to copy all image elements to the new SpatialData object. If set to `False`, image elements will not be included in the result.
    copy_shapes
        Whether to copy all shapes elements to the new SpatialData object. If set to `False`, shapes elements will not be included in the result.
    copy_points
        Whether to copy all points elements to the new SpatialData object. If set to `False`, points elements will not be included in the result.
    output
        Path to the zarr store where the resulting SpatialData object will be backed.
        If None, the new resulting SpatialData object will be persisted in memory.

    Returns
    -------
    A new SpatialData object containing the extracted bounding box region and associated data elements.

    Raises
    ------
    AssertionError
        If the number of provided `labels_name`, `crd` and `to_coordinate_system` is not equal.
    ValueError
        If a `crd` has z bounds or invalid bounds.
    """

    def _fix_name(name: str | Iterable[str]):
        return list(name) if isinstance(name, Iterable) and not isinstance(name, str) else [name]

    # make all input iterables
    labels_name = _fix_name(labels_name)
    crd = _crd_to_iterable_of_iterables(crd)
    to_coordinate_system = _fix_name(to_coordinate_system)
    assert len(labels_name) == len(crd) == len(to_coordinate_system), (
        "The number of 'labels_name', 'crd' and 'to_coordinate_system' specified should all be equal."
    )

    sdata_queried = SpatialData()
    # back resulting sdata to zarr store if output is specified
    if output is not None:
        sdata_queried.write(output)

    # first add queried labels element to sdata, so we do not have to query them + calculate unique labels in them len[*sdata.tables] times.
    labels_ids = []
    # labels_name_queried=[]
    for _labels_name, _crd, _to_coordinate_system in zip(labels_name, crd, to_coordinate_system, strict=True):
        se = get_dataarray(sdata, element_name=_labels_name)

        if _crd is None:
            se_queried = se
        else:
            se_queried = bounding_box_query_spatialdata(
                se,
                axes=("y", "x"),  # for now only support bounding box query in y and x via crd
                min_coordinate=[_crd[2], _crd[0]],
                max_coordinate=[_crd[3], _crd[1]],
                target_coordinate_system=_to_coordinate_system,
            )

        if se_queried is None:
            # set labels_id to empty array, so for this labels element, all instances will be removed from table.
            labels_ids.append(np.array([]))
            log.warning(
                f"Querying labels element '{_labels_name}' with crd x {_crd[0]:g}..{_crd[1]:g}, "
                f"y {_crd[2]:g}..{_crd[3]:g} in coordinate system '{_to_coordinate_system}' resulted in an empty "
                f"labels element. Therefore labels element '{_labels_name}' will not be present in the resulting "
                f"SpatialData object, and instances in tables annotated by '{_labels_name}' are removed from the tables."
            )
        else:
            labels_ids.append(da.unique(se_queried.data).compute())
            sdata_queried = add_labels(
                sdata_queried,
                arr=se_queried.data.rechunk(
                    se_queried.data.chunksize
                ),  # rechunk to avoid irregular chunks when writing to zarr store.
                output_labels_name=_labels_name,
                transformations=get_transformation(se_queried, get_all=True),
                # note that if labels element was multiscale, it will now not be multiscale.
            )

    # now query the associated table element
    for _table_name in [*sdata.tables]:
        region = []
        adata = sdata.tables[_table_name]
        remove = np.ones(len(adata), dtype=bool)
        if TableModel.ATTRS_KEY in adata.uns:
            region_key = adata.uns[TableModel.ATTRS_KEY][TableModel.REGION_KEY_KEY]
            instance_key = adata.uns[TableModel.ATTRS_KEY][TableModel.INSTANCE_KEY]
        else:
            # do not query the table elements that do not annotate any region
            log.info(
                f"table_name={_table_name} does not annotate any spatial element — adding data as such to the resulting SpatialData object."
            )
            sdata_queried = add_table(
                sdata_queried,
                adata=adata.copy(),
                output_table_name=_table_name,
                region=None,
            )
            continue

        for _labels_name, _crd, _to_coordinate_system, _labels_id in zip(
            labels_name,
            crd,
            to_coordinate_system,
            labels_ids,
            strict=True,
        ):
            # the code also handles case when labels element does not annotate the table
            # (i.e. _labels_name not in adata.obs[region_key].values), because remove already set to True for all instances.
            if _labels_name in adata.obs[region_key].values:
                mask_label = adata.obs[region_key] == _labels_name

                remove_label = ~((mask_label) & (adata.obs[instance_key].isin(_labels_id))).to_numpy()
                remove = remove & remove_label
                if remove_label[
                    (mask_label).to_numpy()
                ].all():  # if all instances from this labels element will be removed from adata, then we do not append _labels_name to region
                    continue
                else:
                    region.append(_labels_name)

        if remove.all():
            log.info(
                f"Query removed all instances from table element '{_table_name}'. "
                "Therefore this table element will not be present in resulting spatialdata object."
            )
            continue
        # subset
        adata = adata[~remove].copy()
        # add subsetted adata to sdata
        sdata_queried = add_table(
            sdata_queried,
            adata=adata,
            output_table_name=_table_name,
            region=region,
            instance_key=instance_key,
            region_key=region_key,
        )

    # now copy image, shapes and points element if copy is True.
    element_names_to_copy = []

    if copy_image:
        element_names_to_copy.extend([*sdata.images])
    if copy_shapes:
        element_names_to_copy.extend([*sdata.shapes])
    if copy_points:
        element_names_to_copy.extend([*sdata.points])

    for _element_name_to_copy in element_names_to_copy:
        sdata_queried[_element_name_to_copy] = sdata[_element_name_to_copy]
        if sdata_queried.is_backed():
            sdata_queried.write_element(_element_name_to_copy)

    # if backed, and if there were elements copied, we read back from zarr, otherwise sdata_queried not self contained
    if sdata_queried.is_backed() and element_names_to_copy:
        sdata_queried = read_zarr(sdata_queried.path)

    return sdata_queried


def _crd_to_iterable_of_iterables(
    crd: SpatialBounds
    | tuple[float, float, float, float]
    | Iterable[SpatialBounds | tuple[float, float, float, float] | None]
    | None,
) -> list[tuple[float, float, float, float] | None]:
    """Return one validated tuple `(x_min, x_max, y_min, y_max)`, or None, per labels element."""
    if crd is None or isinstance(crd, SpatialBounds):
        crds = [crd]
    else:
        crds = list(crd)
        # A single tuple holds numbers; an iterable of crds holds SpatialBounds, tuples or None.
        if not any(
            element is None
            or isinstance(element, SpatialBounds)
            or (isinstance(element, Iterable) and not isinstance(element, str))
            for element in crds
        ):
            crds = [crd]

    return [_xy_crd_tuple(_crd, function="harpy.utils.bounding_box_query") for _crd in crds]

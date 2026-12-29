from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from geopandas.geodataframe import GeoDataFrame
from geopandas.geoseries import GeoSeries
from loguru import logger as log
from matplotlib.axes import Axes
from scipy.sparse import issparse
from shapely.affinity import translate
from spatialdata import SpatialData
from spatialdata.models import TableModel
from spatialdata.transformations import get_transformation

from harpy.image._image import _apply_transform, _get_boundary, _get_spatial_element, _unapply_transform
from harpy.shape import intersect_rectangles
from harpy.transformations._transformations import _get_translation_values
from harpy.utils._deprecation import _deprecated_function, _warn_deprecated


def plot_image(
    sdata: SpatialData,
    image_name: str = "raw_image",
    channel: int | str | Iterable[int | str] | None = None,
    z_slice: float | None = None,
    crd: tuple[int, int, int, int] | None = None,
    to_coordinate_system: str = "global",
    output: str | Path | None = None,
    **kwargs: dict[str, Any],
) -> None:
    """
    Plot an image based on given parameters.

    .. warning::
       Deprecated, and will be removed in a future release. Use :func:`harpy.pl.plot_sdata`.

    Parameters
    ----------
    sdata
        Data containing spatial information for plotting.
    image_name
        Image element to be plotted. Default is "raw_image".
    channel
        Channel(s) to be displayed from the image.
    z_slice
        The z_slice to visualize in case of 3D (c,z,y,x) image.
    crd
        The coordinates for the region of interest in the format `(xmin, xmax, ymin, ymax)`. If `None`, the entire image is considered, by default `None`.
    to_coordinate_system
        Coordinate system to plot.
    output
        Path to save the plot. If not provided, plot will be displayed.
    **kwargs
        Additional arguments to be passed to the :func:`harpy.pl.plot_shapes` function.

    See Also
    --------
    harpy.pl.plot_shapes
    harpy.pl.plot
    """
    _warn_deprecated("harpy.pl.plot_image", use="harpy.pl.plot_sdata")
    _plot_shapes(
        sdata,
        image_name=image_name,
        shapes_name=None,
        channel=channel,
        z_slice=z_slice,
        crd=crd,
        to_coordinate_system=to_coordinate_system,
        output=output,
        **kwargs,
    )


def plot_labels(
    sdata: SpatialData,
    labels_name: str = "segmentation_mask",
    z_slice: float | None = None,
    crd: tuple[int, int, int, int] | None = None,
    to_coordinate_system: str = "global",
    output: str | Path | None = None,
    **kwargs: dict[str, Any],
) -> None:
    """
    Plot a labels element (masks) based on given parameters.

    .. warning::
       Deprecated, and will be removed in a future release. Use :func:`harpy.pl.plot_sdata`.

    Parameters
    ----------
    sdata
        Data containing spatial information for plotting.
    labels_name
        Labels element to be plotted. Default is "segmentation_mask".
    z_slice
        The z_slice to visualize in case of 3D (c,z,y,x) labels.
    crd
        The coordinates for the region of interest in the format `(xmin, xmax, ymin, ymax)`. If `None`, the entire image is considered, by default `None`.
    to_coordinate_system
        Coordinate system to plot.
    output
        Path to save the plot. If not provided, plot will be displayed.
    **kwargs
        Additional arguments to be passed to the :func:`harpy.pl.plot_shapes` function.

    See Also
    --------
    harpy.pl.plot_shapes
    harpy.pl.plot
    """
    _warn_deprecated("harpy.pl.plot_labels", use="harpy.pl.plot_sdata")
    _plot_shapes(
        sdata,
        labels_name=labels_name,
        shapes_name=None,
        z_slice=z_slice,
        crd=crd,
        to_coordinate_system=to_coordinate_system,
        output=output,
        **kwargs,
    )


def _plot_shapes(
    sdata: SpatialData,
    image_name: str | Iterable[str] | None = None,
    labels_name: str | Iterable[str] | None = None,
    shapes_name: str | Iterable[str] | None = None,
    table_name: str | None = None,
    column: str | None = None,
    region: str | None = None,
    cmap: str | None = "magma",
    linewidth: float = 1.0,
    channel: int | str | Iterable[int] | Iterable[str] | None = None,
    z_slice: float | None = None,
    alpha: float = 0.5,
    legend: bool = True,
    radius: str | None = None,
    crd: tuple[int, int, int, int] | None = None,
    to_coordinate_system: str = "global",
    vmin: float | None = None,
    vmax: float | None = None,
    vmin_img: float | None = None,
    vmax_img: float | None = None,
    colorbar: bool = False,
    filtered_shapes_name: str | Iterable[str] | None = None,
    img_title: bool = False,
    shapes_title: bool = False,
    channel_title: bool = True,
    aspect: str = "equal",
    figsize: tuple[int, int] | None = None,
    fig_kwargs: Mapping[str, Any] = MappingProxyType({}),
    output: str | Path | None = None,
) -> None:
    """
    Plots a SpatialData object.

    .. warning::
       Deprecated, and will be removed in a future release. Use :func:`harpy.pl.plot_sdata`.

    This function support plotting of a raster (`image_name` or `labels_name`), together with a `shapes_name` respresenting (cell) boundaries.
    These shapes can be colored if a `table_name` and a `column` is specified.

    The number of provided `image_name` or `labels_name` and `shapes_name` should be equal if both are iterables and if their length is greater than 1.

    Examples
    --------
    1. For `image_name=['raw_image', 'clahe']` and `shapes_name=['segmentation_mask_boundaries', 'expanded_cells20']`:
    Subplots:
    - Column 1: 'raw_image' with 'segmentation_mask_boundaries'
    - Column 2: 'clahe' with 'expanded_cells20'

    2. For `image_name=['raw_image', 'clahe']` and `shapes_name='segmentation_mask_boundaries'`:
    Subplots:
    - Column 1: 'raw_image' with 'segmentation_mask_boundaries'
    - Column 2: 'clahe' with 'segmentation_mask_boundaries'

    3. For `image_name=['raw_image', 'clahe']` and `shapes_name=['segmentation_mask_boundaries']` (which behaves the same as the previous example):
    Subplots:
    - Column 1: 'raw_image' with 'segmentation_mask_boundaries'
    - Column 2: 'clahe' with 'segmentation_mask_boundaries'

    4. For `image_name=['raw_image']` and `shapes_name=['segmentation_mask_boundaries', 'expanded_cells20' ]`:
    Subplots:
    - Column 1: 'raw_image' with 'segmentation_mask_boundaries'
    - Column 2: 'raw_image' with 'expanded_cells20'

    5. For `image_name=['raw_image', 'clahe']` and `shapes_name=None`:
    Subplots:
    - Column 1: 'raw_image'
    - Column 2: 'clahe'

    When multiple channels are supplied as an Iterable, they will be displayed as rows in the image

    Parameters
    ----------
    sdata
        Data containing spatial information for plotting.
    image_name
        Image element(s) to be plotted. If not provided, and labels_name is also not provided, the last added image element is plotted.
        Displayed as columns in the plot, if multiple are provided.
    labels_name
        Labels element(s) to be plotted.
        Displayed as columns in the plot, if multiple are provided.
    shapes_name
        Specifies which shapes to plot. Default is 'segmentation_mask_boundaries'. If set to None, no shapes_name is plot.
        Can be colored by `column` in `sdata.tables[table_name].obs` or `sdata.tables[table_name].var`.
        For this the index of the `shapes_name` will be matched with `sdata.tables[table_name].obs[instance_key]` for those observations for which
        `sdata.tables[table_name].obs[region_key]` equals `region` (if `region` is not `None`).
        `instance_key` and `region_key` are read from `sdata.tables[table_name].uns[TableModel.ATTRS_KEY]`.
    table_name
        Table element to be plotted (i.e. to base cell colors on) if `column` is specified.
    column
        Column in `sdata.tables[table_name].obs` or name in `sdata.tables[table_name].var.index` to base cell colors on. If none provided, default color is used.
    region
        If `table_name` and `column` is specified, this specifies the region in `sdata.tables[table_name]` to be plotted (via `sdata.tables[table_name].obs[region_key]`).
    cmap
        Colormap for column. Ignored if column is None, or if column + "_colors" is in `sdata.tables[table_name].uns`.
    linewidth
        linewidth of the shapes element to be plotted.
    channel
        Channel(s) to be displayed from the image. Displayed as rows in the plot.
        If channel is None, get the number of channels from the first image_name given as input.
        Ignored if image_name is None and labels_name is specified.
    z_slice
        The z_slice to visualize in case of 3D (c,z,y,x) image/polygons.
        If no z_slice is specified and `image_name` or `labels_name` is 3D, a max projection along the z-axis will be performed.
        If no z_slice is specified and `shapes_name` is 3D, all polygons in all z-stacks will be plotted.
    alpha
        Transparency level for the cells, given by the alpha parameter of matplotlib.
    legend
        Whether to plot a legend. Ignored if column is `None`.
    radius
        Column in the `shapes_name` specifying the radius. The radius will be applied using `geometry.buffer` before plotting `shapes_name`.
        Useful when the `geometry` of the `shapes_name` contains points instead of polygons.
    crd
        The coordinates for the region of interest in the format `(xmin, xmax, ymin, ymax)`. If `None`, the entire image is considered, by default `None`.
    to_coordinate_system
        Coordinate system to plot.
    vmin
        Lower bound for color scale for continuous data (i.e. a column). Given as a percentile. Ignored if column is None.
    vmax
        Upper bound for color scale for continuous data (i.e. a column). Given as a percentile. Ignored if column is None.
    vmin_img
        Lower bound for plotting of `image_name` or `labels_name`.
    vmax_img
        Upper bound for plotting of `image_name` or `labels_name`.
    colorbar
        Whether to add a colorbar for raster data.
    filtered_shapes_name
        Extra shapes elements to plot. E.g. shapes filtered out in previous preprocessing steps.
    img_title
        A flag indicating whether the image element's name should be added to the title of the plot.
    shapes_title
        A flag indicating whether the shapes element's name should be added to the title of the plot.
    channel_title
        A flag indicating whether the channel's name should be added to the title of the plot.
        Ignored if image_name is None and labels_name is specified.
    aspect
        Aspect ratio for the plot.
    figsize
        Size of the figure for plotting, passed to `.pyplot.figure`. If not provided, a default size is used based on the number of columns and rows.
    fig_kwargs
        Keyword arguments passed to the `.pyplot.figure` call. E.g. `dpi`.
    output
        Path to save the plot. If not provided, plot will be displayed.

    Raises
    ------
    ValueError
        If both `image_name` and `labels_name` are specified.
    ValueError
        If `image_name` or `labels_name` is specified, and they are not found in `sdata.images` respectively `sdata.labels`.
    ValueError
        If z_slice is specified, and it is not a z_slice in specified `image_name` or `labels_name`.
    ValueError
        If a `column` is specified, but no `table_name`.
    ValueError
        If `table_name` is specified, but `table_name` is not a table in `sdata.tables`.
    ValueError
        If the `table_name` annotates more than one element, but `region` is not specified.
    ValueError
        If both `table_name`, `column` and `region` are specified, but `region` is not annotated by the table.

    Notes
    -----
    - This function offers advanced visualization options for `sdata` with support for multiple image elements, labels elements, shapes elements, and channels.
    - Either `image_name` or `labels_name` should be specified, not both.

    See Also
    --------
    harpy.pl.plot
    """
    if image_name is not None and labels_name is not None:
        raise ValueError(
            "Both image_name and labels_name is not None. Please specify either image_name or labels_name, not both."
        )

    if column is not None and table_name is None:
        raise ValueError("Please specify a 'table_name' if a 'column' is specified.")

    # Choose the appropriate raster element or default to the last image element if none is specified.
    if image_name is not None:
        raster_name = image_name
        is_image = True
    elif labels_name is not None:
        raster_name = labels_name
        is_image = False
    else:
        raster_name = [*sdata.images][-1]
        is_image = True
        log.warning(
            f"No image element or labels element specified. "
            f"Plotting last image element '{raster_name}' of the provided SpatialData object."
        )

    if table_name is not None:
        if table_name not in [*sdata.tables]:
            raise ValueError(f"table element '{table_name}' not found in 'sdata.tables'")

    # Make code also work if user would provide another iterable than List
    raster_names = (
        list(raster_name) if isinstance(raster_name, Iterable) and not isinstance(raster_name, str) else [raster_name]
    )
    shapes_name = (
        list(shapes_name) if isinstance(shapes_name, Iterable) and not isinstance(shapes_name, str) else [shapes_name]
    )
    if channel is not None:
        channel = list(channel) if isinstance(channel, Iterable) and not isinstance(channel, str) else [channel]

    # if multiple shapes are provided, and one image_name, then len(shapes_name) subfigures with same image_name beneath are plotted.
    if len(raster_names) == 1 and len(shapes_name) != 1:
        raster_names = raster_names * len(shapes_name)
    # if multiple image elements are provided, and one shapes_name, then len(image_name) subfigures with same shapes_name above are plotted.
    if len(shapes_name) == 1 and len(raster_names) != 1:
        shapes_name = shapes_name * len(raster_names)

    if isinstance(raster_names, list) and isinstance(shapes_name, list) and len(raster_names) != len(shapes_name):
        raise ValueError(f"Length of '{raster_names}' is not equal to the length of shapes_name '{shapes_name}'.")

    nr_of_columns = max(len(raster_names), len(shapes_name))

    if is_image:
        # if channel is None, get the number of channels from the first image_name given, maybe print a message about this.
        if channel is None:
            se = _get_spatial_element(sdata, element_name=raster_names[0])
            channels = se.c.data
        else:
            channels = channel

    else:
        channels = [None]  # for labels_name type, there are no channels

    nr_of_rows = len(channels)

    if figsize is None and "figsize" not in fig_kwargs.keys():
        figsize = (
            10 * nr_of_columns,
            10 * nr_of_rows,
        )
    if "figsize" in fig_kwargs.keys():
        figsize = fig_kwargs.pop("figsize")

    fig, axes = plt.subplots(
        nr_of_rows,
        nr_of_columns,
        figsize=figsize,
        **fig_kwargs,
    )

    # Flattening axes to make iteration easier
    if nr_of_rows == 1 and nr_of_columns == 1:
        axes = np.array([axes])
    elif nr_of_rows == 1 or nr_of_columns == 1:
        axes = axes.reshape(-1)  # make it 1D if it isn't
    else:
        axes = axes.ravel()  # flatten the 2D array to 1D

    idx = 0
    for _channel in channels:
        for _raster_name, _shapes_name in zip(raster_names, shapes_name, strict=True):
            _plot(
                sdata,
                axes[idx],
                image_name=_raster_name if is_image else None,
                labels_name=_raster_name if not is_image else None,
                shapes_name=_shapes_name,
                table_name=table_name,
                column=column,
                region=region,
                cmap=cmap,
                linewidth=linewidth,
                channel=_channel,
                z_slice=z_slice,
                alpha=alpha,
                legend=legend,
                radius=radius,
                crd=crd,
                to_coordinate_system=to_coordinate_system,
                vmin=vmin,
                vmax=vmax,
                vmin_img=vmin_img,
                vmax_img=vmax_img,
                colorbar=colorbar,
                filtered_shapes_name=filtered_shapes_name,
                img_title=img_title,
                shapes_title=shapes_title,
                channel_title=channel_title,
                aspect=aspect,
            )
            idx += 1

    plt.tight_layout()
    # Save the plot to output
    if output:
        fig.savefig(output)
    else:
        plt.show()
    plt.close()


# Harpy's deprecated plots call _plot_shapes, so that each warns only about itself.
plot_shapes = _deprecated_function(_plot_shapes, "harpy.pl.plot_shapes", use="harpy.pl.plot_sdata")


def _plot(
    sdata: SpatialData,
    ax: Axes,
    image_name: str | None = None,
    labels_name: str | None = None,
    shapes_name: str | None = "segmentation_mask_boundaries",
    table_name: str | None = None,
    column: str | None = None,
    region: str | None = None,
    cmap: str | None = "magma",
    linewidth: float = 1.0,
    channel: int | str | None = None,
    z_slice: float | None = None,
    alpha: float = 0.5,
    legend: bool = True,
    radius: str | None = None,
    crd: tuple[int, int, int, int] | None = None,
    to_coordinate_system: str = "global",
    vmin: float | None = None,
    vmax: float | None = None,
    vmin_img: float | None = None,
    vmax_img: float | None = None,
    colorbar: bool = False,
    filtered_shapes_name: str | Iterable[str] | None = None,
    img_title: bool = False,
    shapes_title: bool = False,
    channel_title: bool = True,
    aspect: str = "equal",
) -> Axes:
    """
    Plots a SpatialData object.

    .. warning::
       Deprecated, and will be removed in a future release. Use :func:`harpy.pl.plot_sdata`.

    This function support plotting of a raster (`image_name` or `labels_name`), together with a `shapes_name` respresenting (cell) boundaries.
    These shapes can be colored if a `table_name` and a `column` is specified.

    Parameters
    ----------
    sdata
        Data containing spatial information for plotting.
    ax
       Matplotlib axes object to plot on.
    image_name
        Image element to be plotted. By default, the last added image element is plotted.
    labels_name
        Labels element to be plotted.
    shapes_name
        Specifies which shapes to plot. Default is 'segmentation_mask_boundaries'. If set to None, no shapes_name is plot.
        Can be colored by `column` in `sdata.tables[table_name].obs` or `sdata.tables[table_name].var`.
        For this the index of the `shapes_name` will be matched with `sdata.tables[table_name].obs[instance_key]` for those observations for which
        `sdata.tables[table_name].obs[region_key]` equals `region` (if `region` is not `None`).
        `instance_key` and `region_key` are read from `sdata.tables[table_name].uns[TableModel.ATTRS_KEY]`.
    table_name
        Table element to be plotted (i.e. to base cell colors on) if `column` is specified.
    column
        Column in `sdata.tables[table_name].obs` or name in `sdata.tables[table_name].var.index` to base cell colors on. If none provided, default color is used for plotting shapes.
    region
        If `table_name` and `column` is specified, this specifies the region in `sdata.tables[table_name]` to be plotted.
    cmap
        Colormap for column. Ignored if column is None, or if column + "_colors" is in `sdata.tables[table_name].uns`.
    linewidth
        linewidth of the shapes element to be plotted.
    channel
        Channel to display from the image. If none provided, or if provided channel could not be found, first channel is plot.
        Ignored if image_name is None and labels_name is specified.
    z_slice
        The z_slice to visualize in case of 3D (c,z,y,x) image/polygons.
        If no z_slice is specified and `image_name` or `labels_name` is 3D, a max projection along the z-axis will be performed.
        If no z_slice is specified and `shapes_name` is 3D, all polygons in all z-stacks will be plotted.
    alpha
        Transparency level for the cells, given by the alpha parameter of matplotlib.
    legend
        Whether to plot a legend. Ignored if column is `None`.
    radius
        Column in the `shapes_name` specifying the radius. The radius will be applied using `geometry.buffer` before plotting `shapes_name`.
        Useful when the `geometry` of the `shapes_name` contains points instead of polygons.
    crd
        The coordinates for the region of interest in the format `(xmin, xmax, ymin, ymax)`. If `None`, the entire image is considered, by default `None`.
    to_coordinate_system
        Coordinate system to plot.
    vmin
        Lower bound for color scale for continuous data (i.e. a column). Given as a percentile. Ignored if column is None.
    vmax
        Upper bound for color scale for continuous data (i.e. a column). Given as a percentile. Ignored if column is None.
    vmin_img
        Lower bound for plotting of `image_name` or `labels_name`.
    vmax_img
        Upper bound for plotting of `image_name` or `labels_name`.
    colorbar
        Whether to add a colorbar for raster data.
    filtered_shapes_name
        Extra shapes elements to plot. E.g. shapes filtered out in previous preprocessing steps.
    img_title
        A flag indicating whether the image element's name should be added to the title of the plot.
    shapes_title
        A flag indicating whether the shapes element's name should be added to the title of the plot.
    channel_title
        A flag indicating whether the channel's name should be added to the title of the plot.
        Ignored if image_name is None and labels_name is specified.
    aspect
        Aspect ratio for the plot.

    Returns
    -------
    The :class:`matplotlib.axes.Axes` object.

    Raises
    ------
    ValueError
        If both `image_name` and `labels_name` are specified.
    ValueError
        If `image_name` or `labels_name` is specified, and they are not found in `sdata.images` respectively `sdata.labels`.
    ValueError
        If z_slice is specified, and it is not a z_slice in specified `image_name` or `labels_name`.
    ValueError
        If a `column` is specified, but no `table_name`.
    ValueError
        If `table_name` is specified, but `table_name` is not a table in `sdata.tables`.
    ValueError
        If `table_name` annotates more than on element, but `region` is not specified.
    ValueError
        If both `table_name`, `column` and `region` are specified, but `region` is not annotated by the `table_name`.

    Notes
    -----
    The function supports various visualization options such as image elements, shapes elements, channels, color mapping, and custom regions.
    """
    if image_name is not None and labels_name is not None:
        raise ValueError(
            "Both image_name and labels_name is not None. Please specify either image_name or labels_name, not both."
        )

    if column is not None and table_name is None:
        raise ValueError("Please specify a 'table_name' if a 'column' is specified.")

    # Choose the appropriate raster element or default to the last image element if none is specified.
    if image_name is not None:
        raster_name = image_name
        if raster_name not in sdata.images:
            raise ValueError(f"Provided element '{raster_name}' is not an image element in 'sdata'.")
        is_image = True
    elif labels_name is not None:
        raster_name = labels_name
        is_image = False
        if raster_name not in sdata.labels:
            raise ValueError(f"Provided element '{raster_name}' is not a labels element in 'sdata'.")
    else:
        raster_name = [*sdata.images][-1]
        is_image = True
        log.warning(
            f"No image element or labels element specified. "
            f"Plotting last image element '{raster_name}' of the provided SpatialData object."
        )

    if table_name is not None:
        if table_name not in [*sdata.tables]:
            raise ValueError(f"table element '{table_name}' not found in 'sdata.tables'")

    if filtered_shapes_name is not None:
        filtered_shapes_name = (
            list(filtered_shapes_name)
            if isinstance(filtered_shapes_name, Iterable) and not isinstance(filtered_shapes_name, str)
            else [filtered_shapes_name]
        )

    se = _get_spatial_element(sdata, element_name=raster_name)

    # Update coords
    se, x_coords_orig, y_coords_orig = _apply_transform(se, to_coordinate_system=to_coordinate_system)

    image_boundary = _get_boundary(se, to_coordinate_system=to_coordinate_system)

    if crd is not None:
        _crd = crd
        crd = intersect_rectangles(crd, image_boundary)
        if crd is None:
            log.warning(
                f"Provided crd '{_crd}' and image_boundary '{image_boundary}' do not have any overlap. "
                f"Please provide a crd that has some overlap with the image. Skipping."
            )
            return
    else:
        crd = image_boundary

    z_index = None
    if z_slice is not None:
        if "z" in se.dims:
            if z_slice not in se.z.data:
                raise ValueError(
                    f"z_slice {z_slice} not a z slice in element '{raster_name}' of `sdata`. "
                    f"Please specify a z_slice from the list '{se.z.data}'."
                )
            z_index = np.where(se.z.data == z_slice)[0][0]

    polygons = None
    if shapes_name is not None and not sdata.shapes[shapes_name].empty:
        polygons = sdata.shapes[shapes_name]
        if radius is not None:
            if radius in polygons.columns:
                polygons = polygons.copy()
                polygons["geometry"] = polygons.geometry.buffer(polygons[radius])
            else:
                log.warning(
                    f"radius parameter was specified as '{radius}', but could not be found as a column of shapes element '{shapes_name}'. Will proceed "
                    "plotting while ignoring radius parameter."
                )
        x_translation, y_translation = _get_translation_values_shapes(
            polygons=polygons, to_coordinate_system=to_coordinate_system
        )
        _crd_shapes = [
            crd[0] - x_translation,
            crd[1] - x_translation,
            crd[2] - y_translation,
            crd[3] - y_translation,
        ]
        polygons = polygons.cx[_crd_shapes[0] : _crd_shapes[1], _crd_shapes[2] : _crd_shapes[3]]  # .cx generates a copy
        if x_translation != 0 or y_translation != 0:
            # The latter is slow, so first do cx, then translate
            polygons["geometry"] = polygons["geometry"].apply(
                lambda geom, x_trans=x_translation, y_trans=y_translation: translate(geom, xoff=x_trans, yoff=y_trans)
            )
        if z_index is not None:
            polygons = _get_z_slice_polygons(polygons, z_index=z_index)

    is_categorical = False
    if polygons is not None and column is not None:
        if not polygons.empty:
            adata_view = sdata.tables[table_name]
            region_key = adata_view.uns[TableModel.ATTRS_KEY][TableModel.REGION_KEY_KEY]
            regions_in_table = adata_view.uns[TableModel.ATTRS_KEY][TableModel.REGION_KEY]
            instance_key = adata_view.uns[TableModel.ATTRS_KEY][TableModel.INSTANCE_KEY]
            # do some checks on adata regarding the region.
            if len(regions_in_table) > 1:
                if region is None:
                    raise ValueError(
                        f"'sdata.tables[{table_name}]' contains more than one region in 'sdata.tables[{table_name}].obs[ {region_key} ]', please specify 'region'. Choose from the list '{regions_in_table}'."
                    )
            if region is not None:
                if region not in regions_in_table:
                    raise ValueError(
                        f"Provided 'region' ({region}) is not one of the regions in 'sdata.tables[{table_name}].obs[ {region_key} ]'. Please choose a region from the list '({regions_in_table})'."
                    )
                else:
                    adata_view = adata_view[adata_view.obs[region_key] == region]

            mask = adata_view.obs[instance_key].isin(set(polygons.index.astype(int)))
            adata_view = adata_view[mask]
            # sort both adata and polygons on instance_key
            sorted_index = adata_view.obs[instance_key].sort_values().index
            adata_view = adata_view[sorted_index]

            # sort polygons (their index corresponds to the instance_key):
            polygons.index = polygons.index.astype(int)
            polygons = polygons.sort_index()

            # could be that polygons contains more elements than adata_view. So we also filter in that direction, but with raising a warning
            mask_polygons = polygons.index.isin(adata_view.obs[instance_key])
            if (~mask_polygons).any():
                log.warning(
                    f"There are '{sum(~mask_polygons)}' cells in provided shapes_name '{shapes_name}' not found in 'sdata.tables[{table_name}]' (linked through '{instance_key}'), these cells will not be plotted."
                )
                polygons = polygons[mask_polygons]

            if column + "_colors" in adata_view.uns:
                cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
                    "new_map",
                    adata_view.uns[column + "_colors"],
                    N=len(adata_view.uns[column + "_colors"]),
                )
            if column in adata_view.obs.columns:
                if isinstance(adata_view.obs[column].dtype, pd.CategoricalDtype):
                    is_categorical = True
                else:
                    is_categorical = False
                column = adata_view.obs[[column]].values.flatten()
            elif column in adata_view.var.index:
                column = adata_view.X[:, np.where(adata_view.var.index == column)[0][0]]
                column = column.toarray().flatten() if issparse(column) else column
            else:
                log.info(
                    f"The column '{column}' is not a column in the dataframe 'sdata.tables[{table_name}].obs', "
                    f"nor is it a gene/channel name (sdata.tables[{table_name}].var.index). The plot is made without taking into account this value."
                )
                column = None
                cmap = None

            if column is not None or cmap is not None:
                # sanity checks
                assert adata_view.shape[0] == polygons.shape[0], (
                    f"The number of observations in 'sdata.tables[{table_name}]' (for which 'sdata.tables[{table_name}].obs[ {region_key} ] == {region}') "
                    f"is different than number of observation in 'sdata.shapes[{shapes_name}]'."
                )

                assert np.array_equal(adata_view.obs[instance_key].values, polygons.index.values), (
                    f"'{instance_key}'s of shapes element 'sdata.shapes[{shapes_name}]' are not the same as "
                    f"the '{instance_key}'s in 'sdata.tables[{table_name}].obs' (for which 'sdata.tables[{table_name}].obs[ {region_key} ] == {region}')."
                )

        else:
            log.warning(f"Shapes element '{shapes_name}' was empty for crd {crd}.")
    else:
        cmap = None
    if vmin is not None:
        vmin = np.percentile(column, vmin)
    if vmax is not None:
        vmax = np.percentile(column, vmax)

    if is_image:
        if channel is None:
            # if channel is None, plot the first channel
            channel = se.c.data[0]
            # if channel not in spatialelement, plot the first channel
        elif channel not in se.c.data:
            _channel = channel
            channel = se.c.data[0]
            log.warning(
                f"Provided channel '{_channel}' not in list of available channels '{se.c.data}' "
                f"for provided image_name '{raster_name}'. Falling back to plotting first available channel '{channel}' for this image_name."
            )

        channel_name = se.c.name
        channel_idx = list(se.c.data).index(channel)
        _se = se.isel(c=channel_idx)
        raster_cmap = "gray"
    else:
        _se = se
        raster_cmap = "viridis"

    if z_slice is not None:
        if "z" in _se.dims:
            _se = _se.sel(z=z_slice)
    else:
        if "z" in _se.dims:
            if is_image:
                log.info(
                    f"Element '{raster_name}' has 3 spatial dimensions, but no z-slice was specified. "
                    f"will perform a max projection along the z-axis."
                )
                _se = _se.max(dim="z")
            else:
                log.info(
                    f"Element '{raster_name}' has 3 spatial dimensions, but no z-slice was specified. "
                    f"By default the z-slice located at the midpoint of the z-dimension ({_se.shape[0] // 2}) will be utilized."
                )
                _se = _se[_se.shape[0] // 2, ...]

        _se = _se.squeeze()

    _se.sel(x=slice(crd[0], crd[1]), y=slice(crd[2], crd[3])).plot.imshow(
        cmap=raster_cmap,
        robust=True,
        ax=ax,
        add_colorbar=colorbar,
        vmin=vmin_img,
        vmax=vmax_img,
    )

    if polygons is not None:
        if not polygons.empty:
            if is_categorical:
                polygons["__column_value__"] = column
                polygons["__column_value__"] = polygons["__column_value__"].astype("category")
            polygons.plot(
                ax=ax,
                edgecolor="white",
                column="__column_value__" if is_categorical else column,
                linewidth=linewidth,
                alpha=alpha,
                legend=legend,
                aspect=1,
                cmap=cmap,
                vmax=vmax,  # np.percentile(column,vmax),
                vmin=vmin,  # np.percentile(column,vmin)
            )
        else:
            log.warning(f"Shapes element {shapes_name} was empty for crd {crd}.")
        if filtered_shapes_name is not None:
            for i in filtered_shapes_name:
                if not sdata.shapes[i].empty:
                    x_translation, y_translation = _get_translation_values_shapes(
                        sdata.shapes[i], to_coordinate_system=to_coordinate_system
                    )
                    _crd_shapes = [
                        crd[0] - x_translation,
                        crd[1] - x_translation,
                        crd[2] - y_translation,
                        crd[3] - y_translation,
                    ]
                    polygons = sdata.shapes[i].cx[_crd_shapes[0] : _crd_shapes[1], _crd_shapes[2] : _crd_shapes[3]]
                    if x_translation != 0 or y_translation != 0:
                        polygons = (
                            polygons.copy()
                        )  # copy is necessary, we do not want to alter in memory shapes element
                        polygons["geometry"] = polygons["geometry"].apply(
                            lambda geom, x_trans=x_translation, y_trans=y_translation: translate(
                                geom, xoff=x_trans, yoff=y_trans
                            )
                        )
                    if z_index is not None:
                        polygons = _get_z_slice_polygons(polygons, z_index=z_index)
                    if not polygons.empty:
                        polygons.plot(
                            ax=ax,
                            edgecolor="red",
                            linewidth=linewidth,
                            alpha=alpha,
                            legend=legend,
                            aspect=1,
                            cmap="gray",
                        )
                else:
                    log.warning(f"Shapes element {i} was empty for crd {crd}.")
    ax.axes.set_aspect(aspect)
    ax.set_xlim(crd[0], crd[1])
    ax.set_ylim(crd[2], crd[3])
    ax.invert_yaxis()
    titles = []
    if channel_title and is_image:
        titles.append(f"{channel_name}={channel}")
    if img_title:
        titles.append(raster_name)
    if shapes_title and shapes_name:
        titles.append(shapes_name)
    title = ", ".join(titles)
    ax.set_title(title)
    # ax.axes.xaxis.set_visible(False)
    # ax.axes.yaxis.set_visible(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.spines["left"].set_visible(False)

    # Restore coords
    se = _unapply_transform(se, x_coords_orig, y_coords_orig)

    return ax


# _plot_shapes calls _plot, so that the deprecated plots warn only about themselves.
plot = _deprecated_function(_plot, "harpy.pl.plot", use="harpy.pl.plot_sdata")


def _get_z_slice_polygons(polygons: GeoDataFrame, z_index: int) -> GeoDataFrame:
    def _get_z_slice(geometry: GeoSeries, z_value) -> bool:
        # return original geometry if geometry does not has z dimension
        if not geometry.has_z:
            return True

        if geometry.geom_type == "Polygon":
            for _x, _y, z in geometry.exterior.coords:
                if z == z_value:
                    return True

        elif geometry.geom_type == "MultiPolygon":
            for polygon in geometry.geoms:
                for _x, _y, z in polygon.exterior.coords:
                    if z == z_value:
                        return True

        return False

    if polygons.empty:
        return polygons

    return polygons[polygons["geometry"].apply(_get_z_slice, args=(z_index,))]


def _get_translation_values_shapes(
    polygons: GeoDataFrame, to_coordinate_system: str = "global"
) -> tuple[float | int, float | int]:
    # get the transformation defined on "global"
    transformations = get_transformation(polygons, get_all=True)
    if to_coordinate_system not in [*transformations]:
        raise ValueError(
            f"'Coordinate system {to_coordinate_system}' does not appear to be a coordinate system of the spatial element. "
            f"Please choose a coordinate system from this list: {[*transformations]}."
        )
    transformation = transformations[to_coordinate_system]
    x_translation, y_translation = _get_translation_values(transformation)
    return x_translation, y_translation

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from dask.dataframe import DataFrame as DaskDataFrame
from loguru import logger as log
from shapely.affinity import translate
from spatialdata import SpatialData

from harpy._spatial_bounds import SpatialBounds, _normalize_xy_spatial_bounds
from harpy.image._image import (
    _apply_transform,
    _get_boundary,
    _get_spatial_element,
    _raise_crd_outside_element,
    _unapply_transform,
)
from harpy.plot._plot import _get_translation_values_shapes, _get_z_slice_polygons
from harpy.shape import intersect_rectangles
from harpy.shape._shape import _extract_boundaries_from_geometry_collection
from harpy.transformations._transformations import _identity_check_transformations_points
from harpy.utils._keys import _GENES_KEY


def sanity(
    sdata: SpatialData,
    image_name: str | None = None,
    labels_name: str | None = None,
    points_name: str | None = "transcripts",
    shapes_name: str | None = None,
    channel: int | str | None = None,
    z_slice: float | None = None,
    plot_cell_number: bool = False,
    n_sample: int | None = None,
    name_x: str = "x",
    name_y: str = "y",
    name_z: str = "z",
    name_gene_column: str = _GENES_KEY,
    gene: str | None = None,
    radius: str | None = None,
    crd: SpatialBounds | tuple[float, float, float, float] | None = None,
    to_coordinate_system: str = "global",
    figsize: tuple[int, int] | None = None,
    output: Path | str | None = None,
) -> None:
    """
    Produce a sanity plot to visualize segmentation masks, and/or transcripts on top of an image.

    This function plots a spatial image (e.g. microscopy or histology image) and overlays transcripts and or
    cell boundaries to visually inspect the spatial alignment of the data.
    This can be particularly useful to check data registration and alignment in spatial transcriptomics,
    or to inspect segmentation masks and cell numbers of specific regions.

    Parameters
    ----------
    sdata
        The SpatialData object containing the spatial image and transcripts data.
    image_name
        The image element of the SpatialData object to be plotted. Defaults to the last image element if not provided.
    labels_name
        Labels element to be plotted.
    points_name
        The points element in the SpatialData object representing transcripts.
    shapes_name
        The shapes element in the SpatialData object representing cell boundaries. If None, no cell boundaries are plotted.
    channel
        Channel to display from the image_name. If none provided, or if provided channel could not be found, first channel is plot.
    z_slice
        The z_slice to visualize in case of 3D (c,z,y,x) image/polygons. For transcripts, if the z_slice is specified,
        the transcripts at index corresponding to the z_slice in the image element will be plotted.
        If no z_slice is specified and `image_name` or `labels_name` is 3D, a max projection along the z-axis will be performed.
        If no z_slice is specified and `shapes_name` is 3D, all polygons in all z-stacks will be plotted.
        If no z-slice is specified and `points_name` is 3D, all transcripts in all z-stacks will be plotted.
    plot_cell_number
        Whether to annotate cells with their numbers on the plot.
    n_sample
        The number of transcripts to sample for plotting. Useful for large datasets. Ignored if `gene` is specified or if `points_name` is `None`.
    name_x
        Column name in the points_name representing x-coordinates of transcripts. Ignored if `points_name` is `None`.
    name_y
        Column name in the points_name representing y-coordinates of transcripts. Ignored if `points_name` is `None`.
    name_z
        Column name in the points_name representing z-coordinates of transcripts. Ignored if `points_name` is `None`.
    name_gene_column
        Column name in the points_name representing gene information. Ignored if `points_name` is `None`.
    gene
        Specific gene to filter and plot. If `None`, all genes are plotted. Ignored if `points_name` is `None`.
    radius
        Column in the `shapes_name` specifying the radius. The radius will be applied using `geometry.buffer` before plotting `shapes_name`.
        Useful when the `geometry` of the `shapes_name` contains points instead of polygons.
    crd
        Rectangular region to plot, in `to_coordinate_system`, as :class:`harpy.SpatialBounds`, for example
        `hp.SpatialBounds(x=(xmin, xmax), y=(ymin, ymax))`. A tuple (xmin, xmax, ymin, ymax) is also accepted.
        If None, the entire image boundary is used.
    to_coordinate_system
        Coordinate system to plot.
    figsize
        Size of the figure for plotting.
    output
        Filepath to save the generated plot. If not provided, the plot will be displayed using plt.show().

    Returns
    -------
    Either displays the plot or saves it to the specified output location.

    Raises
    ------
    ValueError
        If both `image_name` and `labels_name` are specified.
    ValueError
        If `image_name` or `labels_name` is specified, and they are not found in `sdata.images` respectively `sdata.labels`.
    ValueError
        If `crd` has z bounds, invalid bounds, or does not overlap the plotted image or labels element.
    AttributeError
        If `sdata` does not contain a `points_name`.
    Warning
        If provided shapes_name is not present in the SpatialData object.

    Notes
    -----
    - If a specific gene is provided, only transcripts corresponding to that gene are plotted.
    - If `plot_cell_number` is set to True, cells are annotated with their numbers.
    - If the `output` parameter is provided, the plot is saved to the specified location, otherwise, it's displayed.
    """
    if image_name is not None and labels_name is not None:
        raise ValueError(
            "Both image_name and labels_name is not None. Please specify either image_name or labels_name, not both."
        )

    # Choose the appropriate raster element or default to the last image element if none is specified.
    if image_name is not None:
        element_name = image_name
        if element_name not in sdata.images:
            raise ValueError(f"Provided element '{element_name}' is not an image element in 'sdata'.")
        is_image = True
    elif labels_name is not None:
        element_name = labels_name
        if element_name not in sdata.labels:
            raise ValueError(f"Provided element '{element_name}' is not a labels element in 'sdata'.")
        is_image = False
    else:
        element_name = [*sdata.images][-1]
        is_image = True
        log.warning(
            f"No image element or labels element specified. "
            f"Plotting last image element {element_name} of the provided SpatialData object."
        )

    se = _get_spatial_element(sdata, element_name=element_name)

    image_boundary = _get_boundary(se, to_coordinate_system=to_coordinate_system)

    bounds = _normalize_xy_spatial_bounds(crd, function="harpy.pl.sanity")
    if bounds is not None:
        crd = intersect_rectangles(bounds.as_tuple(), image_boundary)
        if crd is None:
            _raise_crd_outside_element(
                bounds,
                se,
                to_coordinate_system=to_coordinate_system,
                element_name=element_name,
                element_type="image" if is_image else "labels",
            )
    # if crd is None, set crd equal to image_boundary
    else:
        crd = image_boundary

    _, ax = plt.subplots(figsize=(10, 10) if figsize is None else figsize)

    se, x_coords_orig, y_coords_orig = _apply_transform(se, to_coordinate_system=to_coordinate_system)

    z_index = None
    if z_slice is not None:
        if "z" in se.dims:
            if z_slice not in se.z.data:
                raise ValueError(
                    f"z_slice {z_slice} not a z slice in element '{element_name}' of `sdata`. "
                    f"Please specify a z_slice from the list '{se.z.data}'."
                )
            z_index = np.where(se.z.data == z_slice)[0][0]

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
                f"for provided image_name '{element_name}'. Falling back to plotting first available channel '{channel}' for this image_name."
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
                    f"Element '{element_name}' has 3 spatial dimensions, but no z-slice was added. "
                    f"will perform a max projection along the z-axis."
                )
                _se = _se.max(dim="z")
            else:
                log.info(
                    f"Element '{element_name}' has 3 spatial dimensions, but no z-slice was added. "
                    f"By default the z-slice located at the midpoint of the z-dimension ({_se.shape[0] // 2}) will be utilized."
                )
                _se = _se[_se.shape[0] // 2, ...]
        _se = _se.squeeze()

    _se.sel(x=slice(crd[0], crd[1]), y=slice(crd[2], crd[3])).plot.imshow(
        cmap=raster_cmap, robust=True, ax=ax, add_colorbar=False
    )

    se = _unapply_transform(se, x_coords_orig, y_coords_orig)

    if not hasattr(sdata, "points"):
        raise AttributeError("Please first read transcripts in SpatialData object.")

    if points_name is not None:
        _identity_check_transformations_points(sdata.points[points_name], to_coordinate_system=to_coordinate_system)

        in_df = sdata.points[points_name]

        # query first and then slicing gene is faster than vice versa
        in_df = in_df.query(f"{crd[0]} <= {name_x} < {crd[1]} and {crd[2]} <= {name_y} < {crd[3]}")

        if z_index is not None:
            in_df = in_df.query(f"{name_z} == {z_index}")

        if gene:
            in_df = in_df[in_df[name_gene_column] == gene]

        # we do not sample a fraction of the transcripts if a specific gene is given
        else:
            size = len(in_df)

            log.info(f"size before sampling is {size}")

            if n_sample is not None and size > n_sample:
                fraction = n_sample / size
                in_df = in_df.sample(frac=fraction)

        if isinstance(in_df, DaskDataFrame):
            in_df = in_df.compute()

        log.info(f"Plotting {in_df.shape[0]} transcripts.")

        if gene:
            alpha = 0.5
        else:
            alpha = 0.2

        ax.scatter(in_df[name_x], in_df[name_y], color="r", s=8, alpha=alpha)

    if shapes_name is not None:
        polygons = sdata.shapes[shapes_name]
    else:
        polygons = None

    if polygons is not None:
        log.info("Selecting boundaries")

        if not polygons.empty:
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
                polygons, to_coordinate_system=to_coordinate_system
            )
            _crd_shapes = [
                crd[0] - x_translation,
                crd[1] - x_translation,
                crd[2] - y_translation,
                crd[3] - y_translation,
            ]
            polygons = polygons.cx[_crd_shapes[0] : _crd_shapes[1], _crd_shapes[2] : _crd_shapes[3]]
            if x_translation != 0 or y_translation != 0:
                polygons["geometry"] = polygons["geometry"].apply(
                    lambda geom, x_trans=x_translation, y_trans=y_translation: translate(
                        geom, xoff=x_trans, yoff=y_trans
                    )
                )
            if z_index is not None:
                polygons = _get_z_slice_polygons(polygons, z_index=z_index)

        if not polygons.empty:
            polygons["boundaries"] = polygons["geometry"].apply(_extract_boundaries_from_geometry_collection)
            exploded_boundaries = polygons.explode("boundaries")
            exploded_boundaries["geometry"] = exploded_boundaries["boundaries"]
            exploded_boundaries = exploded_boundaries.drop(columns=["boundaries"])

            log.info("Plotting boundaries")

            # Plot the polygon boundaries
            exploded_boundaries.plot(
                ax=ax,
                aspect=1,
            )

            log.info("End plotting boundaries")

            # Plot the values inside the polygons
            cell_numbers_plotted = set()
            if plot_cell_number:
                for _, row in polygons.iterrows():
                    centroid = row.geometry.centroid
                    value = row.name
                    if value in cell_numbers_plotted:
                        # plot cell number only once for 3D stack of polygons
                        continue
                    cell_numbers_plotted.add(value)
                    ax.annotate(
                        value,
                        (centroid.x, centroid.y),
                        color="green",
                        fontsize=20,
                        ha="center",
                        va="center",
                    )
        else:
            log.warning(f"Shapes element {shapes_name} was empty for crd {crd}.")

    ax.set_xlim(crd[0], crd[1])
    ax.set_ylim(crd[2], crd[3])

    ax.invert_yaxis()

    ax.axis("on")
    if is_image:
        ax.set_title(f"{channel_name}={channel}")

    if points_name is not None and gene is not None:
        ax.set_title(f"Transcripts and cell boundaries for gene: {gene}.")

    if output:
        plt.savefig(output)
    else:
        plt.show()
    plt.close()

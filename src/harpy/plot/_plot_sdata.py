from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd
from loguru import logger as log
from matplotlib.axes import Axes
from spatialdata import SpatialData, bounding_box_query
from spatialdata.models import TableModel
from spatialdata.transformations import get_transformation

from harpy._spatial_bounds import SpatialBounds, _xy_crd_tuple
from harpy.plot._utils import _get_distinct_colors
from harpy.utils._keys import _GENES_KEY
from harpy.utils.utils import _affine_transform, _make_list

try:
    import spatialdata_plot

    _ = spatialdata_plot  # prevent precommit to complain about unused imports
except ImportError:
    log.warning(
        "Module 'spatialdata-plot' not installed, please install 'spatialdata-plot' if you want to use 'harpy.pl.plot_sdata' or 'harpy.pl.plot_sdata_genes'."
    )


def plot_sdata(
    sdata: SpatialData,
    image_name: str,
    channel: str | list[str] | None = None,
    labels_name: str | None = None,
    table_name: str | None = None,
    color: str | None = None,
    crd: SpatialBounds | tuple[float, float, float, float] | None = None,
    to_coordinate_system: str = "global",
    render_images_kwargs: Mapping[str, Any] = MappingProxyType({}),
    render_labels_kwargs: Mapping[str, Any] = MappingProxyType({}),
    show_kwargs: Mapping[str, Any] = MappingProxyType({}),
    ax: Axes | None = None,
) -> Axes:
    """
    Light wrapper around :mod:`spatialdata-plot` to plot a :class:`~spatialdata.SpatialData` object.

    Parameters
    ----------
    sdata
        :class:`~spatialdata.SpatialData` object.
    image_name
        Image element to plot from `sdata.images`.
    channel
        Channel(s) to visualize, passed to `.pl.render_images()`.
    labels_name
        Labels element to plot from `sdata.labels`.
    table_name
        :class:`anndata.AnnData` table from `sdata.tables` used to color instances of the `labels_name`.
        If specified, the labels element at `labels_name` should be annotated by `table_name`.
        Ignored if `color` is `None`.
    color
        Column from `sdata[table_name].obs` or name from `sdata[table_name].var_names` to color the instances from `labels_name`.
        A ValueError is raised when `color` is specified and `table_name` is `None`.
        Set to `None` if you do not want to color the labels, and only want to visualise the labels in `labels_name`.
    crd
        The region of interest, in the coordinate system `to_coordinate_system`, as :class:`harpy.SpatialBounds`,
        for example `hp.SpatialBounds(x=(xmin, xmax), y=(ymin, ymax))`. A tuple `(xmin, xmax, ymin, ymax)` is also
        accepted. z bounds are not supported.
    to_coordinate_system
        Coordinate system to plot.
    render_images_kwargs
        Keyword arguments passed to `.pl.render_images()`.
    render_labels_kwargs
        Keyword arguments passed to `.pl.render_labels()`.
        Ignored if `labels_name` is `None`.
    show_kwargs
        Keyword arguments passed to `.pl.show()`.
    ax:
       :class:`matplotlib.axes.Axes` object to plot on. If ``None``, a new axes is created by
        the underlying plotting function.

    Returns
    -------
    :class:`matplotlib.axes.Axes` object.

    Raises
    ------
    ValueError
        If `table_name` is not None and `labels_name` is None.
    ValueError
        If `color` is not None and `table_name` is None.
    ValueError
        If `coordinate_systems`in `show_kwargs`. Please pass coordinate system to plot via `to_coordinate_system`.
    ValueError
        If `crd` has z bounds, invalid bounds, or does not overlap `image_name` or `labels_name`.


    Examples
    --------
    >>> from spatialdata.datasets import blobs
    >>> import matplotlib.pyplot as plt
    >>> from matplotlib.colors import Normalize
    >>> import harpy as hp
    >>>
    >>> # Load example spatial dataset
    >>> sdata = blobs()
    >>>
    >>> # Configure rendering options
    >>> render_images_kwargs = {
    ...     "palette": ["red", "blue", "green"],
    ...     "scale": "scale2",
    ... }
    >>> render_labels_kwargs = {
    ...     "scale": "scale2",
    ...     "fill_alpha": 0.8,
    ...     "outline_alpha": 0.3,
    ... }
    >>> show_kwargs = {
    ...     "title": "my_multichannel_figure",
    ...     "colorbar": False,
    ...     "dpi": 200,
    ...     "figsize": (20, 20),
    ... }
    >>>
    >>> fig, ax = plt.subplots(1, 2)
    >>>
    >>> # Plot multichannel image with labels and table annotations
    >>> hp.pl.plot_sdata(
    ...     sdata,
    ...     image_name="blobs_multiscale_image",
    ...     channel=[0, 1, 2],
    ...     labels_name="blobs_labels",
    ...     table_name="table",
    ...     color="channel_1_sum",
    ...     render_images_kwargs=render_images_kwargs,
    ...     render_labels_kwargs=render_labels_kwargs,
    ...     show_kwargs=show_kwargs,
    ...     ax=ax[0],
    ... )
    >>>
    >>> # Plot a single channel with intensity normalization and crop
    >>> norm = Normalize(vmin=0.1, vmax=0.2, clip=True)
    >>> render_images_kwargs = {
    ...     "cmap": "grey",
    ...     "scale": "full",
    ...     "norm": norm,
    ... }
    >>> show_kwargs = {
    ...     "title": "my_channel_1",
    ...     "colorbar": False,
    ...     "dpi": 200,
    ...     "figsize": (20, 20),
    ... }
    >>>
    >>> hp.pl.plot_sdata(
    ...     sdata,
    ...     image_name="blobs_multiscale_image",
    ...     channel=1,
    ...     crd=[100, 300, 100, 300],
    ...     render_images_kwargs=render_images_kwargs,
    ...     render_labels_kwargs=render_labels_kwargs,
    ...     show_kwargs=show_kwargs,
    ...     ax=ax[1],
    ... )
    """
    if table_name is not None and labels_name is None:
        raise ValueError(
            f"Please specify a labels element (which is annotated by the table element '{table_name}') if 'table_name' is specified."
        )
    if color is not None and table_name is None:
        raise ValueError(
            f"Please specify a 'table_name' if 'color' is specified. "
            f"Choose from {[*sdata.tables]}, and make sure the table element annotates the labels element '{labels_name}'."
        )

    if table_name is not None:
        adata = sdata.tables[table_name]
        region_key = adata.uns[TableModel.ATTRS_KEY][TableModel.REGION_KEY_KEY]
        # sanity check
        mask = adata.obs[region_key] == labels_name
        if not mask.any():
            raise ValueError(
                f"The labels element '{labels_name}' does not seem to be annotated by the table element '{table_name}'."
            )

    if "coordinate_systems" in show_kwargs.keys():
        raise ValueError(
            "'coordinate_systems' found as key in 'show_kwargs'"
            " Please specify the coordinate sytem to plot via the parameter 'to_coordinate_system', not via 'show_kwargs'."
        )

    if isinstance(show_kwargs, MappingProxyType):
        show_kwargs = {}
    if not isinstance(show_kwargs, dict):
        raise ValueError("Please specify 'show_kwargs' as a dict.")
    show_kwargs = deepcopy(show_kwargs)  # otherwise inplace updsate of show_kwargs
    show_kwargs["coordinate_systems"] = [to_coordinate_system]

    transformations = get_transformation(sdata.images[image_name], get_all=True)
    _valid_coordinate_systems = list(transformations.keys())
    if to_coordinate_system not in _valid_coordinate_systems:
        raise ValueError(
            f"Unknown coordinate system '{to_coordinate_system}', valid choices are: {_valid_coordinate_systems}"
        )

    # we remove points from sdata, because a potential bounding box query on points is slow
    sdata_to_plot = sdata.subset(element_names=[*sdata.images] + [*sdata.labels] + [*sdata.tables])
    queried = False
    crd = _xy_crd_tuple(crd, function="harpy.pl.plot_sdata")
    if crd is not None:
        queried = True
        sdata_to_plot = bounding_box_query(
            sdata_to_plot,
            axes=["x", "y"],
            min_coordinate=[crd[0], crd[2]],
            max_coordinate=[crd[1], crd[3]],
            target_coordinate_system=to_coordinate_system,
            filter_table=True
            if table_name is not None
            else False,  # table do not need to be filtered if table element is not specified
        )
        if image_name not in sdata_to_plot.images:
            raise ValueError(
                f"After applying the bounding-box query with coordinates {crd!r} "
                f"'(xmin, xmax, ymin, ymax)', the image element '{image_name}' is no longer present "
                "in the resulting SpatialData object. Please try different parameters for 'crd'."
            )
        if labels_name is not None and labels_name not in sdata_to_plot.labels:
            raise ValueError(
                f"After applying the bounding-box query with coordinates {crd!r} "
                f"'(xmin, xmax, ymin, ymax)', the labels element '{labels_name}' is no longer present "
                "in the resulting SpatialData object. Please try different parameters for 'crd'."
            )

    if labels_name is None:
        ax = sdata_to_plot.pl.render_images(
            image_name,
            channel=channel,
            **render_images_kwargs,
        ).pl.show(
            **show_kwargs,
            ax=ax,
            return_ax=True,
        )

    else:
        if "table_name" in render_labels_kwargs.keys():
            raise ValueError("Please specify 'table_name' via the keyword argument 'table_name' of 'hp.pl.plot_sdata.'")
        if "color" in render_labels_kwargs.keys():
            raise ValueError("Please specify 'color' via the keyword argument 'color' of 'hp.pl.plot_sdata.'")
        # workaround for https://github.com/scverse/spatialdata-plot/issues/414, also see
        # https://github.com/ArneDefauw/spatialdata-plot/blob/5af65aa118f7abf87e47470038ecdbddb27ef1ca/tests/pl/test_render_labels.py#L250
        # I.e. by making a query (via crd), it could happen that not all categories are still present in the query.
        # if we do not remove unused categories, spatialdata plot will use different colors to color the cells than
        # compared to case without query.
        if queried:
            if (
                color is not None
                and color in sdata_to_plot[table_name].obs
                and isinstance(sdata_to_plot[table_name].obs[color].dtype, pd.CategoricalDtype)
            ):
                sdata_to_plot[table_name].obs[color] = (
                    sdata_to_plot[table_name].obs[color].cat.remove_unused_categories()
                )

        ax = (
            sdata_to_plot.pl.render_images(
                image_name,
                channel=channel,
                **render_images_kwargs,
            )
            .pl.render_labels(
                labels_name,
                table_name=table_name,
                color=color,
                **render_labels_kwargs,
            )
            .pl.show(
                **show_kwargs,
                ax=ax,
                return_ax=True,
            )
        )

    return ax


def plot_sdata_genes(
    sdata: SpatialData,
    points_name: str,
    image_name: str | None = None,
    channel: str | list[str] | None = None,  # ignored if image_name is None
    name_gene_column: str | None = _GENES_KEY,
    genes: str | list[str] = None,  #
    palette: str | list[str] | None = None,
    color: str = "cornflowerblue",  # ignored if genes is not None
    frac: float | None = None,
    size: int | float = 5,  # size of the points
    alpha: float = 1.0,  # alpha of the points (transparency)
    crd: SpatialBounds | tuple[float, float, float, float] | None = None,
    to_coordinate_system: str = "global",
    render_images_kwargs: Mapping[str, Any] = MappingProxyType({}),
    show_kwargs: Mapping[str, Any] = MappingProxyType({}),
    ax: Axes | None = None,
) -> Axes:
    """
    Light wrapper around :mod:`spatialdata-plot` to visualize gene expression from a :class:`~spatialdata.SpatialData` object.

    Parameters
    ----------
    sdata
        :class:`~spatialdata.SpatialData` object.
    points_name
        Points element to plot from ``sdata.points``. The associated :class:`~dask.dataframe.DataFrame` is expected
        to contain gene information in ``name_gene_column``.
    image_name
        Optional image element to plot from ``sdata.images`` as background.
        If ``None``, no image is rendered and ``channel`` is ignored.
    channel
        Channel(s) of ``image_name`` to visualize, passed to ``.pl.render_images()``.
        Ignored if ``image_name`` is ``None``.
    name_gene_column
        Column in the ``points_name`` that stores the gene
        names for each point (e.g. ``"gene"``).
    genes
        Gene or list of genes to visualize.
        * If a list is provided, only points in ``points_name`` from this list (via ``name_gene_column``) are plotted
        (as categories).
        * If ``None``, points are plotted without gene-specific coloring and
        ``color`` is used instead.
    palette
        Colors used to color each gene in ``genes``. If ``None``, defaults to  :mod:`scanpy`’s standard color palette.
        Ignored if ``genes`` is ``None``.
    color
        Color used to plot the points when ``genes`` is ``None``. Ignored if
        ``genes`` is not ``None``.
    frac
        Fraction of points to randomly sample for plotting. If ``None``, all points
        in ``points_name`` are visualized.
    size
        Size of the points.
    alpha
        Transparency of the points.
    crd
        The region of interest, in the coordinate system
        ``to_coordinate_system``, as :class:`harpy.SpatialBounds`, for example
        ``hp.SpatialBounds(x=(xmin, xmax), y=(ymin, ymax))``. A tuple
        ``(xmin, xmax, ymin, ymax)`` is also accepted. z bounds are not
        supported.
    to_coordinate_system
        Coordinate system to plot.
    render_images_kwargs
        Keyword arguments passed to ``.pl.render_images()`` for rendering
        ``image_name``.
    show_kwargs
        Keyword arguments passed to ``.pl.show()``.
    ax
       :class:`matplotlib.axes.Axes` object to plot on. If ``None``, a new axes is created by
        the underlying plotting function.

    Returns
    -------
    :class:`matplotlib.axes.Axes` object.

    Examples
    --------
    Plot gene expression for multiple genes on top of an image:

    >>> from spatialdata.datasets import blobs
    >>> import matplotlib.pyplot as plt
    >>> import harpy as hp
    >>>
    >>> sdata = blobs()
    >>> fig, ax = plt.subplots()
    >>>
    >>> hp.pl.plot_sdata_genes(
    ...     sdata,
    ...     points_name="blobs_points",
    ...     image_name="blobs_image",
    ...     name_gene_column="genes",
    ...     genes=["gene_b", "gene_a"],
    ...     ax=ax,
    ... )

    Plot a single gene:

    >>> fig, ax = plt.subplots()
    >>> hp.pl.plot_sdata_genes(
    ...     sdata,
    ...     points_name="blobs_points",
    ...     image_name="blobs_image",
    ...     name_gene_column="genes",
    ...     genes="gene_b",
    ...     ax=ax,
    ... )

    Plot points without categorical genes, using a single color:

    >>> fig, ax = plt.subplots()
    >>> hp.pl.plot_sdata_genes(
    ...     sdata,
    ...     points_name="blobs_points",
    ...     image_name="blobs_image",
    ...     name_gene_column="genes",
    ...     frac=0.5,
    ...     genes=None,
    ...     color="cornflowerblue",
    ...     ax=ax,
    ... )
    """
    df = sdata.points[points_name]

    transformations = get_transformation(sdata.points[points_name], get_all=True)
    _valid_coordinate_systems = list(transformations.keys())
    if to_coordinate_system not in _valid_coordinate_systems:
        raise ValueError(
            f"Unknown coordinate system '{to_coordinate_system}', valid choices are: {_valid_coordinate_systems}"
        )

    # Dask dataframe operations can drop attrs; keep a copy to restore later.
    points_attrs = dict(df.attrs)
    if image_name is not None:
        se = sdata.images[image_name]
    else:
        se = None
    if name_gene_column not in df.columns:
        raise ValueError(
            f"Column '{name_gene_column}' not found in 'sdata.points[{points_name}].columns'. "
            "Please specify the column in the points element that contains the gene name via "
            "the parameter 'name_gene_column'."
        )
    # if genes is not None, we want the name_gene_column to be ploth as categorical.
    if genes is not None and df[name_gene_column].dtype != "category":
        log.info(
            f"Column '{name_gene_column}' of 'sdata.points[{points_name}]' is not of dtype categorical, while 'genes' is not 'None'. "
            "We proceed with categorizing the column, so spatialdata-plot can plot the genes as categories. In case of a backed SpatialData object, "
            f"this will not affect the underlying zarr store, only the in-memory representation of 'sdata.points[{points_name}][{name_gene_column}]'."
        )
        df = df.categorize(columns=[name_gene_column])
        df.attrs.update(points_attrs)
        # sdata[points_name] = df
    # if genes is None, we want the name_gene_column to NOT be plot as categorical (otherwise all genes are plot as categories, resulting in hundreds of categories,)
    if genes is None and df[name_gene_column].dtype == "category":
        log.info(
            f"Column '{name_gene_column}' of 'sdata.points[{points_name}]' is of dtype categorical, while 'genes' is 'None'. "
            "We proceed with converting to dtype object, to prevent spatialdata-plot to plot all genes as categories. In case of a backed SpatialData object, "
            f"this will not affect the underlying zarr store, only the in-memory representation of 'sdata.points[{points_name}][{name_gene_column}]'."
        )
        df[name_gene_column] = df[name_gene_column].astype(str)
        df.attrs.update(points_attrs)
        # sdata[points_name] = df

    # we work with the palette, to prevent spatialdata-plot to calculate color from total number of categories in the dask dataframe, which can be hundreds,
    # which results in spatialdata-plot setting all genes to grey (if nr of categories >= 103)
    if genes is not None:
        genes = _make_list(genes)
        if palette is None:
            palette = _get_distinct_colors(len(genes))
        palette = _make_list(palette)
        if len(palette) != len(genes):
            raise ValueError(
                f"The number of genes specified via 'genes' ({len(genes)}) differs "
                f"from the number of colors in 'palette' ({len(palette)})."
            )
    else:
        if palette is not None:
            log.info(
                "'palette' is not 'None', while 'genes' is 'None'. Will proceed with setting 'palette' to 'None'. "
                "To set the color when 'genes' is 'None', please set 'color'."
            )
            palette = None

    if "coordinate_systems" in show_kwargs.keys():
        raise ValueError(
            "'coordinate_systems' found as key in 'show_kwargs'"
            " Please specify the coordinate sytem to plot via the parameter 'to_coordinate_system', not via 'show_kwargs'."
        )

    if isinstance(show_kwargs, MappingProxyType):
        show_kwargs = {}
    if not isinstance(show_kwargs, dict):
        raise ValueError("Please specify 'show_kwargs' as a dict.")
    show_kwargs = deepcopy(show_kwargs)  # otherwise inplace update of show_kwargs
    show_kwargs["coordinate_systems"] = [to_coordinate_system]

    sdata_to_plot = SpatialData()

    # Note, we sample, before query.
    # Dask can drop .attrs (including transform metadata) during query/sample operations,
    # so we keep a copy and restore it if needed.
    df_attrs = dict(df.attrs)
    if frac is not None:
        if frac < 0 or frac > 1:
            raise ValueError(f"Please set 'frac' to a value between 0 and 1; received {frac}.")
        df = df.sample(frac=frac, random_state=42)
        df.attrs.update(df_attrs)
        df.attrs.update(points_attrs)

    crd = _xy_crd_tuple(crd, function="harpy.pl.plot_sdata_genes")
    if crd is not None:
        # query the points
        # we do not use bounding_box_query of spatialdata, because querying of points is slow in spatialdata
        coords = np.array([[crd[0], crd[2]], [crd[1], crd[3]]])
        # Ensure transformations metadata is present for get_transformation().
        df.attrs.update(points_attrs)
        transform_matrix = (
            get_transformation(df, to_coordinate_system=to_coordinate_system)
            .inverse()
            .to_affine_matrix(input_axes=["x", "y"], output_axes=["x", "y"])
        )
        coords = _affine_transform(coords=coords, transform_matrix=transform_matrix)
        name_x = "x"  # NOTE: spatialdata always uses the names "x" and "y" as the name of the coordinates for points
        name_y = "y"
        x_query = f"{coords[0, 0].item()} <={name_x} < {coords[1, 0]}"
        y_query = f"{coords[0, 1].item()} <={name_y} < {coords[1, 1]}"

        query = f"{y_query} and {x_query}"

        df = df.query(query)
        df.attrs.update(df_attrs)
        df.attrs.update(points_attrs)
        if len(df) == 0:
            raise ValueError(
                f"After applying the bounding-box query with coordinates {crd!r} "
                f"(xmin, xmax, ymin, ymax), the points element '{points_name}' is no longer present "
                "in the resulting SpatialData object. Please try different parameters for 'crd'."
            )

        if se is not None:
            se = bounding_box_query(
                se,
                axes=["x", "y"],
                min_coordinate=[crd[0], crd[2]],
                max_coordinate=[crd[1], crd[3]],
                target_coordinate_system=to_coordinate_system,
            )
            if se is None:
                raise ValueError(
                    f"After applying the bounding-box query with coordinates {crd!r} "
                    f"(xmin, xmax, ymin, ymax), the image element '{image_name}' is no longer present "
                    "in the resulting SpatialData object. Please try different parameters for 'crd'."
                )
    if se is not None:
        sdata_to_plot.images[image_name] = se
    sdata_to_plot.points[points_name] = df

    if genes is not None:
        log.info(f"Plotting column {name_gene_column} of 'sdata.points[{points_name}]' as categorical.")
        color = name_gene_column
    if image_name is None:
        ax = sdata_to_plot.pl.render_points(
            points_name,
            color=color,
            alpha=alpha,
            palette=palette,
            size=size,
            groups=genes,
        ).pl.show(
            **show_kwargs,
            ax=ax,
            return_ax=True,
        )
    else:
        ax = (
            sdata_to_plot.pl.render_images(
                image_name,
                channel=channel,
                **render_images_kwargs,
            )
            .pl.render_points(
                points_name,
                color=color,
                alpha=alpha,
                palette=palette,
                size=size,
                groups=genes,
            )
            .pl.show(
                **show_kwargs,
                ax=ax,
                return_ax=True,
            )
        )
    return ax

"""Read the DRAGEN output of one StrataMap sample into a SpatialData object."""

import re
import warnings
from pathlib import Path

import anndata as ad
import dask
import geopandas as gpd
import numpy as np
import pandas as pd
import tifffile
import xarray as xr
from dask import array as da
from loguru import logger as log
from shapely import GeometryType
from spatialdata import SpatialData, read_zarr
from spatialdata._core.validation import check_valid_name
from spatialdata.models import ShapesModel
from spatialdata.transformations import BaseTransformation

from harpy.image._image import add_image, add_labels
from harpy.image._rasterize import rasterize
from harpy.io._stratamap._contours import read_contours
from harpy.io._stratamap._coordinates import CoordinateSystems
from harpy.io._stratamap._counts import parse_cell_ids, read_cell_key, read_counts
from harpy.io._stratamap._grid import bin_labels, bin_squares
from harpy.io._stratamap._icm import _DRAGEN_LEIDEN_KEY, _DRAGEN_UMAP_KEY, add_clusters, read_icm_clusters
from harpy.io._stratamap._ome_tiff import (
    _IMAGE_1UM_ID,
    _TISSUE_MASK_ID,
    full_image_id,
    read_ome_image,
    read_ome_metadata,
)
from harpy.io._stratamap._points import spot_points
from harpy.io._stratamap._spots import rasterize_spots
from harpy.metadata._registry import (
    _COORDINATE_SYSTEMS_METADATA_KEY,
    _HARPY_METADATA_KEY,
    _METADATA_VERSION,
    _METADATA_VERSION_KEY,
)
from harpy.points._points import add_points
from harpy.table.io._add_table import add_table
from harpy.utils._keys import _INSTANCE_KEY, _REGION_KEY, _SPATIAL

# Harpy writes each image to the zarr store tile by tile, and spatialdata computes its pyramid. As
# in Harpy's Phenocycler reader, a pyramid halves its image until the longest side is at most
# _PYRAMID_MAX_SIZE pixels, so its depth follows the size of the sample (see
# `_pyramid_scale_factors`). The spot labels get the same pyramid as the full-resolution image, and
# the cell and nucleus labels the same pyramid as the 1 µm image. The tissue mask and the bin
# labels are single-scale, like the bin labels of Harpy's Visium HD reader.
_PYRAMID_MAX_SIZE = 1024
# As in Harpy's Visium HD reader, a table '<t>' has shapes '<dataset_id>_<t>' and labels
# '<dataset_id>_<t>_labels'. '<t>' names what the rows are, not the DRAGEN folder of the counts
# ('raw' would suggest unnormalized counts, as in AnnData.raw, and all the tables hold those). It
# is singular, because in the labels name it modifies 'labels', as in 'nucleus_boundaries'. The
# bins are named after their shape, as Visium HD's 'square_008um', so that they differ from
# hexagonal bins ('hexagon_<NNN>um') added to the same store. The size is zero-padded, so that the
# tables sort by bin size.
_SPOT_TABLE_NAME = "spot"
_CELL_TABLE_NAME = "cell"
_BIN_TABLE_NAME = "square_{bin_size:03}um"
_NUCLEUS_NAME = "nucleus"  # the nuclei have shapes and labels, but no table
_TRANSCRIPTS_NAME = "transcripts"  # the points, one per UMI, as in Harpy's other readers
# DRAGEN's names of the count folders '<prefix>_<name>/'. The ICM archive names its files after
# them too.
_DRAGEN_SPOT_NAME = "raw"
_DRAGEN_CELL_NAME = "cell_binned"
_DRAGEN_BIN_NAME = "grid_binned_{bin_size}um"


def stratamap(
    path: str | Path,
    *,
    dataset_id: str | None = None,
    spot_table: bool = True,
    transcripts: bool = True,
    cell_table: bool = True,
    cell_boundaries: bool = True,
    nucleus_boundaries: bool = True,
    bin_table: bool = True,
    clusters: bool = True,
    instance_key: str = _INSTANCE_KEY,
    region_key: str = _REGION_KEY,
    spatial_key: str = _SPATIAL,
    output: str | Path | None = None,
    overwrite: bool = False,
    chunks: int = 1024,
    spot_radius: float = 0.275,
) -> SpatialData:
    """
    Read an *Illumina StrataMap* sample from its DRAGEN output folder.

    Reads the registered H&E image and the tissue mask in ``<prefix>_registered.ome.tiff``, and
    optionally the spot-level counts in ``<prefix>_raw/``, the cell-binned counts in
    ``<prefix>_cell_binned/``, the cell contours in
    ``<prefix>_Expanded_<d>um_cell_contour_coords.csv``, the nucleus contours in
    ``<prefix>_nuclei_contour_coords.csv``, the grid-binned counts in
    ``<prefix>_grid_binned_<N>um/`` and DRAGEN's clusters and UMAP of the cells and bins in
    ``<prefix>_ICM.tar.gz``. ``<prefix>`` is the sample ID, the name the user gave the sample in
    the StrataMap Image Tool, and is inferred from the file names. The expanded cells are the
    nuclei grown by d µm, so they are the cells whose counts DRAGEN reports.

    As in Harpy's other readers, all elements are in two coordinate systems:

    - ``<dataset_id>``, in pixels of the full-resolution H&E image, with its origin at the
      top-left corner of that image;
    - ``<dataset_id>_micron``, in slide-global µm, the frame in which DRAGEN reports all positions
      (barcodes and contours).

    As in Harpy's Xenium and MERSCOPE readers, the shapes, the points and ``.obsm[spatial_key]``
    are stored in pixels of ``<dataset_id>``. Transform them to ``<dataset_id>_micron`` to get µm
    (e.g. with ``spatialdata.transform``). Harpy's functions that read ``.obsm[spatial_key]`` or
    points, such as ``hp.tb.bin_counts``, need ``to_coordinate_system=<dataset_id>``. Its image
    functions need images and labels whose transformation is a translation: in ``<dataset_id>``
    that is the full-resolution image and the spot labels, in ``<dataset_id>_micron`` the 1 µm
    image, the tissue mask and the cell and nucleus labels.

    As in Harpy's Visium HD reader, each table ``<table>`` annotates the labels
    ``<dataset_id>_<table>_labels`` through ``.obs[region_key]`` (region) and
    ``.obs[instance_key]`` (instance id). The shapes ``<dataset_id>_<table>`` have the instance ids
    as index, named `instance_key`, and are not annotated. The table rows are in the order of
    DRAGEN's ``barcodes.tsv.gz``, the barcodes are the ``.obs_names``, and ``.obsm[spatial_key]``
    holds the barcode positions (x, y) in pixels of ``<dataset_id>``. The barcodes hold them in µm.

    The images, the spot labels and the cell and nucleus labels are multiscale. As in Harpy's
    Phenocycler reader, each pyramid halves its image until the longest side is at most 1024
    pixels, so the number of levels follows the size of the sample. The spot labels have the
    pyramid of the full-resolution image, and the cell and nucleus labels that of the 1 µm image.
    An image whose longest side is at most 1024 pixels is single-scale, and so are the tissue mask
    and the bin labels.

    Parameters
    ----------
    path
        DRAGEN output folder of one sample, i.e. the folder that contains
        ``<prefix>_registered.ome.tiff``.
    dataset_id
        Name of the sample. Prefix of the names of the image, labels and shapes elements, and
        name of the pixel coordinate system. The µm coordinate system is
        ``<dataset_id>_micron``. If None, the sample ID ``<prefix>`` (e.g. ``0000ABCDE_sample1``).
        Must be a valid name of a SpatialData element: only letters, digits, underscores, dots
        and hyphens, and not starting with ``__``. This is checked before anything is read.
    spot_table
        Whether to read the spot-level counts, as table ``spot`` with shapes and labels of the
        spots.
    transcripts
        Whether to add the UMIs of the spots as points, one point per UMI. If True, `spot_table`
        is set to True, so that the points can refer to the spots of table ``spot``.
    cell_table
        Whether to read the cell-binned counts, as table ``cell``. If True, `cell_boundaries` is
        set to True, so that the cell labels can annotate the table.
    cell_boundaries
        Whether to read the cell contours, as shapes and labels.
    nucleus_boundaries
        Whether to read the nucleus contours, as shapes and labels. No table annotates them.
    bin_table
        Whether to read the grid-binned counts of each bin size N found, as table
        ``square_<NNN>um`` with shapes and labels of the bins. ``<NNN>`` is N zero-padded to three
        digits, as in Visium HD's ``square_008um``: the 10 µm bins are table ``square_010um``.
    clusters
        Whether to read the Leiden clusters and the UMAP that DRAGEN computed of the cells and of
        the bins, from ``<prefix>_ICM.tar.gz``. Reading the archive can take a minute: it is one
        gzip stream of several GB, mostly a copy of the OME-TIFF, which has to be decompressed up
        to the last file needed. Ignored if neither `cell_table` nor `bin_table`.
    instance_key
        Column of ``.obs`` of each table that holds the instance ids, and name of the index of
        the shapes. Must differ from `region_key` and from the columns of ``.obs`` that the reader
        writes itself (see Returns), whatever is read.
    region_key
        Column of ``.obs`` of each table that holds the name of the labels that the table
        annotates. Must differ from `instance_key` and from the columns of ``.obs`` that the reader
        writes itself (see Returns), whatever is read.
    spatial_key
        Key in ``.obsm`` of each table that holds the positions (x, y) of its spots, cells or
        bins. Must not be ``X_dragen_umap``, where DRAGEN's UMAP goes.
    output
        The path where the resulting `SpatialData` object will be backed. If None, it will not be
        backed to a zarr store, and all data is held in memory (tens of GB for a whole sample).
        If not None, the tables of the returned object are lazy, as Harpy attaches the tables
        that it writes to a store (see ``hp.tb.io.add_table``): their ``.X`` and ``.obsm`` are
        Dask arrays that read the store. Some functions need a table in memory, such as
        ``hp.tb.bin_counts``: load it with ``AnnData.to_memory``, or read the store with
        ``spatialdata.read_zarr`` or ``hp.io.read_zarr(..., table_mode="eager")``.
    overwrite
        If True, overwrite `output` if it already exists.
    chunks
        Chunk size along y and x of the image and labels elements.
    spot_radius
        Radius in µm of the spots in the shapes and labels elements. Must be finite and positive.
        The default, 0.275 µm, is half of 0.55 µm, the usual smallest distance between
        neighbouring spots (only a few % of the spots have a nearer neighbour), so that the discs
        of neighbouring spots hardly overlap. It was estimated from the spot positions of a
        sample, not taken from a capture spot size specified by Illumina. Ignored if neither
        `spot_table` nor `transcripts`.

    Returns
    -------
    A `SpatialData` object with

    - images ``<dataset_id>_full_image`` (full-resolution H&E) and ``<dataset_id>_1um_image``
      (H&E at 1 µm/px), both multiscale;
    - labels ``<dataset_id>_tissue_mask`` (1 inside the tissue, 0 outside; 1 µm/px).

    If `spot_table`:

    - table ``spot`` with the UMI counts of spots x genes. Spot k (0-based) has instance id k + 1.
      If `cell_table` too, ``.obs["cell"]`` holds DRAGEN's assignment of the spots to cells: the
      cell id of each spot, or 0 for spots in no cell. Do not confuse it with
      ``.obs[instance_key]``, the instance id of the spot itself. The cell contours only
      approximate this assignment: some of the spots of a cell can lie outside its contour;
    - labels ``<dataset_id>_spot_labels`` (the spots, on the pixel grid of the full-resolution
      image, multiscale): each pixel within ``spot_radius`` of a spot is labelled with the nearest
      spot;
    - shapes ``<dataset_id>_spot`` (discs centered on the spot positions, of radius
      ``spot_radius`` µm; like the positions, their ``radius`` column is in pixels).

    If `transcripts`:

    - points ``<dataset_id>_transcripts``, with one point per UMI of table ``spot``, at the
      position of its spot. A molecule's position is known only up to the spot that captured it,
      so all points of a spot coincide. The points have columns ``x`` and ``y`` (pixels of
      ``<dataset_id>``), ``gene`` (categorical, with the var names of the tables as categories)
      and ``spot_ID`` (the instance id of the spot in table ``spot``, its
      ``.obs[instance_key]``). To get the points of a cell, take the spots of table ``spot`` whose
      ``.obs["cell"]`` is the cell's id, and select the points with their ids. The points are in
      spot order, and within a spot in gene order. As in Harpy's Stereo-seq reader, a count of n
      UMIs gives n points, because Harpy's points functions (e.g. ``hp.tb.aggregate_points``)
      count points. A whole sample has hundreds of millions of UMIs. A point takes about 8 bytes
      in the zarr store, and 24 bytes in memory if `output` is None.

    If `cell_table`:

    - table ``cell`` with the UMI counts of cells x genes. The instance id of a cell is its
      DRAGEN cell id, the ``<ID>`` of its barcode ``cell<ID>:<y>:<x>`` and the ``cell_id`` of its
      contours. ``.obs["cell_area"]`` and ``.obs["nucleus_area"]`` hold the areas of the contours
      in µm², and ``.obs["degenerate_cell_contour"]`` and ``.obs["degenerate_nucleus_contour"]``
      flag the contours that are smaller than one pixel of the labels (1 µm²), which are usually
      missing from the labels. The nucleus columns are there only if `nucleus_boundaries`.

    If `cell_boundaries`:

    - shapes ``<dataset_id>_cell`` (the cell contours) and labels ``<dataset_id>_cell_labels``
      (the contours rasterized on the pixel grid of the 1 µm image, multiscale), both with the
      cell ids as instance ids.

    If `nucleus_boundaries`:

    - shapes ``<dataset_id>_nucleus`` and labels ``<dataset_id>_nucleus_labels``, likewise. A
      nucleus has the id of its cell.

    If `bin_table`, for each bin size N:

    - table ``square_<NNN>um`` with the UMI counts of bins x genes. Bin k (0-based) has instance
      id k + 1;
    - shapes ``<dataset_id>_square_<NNN>um`` (squares of N µm) and labels
      ``<dataset_id>_square_<NNN>um_labels`` (one pixel of N µm per bin). Only bins with spots are
      in the table, shapes and labels. Do not bin spots onto these labels with
      ``hp.tb.bin_counts``: it assigns positions to the nearest pixel centre, which shifts the
      bins by half a pixel (see https://github.com/saeyslab/harpy/issues/301).

    If `clusters`, for the table ``cell`` and each table ``square_<NNN>um``:

    - ``.obs["dragen_leiden"]``: DRAGEN's Leiden cluster, as the categories "0", "1", ... Before
      clustering, DRAGEN filters out the cells or bins with few UMIs or a high share of
      mitochondrial UMIs. These have no cluster;
    - ``.obsm["X_dragen_umap"]``: DRAGEN's UMAP, NaN for the cells or bins filtered out;
    - ``.uns["dragen"]["tertiary_args"]``: the parameters of DRAGEN's filter, clustering and UMAP.

    The OME-TIFF metadata is in ``.attrs["stratamap"]``. Harpy's metadata of the coordinate
    system ``<dataset_id>``, its ``sample_id`` (`dataset_id`) and its pixel size in µm
    (``microns_per_unit``), is in ``.attrs["harpy"]["coordinate_systems"]``.
    """
    _check_keys(instance_key, region_key, spatial_key)
    if (spot_table or transcripts) and (not np.isfinite(spot_radius) or spot_radius <= 0):
        raise ValueError("spot_radius must be finite and positive")
    if transcripts and not spot_table:
        log.info(
            "Setting 'spot_table' to 'True', so that the points can refer to the spots of the "
            f"table '{_SPOT_TABLE_NAME}'."
        )
        spot_table = True
    if cell_table and not cell_boundaries:
        log.info(
            f"Setting 'cell_boundaries' to 'True', so that the cell labels can annotate the table '{_CELL_TABLE_NAME}'."
        )
        cell_boundaries = True

    path = Path(path)
    tiff_paths = sorted(path.glob("*_registered.ome.tiff"))
    if len(tiff_paths) != 1:
        raise FileNotFoundError(f"Expected one '*_registered.ome.tiff' in {path}, found {tiff_paths}")
    prefix = tiff_paths[0].name.removesuffix("_registered.ome.tiff")
    if dataset_id is None:
        _check_dataset_id(prefix, inferred=True)
        dataset_id = prefix
        log.info(f"Using the sample ID '{prefix}' as 'dataset_id'.")
    else:
        _check_dataset_id(dataset_id, inferred=False)

    # Find all inputs before writing anything.
    spot_dir = path / f"{prefix}_{_DRAGEN_SPOT_NAME}"
    cell_dir = path / f"{prefix}_{_DRAGEN_CELL_NAME}"
    nucleus_csv = path / f"{prefix}_nuclei_contour_coords.csv"
    cell_csvs = sorted(path.glob(f"{prefix}_Expanded_*um_cell_contour_coords.csv"))
    bin_dirs = _bin_dirs(path, prefix) if bin_table else {}
    icm_archive = path / f"{prefix}_ICM.tar.gz"
    # DRAGEN clustered the cells and the bins, but not the spots. The ICM archive names the files
    # of the clusters after the DRAGEN folders, not after the tables.
    clustered_tables = {}  # table name -> DRAGEN name
    if clusters:
        if cell_table:
            clustered_tables[_CELL_TABLE_NAME] = _DRAGEN_CELL_NAME
        for bin_size in bin_dirs:
            table_name = _BIN_TABLE_NAME.format(bin_size=bin_size)
            clustered_tables[table_name] = _DRAGEN_BIN_NAME.format(bin_size=bin_size)
    _check_found(spot_table, ("spot_table", "transcripts"), spot_dir.is_dir(), f"folder {spot_dir}")
    _check_found(cell_table, "cell_table", cell_dir.is_dir(), f"folder {cell_dir}")
    _check_found(
        cell_boundaries,
        ("cell_table", "cell_boundaries"),
        len(cell_csvs) == 1,
        f"one '{prefix}_Expanded_*um_cell_contour_coords.csv' in {path} (found {cell_csvs})",
    )
    _check_found(nucleus_boundaries, "nucleus_boundaries", nucleus_csv.is_file(), str(nucleus_csv))
    _check_found(
        bin_table,
        "bin_table",
        len(bin_dirs) > 0,
        f"folders '{prefix}_{_DRAGEN_BIN_NAME.format(bin_size='<N>')}' in {path}",
    )
    _check_found(len(clustered_tables) > 0, "clusters", icm_archive.is_file(), str(icm_archive))
    # Only reading the archive tells whether it has the clusters of all tables.
    dragen_clusters = (
        read_icm_clusters(icm_archive, prefix, list(clustered_tables.values())) if clustered_tables else {}
    )

    sdata = SpatialData()
    if output is not None:
        sdata.write(output, overwrite=overwrite)
        sdata = read_zarr(output)

    with tifffile.TiffFile(tiff_paths[0]) as tif:
        ome_images, annotations = read_ome_metadata(tif)
        left = float(annotations["RegisteringData"]["GlobalPos_left"])
        top = float(annotations["RegisteringData"]["GlobalPos_top"])
        full_id = full_image_id(ome_images)
        cs = CoordinateSystems.of_full_image(dataset_id, ome_images[full_id]["pixel_size_um"], left, top)
        # All OME images have their top-left corner at (left, top) µm.
        transformations = {
            image_id: cs.raster_transformations(image["pixel_size_um"], (left, top))
            for image_id, image in ome_images.items()
        }

        for image_id, name in [
            (full_id, f"{dataset_id}_full_image"),
            (_IMAGE_1UM_ID, f"{dataset_id}_1um_image"),
        ]:
            sdata = add_image(
                sdata,
                arr=read_ome_image(tif, ome_images[image_id]),
                output_image_name=name,
                chunks=(3, chunks, chunks),
                transformations=transformations[image_id],
                scale_factors=_pyramid_scale_factors(ome_images[image_id]["shape"]),
                c_coords=["r", "g", "b"],
            )

        # DRAGEN stores the mask as 0 / 255. We store it as 0 / 1, because it is a labels element: there 0 is
        # background and each other value is the id of one object, here the tissue. Viewers colour labels by
        # value, so the 1s are visible. Pixel counts and products with the mask also need no rescaling.
        mask = read_ome_image(tif, ome_images[_TISSUE_MASK_ID]) > 0
        sdata = add_labels(
            sdata,
            arr=mask.astype(np.uint8),
            output_labels_name=f"{dataset_id}_tissue_mask",
            chunks=(chunks, chunks),
            transformations=transformations[_TISSUE_MASK_ID],
        )

    tables = {}  # table name -> AnnData, added to sdata at the end
    if spot_table:
        tables[_SPOT_TABLE_NAME] = read_counts(spot_dir)
    if cell_table:
        tables[_CELL_TABLE_NAME] = read_counts(cell_dir)
    for bin_size, bin_dir in bin_dirs.items():
        tables[_BIN_TABLE_NAME.format(bin_size=bin_size)] = read_counts(bin_dir)
    _check_same_genes(tables)

    if spot_table:
        spots = tables[_SPOT_TABLE_NAME]
        if cell_table:
            # The column that refers to the rows of a table is named after the table.
            spots.obs[_CELL_TABLE_NAME] = read_cell_key(cell_dir, spots.obs_names)
        sdata = _add_spots(
            sdata,
            spots,
            cs=cs,
            full_image=ome_images[full_id],
            transformations=transformations[full_id],
            spot_radius=spot_radius,
            chunks=chunks,
            instance_key=instance_key,
            region_key=region_key,
        )
    if transcripts:
        spots = tables[_SPOT_TABLE_NAME]
        sdata = add_points(
            sdata,
            ddf=spot_points(cs.to_pixels(spots.obsm["spatial"]), spots.X, spots.var_names),
            output_points_name=f"{dataset_id}_{_TRANSCRIPTS_NAME}",
            coordinates={"x": "x", "y": "y"},
            transformations=cs.vector_transformations(),
            overwrite=False,
        )

    # The contours trace the pixels of the 1 µm images, so their labels share that pixel grid.
    grid_1um = ome_images[_TISSUE_MASK_ID]
    pixel_area_1um = grid_1um["pixel_size_um"]["x"] * grid_1um["pixel_size_um"]["y"]
    contour_files = {}  # 'cell' or 'nucleus' -> (CSV, name of the shapes and labels)
    if cell_boundaries:
        contour_files["cell"] = (cell_csvs[0], f"{dataset_id}_{_CELL_TABLE_NAME}")
    if nucleus_boundaries:
        contour_files["nucleus"] = (nucleus_csv, f"{dataset_id}_{_NUCLEUS_NAME}")
    contours = {}  # 'cell' or 'nucleus' -> polygons, indexed by cell id
    for kind, (csv_path, name) in contour_files.items():
        contours[kind] = read_contours(csv_path)
        sdata = _add_contours(
            sdata,
            contours[kind],
            name=name,
            cs=cs,
            grid=grid_1um,
            transformations=transformations[_TISSUE_MASK_ID],
            chunks=chunks,
            instance_key=instance_key,
        )

    if cell_table:
        cells = tables[_CELL_TABLE_NAME]
        cell_ids = parse_cell_ids(cells.obs_names)
        for kind, polygons in contours.items():
            if not np.array_equal(np.sort(polygons.index.to_numpy()), np.sort(cell_ids)):
                raise ValueError(f"The {kind} contours and the cell barcodes have different ids")
            area = polygons.area.loc[cell_ids].to_numpy()
            cells.obs[f"{kind}_area"] = area
            cells.obs[f"degenerate_{kind}_contour"] = area < pixel_area_1um
        _annotate(cells, f"{dataset_id}_{_CELL_TABLE_NAME}_labels", cell_ids, instance_key, region_key)

    for bin_size in bin_dirs:
        table_name = _BIN_TABLE_NAME.format(bin_size=bin_size)
        sdata = _add_bins(
            sdata,
            tables[table_name],
            name=f"{dataset_id}_{table_name}",
            bin_size=bin_size,
            cs=cs,
            chunks=chunks,
            instance_key=instance_key,
            region_key=region_key,
        )

    for table_name, dragen_name in clustered_tables.items():
        table_clusters, args = dragen_clusters[dragen_name]
        add_clusters(tables[table_name], table_clusters, args)

    # The spots, contours and bins above were placed with the DRAGEN positions in µm, which
    # read_counts put in .obsm["spatial"]. Store the positions in pixels, like the shapes and the
    # points, under spatial_key.
    for adata in tables.values():
        adata.obsm[spatial_key] = cs.to_pixels(adata.obsm.pop("spatial"))

    for table_name, adata in tables.items():
        sdata = add_table(
            sdata,
            adata=adata,
            output_table_name=table_name,
            region=[f"{dataset_id}_{table_name}_labels"],
            instance_key=instance_key,
            region_key=region_key,
        )

    sdata.attrs["stratamap"] = {
        "dataset_id": dataset_id,
        "dragen_prefix": prefix,
        "dragen_path": str(path.resolve()),
        "ome_images": ome_images,
        **annotations,  # RegisteringData, ExportMetrics, ActivityTrace
    }
    harpy_metadata = sdata.attrs.setdefault(_HARPY_METADATA_KEY, {})
    harpy_metadata.setdefault(_METADATA_VERSION_KEY, _METADATA_VERSION)
    coordinate_systems = harpy_metadata.setdefault(_COORDINATE_SYSTEMS_METADATA_KEY, {})
    coordinate_systems[dataset_id] = cs.harpy_metadata()
    if sdata.is_backed():
        sdata.write_attrs()
    return sdata


def _check_keys(instance_key: str, region_key: str, spatial_key: str) -> None:
    """
    Raise if the keys clash with each other, or with the columns that the reader writes itself.

    The reader writes the keys without checking which columns of ``.obs`` and ``.obsm`` are there,
    so a key that equals one of its own columns would silently replace it, or be replaced by it.
    The check does not depend on what is read, so that whether a key is accepted does not either.
    """
    if instance_key == region_key:
        raise ValueError(f"instance_key and region_key must differ, found {instance_key!r} for both")
    own_obs_columns = (
        _CELL_TABLE_NAME,  # table 'spot': the cell of each spot
        "cell_area",  # table 'cell'
        "nucleus_area",
        "degenerate_cell_contour",
        "degenerate_nucleus_contour",
        _DRAGEN_LEIDEN_KEY,  # tables 'cell' and 'square_<NNN>um'
    )
    for name, key in [("instance_key", instance_key), ("region_key", region_key)]:
        if key in own_obs_columns:
            raise ValueError(f"{name} {key!r} would replace the column {key!r} of .obs that the reader writes")
    if spatial_key == _DRAGEN_UMAP_KEY:
        raise ValueError(f"spatial_key {spatial_key!r} would replace DRAGEN's UMAP in .obsm[{spatial_key!r}]")


def _check_dataset_id(dataset_id: str, *, inferred: bool) -> None:
    """
    Raise if `dataset_id` is not a valid name of a SpatialData element.

    The element names start with it, so this rejects the names that SpatialData would reject only
    when the first element is added, after the store has been written.
    """
    try:
        check_valid_name(dataset_id)
    except ValueError as e:
        if inferred:
            raise ValueError(
                f"The sample ID {dataset_id!r}, the prefix of the file names, is not a valid "
                f"dataset_id: {e} Pass a valid dataset_id."
            ) from e
        raise ValueError(f"dataset_id {dataset_id!r} is not valid: {e}") from e


def _check_found(requested: bool, flags: str | tuple[str, ...], found: bool, what: str) -> None:
    """Raise if an input that is `requested` by the parameters `flags` is not `found`."""
    if requested and not found:
        names = " and ".join(f"'{flag}'" for flag in ((flags,) if isinstance(flags, str) else flags))
        raise FileNotFoundError(f"Missing {what}. Set {names} to False to read the sample without it.")


def _bin_dirs(path: Path, prefix: str) -> dict[int, Path]:
    """Return the folders '<prefix>_grid_binned_<N>um' in `path`, keyed by bin size N, ascending."""
    bin_dirs = {}
    for folder in path.glob(f"{prefix}_grid_binned_*um"):
        match = re.fullmatch(rf"{re.escape(prefix)}_grid_binned_(\d+)um", folder.name)
        if match and folder.is_dir():
            bin_dirs[int(match[1])] = folder
    return dict(sorted(bin_dirs.items()))


def _check_same_genes(tables: dict[str, ad.AnnData]) -> None:
    """Raise if the tables do not have the same genes, in the same order."""
    gene_ids = [adata.var["gene_ids"] for adata in tables.values()]
    if not all(ids.equals(gene_ids[0]) for ids in gene_ids[1:]):
        raise ValueError(f"The tables {list(tables)} do not have the same genes")


# TODO: this is the same code as `_default_scale_factors` in `harpy/io/_phenocycler.py`. Factor it
#       out so that both readers share it. The tests in test_pyramid.py patch `_PYRAMID_MAX_SIZE`,
#       so they would need adjusting.
def _pyramid_scale_factors(shape: tuple[int, int]) -> list[int] | None:
    """
    The scale factors of the pyramid of an image or labels element of `shape` (y, x).

    Factors 2 until the longest side is at most _PYRAMID_MAX_SIZE pixels, as in Harpy's Phenocycler
    reader.

    None if the element is that small already, so that it is single-scale: spatialdata would read a
    pyramid of a single level (scale factors []) back from a zarr store as a single-scale element.
    """
    size = max(shape)
    scale_factors = []
    while size > _PYRAMID_MAX_SIZE:
        scale_factors.append(2)
        size = -(-size // 2)  # rounded up, as in Harpy
    return scale_factors or None


def _full_resolution(element: xr.DataArray | xr.DataTree) -> xr.DataArray:
    """The full-resolution level of an image or labels element, multiscale or not."""
    return element["scale0"].image if isinstance(element, xr.DataTree) else element


def _annotate(
    adata: ad.AnnData, labels_name: str, instance_ids: np.ndarray, instance_key: str, region_key: str
) -> None:
    """Let `adata` annotate the labels `labels_name`, with instance id ``instance_ids[k]`` in row k."""
    adata.obs[region_key] = pd.Categorical.from_codes(np.zeros(adata.n_obs, dtype=np.int8), categories=[labels_name])
    adata.obs[instance_key] = instance_ids


def _add_shapes(
    sdata: SpatialData, name: str, cs: CoordinateSystems, *args, instance_key: str, **kwargs
) -> SpatialData:
    """
    Add the shapes `name`, parsed by ShapesModel from `args` and `kwargs`.

    The shapes in `args` and `kwargs` are in pixels of the pixel coordinate system of `cs`, and
    indexed by instance id. The index is named `instance_key`, as in Harpy's Visium HD reader.
    """
    shapes = ShapesModel.parse(*args, transformations=cs.vector_transformations(), **kwargs)
    shapes.index.name = instance_key
    sdata.shapes[name] = shapes
    if sdata.is_backed():
        sdata.write_element(name)
    return sdata


def _add_spots(
    sdata: SpatialData,
    adata: ad.AnnData,
    cs: CoordinateSystems,
    full_image: dict,
    transformations: dict[str, BaseTransformation],
    spot_radius: float,
    chunks: int,
    instance_key: str,
    region_key: str,
) -> SpatialData:
    """
    Add the spots of the table `adata` as labels and as shapes.

    The ``.obsm["spatial"]`` of `adata` is in slide µm. The labels are on the pixel grid of the
    full-resolution image, and the shapes are discs. `adata` is made to annotate the labels.
    """
    # Named like the bins of Harpy's Visium HD reader: '<dataset_id>_<table>(_labels)'.
    shapes_name = f"{cs.dataset_id}_{_SPOT_TABLE_NAME}"
    labels_name = f"{shapes_name}_labels"
    # Spot k (0-based) has instance id k + 1, which is its value in the labels.
    instance_ids = np.arange(1, adata.n_obs + 1, dtype=np.uint32)
    _annotate(adata, labels_name, instance_ids, instance_key, region_key)

    sdata = add_labels(
        sdata,
        arr=rasterize_spots(
            adata.obsm["spatial"],
            shape=full_image["shape"],
            pixel_size_um=full_image["pixel_size_um"],
            left=cs.left,
            top=cs.top,
            radius=spot_radius,
            chunks=chunks,
        ),
        output_labels_name=labels_name,
        chunks=(chunks, chunks),
        transformations=transformations,
        scale_factors=_pyramid_scale_factors(full_image["shape"]),
    )
    return _add_shapes(
        sdata,
        shapes_name,
        cs,
        cs.to_pixels(adata.obsm["spatial"]),
        geometry=GeometryType.POINT,  # points with a radius are circles in SpatialData
        radius=spot_radius / cs.pixel_size,
        index=pd.Index(instance_ids),
        instance_key=instance_key,
    )


def _add_contours(
    sdata: SpatialData,
    polygons: gpd.GeoDataFrame,
    name: str,
    cs: CoordinateSystems,
    grid: dict,
    transformations: dict[str, BaseTransformation],
    chunks: int,
    instance_key: str,
) -> SpatialData:
    """
    Add contours as shapes `name`, and rasterized as labels ``<name>_labels``.

    The contours are polygons in slide µm, indexed by cell id. The labels are on the pixel grid of
    the OME image `grid`, which has `transformations` and its top-left corner at the origin of the
    pixel coordinate system of `cs`.

    Warns if some contours are missing from the labels, which happens to contours smaller than a
    pixel.
    """
    # hp.im.rasterize takes the coordinates of the shapes as pixel coordinates of the labels. So
    # rasterize a copy of the contours in pixels of the grid, which is not written to the zarr store.
    psx, psy = grid["pixel_size_um"]["x"], grid["pixel_size_um"]["y"]
    in_grid_pixels = polygons.copy()
    in_grid_pixels.geometry = polygons.geometry.affine_transform(
        [1 / psx, 0, 0, 1 / psy, -cs.left / psx, -cs.top / psy]
    )
    sdata = _add_shapes(sdata, name, cs, cs.geometries_to_pixels(polygons), instance_key=instance_key)

    pixels_name = f"{name}_pixels"
    labels_name = f"{name}_labels"
    sdata.shapes[pixels_name] = ShapesModel.parse(in_grid_pixels, transformations=transformations)
    # With dask threads, hp.im.rasterize leaves a filter that ignores all warnings, because
    # datashader and shapely use warnings.catch_warnings(), which is not thread-safe. Threads also
    # trigger a race condition in shapely with pandas 3 ("ValueError: cannot set WRITEABLE flag to
    # True of this array"). The synchronous scheduler avoids both, and is not slower (about 7 s
    # for 100,000 cells).
    try:
        with dask.config.set(scheduler="synchronous"):
            sdata = rasterize(
                sdata,
                shapes_name=pixels_name,
                output_labels_name=labels_name,
                out_shape=grid["shape"],
                chunks=chunks,
                scale_factors=_pyramid_scale_factors(grid["shape"]),
            )
    finally:
        del sdata.shapes[pixels_name]

    present = da.unique(_full_resolution(sdata.labels[labels_name]).data).compute()
    n_missing = np.count_nonzero(~np.isin(polygons.index.to_numpy(), present))
    if n_missing > 0:
        n_small = np.count_nonzero(polygons.area < psx * psy)
        warnings.warn(
            f"{n_missing} of the {len(polygons)} contours in '{name}' are missing from "
            f"'{labels_name}'. {n_small} contours are smaller than one pixel ({psx * psy} µm²).",
            # Point at the first caller outside this package, such as the user's call of stratamap().
            skip_file_prefixes=(str(Path(__file__).parent),),
        )
    return sdata


def _add_bins(
    sdata: SpatialData,
    adata: ad.AnnData,
    name: str,
    bin_size: int,
    cs: CoordinateSystems,
    chunks: int,
    instance_key: str,
    region_key: str,
) -> SpatialData:
    """
    Add the bins of the grid-binned table `adata` as labels and as shapes.

    The ``.obsm["spatial"]`` of `adata` is in slide µm. The labels ``<name>_labels`` have one pixel
    per bin, and the shapes `name` are squares. `adata` is made to annotate the labels.
    """
    if not adata.obs_names.str.startswith(f"bin{bin_size}:").all():
        raise ValueError(f"Expected bin barcodes of the form 'bin{bin_size}:<y>:<x>' in '{name}'")
    labels_name = f"{name}_labels"
    # Bin k (0-based) has instance id k + 1, which is its value in the labels.
    instance_ids = np.arange(1, adata.n_obs + 1, dtype=np.uint32)
    _annotate(adata, labels_name, instance_ids, instance_key, region_key)

    labels, corner = bin_labels(adata.obsm["spatial"], bin_size)
    sdata = add_labels(
        sdata,
        arr=da.from_array(labels, chunks=chunks),
        output_labels_name=labels_name,
        chunks=(chunks, chunks),
        transformations=cs.raster_transformations({"x": bin_size, "y": bin_size}, corner),
    )
    squares = bin_squares(adata.obsm["spatial"], bin_size, index=pd.Index(instance_ids))
    return _add_shapes(sdata, name, cs, cs.geometries_to_pixels(squares), instance_key=instance_key)

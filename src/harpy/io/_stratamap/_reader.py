"""Read the DRAGEN output of one StrataMap sample into a SpatialData object."""

import glob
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

from harpy import __version__
from harpy.image._image import add_image, add_labels
from harpy.image._rasterize import rasterize
from harpy.io._staging import (
    _publish_staging_store,
    _remove_generated_path,
    _unique_sibling,
    _validate_replaceable_output,
)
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
    _PROVENANCE_METADATA_KEY,
    _harpy_metadata,
    _metadata_registry,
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
# The reader in harpy.provenance of the stores it writes: overwrite replaces only such a store.
_READER = "stratamap"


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
    """Read the DRAGEN output of one Illumina StrataMap sample into a SpatialData object.

    The reader reads the registered H&E image and the tissue mask from
    ``<prefix>_registered.ome.tiff``, and optionally the spot counts, the cell-binned counts, the
    cell and nucleus contours, the grid-binned counts, and DRAGEN's clusters and UMAP.
    ``<prefix>`` is the sample ID given in the StrataMap Image Tool, inferred from the file names.
    All requested inputs are found before anything is written.

    Every element lies in two coordinate systems: ``<dataset_id>``, in pixels of the
    full-resolution H&E image, and ``<dataset_id>_micron``, in the slide-global µm in which DRAGEN
    reports positions. Shapes, points and ``.obsm[spatial_key]`` are stored in pixels of
    ``<dataset_id>``, so Harpy functions that read them need ``to_coordinate_system=<dataset_id>``.

    Each table ``<table>`` annotates the labels ``<dataset_id>_<table>_labels`` through
    ``.obs[region_key]`` and ``.obs[instance_key]``, and the shapes ``<dataset_id>_<table>`` have
    the same instance ids as index. The rows follow DRAGEN's ``barcodes.tsv.gz``, with the
    barcodes as ``.obs_names`` and their positions (x, y) in ``.obsm[spatial_key]``.

    Parameters
    ----------
    path
        DRAGEN output folder of one sample, the folder with ``<prefix>_registered.ome.tiff``.
    dataset_id
        Name of the sample: prefix of the element names and name of the pixel coordinate system.
        If None, the sample ID ``<prefix>``. Must be a valid SpatialData element name.
    spot_table
        Whether to read the spot counts in ``<prefix>_raw/`` as table ``spot``.
    transcripts
        Whether to add the UMIs of the spots as points, one per UMI. Sets `spot_table` to True.
    cell_table
        Whether to read the cell-binned counts in ``<prefix>_cell_binned/`` as table ``cell``.
        Sets `cell_boundaries` to True.
    cell_boundaries
        Whether to read the cell contours, the nuclei grown by d µm, in
        ``<prefix>_Expanded_<d>um_cell_contour_coords.csv``.
    nucleus_boundaries
        Whether to read the nucleus contours in ``<prefix>_nuclei_contour_coords.csv``.
    bin_table
        Whether to read the grid-binned counts in ``<prefix>_grid_binned_<N>um/`` of each bin size
        N, as table ``square_<NNN>um``, with N zero-padded to three digits.
    clusters
        Whether to read DRAGEN's Leiden clusters and UMAP of the cells and bins from
        ``<prefix>_ICM.tar.gz``, which can take a minute. Ignored if neither `cell_table` nor
        `bin_table`.
    instance_key
        Column of ``.obs`` with the instance ids, and name of the index of the shapes.
    region_key
        Column of ``.obs`` with the name of the labels that the table annotates. `instance_key`
        and `region_key` must differ from each other and from the ``.obs`` columns of the reader.
    spatial_key
        Key of ``.obsm`` with the positions (x, y). Must not be ``X_dragen_umap``.
    output
        Path of the zarr store that backs the result. If None, all data is held in memory. If
        given, the tables are lazy. A failed read leaves no store at `output`.
    overwrite
        If True, replace `output` if it exists and was written by this reader. A failed read keeps
        it unchanged.
    chunks
        Chunk size along y and x of the images and labels.
    spot_radius
        Radius in µm of the spots in their shapes and labels. The default is half of 0.55 µm, the
        usual smallest distance between spots, estimated from the spot positions of a sample.
        Ignored if neither `spot_table` nor `transcripts`.

    Returns
    -------
    SpatialData object, backed by `output` if given.

    Notes
    -----
    The reader always writes the images ``<dataset_id>_full_image`` (full resolution) and
    ``<dataset_id>_1um_image`` (1 µm/px), and the labels ``<dataset_id>_tissue_mask`` (1 inside
    the tissue, 0 outside, 1 µm/px). The other elements depend on the parameters:

    - `spot_table`: table ``spot``, shapes ``<dataset_id>_spot`` (discs of radius `spot_radius`)
      and labels ``<dataset_id>_spot_labels`` (each pixel within `spot_radius` of a spot holds the
      nearest spot, on the full-resolution grid). Spot k (0-based) has instance id k + 1. With
      `cell_table`, ``.obs["cell"]`` holds DRAGEN's cell of each spot, or 0; the cell contours
      only approximate this assignment.
    - `transcripts`: points ``<dataset_id>_transcripts``, one per UMI, at the position of its
      spot, with columns ``x``, ``y``, ``gene`` and ``spot_ID``, the spot's instance id. A whole
      sample has hundreds of millions of UMIs.
    - `cell_table`: table ``cell``, with DRAGEN's cell ids as instance ids.
      ``.obs["cell_area"]`` and ``.obs["nucleus_area"]`` hold the contour areas in µm²;
      ``.obs["degenerate_cell_contour"]`` and ``.obs["degenerate_nucleus_contour"]`` flag
      contours below 1 µm², which are usually missing from the labels. The nucleus columns need
      `nucleus_boundaries`.
    - `cell_boundaries`: shapes ``<dataset_id>_cell`` and labels ``<dataset_id>_cell_labels``, on
      the grid of the 1 µm image.
    - `nucleus_boundaries`: shapes ``<dataset_id>_nucleus`` and labels
      ``<dataset_id>_nucleus_labels``, likewise. A nucleus has the id of its cell.
    - `bin_table`: for each bin size, table ``square_<NNN>um``, shapes
      ``<dataset_id>_square_<NNN>um`` and labels ``<dataset_id>_square_<NNN>um_labels`` (one pixel
      per bin), for the bins with spots. Bin k (0-based) has instance id k + 1.
    - `clusters`: in tables ``cell`` and ``square_<NNN>um``, ``.obs["dragen_leiden"]``,
      ``.obsm["X_dragen_umap"]`` and, in ``.uns["dragen"]["tertiary_args"]``, the parameters.
      Cells and bins that DRAGEN filtered out before clustering have no cluster and a NaN UMAP.

    The images, the spot labels and the cell and nucleus labels are multiscale when their longest
    side exceeds 1024 pixels: each pyramid halves the element until its longest side is at most
    1024 pixels. The tissue mask and the bin labels are single-scale. Harpy's image functions need
    elements whose transformation is a translation: in ``<dataset_id>`` the full-resolution image
    and the spot labels, in ``<dataset_id>_micron`` the 1 µm image, the tissue mask and the cell
    and nucleus labels.

    Reader metadata is stored under ``sdata.attrs["harpy"]``. This is a versioned Harpy convention,
    not part of the SpatialData standard. Its structure is::

        sdata.attrs["harpy"]
        ├── metadata_version: 1
        │
        ├── provenance
        │   ├── reader: "stratamap"
        │   └── reader_version: <Harpy version>
        │
        └── coordinate_systems
            └── <dataset_id>
                ├── sample_id: <dataset_id>
                ├── microns_per_unit: <pixel size of the full-resolution image>
                ├── dragen_prefix: <prefix>
                └── ome_annotations
                    └── <OME map annotation name>: {...}

    ``coordinate_systems`` holds one record, for the pixel coordinate system ``<dataset_id>``, as
    an element may be transformed to at most one coordinate system with a record. It holds the
    facts of the sample: ``microns_per_unit`` is the micrometers per unit of ``<dataset_id>``, the
    pixel size of the full-resolution image, and ``ome_annotations`` holds the map annotations of
    the OME-XML, such as ``RegisteringData``, which places the image on the slide. The pixel size
    of any element is ``microns_per_unit`` times the scale of its transformation to
    ``<dataset_id>``, as returned by :func:`harpy.get_element_microns_per_pixel`: 1 µm for the
    1 µm image, the tissue mask and the cell and nucleus labels.

    :func:`harpy.get_coordinate_system_metadata` returns the record as a table, and
    :func:`harpy.get_element_coordinate_system` returns ``<dataset_id>`` for every element.
    """
    staging = None
    output_exists = False
    if output is not None:
        output = Path(output).expanduser().resolve()
        output_exists = output.exists()
        if output_exists and not overwrite:
            raise FileExistsError(f"StrataMap output already exists: {output}. Pass overwrite=True to replace it.")
        if output_exists:
            _validate_replaceable_output(output, reader=_READER, reader_name="StrataMap")
        # Write into a hidden staging store next to `output`, and replace `output` with it only once
        # the sample is read completely: a failed read then leaves no partial store, and keeps an
        # existing one.
        output.parent.mkdir(parents=True, exist_ok=True)
        staging = _unique_sibling(output, reader=_READER, purpose="staging")
    try:
        sdata = _read_stratamap(
            path,
            dataset_id=dataset_id,
            spot_table=spot_table,
            transcripts=transcripts,
            cell_table=cell_table,
            cell_boundaries=cell_boundaries,
            nucleus_boundaries=nucleus_boundaries,
            bin_table=bin_table,
            clusters=clusters,
            instance_key=instance_key,
            region_key=region_key,
            spatial_key=spatial_key,
            output=staging,
            chunks=chunks,
            spot_radius=spot_radius,
        )
        if staging is None:
            return sdata
        return _publish_staging_store(staging, output, reader=_READER, replace_existing=output_exists)
    # Also on an interrupt (Ctrl-C), which is not an Exception.
    except BaseException:
        if staging is not None:
            _remove_generated_path(staging)
        raise


def _read_stratamap(
    path: str | Path,
    *,
    dataset_id: str | None,
    spot_table: bool,
    transcripts: bool,
    cell_table: bool,
    cell_boundaries: bool,
    nucleus_boundaries: bool,
    bin_table: bool,
    clusters: bool,
    instance_key: str,
    region_key: str,
    spatial_key: str,
    output: Path | None,
    chunks: int,
    spot_radius: float,
) -> SpatialData:
    """Read the sample as `stratamap` documents it, backed by a new store at `output` if not None."""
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
    # The sample ID is escaped, as it can hold characters that glob reads as a pattern, such as '['.
    cell_csvs = sorted(path.glob(f"{glob.escape(prefix)}_Expanded_*um_cell_contour_coords.csv"))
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
        sdata.write(output)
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

    # The facts of the sample are recorded once, in the record of its pixel coordinate system.
    _harpy_metadata(sdata.attrs)[_PROVENANCE_METADATA_KEY] = {"reader": _READER, "reader_version": __version__}
    _metadata_registry(sdata.attrs, _COORDINATE_SYSTEMS_METADATA_KEY)[dataset_id] = {
        **cs.harpy_metadata(),
        "dragen_prefix": prefix,
        "ome_annotations": annotations,  # RegisteringData, ExportMetrics, ActivityTrace
    }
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
    for folder in path.glob(f"{glob.escape(prefix)}_grid_binned_*um"):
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

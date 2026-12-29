from __future__ import annotations

import csv
from collections.abc import Mapping, Sequence
from pathlib import Path

import dask.dataframe as dd
import numpy as np
import pandas as pd
from dask.dataframe import DataFrame as DaskDataFrame
from dask.utils import parse_bytes
from spatialdata import SpatialData
from spatialdata.transformations import Identity

from harpy._feature_panels import _parse_feature_panel_registry, _validate_feature_panel_collision
from harpy.io._cosmx._metadata import _commit_element_metadata, _coordinate_system_record
from harpy.io._cosmx._models import _CosmxPreview
from harpy.io._cosmx._names import _element_name, _pixel_coordinate_system
from harpy.metadata._registry import (
    _COORDINATE_SYSTEMS_METADATA_KEY,
    _FEATURE_PANELS_METADATA_KEY,
    _HARPY_METADATA_KEY,
    _POINTS_METADATA_KEY,
    _validate_metadata_destination,
)
from harpy.points._points import add_points

_SOURCE_COLUMNS = ("V1", "CellComp", "codeclass", "target", "x", "y", "z")
_IGNORED_SOURCE_COLUMNS = frozenset({"CellId", "fov"})
_SOURCE_TO_OUTPUT = {
    "V1": "transcript_id",
    "CellComp": "source_compartment",
    "codeclass": "code_class",
    "target": "gene",
    "z": "source_z",
}
_OUTPUT_COLUMNS = ("transcript_id", "source_compartment", "code_class", "gene", "x", "y", "source_z")
_SOURCE_DTYPES = {
    "V1": "int64",
    "CellComp": "string[pyarrow]",
    "codeclass": "string[pyarrow]",
    "target": "string[pyarrow]",
    "x": "float64",
    "y": "float64",
}
# Keeps on the pixel AtoMx assigns them to the coordinates that would otherwise fall on a neighbouring
# pixel: points on a FOV's far edge, and whole-number coordinates on a flipped axis, which lie on a pixel
# boundary. AtoMx writes 2 decimals; 1e-6 pixel is far below that, and far above the spacing of float64
# at mosaic coordinates.
_TIE_EPSILON = 1e-6


def _add_transcript_points(
    sdata: SpatialData,
    preview: _CosmxPreview,
    *,
    sample_id: str,
    output_points_name: str = "transcripts",
    coordinate_system: str = "global",
    flip_x: bool = True,
    flip_y: bool = False,
    blocksize: str | int = "64MB",
    reader_version: str | None = None,
) -> SpatialData:
    """Add one backed, out-of-core transcript points element per mosaic.

    Only transcript CSVs selected by ``preview`` are read. Each FOV's local
    coordinates keep AtoMx's pixel corners, are oriented exactly like its raster
    tile, and are translated into its mosaic-local canvas. The resulting Dask
    DataFrames remain lazy until SpatialData writes them as partitioned Parquet
    inside the backing store.

    The vendor ``CellId`` and CSV ``fov`` columns are deliberately excluded at
    parse time. Instance assignment is a downstream spatial operation against
    the final label raster, while FOV routing comes from the validated manifest.

    Each points element is written unscaled in its mosaic's pixel coordinate
    system, in mosaic-local coordinates starting at ``(0, 0)``. The record of
    that coordinate system in ``sdata.attrs["harpy"]["coordinate_systems"]``
    holds the facts of the mosaic, such as its ``sample_id``, ``mosaic``
    number, ``microns_per_unit`` and ``fov_bounds``; see
    :func:`harpy.io.cosmx`.

    When authoritative panel metadata is available, the element's own record
    holds ``feature_panel``: the key of the shared record in
    ``harpy.feature_panels``. That record maps every assay-defined transcript
    feature to one class, including features with zero detections. It
    describes assay features, not individual physical probes. Without a panel,
    the element has no record.

    Parameters
    ----------
    sdata
        Backed SpatialData object receiving the points elements.
    preview
        Validated selection and mosaic geometry shared with raster ingestion.
    sample_id
        Identifier of the sample that owns the generated elements.
    output_points_name
        Base points-element name; ``_mosaic_<n>`` is appended per mosaic.
    coordinate_system
        Base name for each mosaic's own pixel coordinate system, ``<base>_n``.
    flip_x, flip_y
        Dataset-wide local-coordinate flips. These must match image and label
        ingestion.
    blocksize
        Positive byte count or Dask byte-size string used to partition each
        source CSV.
    reader_version
        Optional Harpy version persisted with each successfully written element.

    Returns
    -------
    SpatialData
        The input object with one backed transcript element per mosaic.
    """
    if not sdata.is_backed():
        raise ValueError("CosMx transcript ingestion requires a backed SpatialData object.")
    if not preview.mosaics:
        raise ValueError("CosMx transcript ingestion requires at least one selected mosaic.")
    if not output_points_name:
        raise ValueError("CosMx output points base name must not be empty.")
    if not coordinate_system:
        raise ValueError("CosMx coordinate-system base name must not be empty.")

    _validate_blocksize(blocksize)
    _validate_metadata_destination(
        sdata, _POINTS_METADATA_KEY, _FEATURE_PANELS_METADATA_KEY, _COORDINATE_SYSTEMS_METADATA_KEY
    )

    output_element_names = tuple(_element_name(output_points_name, mosaic.mosaic) for mosaic in preview.mosaics)
    existing = {name: element_type for element_type, name, _ in sdata.gen_elements() if name in output_element_names}
    wrong_type = sorted(name for name, element_type in existing.items() if element_type != "points")
    if wrong_type:
        raise ValueError(f"CosMx transcript output names already belong to non-points elements: {wrong_type}.")
    if existing:
        raise ValueError(f"CosMx transcript points elements already exist: {sorted(existing)}.")

    sources = _transcript_sources(preview)
    headers = {fov: _read_transcript_header(path) for fov, path in sources.items()}
    gene_categories = _gene_categories(tuple(sources.values()), blocksize=blocksize)
    panel = preview.manifest.feature_panel
    panel_record = None
    panel_name = None
    if panel is not None:
        panel_name = panel.storage_key
        panel_records = (sdata.attrs.get(_HARPY_METADATA_KEY) or {}).get(_FEATURE_PANELS_METADATA_KEY) or {}
        existing_panels = _parse_feature_panel_registry(panel_records)
        _validate_feature_panel_collision(panel, existing_panels=existing_panels)
        panel_record = panel.to_dict()
    code_class_categories = None if panel is None else panel.classes
    class_by_feature = None if panel is None else panel.class_by_feature

    for mosaic, output_element_name in zip(preview.mosaics, output_element_names, strict=True):
        pixel_coordinate_system = _pixel_coordinate_system(coordinate_system, mosaic.mosaic)
        coordinate_system_record = _coordinate_system_record(
            preview, mosaic, sample_id=sample_id, flip_x=flip_x, flip_y=flip_y
        )
        frames = [
            _read_fov_transcripts(
                sources[fov],
                header=headers[fov],
                tile_origin=mosaic.tile_origins[fov],
                tile_shape=mosaic.tile_shape,
                gene_categories=gene_categories,
                flip_x=flip_x,
                flip_y=flip_y,
                blocksize=blocksize,
                code_class_categories=code_class_categories,
                class_by_feature=class_by_feature,
            )
            for fov in mosaic.fovs
        ]
        points = frames[0] if len(frames) == 1 else dd.concat(frames, axis=0, interleave_partitions=True)
        sdata = add_points(
            sdata,
            ddf=points,
            output_points_name=output_element_name,
            coordinates={"x": "x", "y": "y"},
            transformations={pixel_coordinate_system: Identity()},
        )
        _commit_element_metadata(
            sdata,
            coordinate_system=(pixel_coordinate_system, coordinate_system_record),
            registry=_POINTS_METADATA_KEY,
            element_name=output_element_name,
            record=None if panel_name is None else {"feature_panel": panel_name},
            reader_version=reader_version,
            feature_panel=(panel_name, panel_record) if panel_name is not None and panel_record is not None else None,
        )
    return sdata


def _validate_blocksize(blocksize: str | int) -> None:
    """Require a positive Dask-compatible CSV partition size."""
    if isinstance(blocksize, bool) or not isinstance(blocksize, (str, int)):
        raise ValueError(
            f"CosMx transcript blocksize must be a positive integer or byte-size string, found {blocksize!r}."
        )
    try:
        size = parse_bytes(blocksize) if isinstance(blocksize, str) else blocksize
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid CosMx transcript blocksize {blocksize!r}.") from error
    if size < 1:
        raise ValueError(f"CosMx transcript blocksize must be positive, found {blocksize!r}.")


def _transcript_sources(preview: _CosmxPreview) -> dict[int, Path]:
    """Resolve selected transcript sources from the manifest without CSV routing."""
    sources = {}
    fovs_by_id = preview.manifest.fovs_by_id
    for fov in preview.included_fovs:
        path = fovs_by_id[fov].transcripts
        if path is None:
            raise ValueError(f"CosMx included FOV {fov} has no transcript source.")
        sources[fov] = path
    return sources


def _read_transcript_header(path: Path) -> tuple[str, ...]:
    """Read and validate one CSV header without parsing transcript rows."""
    with path.open(newline="", encoding="utf-8-sig") as file:
        try:
            header = tuple(next(csv.reader(file)))
        except StopIteration as error:
            raise ValueError(f"CosMx transcript CSV {path} is empty.") from error
    if not header or any(not column for column in header):
        raise ValueError(f"CosMx transcript CSV {path} has an empty column name in {header}.")
    if len(set(header)) != len(header):
        raise ValueError(f"CosMx transcript CSV {path} has duplicate column names in {header}.")
    missing = sorted(set(_SOURCE_COLUMNS) - set(header))
    if missing:
        raise ValueError(f"CosMx transcript CSV {path} is missing required columns {missing}.")

    extras = set(header) - set(_SOURCE_COLUMNS) - _IGNORED_SOURCE_COLUMNS
    collisions = sorted(extras & set(_OUTPUT_COLUMNS))
    if collisions:
        raise ValueError(
            f"CosMx transcript CSV {path} has additional columns that collide with canonical output names: "
            f"{collisions}."
        )
    return header


def _gene_categories(paths: Sequence[Path], *, blocksize: str | int) -> tuple[str, ...]:
    """Discover one deterministic target vocabulary shared by all mosaics."""
    frames = [
        dd.read_csv(
            path,
            usecols=["target"],
            dtype={"target": "string[pyarrow]"},
            encoding="utf-8-sig",
            blocksize=blocksize,
        )["target"]
        for path in paths
    ]
    targets = frames[0] if len(frames) == 1 else dd.concat(frames, axis=0, interleave_partitions=True)
    values = targets.dropna().drop_duplicates().compute().tolist()
    categories = tuple(sorted(str(value) for value in values))
    if not categories:
        raise ValueError("CosMx transcript sources contain no non-null gene targets.")
    return categories


def _read_fov_transcripts(
    path: Path,
    *,
    header: tuple[str, ...],
    tile_origin: tuple[int, int],
    tile_shape: tuple[int, int],
    gene_categories: tuple[str, ...],
    flip_x: bool,
    flip_y: bool,
    blocksize: str | int,
    code_class_categories: tuple[str, ...] | None,
    class_by_feature: Mapping[str, str] | None,
) -> DaskDataFrame:
    """Build a lazy canonical transcript frame for one manifest-routed FOV."""
    retained = [column for column in header if column not in _IGNORED_SOURCE_COLUMNS]
    dtype = {column: value for column, value in _SOURCE_DTYPES.items() if column in retained}
    raw = dd.read_csv(path, usecols=retained, dtype=dtype, encoding="utf-8-sig", blocksize=blocksize)
    meta = _normalize_transcript_partition(
        raw._meta,
        tile_origin=tile_origin,
        tile_shape=tile_shape,
        gene_categories=gene_categories,
        flip_x=flip_x,
        flip_y=flip_y,
        path=path,
        code_class_categories=code_class_categories,
        class_by_feature=class_by_feature,
    )
    return raw.map_partitions(
        _normalize_transcript_partition,
        tile_origin=tile_origin,
        tile_shape=tile_shape,
        gene_categories=gene_categories,
        flip_x=flip_x,
        flip_y=flip_y,
        path=path,
        code_class_categories=code_class_categories,
        class_by_feature=class_by_feature,
        meta=meta,
    )


def _normalize_transcript_partition(
    frame: pd.DataFrame,
    *,
    tile_origin: tuple[int, int],
    tile_shape: tuple[int, int],
    gene_categories: tuple[str, ...],
    flip_x: bool,
    flip_y: bool,
    path: Path,
    code_class_categories: tuple[str, ...] | None = None,
    class_by_feature: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """Validate and normalize one lazy transcript partition.

    In addition to renaming retained fields and mapping FOV-local coordinates
    into a mosaic, this function checks transcript classes against the feature
    panel when one is available. The panel's feature-to-class relation is
    authoritative: every observed feature must occur in the panel, and its CSV
    ``codeclass`` must equal the class assigned by the panel. The reverse is not
    required, because panel features may legitimately have zero detections.

    Dask calls this function when a partition is materialized, so these
    row-level checks run during transcript computation or writing rather than
    during manifest discovery. Without a feature panel, the cross-validation is
    skipped and the transcript-provided classes are retained.
    """
    source_x = frame["x"].to_numpy(dtype=np.float64, na_value=np.nan)
    source_y = frame["y"].to_numpy(dtype=np.float64, na_value=np.nan)
    if not np.isfinite(source_x).all() or not np.isfinite(source_y).all():
        raise ValueError(f"CosMx transcript CSV {path} contains non-finite x or y coordinates.")
    if frame["target"].isna().any():
        raise ValueError(f"CosMx transcript CSV {path} contains null gene targets.")
    if (code_class_categories is None) != (class_by_feature is None):
        raise ValueError("CosMx transcript feature-class categories and feature mapping must be provided together.")
    if code_class_categories is not None and class_by_feature is not None:
        if frame["codeclass"].isna().any():
            raise ValueError(f"CosMx transcript CSV {path} contains null feature classes.")
        expected_classes = frame["target"].map(class_by_feature)
        unknown_targets = sorted(str(value) for value in frame.loc[expected_classes.isna(), "target"].unique())
        if unknown_targets:
            raise ValueError(
                f"CosMx transcript CSV {path} contains targets absent from the feature panel: {unknown_targets}."
            )
        mismatched = frame["codeclass"].astype(str) != expected_classes.astype(str)
        if mismatched.any():
            pairs = sorted(
                {
                    (str(target), str(observed), str(expected))
                    for target, observed, expected in zip(
                        frame.loc[mismatched, "target"],
                        frame.loc[mismatched, "codeclass"],
                        expected_classes.loc[mismatched],
                        strict=True,
                    )
                }
            )
            raise ValueError(
                f"CosMx transcript CSV {path} has target/class values that disagree with the feature panel: {pairs}."
            )

    tile_height, tile_width = tile_shape
    # AtoMx measures coordinates from pixel corners, in the closed ranges [0, width] and [0, height].
    outside = ~((0 <= source_x) & (source_x <= tile_width) & (0 <= source_y) & (source_y <= tile_height))
    if outside.any():
        first = int(np.flatnonzero(outside)[0])
        raise ValueError(
            f"CosMx transcript CSV {path} contains coordinates outside FOV bounds "
            f"0 <= x <= {tile_width} and 0 <= y <= {tile_height}, such as "
            f"(x, y) = ({source_x[first]}, {source_y[first]}). Check that the CSV holds this FOV's local pixel "
            "coordinates."
        )
    origin_y, origin_x = tile_origin
    x = _to_pixel_corners(source_x, tile_width, flip=flip_x)
    y = _to_pixel_corners(source_y, tile_height, flip=flip_y)

    result = frame.drop(columns=["x", "y"]).rename(columns=_SOURCE_TO_OUTPUT)
    result["gene"] = result["gene"].astype(pd.CategoricalDtype(categories=gene_categories))
    if code_class_categories is not None:
        result["code_class"] = result["code_class"].astype(pd.CategoricalDtype(categories=code_class_categories))
    result["x"] = x + origin_x
    result["y"] = y + origin_y
    extras = [column for column in result.columns if column not in _OUTPUT_COLUMNS]
    return result[[*_OUTPUT_COLUMNS, *extras]]


def _to_pixel_corners(source: np.ndarray, size: int, *, flip: bool) -> np.ndarray:
    """Map AtoMx FOV-local coordinates along one axis to the FOV's pixels, flipped if needed.

    AtoMx measures from pixel corners, as spatialdata and Harpy do: pixel ``j`` spans ``[j, j + 1)``,
    and AtoMx assigns a coordinate of exactly ``size`` to the last pixel. The result keeps that
    convention, so its floor is the pixel AtoMx assigns the point to. With ``flip``, pixel ``j``
    becomes ``size - 1 - j``, as the FOV's raster tile is flipped by index.
    """
    # The edge belongs to the last pixel.
    inside = np.minimum(source, size - _TIE_EPSILON)
    if not flip:
        return inside
    # Mirroring turns [j, j + 1) into (size - 1 - j, size - j]; the epsilon moves whole-number
    # coordinates, now on the right boundary, back into the mirrored pixel size - 1 - j.
    return size - inside - _TIE_EPSILON

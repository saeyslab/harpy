"""
Read the contours of the segmented nuclei and cells of a StrataMap sample.

The contours are in the DRAGEN files ``<prefix>_nuclei_contour_coords.csv`` and
``<prefix>_Expanded_<d>um_cell_contour_coords.csv``.

Both files have one row per polygon vertex, with columns ``cell_id``, ``vertex_x`` and ``vertex_y``
(slide µm, in the usual (x, y) order). The vertices of each polygon are contiguous, and the last
vertex of each polygon repeats the first. ``cell_id`` is the ``<ID>`` of the cell barcodes
``cell<ID>:<y>:<x>``, and is the same for a nucleus and its expanded cell.

The vertices lie on the pixel grid of the 1 µm images of the OME-TIFF, with ±0.2 µm corner cuts, so
DRAGEN segmented at 1 µm/px. Some contours are degenerate: smaller than one such pixel, mostly
0.4 µm wide diamonds around one grid point, although their cells have counts and usually
a normal nucleus. They are usually missing from rasterized labels.
"""

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv
import shapely

from harpy.utils._keys import _INSTANCE_KEY


def read_contours(path: Path) -> gpd.GeoDataFrame:
    """Read a DRAGEN contour CSV into polygons in slide µm, indexed by cell id (``cell_ID``)."""
    vertices = pacsv.read_csv(
        path,
        convert_options=pacsv.ConvertOptions(
            column_types={
                "cell_id": pa.uint32(),
                "vertex_x": pa.float64(),
                "vertex_y": pa.float64(),
            }
        ),
    )
    cell_id = vertices.column("cell_id").to_numpy()
    xy = np.column_stack([vertices.column("vertex_x").to_numpy(), vertices.column("vertex_y").to_numpy()])
    starts = np.flatnonzero(np.r_[True, cell_id[1:] != cell_id[:-1]])
    ends = np.r_[starts[1:], len(cell_id)]
    ids = cell_id[starts]
    if len(np.unique(ids)) != len(ids):
        raise ValueError(f"The vertices of each polygon in {path} are not contiguous")
    if not np.array_equal(xy[starts], xy[ends - 1]):
        raise ValueError(f"Some polygons in {path} are not closed")

    rings = shapely.linearrings(xy, indices=np.repeat(np.arange(len(ids)), ends - starts))
    return gpd.GeoDataFrame(geometry=shapely.polygons(rings), index=pd.Index(ids, name=_INSTANCE_KEY))

"""
Represent the bins of a StrataMap grid-binned table as squares and as labels.

The counts of the table are in the DRAGEN folder ``<prefix>_grid_binned_<N>um/``.

The bin barcodes ``bin<N>:<y>:<x>`` hold the bin centres in slide µm. The bins are aligned to
multiples of N µm: a spot at x is in the bin with centre ``floor(x / N) * N + N / 2``, and likewise
for y. Only bins that contain at least one spot are listed.

The labels have one pixel per bin, like the labels that spatialdata's ``rasterize_bins`` makes of
Visium HD bins, so they represent the bins exactly. Pixel (i, j) covers [j, j + 1) x [i, i + 1) in
intrinsic coordinates, as in spatialdata.
"""

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely


def bin_squares(centres: np.ndarray, bin_size: float, index: pd.Index) -> gpd.GeoDataFrame:
    """Squares of `bin_size` µm centred on `centres` (x, y in µm), with `index` as index."""
    x, y = centres[:, 0], centres[:, 1]
    half = bin_size / 2
    return gpd.GeoDataFrame(geometry=shapely.box(x - half, y - half, x + half, y + half), index=index)


def bin_labels(centres: np.ndarray, bin_size: float) -> tuple[np.ndarray, tuple[float, float]]:
    """
    Labels image with one pixel per bin, in which the bin centred on ``centres[k]`` has label k + 1.

    `centres` holds the bin centres (x, y) in µm. Returns the labels (y, x), with 0 for bins that
    are not in `centres`, and the top-left corner (x, y) of pixel (0, 0) in µm. The pixels are
    `bin_size` µm.
    """
    corners = (centres - bin_size / 2) / bin_size  # in bins
    col_row = np.round(corners).astype(np.int64)
    if not np.allclose(corners, col_row):
        raise ValueError(f"The bin centres are not on a {bin_size} µm grid aligned to multiples of {bin_size} µm")
    col0, row0 = col_row.min(axis=0)
    col, row = (col_row - [col0, row0]).T
    labels = np.zeros((row.max() + 1, col.max() + 1), dtype=np.uint32)
    labels[row, col] = np.arange(1, len(centres) + 1, dtype=np.uint32)
    if np.count_nonzero(labels) != len(centres):
        raise ValueError("Some bins have the same centre")
    return labels, (float(col0 * bin_size), float(row0 * bin_size))

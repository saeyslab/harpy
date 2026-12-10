"""
Rasterize the capture spots of a StrataMap sample into a labels image.

The spots are not on a lattice: they are randomly packed beads, typically about 0.7 µm apart, and
sometimes as close as 0.25 µm. So they cannot be rasterized like Visium HD bins, where one bin is
one pixel. Drawing discs one after the other, like ``hp.im.rasterize`` does, would partly or fully
hide spots under their neighbours wherever discs overlap. Instead, each pixel gets
the label of the spot nearest to its centre, if that spot is within the spot radius: a Voronoi
tessellation of the spots, clipped to the discs.

Pixel (i, j) has its centre at (j + 0.5, i + 0.5) in intrinsic coordinates, as in spatialdata.
"""

import warnings
from pathlib import Path
from typing import Any

import dask.array as da
import numpy as np
from scipy.spatial import KDTree


def rasterize_spots(
    spots: np.ndarray,
    shape: tuple[int, int],
    pixel_size_um: dict[str, float],
    left: float,
    top: float,
    radius: float,
    chunks: int,
) -> da.Array:
    """
    Lazily rasterize spots into a labels image, in which spot ``spots[k]`` has label ``k + 1``.

    `spots` holds the (x, y) spot positions in slide-global µm. The labels image has `shape`
    (y, x), pixels of `pixel_size_um` (keys "x" and "y"), and its top-left corner at (`left`,
    `top`) µm. `radius` is in µm. Warns if some spots may be missing from the labels, which
    happens if a spot is nearer to the centre of another spot's pixel than that spot itself.
    """
    psx, psy = pixel_size_um["x"], pixel_size_um["y"]
    tree = KDTree(spots)

    # Each spot is in the labels at least in the pixel it lies in, if it is the spot nearest to
    # that pixel's centre (and within the radius).
    col = np.clip(np.floor((spots[:, 0] - left) / psx), 0, shape[1] - 1)
    row = np.clip(np.floor((spots[:, 1] - top) / psy), 0, shape[0] - 1)
    _, nearest = tree.query(
        np.column_stack([left + (col + 0.5) * psx, top + (row + 0.5) * psy]),
        distance_upper_bound=radius,
        workers=-1,
    )
    n_unsure = np.count_nonzero(nearest != np.arange(len(spots)))
    if n_unsure > 0:
        warnings.warn(
            f"{n_unsure} spots are not the nearest spot to the pixel they lie in, and may be "
            "missing from the spot labels",
            # Point at the first caller outside this package, such as the user's call of stratamap().
            skip_file_prefixes=(str(Path(__file__).parent),),
        )

    def _label_block(block_info: dict[int | None, dict[str, Any]]) -> np.ndarray:
        (r0, r1), (c0, c1) = block_info[None]["array-location"]
        x, y = np.meshgrid(left + (np.arange(c0, c1) + 0.5) * psx, top + (np.arange(r0, r1) + 0.5) * psy)
        dist, idx = tree.query(np.column_stack([x.ravel(), y.ravel()]), distance_upper_bound=radius)
        # Pixels without a spot get idx == len(spots).
        labels = np.where(np.isfinite(dist), idx + 1, 0)
        return labels.astype(np.uint32).reshape(r1 - r0, c1 - c0)

    return da.map_blocks(
        _label_block,
        chunks=da.core.normalize_chunks((chunks, chunks), shape),
        dtype=np.uint32,
        meta=np.empty((0, 0), dtype=np.uint32),
    )

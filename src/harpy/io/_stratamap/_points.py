"""
Turn the spot-level counts of a StrataMap sample into points, one per UMI at its spot.

DRAGEN's spot-level counts list, for each spot, its position and how many UMIs of each gene it
captured. A molecule's position is known only up to the spot that captured it, so all UMIs of a
spot are points at the spot's position. Like Harpy's Stereo-seq reader
(``harpy.io.read_stereoseq_transcripts``), each count is expanded into that many points, because
Harpy's points functions (e.g. ``harpy.tb.aggregate_points``) count points, not a count column.

The points are built lazily, one partition per block of consecutive spots, so that only a few
partitions are in memory at a time.
"""

import uuid

import dask.dataframe as dd
import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy import sparse

from harpy.utils._keys import _GENES_KEY

_SPOT_ID_KEY = "spot_ID"
# About 50 MB per partition: x and y (float64), gene (int32 codes) and spot_ID (uint32).
_POINTS_PER_PARTITION = 2_000_000


def spot_points(
    xy: ArrayLike,
    counts: ArrayLike | sparse.spmatrix | sparse.sparray,
    genes: pd.Index,
    points_per_partition: int = _POINTS_PER_PARTITION,
) -> dd.DataFrame:
    """
    Lazily expand the UMI counts of spots into points, one per UMI.

    `xy` holds the (x, y) positions of the spots, `counts` their UMI counts (spots x genes, whole
    non-negative numbers), and `genes` the gene names (the columns of `counts`).

    Returns a dask DataFrame with columns ``x`` and ``y`` (the position of the spot),
    ``gene`` (categorical, with all of `genes` as categories) and ``spot_ID`` (the instance id of
    the spot: spot k, 0-based, has id k + 1). The points are in spot order, and within a spot in
    gene order. A partition holds the points of consecutive spots, about
    `points_per_partition` of them, but never splits a spot.
    """
    positions = np.asarray(xy, dtype=np.float64)
    counts = sparse.csr_matrix(counts)
    n_spots, n_genes = counts.shape
    if positions.shape != (n_spots, 2):
        raise ValueError(f"Expected {n_spots} spot positions (x, y), got an array of shape {positions.shape}")
    if len(genes) != n_genes:
        raise ValueError(f"Expected {n_genes} gene names, got {len(genes)}")
    if points_per_partition < 1:
        raise ValueError("points_per_partition must be positive")
    # np.repeat (in _SpotPoints) needs integer counts, and int32 holds any count of one gene in one
    # spot, in half the memory of int64. Counts that are int32 already are used without a copy.
    umis = counts.data.astype(np.int32, copy=False)
    if (umis < 0).any() or not np.array_equal(umis, counts.data):
        raise ValueError("The UMI counts must be whole non-negative numbers")
    counts = sparse.csr_matrix((umis, counts.indices, counts.indptr), shape=counts.shape)

    # umis_before[k] is the number of UMIs of the spots before spot k. Start a new partition at
    # the first spot that reaches the next multiple of points_per_partition.
    umis_per_spot = np.asarray(counts.sum(axis=1, dtype=np.int64)).ravel()
    umis_before = np.concatenate([[0], np.cumsum(umis_per_spot)])
    n_umis = int(umis_before[-1])
    n_partitions = max(1, -(-n_umis // points_per_partition))  # rounded up
    targets = np.arange(1, n_partitions) * points_per_partition
    bounds = np.unique(np.concatenate([[0], np.searchsorted(umis_before, targets), [n_spots]]))
    # Only the last partition can be empty: if all its spots have no UMIs. Merge it into the one
    # before, so that every partition has points and the divisions below are valid.
    if len(bounds) > 2 and umis_before[bounds[-2]] == n_umis:
        bounds = np.delete(bounds, -2)
    if len(bounds) == 1:  # no spots
        bounds = np.array([0, 0])

    # The index numbers the points 0, 1, ... across all partitions, which gives known divisions.
    divisions = None
    if n_umis > 0:
        divisions = (*umis_before[bounds[:-1]].tolist(), n_umis - 1)
    expand = _SpotPoints(positions, counts, pd.CategoricalDtype(genes), umis_before)
    return dd.from_map(
        expand,
        list(zip(bounds[:-1].tolist(), bounds[1:].tolist(), strict=True)),
        meta=expand((0, 0)),
        divisions=divisions,
        enforce_metadata=False,
    )


class _SpotPoints:
    """Make the points of a block of spots: `dd.from_map` calls it once per partition."""

    def __init__(
        self,
        xy: np.ndarray,
        counts: sparse.csr_matrix,
        gene_dtype: pd.CategoricalDtype,
        umis_before: np.ndarray,
    ):
        self.xy = xy
        self.counts = counts
        self.gene_dtype = gene_dtype
        self.umis_before = umis_before
        # dask names the partitions after a token of `from_map`'s arguments. Without this token it
        # would hash or pickle the whole count matrix to compute one.
        self.token = uuid.uuid4().hex

    def __dask_tokenize__(self) -> str:
        return self.token

    def __call__(self, spots: tuple[int, int]) -> pd.DataFrame:
        start, stop = spots
        block = self.counts[start:stop]
        # Repeat each spot once per gene it has UMIs of, then each (spot, gene) once per UMI.
        entries_per_spot = np.diff(block.indptr)
        spot = np.repeat(np.repeat(np.arange(start, stop), entries_per_spot), block.data)
        gene = np.repeat(block.indices, block.data)
        return pd.DataFrame(
            {
                "x": self.xy[spot, 0],
                "y": self.xy[spot, 1],
                _GENES_KEY: pd.Categorical.from_codes(gene, dtype=self.gene_dtype),
                _SPOT_ID_KEY: (spot + 1).astype(np.uint32),
            },
            index=pd.RangeIndex(self.umis_before[start], self.umis_before[stop]),
        )

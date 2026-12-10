"""Tests of `harpy.io._stratamap._points`: expanding the spot counts into one point per UMI."""

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from harpy.io._stratamap._points import spot_points

GENES = pd.Index(["a", "b", "c"])
# Spots x genes. Spot 1 and the last spot have no UMIs. In all 3 + 4 + 3 = 10 UMIs.
COUNTS = np.array([[0, 2, 1], [0, 0, 0], [3, 0, 1], [1, 1, 1], [0, 0, 0]])
XY = np.arange(10.0).reshape(5, 2) + 0.5


def _expected() -> pd.DataFrame:
    spot, gene = np.nonzero(COUNTS)
    n_umis = COUNTS[spot, gene]
    spot, gene = np.repeat(spot, n_umis), np.repeat(gene, n_umis)
    return pd.DataFrame(
        {
            "x": XY[spot, 0],
            "y": XY[spot, 1],
            "gene": pd.Categorical.from_codes(gene, categories=GENES),
            "spot_ID": (spot + 1).astype(np.uint32),
        },
        index=pd.RangeIndex(len(spot)),
    )


@pytest.mark.parametrize("counts", [sparse.csc_matrix(COUNTS, dtype=np.float32), sparse.csr_array(COUNTS), COUNTS])
def test_spot_points(counts):
    points = spot_points(XY, counts, GENES)
    assert points.npartitions == 1
    pd.testing.assert_frame_equal(points.compute(), _expected())


# points_per_partition -> the UMIs that start each partition, and the last UMI
DIVISIONS = {
    1: (0, 3, 7, 9),  # every partition holds whole spots: spot 2 has 4 UMIs
    3: (0, 3, 7, 9),
    4: (0, 7, 9),  # spot 2 reaches 4 UMIs only with its last UMI
    7: (0, 7, 9),
    10: (0, 9),
}


@pytest.mark.parametrize("points_per_partition, divisions", DIVISIONS.items())
def test_partitions(points_per_partition, divisions):
    points = spot_points(XY, COUNTS, GENES, points_per_partition=points_per_partition)
    assert points.divisions == divisions
    partitions = [points.get_partition(i).compute() for i in range(points.npartitions)]
    for partition, start in zip(partitions, divisions, strict=False):
        assert len(partition) > 0
        assert partition.index[0] == start
    # The last spot has no UMIs, so it adds no partition. A spot is never split.
    spots = [set(partition["spot_ID"]) for partition in partitions]
    assert all(a.isdisjoint(b) for i, a in enumerate(spots) for b in spots[i + 1 :])
    pd.testing.assert_frame_equal(pd.concat(partitions), _expected())


def test_no_umis():
    points = spot_points(XY[:2], np.zeros((2, 3)), GENES)
    assert points.npartitions == 1
    assert len(points.compute()) == 0
    assert list(points.compute()["gene"].cat.categories) == list(GENES)


def test_no_spots():
    points = spot_points(np.zeros((0, 2)), np.zeros((0, 3)), GENES)
    assert len(points.compute()) == 0


@pytest.mark.parametrize("bad", [0.5, -1])
def test_counts_must_be_whole_and_non_negative(bad):
    counts = COUNTS.astype(float)
    counts[0, 0] = bad
    with pytest.raises(ValueError, match="whole non-negative"):
        spot_points(XY, counts, GENES)


def test_shapes_must_match():
    with pytest.raises(ValueError, match="spot positions"):
        spot_points(XY[:4], COUNTS, GENES)
    with pytest.raises(ValueError, match="gene names"):
        spot_points(XY, COUNTS, GENES[:2])

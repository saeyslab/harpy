import numpy as np
import pytest
import scipy

from harpy.image.segmentation._utils import (
    _linked_label_mapping,
    _relabel_block,
    _smallest_label_per_component,
)


def _label_groups(edges: list[tuple[int, int]], n_labels: int) -> scipy.sparse.csr_matrix:
    """Build an adjacency matrix with one node per label value, so that node `k` is label `k`."""
    i = np.asarray([label_1 for label_1, _ in edges], dtype=np.int64)
    j = np.asarray([label_2 for _, label_2 in edges], dtype=np.int64)
    return scipy.sparse.coo_matrix((np.ones(i.size), (i, j)), shape=(n_labels, n_labels)).tocsr()


@pytest.mark.parametrize(
    ("edges", "expected"),
    [
        # No links: every label keeps its value.
        ([], [0, 1, 2, 3, 4, 5, 6]),
        # The example from the docstring: 4 is joined into 2. Numbering the
        # components would give [0, 1, 2, 3, 2, 4, 5], shifting 5 and 6.
        ([(2, 4)], [0, 1, 2, 3, 2, 5, 6]),
    ],
)
def test_smallest_label_per_component_keeps_unlinked_labels(edges: list[tuple[int, int]], expected: list[int]) -> None:
    result = _smallest_label_per_component(_label_groups(edges, n_labels=7))

    assert result.tolist() == expected


def test_smallest_label_per_component_groups_of_more_than_two_labels() -> None:
    # A chain 7 - 3 - 5 and a pair 9 - 2, given in either direction.
    result = _smallest_label_per_component(_label_groups([(7, 3), (3, 5), (9, 2)], n_labels=11))

    assert result.tolist() == [0, 1, 2, 3, 4, 3, 6, 3, 8, 2, 10]


@pytest.mark.parametrize("seed", range(20))
def test_linked_label_mapping_matches_mapping_over_all_label_values(seed: int) -> None:
    # Random pairs, including pairs of a label with itself and repeated pairs. The
    # mapping over the linked labels only must equal the mapping over a graph with
    # one node per label value.
    rng = np.random.default_rng(seed)
    n_labels = 40
    label_pairs = rng.integers(1, n_labels, size=(2, rng.integers(0, 30))).astype(np.uint32)

    from_labels, to_labels = _linked_label_mapping(label_pairs)

    expected_mapping = _smallest_label_per_component(
        _label_groups(list(zip(*label_pairs.tolist(), strict=True)), n_labels)
    )
    expected_from_labels = np.flatnonzero(expected_mapping != np.arange(n_labels))
    assert from_labels.tolist() == expected_from_labels.tolist()
    assert to_labels.tolist() == expected_mapping[expected_from_labels].tolist()
    assert from_labels.dtype == to_labels.dtype == np.uint32


@pytest.mark.parametrize(("offset", "dtype"), [(0, np.uint32), (2**40, np.uint64)])
def test_linked_label_mapping_docstring_example(offset: int, dtype: type) -> None:
    # The example from the docstring, also with ids far above any number of labels.
    label_pairs = np.array([[9, 70, 30], [9, 30, 50]], dtype=dtype) + dtype(offset)

    from_labels, to_labels = _linked_label_mapping(label_pairs)

    assert from_labels.tolist() == [offset + 50, offset + 70]
    assert to_labels.tolist() == [offset + 30, offset + 30]
    assert from_labels.dtype == to_labels.dtype == dtype


@pytest.mark.parametrize(
    "label_pairs",
    [np.empty((2, 0), dtype=np.uint32), np.array([[5, 7], [5, 7]], dtype=np.uint32)],
    ids=["no pairs", "only labels linked to themselves"],
)
def test_linked_label_mapping_without_links(label_pairs: np.ndarray) -> None:
    from_labels, to_labels = _linked_label_mapping(label_pairs)

    assert from_labels.size == to_labels.size == 0
    assert from_labels.dtype == to_labels.dtype == np.uint32


def test_relabel_block_changes_only_linked_labels() -> None:
    # 9 lies below, 60 between and 2**31 + 1 above the linked labels 50 and 70.
    block = np.array([[[0, 50, 50, 9], [70, 60, 30, 2**31 + 1]]], dtype=np.uint32)
    block_before = block.copy()
    mapping = (np.array([50, 70], dtype=np.uint32), np.array([30, 30], dtype=np.uint32))

    result = _relabel_block(block, mapping)

    assert result.tolist() == [[[0, 30, 30, 9], [30, 60, 30, 2**31 + 1]]]
    assert result.dtype == np.uint32
    assert np.array_equal(block, block_before)

import dask.array as da
import numpy as np
import pytest
from pandas import DataFrame
from spatialdata import SpatialData
from spatialdata.transformations import Scale

from harpy.image._image import add_labels, get_dataarray
from harpy.image.segmentation._merge_masks import (
    _get_source_ids_to_reference_overlap_counts,
    match_labels_to_reference,
    merge_labels,
    merge_labels_nuclei,
)


def test_merge_labels(sdata_multi_c_no_backed: SpatialData):
    sdata_multi_c_no_backed = merge_labels(
        sdata_multi_c_no_backed,
        candidate_labels_name="masks_whole",
        priority_labels_name="masks_nuclear",
        output_labels_name="masks_merged",
        output_shapes_name=None,
        overwrite=True,
        chunks=256,
    )

    assert "masks_merged" in sdata_multi_c_no_backed.labels
    assert isinstance(sdata_multi_c_no_backed, SpatialData)


def test_merge_labels_nuclei(sdata_multi_c_no_backed: SpatialData):
    with pytest.warns(FutureWarning, match="merge_labels_nuclei is deprecated"):
        sdata_multi_c_no_backed = merge_labels_nuclei(
            sdata_multi_c_no_backed,
            labels_name="masks_whole",
            labels_name_nuclei_expanded="masks_nuclear",
            labels_name_nuclei="masks_nuclear",
            output_labels_name="masks_merged_nuclear",
            output_shapes_name=None,
            overwrite=True,
            chunks=256,
            depth=100,
        )

    assert "masks_merged_nuclear" in sdata_multi_c_no_backed.labels
    assert isinstance(sdata_multi_c_no_backed, SpatialData)


def test_merge_labels_small_sdata_keeps_no_overlap_candidates() -> None:
    sdata = SpatialData()
    candidate = da.from_array(np.array([[1, 1, 2, 2], [1, 1, 2, 0]], dtype=np.uint32), chunks=(1, 2))
    priority = da.from_array(np.array([[5, 5, 0, 0], [5, 5, 0, 0]], dtype=np.uint32), chunks=(1, 2))

    sdata = add_labels(sdata, arr=candidate, output_labels_name="candidate", overwrite=True)
    sdata = add_labels(sdata, arr=priority, output_labels_name="priority", overwrite=True)

    sdata = merge_labels(
        sdata,
        candidate_labels_name="candidate",
        priority_labels_name="priority",
        output_labels_name="merged",
        overwrite=True,
        chunks=2,
        threshold=0.5,
    )

    result = get_dataarray(sdata, element_name="merged").data.compute()
    expected = np.array([[5, 5, 6, 6], [5, 5, 6, 0]], dtype=np.uint32)
    assert np.array_equal(result, expected)


def test_merge_labels_uses_global_candidate_fraction_across_chunks() -> None:
    sdata = SpatialData()
    candidate = da.from_array(np.array([[1, 1, 1, 1, 2, 2]], dtype=np.uint32), chunks=(1, 2))
    priority = da.from_array(np.array([[5, 5, 0, 0, 0, 0]], dtype=np.uint32), chunks=(1, 2))

    sdata = add_labels(sdata, arr=candidate, output_labels_name="candidate", overwrite=True)
    sdata = add_labels(sdata, arr=priority, output_labels_name="priority", overwrite=True)

    sdata = merge_labels(
        sdata,
        candidate_labels_name="candidate",
        priority_labels_name="priority",
        output_labels_name="merged",
        overwrite=True,
        chunks=2,
        threshold=0.4,
    )

    # Candidate label 1 spans two chunks and overlaps the priority layer in 2 of
    # its 4 pixels, so its global candidate_fraction is 2 / 4 = 0.5 and it is
    # rejected for threshold 0.4. Candidate label 2 has no overlap and is kept.
    result = get_dataarray(sdata, element_name="merged").data.compute()
    expected = np.array([[5, 5, 0, 0, 6, 6]], dtype=np.uint32)
    assert np.array_equal(result, expected)


def _sdata_with_labels(**arrays: np.ndarray) -> SpatialData:
    sdata = SpatialData()
    for labels_name, array in arrays.items():
        sdata = add_labels(
            sdata,
            arr=da.from_array(np.asarray(array, dtype=np.uint32), chunks=(1, 2)),
            output_labels_name=labels_name,
            overwrite=True,
        )
    return sdata


@pytest.mark.parametrize("chunks", [2, 8])
def test_merge_labels_overlap_labels_decide_which_candidates_are_kept(chunks: int) -> None:
    # Nucleus 1 overlaps the cell in 1 of its 2 pixels (0.5 <= threshold), while its
    # expansion overlaps the cell in 3 of its 5 pixels (0.6 > threshold). Chunks of
    # size 2 split the expanded nucleus over three chunks.
    sdata = _sdata_with_labels(
        cells=np.array([[5, 5, 5, 5, 0, 0, 0, 0]]),
        nuclei=np.array([[0, 0, 0, 1, 1, 0, 0, 0]]),
        nuclei_expanded=np.array([[0, 1, 1, 1, 1, 1, 0, 0]]),
    )

    sdata = merge_labels(
        sdata,
        candidate_labels_name="nuclei_expanded",
        priority_labels_name="cells",
        overlap_labels_name="nuclei",
        threshold=0.5,
        chunks=chunks,
        output_labels_name="merged_on_nuclei",
        overwrite=True,
    )
    sdata = merge_labels(
        sdata,
        candidate_labels_name="nuclei_expanded",
        priority_labels_name="cells",
        threshold=0.5,
        chunks=chunks,
        output_labels_name="merged_on_expanded",
        overwrite=True,
    )

    merged_on_nuclei = get_dataarray(sdata, element_name="merged_on_nuclei").data.compute()
    merged_on_expanded = get_dataarray(sdata, element_name="merged_on_expanded").data.compute()
    assert np.array_equal(merged_on_nuclei, np.array([[5, 5, 5, 5, 6, 6, 0, 0]], dtype=np.uint32))
    assert np.array_equal(merged_on_expanded, np.array([[5, 5, 5, 5, 0, 0, 0, 0]], dtype=np.uint32))


def test_merge_labels_overlap_labels_numbering_and_background_only() -> None:
    # Nuclei 12 and 2 do not overlap the cells and are kept; nucleus 4 lies inside
    # cell 3 and is dropped. Nucleus 11 has no candidate and is ignored. The kept
    # candidates are numbered from max(priority) + 1 = 8 in the order of their ids
    # (2 -> 8, 12 -> 9), not in the order in which they appear in the image. They
    # are written only where the cells are 0, so cells 7 and 3 keep all their pixels.
    sdata = _sdata_with_labels(
        cells=np.array(
            [
                [7, 7, 0, 0, 0, 0, 0, 0],
                [7, 7, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 3, 3, 3],
                [0, 0, 0, 0, 0, 3, 3, 3],
            ]
        ),
        nuclei=np.array(
            [
                [0, 0, 12, 0, 0, 0, 0, 0],
                [0, 0, 12, 0, 0, 0, 0, 11],
                [0, 0, 0, 0, 0, 4, 4, 0],
                [2, 0, 0, 0, 0, 4, 4, 0],
            ]
        ),
        nuclei_expanded=np.array(
            [
                [0, 12, 12, 12, 0, 0, 0, 0],
                [0, 12, 12, 12, 0, 0, 0, 0],
                [0, 0, 0, 0, 4, 4, 4, 0],
                [2, 2, 0, 0, 4, 4, 4, 0],
            ]
        ),
    )

    sdata = merge_labels(
        sdata,
        candidate_labels_name="nuclei_expanded",
        priority_labels_name="cells",
        overlap_labels_name="nuclei",
        threshold=0.5,
        chunks=2,
        output_labels_name="merged",
        overwrite=True,
    )

    result = get_dataarray(sdata, element_name="merged").data.compute()
    expected = np.array(
        [
            [7, 7, 9, 9, 0, 0, 0, 0],
            [7, 7, 9, 9, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 3, 3, 3],
            [8, 8, 0, 0, 0, 3, 3, 3],
        ],
        dtype=np.uint32,
    )
    assert np.array_equal(result, expected)


def test_merge_labels_overlap_labels_raises_for_shape_mismatch() -> None:
    sdata = _sdata_with_labels(
        cells=np.zeros((1, 8)),
        nuclei=np.zeros((1, 6)),
        nuclei_expanded=np.zeros((1, 8)),
    )

    with pytest.raises(ValueError, match="overlap labels element 'nuclei' has shape"):
        merge_labels(
            sdata,
            candidate_labels_name="nuclei_expanded",
            priority_labels_name="cells",
            overlap_labels_name="nuclei",
            output_labels_name="merged",
        )


def test_merge_labels_overlap_labels_raises_for_transformation_mismatch() -> None:
    sdata = _sdata_with_labels(cells=np.zeros((1, 8)), nuclei_expanded=np.array([[0, 1, 1, 1, 0, 0, 0, 0]]))
    sdata = add_labels(
        sdata,
        arr=da.from_array(np.array([[0, 0, 1, 0, 0, 0, 0, 0]], dtype=np.uint32), chunks=(1, 2)),
        output_labels_name="nuclei",
        transformations={"global": Scale([2.0, 2.0], axes=("y", "x"))},
        overwrite=True,
    )

    with pytest.raises(ValueError, match="should have the same transformations"):
        merge_labels(
            sdata,
            candidate_labels_name="nuclei_expanded",
            priority_labels_name="cells",
            overlap_labels_name="nuclei",
            output_labels_name="merged",
        )


@pytest.mark.parametrize(
    ("nuclei", "match"),
    [
        # Candidate 2 has no nucleus.
        (np.array([[0, 1, 0, 0, 0, 0, 0, 0]]), r"1 candidate ids .* do not occur .*: \[2\]"),
        # Ids shifted by one after nuclei 1 and 2 were joined into candidate 1:
        # nucleus 2 lies inside candidate 1, and candidate 2 holds nucleus 3.
        (np.array([[1, 0, 0, 2, 0, 0, 3, 0]]), r"For 1 ids, .* lies for half of its area or more outside .*: \[2\]"),
        # Nuclei 1 and 3 were joined into candidate 1, without shifting ids.
        (
            np.array([[1, 0, 3, 0, 0, 2, 0, 0]]),
            r"1 objects .* lie for more than half of their area inside a candidate with another id: \[3 in 1\]",
        ),
    ],
)
def test_merge_labels_overlap_labels_raises_for_unpaired_ids(nuclei: np.ndarray, match: str) -> None:
    sdata = _sdata_with_labels(
        cells=np.zeros((1, 8)),
        nuclei=nuclei,
        nuclei_expanded=np.array([[1, 1, 1, 1, 0, 2, 2, 2]]),
    )

    with pytest.raises(ValueError, match=match):
        merge_labels(
            sdata,
            candidate_labels_name="nuclei_expanded",
            priority_labels_name="cells",
            overlap_labels_name="nuclei",
            chunks=2,
            output_labels_name="merged",
        )


def test_match_labels_to_reference(sdata_multi_c_no_backed: SpatialData):
    df = match_labels_to_reference(
        sdata_multi_c_no_backed,
        source_labels_name="masks_whole",
        reference_labels_name=["masks_nuclear"],
        chunks=256,
    )

    assert df.shape == (674, 1)
    assert isinstance(df, DataFrame)


def test_get_source_ids_to_reference_overlap_counts() -> None:
    source = np.array(
        [
            [0, 1, 1, 2],
            [3, 3, 2, 2],
            [4, 4, 4, 2],
        ]
    )
    reference = np.array(
        [
            [9, 5, 5, 8],
            [1, 1, 8, 7],
            [2, 2, 3, 7],
        ]
    )

    result = _get_source_ids_to_reference_overlap_counts(
        source=da.from_array(source, chunks=(2, 2)),
        reference=reference,
    )

    assert result == {1: {5: 2}, 2: {7: 2, 8: 2}, 3: {1: 2}, 4: {2: 2, 3: 1}}


def test_get_source_ids_to_reference_overlap_counts_ignores_background_only_overlap() -> None:
    source = da.from_array(np.array([[1, 1, 2, 2]]), chunks=(1, 2))
    reference = da.from_array(np.array([[0, 0, 5, 5]]), chunks=(1, 2))

    result = _get_source_ids_to_reference_overlap_counts(source=source, reference=reference)

    assert result == {2: {5: 2}}


def test_get_source_ids_to_reference_overlap_counts_keeps_tied_candidates() -> None:
    source = da.from_array(np.array([[1, 1, 1, 1]]), chunks=(1, 2))
    reference = da.from_array(np.array([[7, 2, 2, 7]]), chunks=(1, 2))

    result = _get_source_ids_to_reference_overlap_counts(source=source, reference=reference)

    assert result == {1: {2: 2, 7: 2}}


def test_get_source_ids_to_reference_overlap_counts_uses_subset_filters() -> None:
    source = da.from_array(np.array([[1, 1, 2, 2], [3, 3, 2, 2]]), chunks=(1, 2))
    reference = da.from_array(np.array([[5, 5, 7, 7], [9, 9, 7, 8]]), chunks=(1, 2))

    result = _get_source_ids_to_reference_overlap_counts(
        source=source,
        reference=reference,
        source_ids=np.array([2, 99]),
        reference_ids=np.array([7, 8]),
    )

    assert result == {2: {7: 3, 8: 1}}


def test_match_labels_to_reference_small_sdata() -> None:
    sdata = SpatialData()
    mask = da.from_array(np.array([[1, 1, 2, 2], [1, 0, 2, 3]], dtype=np.uint32), chunks=(1, 2))
    original_1 = da.from_array(np.array([[5, 5, 7, 7], [0, 0, 8, 0]], dtype=np.uint32), chunks=(1, 2))
    original_2 = da.from_array(np.array([[10, 10, 0, 0], [10, 0, 0, 20]], dtype=np.uint32), chunks=(1, 2))

    sdata = add_labels(sdata, arr=mask, output_labels_name="mask", overwrite=True)
    sdata = add_labels(sdata, arr=original_1, output_labels_name="original_1", overwrite=True)
    sdata = add_labels(sdata, arr=original_2, output_labels_name="original_2", overwrite=True)

    result = match_labels_to_reference(
        sdata,
        source_labels_name="mask",
        reference_labels_name=["original_1", "original_2"],
        chunks=2,
    )

    expected = DataFrame(
        np.array([[5, 10], [7, 0], [0, 20]], dtype=np.uint32),
        index=["1", "2", "3"],
        columns=["original_1", "original_2"],
    )
    assert result.equals(expected)


@pytest.mark.parametrize(
    ("overlap_metric", "threshold"),
    [
        ("source_fraction", 0.5),
        ("iou", 0.5),
    ],
)
def test_match_labels_to_reference_empty_source_returns_empty_dataframe(overlap_metric: str, threshold: float) -> None:
    sdata = SpatialData()
    source = da.from_array(np.zeros((2, 2), dtype=np.uint32), chunks=(1, 2))
    reference = da.from_array(np.array([[5, 5], [0, 0]], dtype=np.uint32), chunks=(1, 2))

    sdata = add_labels(sdata, arr=source, output_labels_name="source", overwrite=True)
    sdata = add_labels(sdata, arr=reference, output_labels_name="reference", overwrite=True)

    result = match_labels_to_reference(
        sdata,
        source_labels_name="source",
        reference_labels_name=["reference"],
        chunks=2,
        threshold=threshold,
        overlap_metric=overlap_metric,  # type: ignore[arg-type]
    )

    assert result.empty
    assert result.shape == (0, 1)
    assert list(result.columns) == ["reference"]


def test_match_labels_to_reference_supports_overlap_metrics() -> None:
    sdata = SpatialData()
    mask = da.from_array(np.array([[1, 1, 0, 0], [1, 0, 0, 0]], dtype=np.uint32), chunks=(1, 2))
    original = da.from_array(np.array([[5, 5, 5, 5], [0, 0, 5, 0]], dtype=np.uint32), chunks=(1, 2))

    # For mask label 1 and original label 5:
    # - mask area = 3
    # - original area = 5
    # - non-background overlap = 2
    # The pixel where mask == 1 and original == 0 contributes to the mask area
    # but not to the overlap. This gives:
    # - source_fraction = 2 / 3 = 0.666...
    # - reference_fraction = 2 / 5 = 0.4
    # - iou = 2 / (3 + 5 - 2) = 2 / 6 = 0.333...
    # With threshold = 0.5, only source_fraction keeps label 5.
    sdata = add_labels(sdata, arr=mask, output_labels_name="mask", overwrite=True)
    sdata = add_labels(sdata, arr=original, output_labels_name="original", overwrite=True)

    result_source_fraction = match_labels_to_reference(
        sdata,
        source_labels_name="mask",
        reference_labels_name=["original"],
        chunks=2,
        threshold=0.5,
        overlap_metric="source_fraction",
    )
    result_reference_fraction = match_labels_to_reference(
        sdata,
        source_labels_name="mask",
        reference_labels_name=["original"],
        chunks=2,
        threshold=0.5,
        overlap_metric="reference_fraction",
    )
    result_iou = match_labels_to_reference(
        sdata,
        source_labels_name="mask",
        reference_labels_name=["original"],
        chunks=2,
        threshold=0.5,
        overlap_metric="iou",
    )

    assert result_source_fraction.equals(DataFrame(np.array([[5]], dtype=np.uint32), index=["1"], columns=["original"]))
    assert result_reference_fraction.equals(
        DataFrame(np.array([[0]], dtype=np.uint32), index=["1"], columns=["original"])
    )
    assert result_iou.equals(DataFrame(np.array([[0]], dtype=np.uint32), index=["1"], columns=["original"]))


def test_match_labels_to_reference_selects_winner_using_overlap_metric() -> None:
    sdata = SpatialData()
    mask = da.from_array(
        np.array(
            [
                [1, 1, 1, 0],
                [1, 1, 1, 0],
                [0, 0, 0, 0],
                [0, 0, 0, 0],
            ],
            dtype=np.uint32,
        ),
        chunks=(2, 2),
    )
    original = da.from_array(
        np.array(
            [
                [5, 5, 5, 5],
                [5, 6, 6, 5],
                [5, 5, 5, 5],
                [5, 5, 0, 0],
            ],
            dtype=np.uint32,
        ),
        chunks=(2, 2),
    )

    sdata = add_labels(sdata, arr=mask, output_labels_name="mask", overwrite=True)
    sdata = add_labels(sdata, arr=original, output_labels_name="original", overwrite=True)

    # Mask label 1 covers 6 pixels. Within that mask:
    # - original label 5 overlaps in 4 pixels
    # - original label 6 overlaps in 2 pixels
    #
    # source_fraction picks label 5:
    # - source_fraction(5) = 4 / 6
    # - source_fraction(6) = 2 / 6
    #
    # But original label 5 is much larger overall:
    # - area_original(5) = 12
    # - area_original(6) = 2
    #
    # Therefore the winner flips for the other metrics:
    # - reference_fraction(5) = 4 / 12
    # - reference_fraction(6) = 2 / 2
    # - iou(5) = 4 / (6 + 12 - 4)
    # - iou(6) = 2 / (6 + 2 - 2)
    #
    # So source_fraction keeps label 5, while reference_fraction and iou select
    # label 6.
    result_source_fraction = match_labels_to_reference(
        sdata,
        source_labels_name="mask",
        reference_labels_name=["original"],
        chunks=2,
        overlap_metric="source_fraction",
    )
    result_reference_fraction = match_labels_to_reference(
        sdata,
        source_labels_name="mask",
        reference_labels_name=["original"],
        chunks=2,
        overlap_metric="reference_fraction",
    )
    result_iou = match_labels_to_reference(
        sdata,
        source_labels_name="mask",
        reference_labels_name=["original"],
        chunks=2,
        overlap_metric="iou",
    )

    assert result_source_fraction.equals(DataFrame(np.array([[5]], dtype=np.uint32), index=["1"], columns=["original"]))
    assert result_reference_fraction.equals(
        DataFrame(np.array([[6]], dtype=np.uint32), index=["1"], columns=["original"])
    )
    assert result_iou.equals(DataFrame(np.array([[6]], dtype=np.uint32), index=["1"], columns=["original"]))


def test_match_labels_to_reference_raises_for_invalid_threshold() -> None:
    sdata = SpatialData()
    mask = da.from_array(np.array([[1, 1]], dtype=np.uint32), chunks=(1, 2))
    original = da.from_array(np.array([[5, 5]], dtype=np.uint32), chunks=(1, 2))

    sdata = add_labels(sdata, arr=mask, output_labels_name="mask", overwrite=True)
    sdata = add_labels(sdata, arr=original, output_labels_name="original", overwrite=True)

    with pytest.raises(ValueError, match="threshold"):
        match_labels_to_reference(
            sdata,
            source_labels_name="mask",
            reference_labels_name=["original"],
            threshold=1.5,
        )


def test_match_labels_to_reference_raises_for_invalid_overlap_metric() -> None:
    sdata = SpatialData()
    mask = da.from_array(np.array([[1, 1]], dtype=np.uint32), chunks=(1, 2))
    original = da.from_array(np.array([[5, 5]], dtype=np.uint32), chunks=(1, 2))

    sdata = add_labels(sdata, arr=mask, output_labels_name="mask", overwrite=True)
    sdata = add_labels(sdata, arr=original, output_labels_name="original", overwrite=True)

    with pytest.raises(ValueError, match="overlap_metric"):
        match_labels_to_reference(
            sdata,
            source_labels_name="mask",
            reference_labels_name=["original"],
            overlap_metric="dice",  # type: ignore[arg-type]
        )

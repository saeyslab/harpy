import dask.array as da
import numpy as np
import pytest
from skimage.segmentation import expand_labels as skimage_expand_labels
from spatialdata import SpatialData

from harpy.image._image import add_labels, get_dataarray
from harpy.image.segmentation._expand_masks import expand_labels


def test_expand_labels(sdata_multi_c_no_backed: SpatialData):
    sdata_multi_c_no_backed = expand_labels(
        sdata_multi_c_no_backed,
        labels_name="masks_cellpose_3D",
        distance=10,
        chunks=256,
        output_labels_name="masks_cellpose_3D_expanded",
        output_shapes_name="masks_cellpose_3D_expanded_boundaries",
        overwrite=True,
    )

    assert "masks_cellpose_3D_expanded" in sdata_multi_c_no_backed.labels
    assert "masks_cellpose_3D_expanded_boundaries" in sdata_multi_c_no_backed.shapes

    assert isinstance(sdata_multi_c_no_backed, SpatialData)

    sdata_multi_c_no_backed = expand_labels(
        sdata_multi_c_no_backed,
        labels_name="masks_nuclear",
        distance=10,
        chunks=256,
        output_labels_name="masks_nuclear_expanded",
        output_shapes_name="masks_nuclear_expanded_boundaries",
        overwrite=True,
    )

    assert "masks_nuclear_expanded" in sdata_multi_c_no_backed.labels
    assert "masks_nuclear_expanded_boundaries" in sdata_multi_c_no_backed.shapes

    assert isinstance(sdata_multi_c_no_backed, SpatialData)


def _expand_in_two_chunks(labels: np.ndarray, chunks: tuple[int, int] = (40, 60)) -> np.ndarray:
    """Expand `labels` by 8 pixels with `expand_labels`, by default in two chunks of 40 x 60 pixels, with the border at x = 60."""
    sdata = add_labels(SpatialData(), arr=da.from_array(labels, chunks=(40, 60)), output_labels_name="labels")
    sdata = expand_labels(
        sdata,
        labels_name="labels",
        distance=8,
        chunks=chunks,
        output_labels_name="labels_expanded",
        overwrite=True,
    )
    return get_dataarray(sdata, element_name="labels_expanded").data.compute()


@pytest.mark.parametrize(
    ("x_ranges"),
    [
        # Label 20 (x = 67..70) grows across the chunk border into the left chunk, up
        # to x = 59, which is 8 pixels away. The left chunk ends at x = 59 and must
        # load 8 pixels of the right chunk, up to x = 67, to see label 20.
        {10: (44, 48), 20: (67, 71)},
        # Labels 10 (x = 52..55) and 20 (x = 64..67) lie on opposite sides of the
        # chunk border, 8 background pixels apart, and split the gap between them
        # (x = 56..59 goes to 10, x = 60..63 to 20). Each chunk must see both labels.
        {10: (52, 56), 20: (64, 68)},
    ],
    ids=["label grows across the border", "labels split the gap at the border"],
)
def test_expand_labels_matches_expanding_the_whole_labels_element(x_ranges: dict[int, tuple[int, int]]) -> None:
    labels = np.zeros((40, 120), dtype=np.uint32)
    for label_id, (x_start, x_stop) in x_ranges.items():
        labels[10:20, x_start:x_stop] = label_id
    # Labels far from the border keep their ids too.
    labels[10:20, 5:9] = 30
    labels[25:35, 100:104] = 40

    expanded = _expand_in_two_chunks(labels)

    assert np.array_equal(expanded, skimage_expand_labels(labels, distance=8))


def test_expand_labels_with_chunks_as_wide_as_distance_matches_expanding_the_whole_labels_element() -> None:
    # Chunks of 8 pixels in x, the smallest that can load `distance=8` pixels of their neighbours. Label 20
    # (x = 71..74) grows 8 pixels to the left, across the chunk border at x = 64, up to x = 63. The chunk
    # x = 56..63 must load 8 pixels of the next chunk, up to x = 71, to see label 20.
    labels = np.zeros((40, 120), dtype=np.uint32)
    labels[10:20, 44:48] = 10
    labels[10:20, 71:75] = 20

    expanded = _expand_in_two_chunks(labels, chunks=(40, 8))

    assert np.array_equal(expanded, skimage_expand_labels(labels, distance=8))


def test_expand_labels_rejects_chunks_smaller_than_distance() -> None:
    labels = np.zeros((40, 120), dtype=np.uint32)
    labels[10:20, 52:56] = 10

    with pytest.raises(
        ValueError, match=r"chunks must be at least 8 pixels in y and x, but the chunks of .* are 40 x 6 pixels"
    ):
        _expand_in_two_chunks(labels, chunks=(40, 6))

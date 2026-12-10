import dask.array as da
import numpy as np
import pytest
from spatialdata import SpatialData

from harpy.image._image import add_labels, get_dataarray
from harpy.image.segmentation._expand_masks import expand_labels


def test_expand_labels(sdata_multi_c_no_backed: SpatialData):
    sdata_multi_c_no_backed = expand_labels(
        sdata_multi_c_no_backed,
        labels_name="masks_cellpose_3D",
        distance=10,
        depth=100,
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
        depth=100,
        chunks=256,
        output_labels_name="masks_nuclear_expanded",
        output_shapes_name="masks_nuclear_expanded_boundaries",
        overwrite=True,
    )

    assert "masks_nuclear_expanded" in sdata_multi_c_no_backed.labels
    assert "masks_nuclear_expanded_boundaries" in sdata_multi_c_no_backed.shapes

    assert isinstance(sdata_multi_c_no_backed, SpatialData)


@pytest.mark.parametrize(
    ("depth", "expanded_id_by_label_id"),
    [
        # `depth` is (y, x). There is one chunk along y, so only the x depth matters:
        # each chunk is expanded together with `depth` pixels of its neighbour.
        #
        # x depth 40: the left chunk sees x < 100 and the right chunk sees x >= 20, so
        # both see labels 10 and 20 and split the gap between them as on the whole
        # image (x = 56..59 goes to 10, x = 60..63 to 20). Around the chunk border both
        # chunks agree, so no labels are joined.
        ((20, 40), {10: 10, 20: 20, 30: 30, 40: 40, 50: 50}),
        # x depth 3: the left chunk sees x < 63 and misses label 20, so it expands 10
        # up to x = 62. The right chunk sees x >= 57 and misses label 10, so it expands
        # 20 down to x = 57. Linking compares both chunks in the strip x = 58..61
        # (`iou_depth=2` on each side of the border): the left chunk has 10 where the
        # right chunk has 20, so 10 and 20 are taken for one object cut by the border
        # and joined. The joined label keeps the smaller id, 10. Labels 30, 40 and 50
        # keep their ids; numbering the components instead would turn them into 29,
        # 39 and 49.
        ((3, 3), {10: 10, 20: 10, 30: 30, 40: 40, 50: 50}),
    ],
)
def test_expand_labels_keeps_label_ids(depth: tuple[int, int], expanded_id_by_label_id: dict[int, int]) -> None:
    # Two chunks of 40 x 60 pixels, with the chunk border at x = 60.
    labels = np.zeros((40, 120), dtype=np.uint32)
    # Labels 10 (x = 52..55) and 20 (x = 64..67) lie on opposite sides of the chunk
    # border, with 8 background pixels between them, so that `distance=8` lets each
    # of them fill the gap on its own. Labels 30, 40 and 50 lie far from the border.
    labels[10:20, 52:56] = 10
    labels[10:20, 64:68] = 20
    labels[10:20, 5:9] = 30
    labels[10:20, 100:104] = 40
    labels[25:35, 20:24] = 50

    sdata = add_labels(SpatialData(), arr=da.from_array(labels, chunks=(40, 60)), output_labels_name="labels")
    sdata = expand_labels(
        sdata,
        labels_name="labels",
        distance=8,
        depth=depth,
        iou_depth=2,
        chunks=(40, 60),
        output_labels_name="labels_expanded",
        overwrite=True,
    )

    expanded = get_dataarray(sdata, element_name="labels_expanded").data.compute()
    for label_id, expanded_id in expanded_id_by_label_id.items():
        assert np.unique(expanded[labels == label_id]).tolist() == [expanded_id]

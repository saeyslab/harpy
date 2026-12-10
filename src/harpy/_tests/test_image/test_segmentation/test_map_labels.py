import dask.array as da
import numpy as np
import pytest
from spatialdata import SpatialData

from harpy.image import map_labels
from harpy.image._image import add_labels, get_dataarray


def test_map_labels(sdata_multi_c_no_backed: SpatialData):
    def _copy(img):
        return img

    depth = (100, 120)

    sdata_multi_c_no_backed = map_labels(
        sdata_multi_c_no_backed,
        func=_copy,
        labels_name="masks_whole",
        output_labels_name="masks_whole_copy",
        output_shapes_name=None,
        depth=depth,
        overwrite=True,
        chunks=256,
        relabel_chunks=True,
    )


def test_map_labels_links_objects_across_chunks() -> None:
    # Objects of 32 x 32 pixels, offset by 16 pixels so that the chunk borders at
    # 64, 128 and 192 cut through them. With `relabel_chunks=True`, the parts of an
    # object in different chunks get different ids, which linking must join again.
    rng = np.random.default_rng(0)
    object_ids = rng.permutation(np.arange(1, 9 * 9 + 1, dtype=np.uint32))
    object_ids[rng.random(object_ids.size) < 0.2] = 0
    labels = np.kron(object_ids.reshape(9, 9), np.ones((32, 32), dtype=np.uint32))[16 : 16 + 256, 16 : 16 + 256]

    def _copy(img):
        return img

    sdata = add_labels(SpatialData(), arr=da.from_array(labels, chunks=64), output_labels_name="labels")
    sdata = map_labels(
        sdata,
        func=_copy,
        labels_name="labels",
        output_labels_name="labels_linked",
        depth=20,
        iou_depth=2,
        chunks=64,
        relabel_chunks=True,
        overwrite=True,
    )

    linked = get_dataarray(sdata, element_name="labels_linked").data.compute()
    # Each object is one label again: input and output ids correspond one to one.
    id_pairs = np.unique(np.stack([labels.ravel(), linked.ravel()]), axis=1)
    assert id_pairs.shape[1] == np.unique(labels).size == np.unique(linked).size
    assert linked.dtype == np.uint32


def _labels_with_objects(shape: tuple[int, int], objects: list[tuple[tuple[int, int], tuple[int, int]]]) -> np.ndarray:
    """Draw rectangular objects `((y_start, y_stop), (x_start, x_stop))` with ids 1, 2, ..."""
    labels = np.zeros(shape, dtype=np.uint32)
    for label_id, ((y_start, y_stop), (x_start, x_stop)) in enumerate(objects, start=1):
        labels[y_start:y_stop, x_start:x_stop] = label_id
    return labels


def _link_with_map_labels(labels: np.ndarray, chunks: int | tuple[int, int]) -> np.ndarray:
    """Run `map_labels` with the identity, so that only the encoding per chunk and the linking change the labels."""

    def _copy(img):
        return img

    sdata = add_labels(SpatialData(), arr=da.from_array(labels, chunks=chunks), output_labels_name="labels")
    sdata = map_labels(
        sdata,
        func=_copy,
        labels_name="labels",
        output_labels_name="labels_linked",
        depth=20,
        iou_depth=2,
        chunks=chunks,
        relabel_chunks=True,
        overwrite=True,
    )
    linked = get_dataarray(sdata, element_name="labels_linked").data.compute()
    assert linked.dtype == np.uint32
    return linked


@pytest.mark.parametrize(
    ("shape", "chunks", "objects"),
    [
        # Object 1 covers the corner where four chunks meet: the links along y and
        # along x must combine into one label.
        ((128, 128), 64, [((48, 80), (48, 80)), ((5, 15), (5, 15))]),
        # Object 1 crosses three chunks in a row: a chain of two links.
        ((32, 192), (32, 64), [((8, 24), (20, 172)), ((2, 6), (2, 6))]),
        # The last chunks are smaller (36 rows, 22 columns). Object 1 crosses the
        # borders at y = 64 and x = 128 into them; object 2 crosses x = 64.
        ((100, 150), 64, [((50, 80), (120, 140)), ((10, 30), (55, 75))]),
    ],
    ids=["corner of four chunks", "three chunks in a row", "smaller last chunks"],
)
def test_map_labels_links_objects_in_chunk_layouts(
    shape: tuple[int, int],
    chunks: int | tuple[int, int],
    objects: list[tuple[tuple[int, int], tuple[int, int]]],
) -> None:
    labels = _labels_with_objects(shape, objects)

    linked = _link_with_map_labels(labels, chunks)

    # Each object is one label again: input and output ids correspond one to one.
    id_pairs = np.unique(np.stack([labels.ravel(), linked.ravel()]), axis=1)
    assert id_pairs.shape[1] == np.unique(labels).size == np.unique(linked).size


@pytest.mark.parametrize(
    "labels",
    [
        _labels_with_objects((64, 64), [((5, 15), (5, 15)), ((30, 60), (20, 40))]),
        np.zeros((128, 128), dtype=np.uint32),
    ],
    ids=["single chunk", "only background"],
)
def test_map_labels_without_links_keeps_labels(labels: np.ndarray) -> None:
    # A single chunk has no borders, and background is never linked, so there is
    # nothing to relabel. With one chunk, the encoding per chunk leaves the ids as they are.
    linked = _link_with_map_labels(labels, chunks=64)

    assert np.array_equal(linked, labels)

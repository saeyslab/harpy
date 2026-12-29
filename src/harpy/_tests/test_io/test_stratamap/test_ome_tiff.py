"""Tests of `harpy.io._stratamap._ome_tiff`: the registered OME-TIFF."""

import asyncio

import numpy as np
import pytest
import tifffile
from zarr.abc.store import OffsetByteRequest, RangeByteRequest, SuffixByteRequest
from zarr.buffer import default_buffer_prototype

from harpy._tests.test_io.test_stratamap.synthetic import write_ome_tiff
from harpy.io._stratamap._ome_tiff import (
    _IMAGE_1UM_ID,
    _TISSUE_MASK_ID,
    _ByteRangeStore,
    full_image_id,
    read_ome_image,
    read_ome_metadata,
)

ANNOTATIONS = {
    "RegisteringData": {"GlobalPos_top": "3000.99", "GlobalPos_left": "3366.55"},
    "ExportMetrics": {"rot_estimate": -0.98, "global_direction": "HORIZONTAL"},
}


@pytest.fixture(scope="module")
def tiff(tmp_path_factory):
    rng = np.random.default_rng(0)
    images = {
        "full": rng.integers(0, 256, (70, 90, 3), dtype=np.uint8),
        "image_1um": rng.integers(0, 256, (12, 15, 3), dtype=np.uint8),
        "mask": (rng.random((12, 15)) > 0.5).astype(np.uint8) * 255,
    }
    path = tmp_path_factory.mktemp("tiff") / "x_registered.ome.tiff"
    write_ome_tiff(
        path,
        images["full"],
        images["image_1um"],
        images["mask"],
        ANNOTATIONS,
        full_image_id="Image:RegImage_40x_pyramid",  # a magnification other than 20x
    )
    return path, images


def test_read_ome_metadata(tiff):
    path, _ = tiff
    with tifffile.TiffFile(path) as tif:
        ome_images, annotations = read_ome_metadata(tif)
    assert ome_images == {
        "Image:RegImage_40x_pyramid": {
            "series": 0,
            "shape": (70, 90),
            "pixel_size_um": {"x": pytest.approx(0.172), "y": pytest.approx(0.172)},
        },
        _TISSUE_MASK_ID: {"series": 1, "shape": (12, 15), "pixel_size_um": {"x": 1.0, "y": 1.0}},
        _IMAGE_1UM_ID: {"series": 2, "shape": (12, 15), "pixel_size_um": {"x": 1.0, "y": 1.0}},
    }
    # Annotations with a single 'json' entry are decoded.
    assert annotations == ANNOTATIONS


def test_read_ome_image(tiff):
    path, images = tiff
    with tifffile.TiffFile(path) as tif:
        ome_images, _ = read_ome_metadata(tif)
        full = read_ome_image(tif, ome_images[full_image_id(ome_images)])
        mask = read_ome_image(tif, ome_images[_TISSUE_MASK_ID])
        image_1um = read_ome_image(tif, ome_images[_IMAGE_1UM_ID])
        np.testing.assert_array_equal(full.compute(), images["full"].transpose(2, 0, 1))
        np.testing.assert_array_equal(mask.compute(), images["mask"])
        np.testing.assert_array_equal(image_1um.compute(), images["image_1um"].transpose(2, 0, 1))


@pytest.mark.parametrize(
    "byte_range, expected",
    [
        (None, slice(None)),
        (RangeByteRequest(3, 10), slice(3, 10)),
        (OffsetByteRequest(5), slice(5, None)),
        (SuffixByteRequest(4), slice(-4, None)),
        (SuffixByteRequest(10**6), slice(None)),  # more bytes than the chunk has
    ],
)
def test_byte_range_store(tiff, byte_range, expected):
    """zarr >= 3.5 reads parts of a chunk, which the store of tifffile does not support itself."""
    path, _ = tiff
    prototype = default_buffer_prototype()
    with tifffile.TiffFile(path) as tif:
        tiff_store = tif.series[0].aszarr(level=0)
        chunk = asyncio.run(tiff_store.get("c/0/0/0", prototype)).to_bytes()
        part = asyncio.run(_ByteRangeStore(tiff_store).get("c/0/0/0", prototype, byte_range)).to_bytes()
    assert len(chunk) > 10
    assert part == chunk[expected]


@pytest.mark.parametrize(
    "ids, expected",
    [
        (
            ["Image:RegImage_20x_pyramid", _IMAGE_1UM_ID, _TISSUE_MASK_ID],
            "Image:RegImage_20x_pyramid",
        ),
        ([_IMAGE_1UM_ID, "Image:RegImage_40x", _TISSUE_MASK_ID], "Image:RegImage_40x"),
    ],
)
def test_full_image_id(ids, expected):
    assert full_image_id(dict.fromkeys(ids, {})) == expected


@pytest.mark.parametrize(
    "ids",
    [
        [_IMAGE_1UM_ID, _TISSUE_MASK_ID],
        ["Image:RegImage_20x", "Image:RegImage_40x", _IMAGE_1UM_ID],
    ],
)
def test_full_image_id_errors(ids):
    with pytest.raises(ValueError, match="Expected one full-resolution H&E image"):
        full_image_id(dict.fromkeys(ids, {}))

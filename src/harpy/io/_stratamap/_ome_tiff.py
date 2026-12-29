"""
Read the registered OME-TIFF of a StrataMap sample, ``<prefix>_registered.ome.tiff``.

The OME-TIFF holds three OME images, which tifffile exposes as series in the same order:

- ``Image:RegImage_20x_pyramid``: H&E at full resolution (e.g. 0.172 µm/px), with several image pyramid levels
- ``Image:TissueMask_1um``: tissue mask, 0 / 255, 1 µm/px
- ``Image:RegImage_1um``: H&E, 1 µm/px

The images are selected by their OME Image ID, not by series index. The full-resolution image is
the one ``Image:RegImage_*`` that is not ``Image:RegImage_1um``, so a different magnification in
its name is still found. Each image is read lazily as a dask array.
"""

import json
import xml.etree.ElementTree as ET

import dask.array as da
import tifffile
import zarr
from zarr.abc.buffer import Buffer, BufferPrototype
from zarr.abc.store import ByteRequest, OffsetByteRequest, RangeByteRequest, SuffixByteRequest
from zarr.storage import WrapperStore

_OME_NS = {"ome": "http://www.openmicroscopy.org/Schemas/OME/2016-06"}
_UM_PER_UNIT = {"nm": 1e-3, "µm": 1.0, "um": 1.0}  # OME's default unit is µm

_FULL_IMAGE_ID_PREFIX = "Image:RegImage_"  # e.g. "Image:RegImage_20x_pyramid"
_IMAGE_1UM_ID = "Image:RegImage_1um"
_TISSUE_MASK_ID = "Image:TissueMask_1um"


class _ByteRangeStore(WrapperStore):
    """
    Add reads of a byte range to the zarr store of tifffile, which only returns whole chunks.

    zarr >= 3.5 requests a byte range when it needs part of an uncompressed chunk, and tifffile raises
    a NotImplementedError for it. Its chunks are decoded TIFF tiles, so the range is cut from the tile.
    """

    async def get(self, key: str, prototype: BufferPrototype, byte_range: ByteRequest | None = None) -> Buffer | None:
        chunk = await self._store.get(key, prototype)
        if chunk is None or byte_range is None:
            return chunk
        match byte_range:
            case RangeByteRequest(start=start, end=end):
                return chunk[start:end]
            case OffsetByteRequest(offset=offset):
                return chunk[offset:]
            case SuffixByteRequest(suffix=suffix):
                return chunk[max(0, len(chunk) - suffix) :]
        raise ValueError(f"Unexpected byte_range {byte_range!r}")


def read_ome_metadata(tif: tifffile.TiffFile) -> tuple[dict[str, dict], dict[str, dict]]:
    """
    Parse the OME-XML of the registered StrataMap TIFF.

    Returns the OME images, keyed by OME Image ID, with their tifffile series index, shape (y, x)
    and pixel size in µm; and the map annotations, keyed by annotation name without the
    'Annotation:' prefix. Annotations that consist of a single 'json' entry are decoded.
    """
    root = ET.fromstring(tif.ome_metadata)
    images = {}
    for series_index, image in enumerate(root.findall("ome:Image", _OME_NS)):
        pixels = image.find("ome:Pixels", _OME_NS)
        pixel_size_um = {
            axis.lower(): float(pixels.get(f"PhysicalSize{axis}"))
            * _UM_PER_UNIT[pixels.get(f"PhysicalSize{axis}Unit", "µm")]
            for axis in ("X", "Y")
        }
        images[image.get("ID")] = {
            "series": series_index,
            "shape": (int(pixels.get("SizeY")), int(pixels.get("SizeX"))),
            "pixel_size_um": pixel_size_um,
        }

    annotations = {}
    for annotation in root.findall(".//ome:MapAnnotation", _OME_NS):
        values = {m.get("K"): m.text for m in annotation.findall("ome:Value/ome:M", _OME_NS)}
        if set(values) == {"json"}:
            values = json.loads(values["json"])
        annotations[annotation.get("ID").removeprefix("Annotation:")] = values
    return images, annotations


def full_image_id(ome_images: dict[str, dict]) -> str:
    """Return the OME Image ID of the full-resolution H&E image."""
    ids = [i for i in ome_images if i.startswith(_FULL_IMAGE_ID_PREFIX) and i != _IMAGE_1UM_ID]
    if len(ids) != 1:
        raise ValueError(f"Expected one full-resolution H&E image in the OME-TIFF, found {ids}")
    return ids[0]


def read_ome_image(tif: tifffile.TiffFile, ome_image: dict) -> da.Array:
    """Lazily read the full-resolution level of an OME image. RGB (y, x, s) becomes (c, y, x)."""
    series = tif.series[ome_image["series"]]
    if series.shape[:2] != ome_image["shape"]:
        raise ValueError(
            f"Series {ome_image['series']} has shape {series.shape}, while the OME-XML says {ome_image['shape']}"
        )
    arr = da.from_zarr(zarr.open(_ByteRangeStore(series.aszarr(level=0)), mode="r"))
    return arr.transpose(2, 0, 1) if arr.ndim == 3 else arr

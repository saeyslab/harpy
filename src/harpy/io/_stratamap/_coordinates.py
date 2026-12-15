"""
The coordinate systems of a StrataMap sample.

They are named as in Harpy's other readers (e.g. ``harpy.io.xenium``):

- ``<dataset_id>``: the pixels of the full-resolution H&E image, the frame in which Harpy's
  functions work. Its origin is the top-left corner of that image.
- ``<dataset_id>_micron``: slide-global µm, the frame in which DRAGEN reports all positions
  (barcodes and contours). The top-left corner of the images is at (GlobalPos_left,
  GlobalPos_top) µm in it.

As in Harpy's Xenium and MERSCOPE readers, the shapes, the points and the positions in
``.obsm["spatial"]`` of the tables are stored in the pixel coordinate system: their transformation
to ``<dataset_id>`` is the identity. The images and the labels keep their own pixel grids, with a
transformation to each coordinate system.
"""

from dataclasses import dataclass

import geopandas as gpd
import numpy as np
from numpy.typing import ArrayLike
from spatialdata.transformations import (
    BaseTransformation,
    Identity,
    Scale,
    Sequence,
    Translation,
)

from harpy.metadata._registry import _MICRONS_PER_UNIT_KEY, _SAMPLE_ID_KEY

_MICRON_COORDINATE_SYSTEM = "{dataset_id}_micron"


@dataclass(frozen=True)
class CoordinateSystems:
    """
    The pixel and µm coordinate systems of a sample.

    `dataset_id` is in pixels of the full-resolution image, of `pixel_size` µm, and
    ``<dataset_id>_micron`` in slide µm. The top-left corner of the full-resolution image is at
    (`left`, `top`) µm.
    """

    dataset_id: str
    pixel_size: float
    left: float
    top: float

    @classmethod
    def of_full_image(
        cls, dataset_id: str, pixel_size_um: dict[str, float], left: float, top: float
    ) -> "CoordinateSystems":
        """
        The coordinate systems of a full-resolution image with pixels of `pixel_size_um`.

        `pixel_size_um` has keys "x" and "y". Raises if the pixels are not square, because the
        spot discs would not be discs in pixels.
        """
        if pixel_size_um["x"] != pixel_size_um["y"]:
            raise ValueError(
                f"The full-resolution image has pixels of {pixel_size_um['x']} x "
                f"{pixel_size_um['y']} µm. The reader needs square pixels."
            )
        return cls(dataset_id, pixel_size_um["x"], left, top)

    @property
    def micron(self) -> str:
        """The name of the µm coordinate system."""
        return _MICRON_COORDINATE_SYSTEM.format(dataset_id=self.dataset_id)

    def to_pixels(self, xy: ArrayLike) -> np.ndarray:
        """Map positions (x, y) from slide µm to the pixel coordinate system."""
        return (np.asarray(xy, dtype=np.float64) - [self.left, self.top]) / self.pixel_size

    def geometries_to_pixels(self, shapes: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        """A copy of `shapes`, with the geometries mapped from slide µm to pixels."""
        s = 1 / self.pixel_size
        in_pixels = shapes.copy()
        in_pixels.geometry = shapes.geometry.affine_transform([s, 0, 0, s, -self.left * s, -self.top * s])
        return in_pixels

    def vector_transformations(self) -> dict[str, BaseTransformation]:
        """The transformations of shapes and points stored in the pixel coordinate system."""
        return {
            self.dataset_id: Identity(),
            self.micron: _scale_translate((self.pixel_size, self.pixel_size), (self.top, self.left)),
        }

    def raster_transformations(
        self, pixel_size_um: dict[str, float], corner: tuple[float, float]
    ) -> dict[str, BaseTransformation]:
        """
        The transformations of an image or labels element to both coordinate systems.

        The element has pixels of `pixel_size_um` (keys "x" and "y"), and the top-left corner of
        its pixel (0, 0) at `corner` (x, y) in slide µm.

        The full-resolution image gets an Identity to the pixel coordinate system, and a 1 µm
        image a Translation to the µm coordinate system, as Harpy's image functions need.
        """
        x0, y0 = corner
        p = self.pixel_size
        sx, sy = pixel_size_um["x"], pixel_size_um["y"]
        return {
            self.dataset_id: _scale_translate((sy / p, sx / p), ((y0 - self.top) / p, (x0 - self.left) / p)),
            self.micron: _scale_translate((sy, sx), (y0, x0)),
        }

    def harpy_metadata(self) -> dict:
        """
        Harpy's metadata of the pixel coordinate system: the sample and the pixel size.

        It goes in ``sdata.attrs["harpy"]["coordinate_systems"]`` (see
        `harpy.get_coordinate_system_metadata`). Every element may have a transformation to at
        most one coordinate system with Harpy metadata, so only the pixel coordinate system has
        it, as in `harpy.io.cosmx`.
        """
        return {_SAMPLE_ID_KEY: self.dataset_id, _MICRONS_PER_UNIT_KEY: self.pixel_size}


def _scale_translate(scale: tuple[float, float], translation: tuple[float, float]) -> BaseTransformation:
    """
    Scale by `scale` (y, x), then translate by `translation` (y, x).

    Returns the simplest transformation that does that, so that a unit scale and a zero
    translation give an exact Identity, which is what Harpy checks for.
    """
    steps = []
    if scale != (1, 1):
        steps.append(Scale(list(scale), axes=("y", "x")))
    if translation != (0, 0):
        steps.append(Translation(list(translation), axes=("y", "x")))
    if not steps:
        return Identity()
    return steps[0] if len(steps) == 1 else Sequence(steps)

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import KW_ONLY, dataclass
from pathlib import Path

import numpy as np

from harpy._feature_panels import _FeaturePanelContract
from harpy.io._cosmx._constants import _FOV_BOUNDS_FIELDS

_MORPHOLOGY_PRODUCT = "morphology"
_INSTANCE_LABELS_PRODUCT = "instance_labels"
_COMPARTMENT_LABELS_PRODUCT = "compartment_labels"
_TRANSCRIPTS_PRODUCT = "transcripts"
_PRODUCTS = (
    _MORPHOLOGY_PRODUCT,
    _INSTANCE_LABELS_PRODUCT,
    _COMPARTMENT_LABELS_PRODUCT,
    _TRANSCRIPTS_PRODUCT,
)
_INSTANCE_ID_DTYPE = np.dtype(np.uint32)
_IDENTIFIER_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")


@dataclass(frozen=True)
class CosmxSample:
    """Configuration for one independently named decoded CosMx run.

    ``coordinate_system`` is a base name. The reader prefixes it with the
    sample identifier supplied to :func:`harpy.io.cosmx` and appends the mosaic
    number. General FOV and channel sequences are copied to tuples so this
    frozen configuration never retains caller-owned mutable lists. All fields
    after ``path`` are keyword-only.

    Parameters
    ----------
    path
        Decoded CosMx run directory, or a parent containing exactly one
        decoded run.
    sections
        Number of tissue sections on the slide; required. The reader groups the
        FOVs into this many sections, one mosaic each, by the gaps between
        them; ``sections=1`` places all FOVs in one mosaic. Groups of fewer
        than ``min_section_fovs`` FOVs far from every section, such as FOVs
        placed off the tissue, become stray sections, each a mosaic of its own,
        numbered after the sections. The log reports the grouping, and how to
        change it.
    min_section_fovs
        Smallest number of FOVs of a section. Lower it for samples with small
        sections, such as TMA cores; with ``1``, every group counts as a
        section, and none is a stray section.
    fovs
        Optional requested FOV numbers. An ID absent from the run manifest
        raises an error. A known requested FOV that lacks a position or a
        source for any enabled modality is excluded. Ingestion proceeds when
        at least one requested FOV remains usable and raises when none remain.
    channels
        Optional morphology channel IDs or unambiguous biological names.
        Selection preserves acquisition order and has no effect when morphology
        ingestion is disabled.
    coordinate_system
        Base name for this sample's coordinate systems, one per mosaic, in
        pixels. It must match ``^[A-Za-z][A-Za-z0-9_]*$``.
    flip_x, flip_y
        Local-axis orientation applied consistently to the sample's rasters
        and transcript coordinates.

    Notes
    -----
    The reader groups the FOVs of a sample by the gaps between them, in
    source pixels:

    1. The gap between two FOVs is the distance between their edges: 0 when
       they touch, also at a corner.
    2. Groups grow by joining the two closest groups, smallest gap first, as
       in single-linkage clustering.
    3. A group of at least ``min_section_fovs`` FOVs can be a section. The
       ``sections - 1`` largest gaps that join two such groups separate the
       sections; the smallest of them is the section gap.
    4. A smaller group joins a section only when it lies closer to it than a
       quarter of the section gap; otherwise it is a stray section.

    For example, with ``sections=2`` and the default ``min_section_fovs=5``::

        ┌──┬──┬──┐  ┌──┬──┐  ┌──┐                     ┌──┬──┬──┬──┐
        │ 1│ 2│ 3│  │ 4│ 5│  │ 6│                     │ 8│ 9│10│11│
        └──┴──┴──┘  └──┴──┘  └──┘                     ├──┼──┼──┴──┘
                                 ◄── section gap ──►  │12│13│
                                                      └──┴──┘
                   ┌──┐
                   │ 7│
                   └──┘

        mosaic 1   section         FOVs 1-6: FOVs 1-3 and 4-5 join across a
                                   hole of 150 px, and FOV 6 joins FOV 5,
                                   both well under a quarter of the section gap.
        mosaic 2   section         FOVs 8-13.
        mosaic 3   stray section   FOV 7: fewer than 5 FOVs, and 800 px from
                                   the nearest section, more than a quarter
                                   of the 2,150 px section gap.

    The log reports the grouping of each sample, and its margin: the section
    gap over the largest gap bridged inside a section, here 2,150 px over
    150 px, 14.3. Below 2, the sections are hard to tell from the gaps inside
    them, and the log warns. A line of FOVs running between two sections joins
    them, as in any single linkage; the margin shows how close a sample is to
    that.

    To change the grouping:

    - an FOV off the tissue that joined a section: leave it out of ``fovs``;
    - a piece of a section that became a stray section: lower
      ``min_section_fovs`` to at most its number of FOVs;
    - small sections, such as TMA cores: lower ``min_section_fovs``; with
      ``1``, every group counts as a section;
    - with ``sections=1``, all FOVs form one mosaic; the log names the
      largest gap bridged, and the settings to split there.
    """

    path: str | Path
    _: KW_ONLY
    sections: int
    min_section_fovs: int = 5
    fovs: Sequence[int] | None = None
    channels: Sequence[str] | None = None
    coordinate_system: str = "global"
    flip_x: bool = True
    flip_y: bool = False

    def __post_init__(self) -> None:
        if self.fovs is not None:
            object.__setattr__(self, "fovs", tuple(self.fovs))
        if self.channels is not None:
            channels = (self.channels,) if isinstance(self.channels, str) else tuple(self.channels)
            object.__setattr__(self, "channels", channels)
        for name, value in (("sections", self.sections), ("min_section_fovs", self.min_section_fovs)):
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"CosMx {name} must be a positive integer, found {value!r}.")
        _validate_identifier(self.coordinate_system, name="coordinate-system base name")


@dataclass(frozen=True)
class _CosmxChannel:
    channel_id: str
    name: str

    def __post_init__(self) -> None:
        if not self.channel_id:
            raise ValueError("CosMx channel ID must not be empty.")
        if not self.name:
            raise ValueError("CosMx channel name must not be empty.")


@dataclass(frozen=True)
class _CosmxRunMetadata:
    declared_fov_count: int | None
    acquisition_timestamp: str | None
    channels: tuple[_CosmxChannel, ...]
    pixel_size_um: float
    tile_shape: tuple[int, int]
    morphology_dtype: str | None
    instance_labels_dtype: str | None
    compartment_labels_dtype: str | None

    def __post_init__(self) -> None:
        if self.declared_fov_count is not None and self.declared_fov_count < 1:
            raise ValueError(f"Declared CosMx FOV count must be positive, found {self.declared_fov_count}.")
        if self.acquisition_timestamp is not None and (
            not isinstance(self.acquisition_timestamp, str)
            or not self.acquisition_timestamp
            or self.acquisition_timestamp != self.acquisition_timestamp.strip()
        ):
            raise ValueError(
                "CosMx acquisition timestamp must be a non-empty trimmed string or None, "
                f"found {self.acquisition_timestamp!r}."
            )
        if self.morphology_dtype is not None and not self.channels:
            raise ValueError("CosMx run metadata must contain at least one channel.")
        if self.morphology_dtype is None and self.channels:
            raise ValueError("CosMx morphology channels require a morphology dtype.")
        channel_ids = tuple(channel.channel_id for channel in self.channels)
        if len(set(channel_ids)) != len(channel_ids):
            raise ValueError(f"CosMx channel IDs must be unique, found {channel_ids}.")
        if not math.isfinite(self.pixel_size_um) or self.pixel_size_um <= 0:
            raise ValueError(f"CosMx pixel size must be finite and positive, found {self.pixel_size_um}.")
        if len(self.tile_shape) != 2 or any(size <= 0 for size in self.tile_shape):
            raise ValueError(f"CosMx tile shape must contain two positive dimensions, found {self.tile_shape}.")
        if self.morphology_dtype is not None:
            _validate_dtype(self.morphology_dtype, name="morphology")
        for name, dtype in (
            ("instance labels", self.instance_labels_dtype),
            ("compartment labels", self.compartment_labels_dtype),
        ):
            if dtype is not None and _validate_dtype(dtype, name=name).kind != "u":
                raise ValueError(f"CosMx {name} dtype must be unsigned integer, found {dtype}.")


@dataclass(frozen=True)
class _CosmxFovFiles:
    fov: int
    morphology: Path | None = None
    instance_labels: Path | None = None
    compartment_labels: Path | None = None
    transcripts: Path | None = None

    def __post_init__(self) -> None:
        _validate_fov(self.fov)


@dataclass(frozen=True)
class _CosmxFovPosition:
    fov: int
    x_px: int
    y_px: int
    x_mm: float
    y_mm: float

    def __post_init__(self) -> None:
        _validate_fov(self.fov)
        _validate_stage_position(self.x_mm, self.y_mm, fov=self.fov)


@dataclass(frozen=True)
class _CosmxManifest:
    root: Path
    fovs: tuple[_CosmxFovFiles, ...]
    positions: tuple[_CosmxFovPosition, ...]
    run: _CosmxRunMetadata
    diagnostics: tuple[str, ...]
    feature_panel: _FeaturePanelContract | None = None

    def __post_init__(self) -> None:
        fov_ids = self.fov_ids
        if not fov_ids:
            raise ValueError("CosMx manifest must contain at least one FOV.")
        _validate_sorted_unique_fovs(fov_ids, name="manifest FOVs")
        position_fovs = tuple(position.fov for position in self.positions)
        _validate_sorted_unique_fovs(position_fovs, name="position FOVs")
        unknown_position_fovs = set(position_fovs) - set(fov_ids)
        if unknown_position_fovs:
            raise ValueError(f"CosMx positions reference unknown FOVs {sorted(unknown_position_fovs)}.")
        if self.run.declared_fov_count is not None:
            expected_fovs = tuple(range(1, self.run.declared_fov_count + 1))
            if fov_ids != expected_fovs:
                raise ValueError(f"CosMx manifest FOVs must match the declared range {expected_fovs}, found {fov_ids}.")

    @property
    def fov_ids(self) -> tuple[int, ...]:
        return tuple(item.fov for item in self.fovs)

    @property
    def fovs_by_id(self) -> dict[int, _CosmxFovFiles]:
        return {item.fov: item for item in self.fovs}

    @property
    def positions_by_fov(self) -> dict[int, _CosmxFovPosition]:
        return {item.fov: item for item in self.positions}

    def available_fovs(self, product: str) -> tuple[int, ...]:
        if product not in _PRODUCTS:
            raise ValueError(f"Unknown CosMx product {product!r}. Expected one of {_PRODUCTS}.")
        return tuple(item.fov for item in self.fovs if getattr(item, product) is not None)


@dataclass(frozen=True)
class _CosmxMosaicGeometry:
    """Geometry of one mosaic: a section or a stray section of CosMx FOVs.

    The FOVs are one group of :func:`~harpy.io._cosmx._sections._group_fovs`.
    Harpy derives the group from where the tiles lie: it is not a region
    defined in the CosMx software, and a section need not match a tissue
    section exactly. ``fovs``, ``shape`` and ``fov_bounds_px`` follow from the
    tiles.

    Attributes
    ----------
    mosaic
        Mosaic number within the sample, counting from 1.
    origin_x_px, origin_y_px
        Upper-left corner of the mosaic's canvas in the source pixel frame.
    tile_origins
        Mosaic-local ``(y, x)`` origin of each FOV's tile, keyed by FOV
        number. The topmost and leftmost tiles start at zero.
    tile_shape
        Shape ``(height, width)`` shared by all tiles.
    """

    mosaic: int
    origin_x_px: int
    origin_y_px: int
    tile_origins: dict[int, tuple[int, int]]
    tile_shape: tuple[int, int]

    def __post_init__(self) -> None:
        if self.mosaic < 1:
            raise ValueError(f"CosMx mosaic number must be positive, found {self.mosaic}.")
        if not self.tile_origins:
            raise ValueError("CosMx mosaic geometry must contain at least one FOV.")
        _validate_sorted_unique_fovs(self.fovs, name=f"mosaic {self.mosaic} FOVs")
        if len(self.tile_shape) != 2 or any(size <= 0 for size in self.tile_shape):
            raise ValueError(f"CosMx mosaic tile shape must contain two positive dimensions, found {self.tile_shape}.")
        first_pixel = (
            min(y for y, _ in self.tile_origins.values()),
            min(x for _, x in self.tile_origins.values()),
        )
        if first_pixel != (0, 0):
            raise ValueError(f"CosMx mosaic {self.mosaic} tile origins must start at (0, 0), found {first_pixel}.")

    @property
    def fovs(self) -> tuple[int, ...]:
        """Source FOV numbers of the mosaic, sorted."""
        return tuple(sorted(self.tile_origins))

    @property
    def shape(self) -> tuple[int, int]:
        """Mosaic canvas shape as ``(height, width)``."""
        height, width = self.tile_shape
        return (
            max(y for y, _ in self.tile_origins.values()) + height,
            max(x for _, x in self.tile_origins.values()) + width,
        )

    @property
    def fov_bounds_px(self) -> dict[str, dict[str, int]]:
        """Each FOV's half-open mosaic-local pixel bounds, keyed by FOV number as a string."""
        height, width = self.tile_shape
        return {
            str(fov): dict(zip(_FOV_BOUNDS_FIELDS, (y, x, y + height, x + width), strict=True))
            for fov, (y, x) in sorted(self.tile_origins.items())
        }


@dataclass(frozen=True)
class _CosmxPreview:
    """The planned FOV selection and mosaics of one sample, before any payload is read.

    Attributes
    ----------
    manifest
        Discovered files, positions and run metadata of the sample.
    included_fovs
        Sorted FOVs that are read: requested, with a stage position, and with
        a source for every enabled product.
    excluded_fovs
        Sorted FOVs of the manifest that are not read.
    unpositioned_fovs
        Sorted FOVs without a stage position, as they have no morphology TIFF;
        they are always excluded.
    mosaics
        One geometry per group of the grouping, numbered from 1: the sections
        first, then the stray sections.
    diagnostics
        Messages to log at info level, from discovery, selection and grouping.
    sections, min_section_fovs
        The grouping settings; see :func:`~harpy.io._cosmx._sections._group_fovs`.
    warnings
        Messages to log as warnings, from the grouping.
    products
        Products enabled for this read; FOV availability is intersected across
        them.
    """

    manifest: _CosmxManifest
    included_fovs: tuple[int, ...]
    excluded_fovs: tuple[int, ...]
    unpositioned_fovs: tuple[int, ...]
    mosaics: tuple[_CosmxMosaicGeometry, ...]
    diagnostics: tuple[str, ...]
    sections: int
    min_section_fovs: int
    warnings: tuple[str, ...] = ()
    products: tuple[str, ...] = _PRODUCTS

    def __post_init__(self) -> None:
        if not self.products or len(set(self.products)) != len(self.products):
            raise ValueError(f"CosMx preview products must be non-empty and unique, found {self.products}.")
        unknown_products = set(self.products) - set(_PRODUCTS)
        if unknown_products:
            raise ValueError(
                f"Unknown CosMx preview products {sorted(unknown_products)}; expected a subset of {_PRODUCTS}."
            )
        for name, value in (("sections", self.sections), ("min_section_fovs", self.min_section_fovs)):
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"CosMx {name} must be a positive integer, found {value!r}.")
        _validate_sorted_unique_fovs(self.included_fovs, name="included FOVs")
        _validate_sorted_unique_fovs(self.excluded_fovs, name="excluded FOVs")
        _validate_sorted_unique_fovs(self.unpositioned_fovs, name="unpositioned FOVs")

        manifest_fovs = set(self.manifest.fov_ids)
        included = set(self.included_fovs)
        excluded = set(self.excluded_fovs)
        if included & excluded or included | excluded != manifest_fovs:
            raise ValueError("CosMx included and excluded FOVs must form a disjoint partition of the manifest.")

        positioned = set(self.manifest.positions_by_fov)
        expected_unpositioned = manifest_fovs - positioned
        if set(self.unpositioned_fovs) != expected_unpositioned:
            raise ValueError(
                f"CosMx unpositioned FOVs must be {sorted(expected_unpositioned)}, found {self.unpositioned_fovs}."
            )
        if not included <= positioned:
            raise ValueError(
                f"CosMx included FOVs must have positions, found unpositioned {sorted(included - positioned)}."
            )

        mosaic_ids = tuple(mosaic.mosaic for mosaic in self.mosaics)
        if mosaic_ids != tuple(range(1, len(self.mosaics) + 1)):
            raise ValueError(f"CosMx mosaic numbers must be consecutive from 1, found {mosaic_ids}.")
        mosaic_fovs = tuple(fov for mosaic in self.mosaics for fov in mosaic.fovs)
        if len(set(mosaic_fovs)) != len(mosaic_fovs) or set(mosaic_fovs) != included:
            raise ValueError("Every included CosMx FOV must belong to exactly one mosaic.")
        _validate_section_mosaics(self.mosaics, sections=self.sections, min_section_fovs=self.min_section_fovs)
        _validate_preview_mosaics(self.manifest, self.mosaics, products=self.products)

    @property
    def estimated_image_nbytes(self) -> int:
        """Estimated bytes for dense mosaics containing every image channel."""
        if _MORPHOLOGY_PRODUCT not in self.products:
            return 0
        dtype = self.manifest.run.morphology_dtype
        assert dtype is not None
        return self._mosaic_pixel_count * len(self.manifest.run.channels) * np.dtype(dtype).itemsize

    @property
    def estimated_instance_labels_nbytes(self) -> int:
        """Estimated bytes for dense ``uint32`` instance-label mosaics."""
        if _INSTANCE_LABELS_PRODUCT not in self.products:
            return 0
        return self._mosaic_pixel_count * _INSTANCE_ID_DTYPE.itemsize

    @property
    def estimated_compartment_labels_nbytes(self) -> int:
        """Estimated bytes for dense compartment-label mosaics."""
        if not self.mosaics or _COMPARTMENT_LABELS_PRODUCT not in self.products:
            return 0
        dtype = self.manifest.run.compartment_labels_dtype
        assert dtype is not None
        return self._mosaic_pixel_count * np.dtype(dtype).itemsize

    @property
    def _mosaic_pixel_count(self) -> int:
        return sum(mosaic.shape[0] * mosaic.shape[1] for mosaic in self.mosaics)


@dataclass(frozen=True)
class _MorphologyPosition:
    fov: int
    x_mm: float
    y_mm: float

    def __post_init__(self) -> None:
        _validate_fov(self.fov)
        _validate_stage_position(self.x_mm, self.y_mm, fov=self.fov)


def _validate_dtype(dtype: str, *, name: str) -> np.dtype:
    try:
        return np.dtype(dtype)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid CosMx {name} dtype {dtype!r}.") from error


def _validate_fov(fov: int) -> None:
    if fov < 1:
        raise ValueError(f"CosMx FOV number must be positive, found {fov}.")


def _validate_sorted_unique_fovs(fovs: tuple[int, ...], *, name: str) -> None:
    if tuple(sorted(fovs)) != fovs or len(set(fovs)) != len(fovs):
        raise ValueError(f"CosMx {name} must be sorted and unique, found {fovs}.")
    for fov in fovs:
        _validate_fov(fov)


def _validate_section_mosaics(
    mosaics: tuple[_CosmxMosaicGeometry, ...],
    *,
    sections: int,
    min_section_fovs: int,
) -> None:
    """Check the numbering of sections and stray sections.

    Mosaics 1 to ``sections`` are the sections, and the mosaics after them the
    stray sections. With ``sections`` of 2 or more, the sections have at least
    ``min_section_fovs`` FOVs each, and the stray sections fewer. With
    ``sections=1``, one mosaic holds all FOVs. Without FOVs, there are no
    mosaics.
    """
    if not mosaics:
        return
    if sections == 1:
        if len(mosaics) != 1:
            raise ValueError(f"CosMx preview with sections=1 must have one mosaic, found {len(mosaics)}.")
        return
    if len(mosaics) < sections:
        raise ValueError(
            f"CosMx preview with sections={sections} must have at least {sections} mosaics, found {len(mosaics)}."
        )
    small_sections = [mosaic.mosaic for mosaic in mosaics[:sections] if len(mosaic.fovs) < min_section_fovs]
    if small_sections:
        raise ValueError(
            f"CosMx mosaics {small_sections} are sections, numbered up to sections={sections}, but have fewer "
            f"than min_section_fovs={min_section_fovs} FOVs."
        )
    large_strays = [mosaic.mosaic for mosaic in mosaics[sections:] if len(mosaic.fovs) >= min_section_fovs]
    if large_strays:
        raise ValueError(
            f"CosMx mosaics {large_strays} are stray sections, numbered after sections={sections}, but have "
            f"min_section_fovs={min_section_fovs} FOVs or more."
        )


def _validate_preview_mosaics(
    manifest: _CosmxManifest,
    mosaics: tuple[_CosmxMosaicGeometry, ...],
    *,
    products: tuple[str, ...] = _PRODUCTS,
) -> None:
    """Validate mosaic sources and geometry against the manifest.

    FOV rectangles may share an edge or meet at a corner: either case has zero
    intersection area and does not create conflicting raster pixels. FOVs may
    also be separated by uncovered gaps within a mosaic. An intersection with
    positive extent along both x and y is rejected because the reader has no
    image-blending or label-conflict policy.

    Edge contact is allowed because its overlap width is zero::

        ┌────────┐┌────────┐
        │ FOV 1  ││ FOV 2  │
        └────────┘└────────┘
                 ↑ overlap width = 0

    Positive-area overlap is rejected::

        ┌────────┐
        │ FOV 1  │
        │    ┌───┼────┐
        └────┼───┘    │
             │ FOV 2  │
             └────────┘
    """
    positions = manifest.positions_by_fov
    fovs_by_id = manifest.fovs_by_id
    tile_height, tile_width = manifest.run.tile_shape

    if mosaics and _INSTANCE_LABELS_PRODUCT in products:
        instance_labels_dtype = manifest.run.instance_labels_dtype
        if instance_labels_dtype is None:
            raise ValueError("CosMx preview mosaics require an instance-label dtype when instance labels are enabled.")
        # Reserve one complete source-dtype ID range per FOV:
        # global_id = (fov - 1) * number_of_source_dtype_values + local_id.
        # Validate against the full manifest so IDs remain stable across subsets.
        _validate_instance_id_encoding(instance_labels_dtype, max(manifest.fov_ids))
    if (
        mosaics
        and _MORPHOLOGY_PRODUCT in products
        and (manifest.run.morphology_dtype is None or not manifest.run.channels)
    ):
        raise ValueError("CosMx preview mosaics require morphology dtype and channels when morphology is enabled.")
    if mosaics and _COMPARTMENT_LABELS_PRODUCT in products and manifest.run.compartment_labels_dtype is None:
        raise ValueError("CosMx preview mosaics require a compartment-label dtype when compartment labels are enabled.")

    for mosaic in mosaics:
        for product in products:
            missing_sources = [fov for fov in mosaic.fovs if getattr(fovs_by_id[fov], product) is None]
            if missing_sources:
                raise ValueError(f"CosMx mosaic {mosaic.mosaic} FOVs have no {product} sources: {missing_sources}.")

        if mosaic.tile_shape != manifest.run.tile_shape:
            raise ValueError(
                f"CosMx mosaic {mosaic.mosaic} tile shape must be {manifest.run.tile_shape}, found {mosaic.tile_shape}."
            )
        # The geometry requires its tile origins to start at (0, 0), so matching
        # every tile to its source position also fixes the mosaic origin.
        for fov in mosaic.fovs:
            expected = (positions[fov].y_px - mosaic.origin_y_px, positions[fov].x_px - mosaic.origin_x_px)
            if mosaic.tile_origins[fov] != expected:
                raise ValueError(
                    f"CosMx mosaic {mosaic.mosaic} tile origin of FOV {fov} must be {expected}, "
                    f"found {mosaic.tile_origins[fov]}."
                )

        for index, left in enumerate(mosaic.fovs):
            left_position = positions[left]
            for right in mosaic.fovs[index + 1 :]:
                right_position = positions[right]
                overlap_x0 = max(left_position.x_px, right_position.x_px)
                overlap_x1 = min(left_position.x_px + tile_width, right_position.x_px + tile_width)
                overlap_y0 = max(left_position.y_px, right_position.y_px)
                overlap_y1 = min(left_position.y_px + tile_height, right_position.y_px + tile_height)
                # A zero extent means allowed edge or corner contact. Only an
                # intersection that is positive along both axes covers pixels.
                if overlap_x1 > overlap_x0 and overlap_y1 > overlap_y0:
                    raise ValueError(
                        f"CosMx mosaic {mosaic.mosaic} has positive-area overlap between FOVs {left} and {right}: "
                        f"x=[{overlap_x0}, {overlap_x1}), y=[{overlap_y0}, {overlap_y1})."
                    )


def _validate_instance_id_encoding(source_dtype: str, max_fov: int) -> None:
    """Validate that FOV-local instance IDs can be encoded safely as ``uint32``.

    A later ingestion step will map each nonzero local instance ID using::

        global_id = (fov - 1) * number_of_source_dtype_values + local_id

    Here, ``number_of_source_dtype_values`` is the size of the complete value
    range representable by the unsigned source dtype (for example, 65,536 for
    ``uint16``). This reserves a non-overlapping ID range for every FOV while
    keeping zero as background.

    This function checks the encoding from dtype metadata and the maximum FOV
    number only. It neither reads label pixels nor performs the remapping.

    Parameters
    ----------
    source_dtype
        Dtype of the FOV-local instance-label rasters. It must be an unsigned
        integer dtype.
    max_fov
        Largest FOV number that the encoding must support. It must be positive
        and should cover the complete manifest rather than a selected subset.

    Raises
    ------
    ValueError
        If the source dtype is not unsigned, ``max_fov`` is not positive, or
        the largest possible encoded ID does not fit in ``uint32``.
    """
    source = np.dtype(source_dtype)
    base = _instance_id_base(source)
    if max_fov < 1:
        raise ValueError(f"Maximum CosMx FOV number must be positive, found {max_fov}.")
    max_global_id = (max_fov - 1) * base + (base - 1)
    if max_global_id > np.iinfo(_INSTANCE_ID_DTYPE).max:
        raise ValueError(
            f"CosMx instance-ID encoding requires maximum ID {max_global_id}, which does not fit in uint32."
        )


def _instance_id_base(source_dtype: str | np.dtype) -> int:
    """Return the complete value-range size reserved for each FOV's IDs."""
    source = np.dtype(source_dtype)
    if source.kind != "u":
        raise ValueError(f"CosMx instance labels must use an unsigned integer dtype, found {source.name}.")
    return 1 << (source.itemsize * 8)


def _validate_stage_position(x_mm: float, y_mm: float, *, fov: int) -> None:
    if not math.isfinite(x_mm) or not math.isfinite(y_mm):
        raise ValueError(f"CosMx stage position for FOV {fov} must be finite, found {(x_mm, y_mm)}.")


def _validate_identifier(value: object, *, name: str) -> None:
    """Require an exact identifier accepted by Harpy and SpatialData tooling."""
    if not isinstance(value, str) or _IDENTIFIER_RE.fullmatch(value) is None:
        raise ValueError(f"CosMx {name} must match {_IDENTIFIER_RE.pattern!r}, found {value!r}.")

"""Find the coordinate systems with Harpy metadata, the one of an element, and its pixel size."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from numbers import Real
from typing import Any

import numpy as np
import pandas as pd
from spatialdata import SpatialData
from spatialdata.transformations import get_transformation

from harpy.metadata._registry import _COORDINATE_SYSTEMS_METADATA_KEY, _HARPY_METADATA_KEY, _MICRONS_PER_UNIT_KEY

# The name of the index of get_coordinate_system_metadata.
_INDEX_NAME = "coordinate_system"


def get_coordinate_system_metadata(sdata: SpatialData) -> pd.DataFrame:
    """Return the Harpy metadata of the coordinate systems of ``sdata``, one row per coordinate system.

    Readers record this metadata in ``sdata.attrs["harpy"]["coordinate_systems"]``;
    :func:`harpy.io.cosmx` records one coordinate system per mosaic. Find the
    coordinate system of an element with :func:`harpy.get_element_coordinate_system`.

    Parameters
    ----------
    sdata
        SpatialData object.

    Returns
    -------
    pandas.DataFrame
        Indexed by coordinate system, ``coordinate_system``, with one column
        per field of the metadata, in the order the fields first occur, as
        their writer documents them, such as :func:`harpy.io.cosmx`. A field
        that a coordinate system's metadata lacks is missing, and nested values
        are copies of those in ``sdata.attrs``. Without coordinate systems with
        Harpy metadata, the DataFrame is empty.

    Raises
    ------
    ValueError
        If ``sdata.attrs["harpy"]``, its ``coordinate_systems``, or the metadata
        of a coordinate system is present but not a mapping.

    Examples
    --------
    The mosaic, sample and pixel size of the labels that a table annotates:

    .. code-block:: python

        # Labels segmented on a crop of the morphology image of mosaic 1 of sample s1.
        metadata = hp.get_coordinate_system_metadata(sdata)
        coordinate_system = hp.get_element_coordinate_system(sdata, "cellpose_labels")  # "s1_global_1"
        metadata.loc[coordinate_system, ["sample_id", "mosaic", "microns_per_unit"]]
        # sample_id               s1
        # mosaic                   1
        # microns_per_unit    0.1203
    """
    records = _coordinate_system_records(sdata)
    rows = [deepcopy(dict(record)) for record in records.values()]
    return pd.DataFrame(
        rows,
        index=pd.Index(list(records), name=_INDEX_NAME, dtype=object),
        columns=list(dict.fromkeys(key for row in rows for key in row)),
    )


def get_element_coordinate_system(sdata: SpatialData, element_name: str) -> str | None:
    """Return the coordinate system with Harpy metadata that an element lies in.

    A reader records metadata for the coordinate systems it writes, such as
    one per CosMx mosaic, in ``sdata.attrs["harpy"]["coordinate_systems"]``;
    see :func:`harpy.get_coordinate_system_metadata`. The coordinate system
    of an element is the one with Harpy metadata to which it has a
    transformation. Harpy's functions copy the transformations of an element
    to the elements they derive from it, so a segmentation of a morphology
    image, also of a crop of it, lies in the image's coordinate system, without
    metadata of its own::

        image   s1_morphology_image_mosaic_1   {"s1_global_1": Identity()}
        labels  cellpose_labels                {"s1_global_1": Translation(...)}
            -> "s1_global_1", for both

    Parameters
    ----------
    sdata
        SpatialData object with the element.
    element_name
        Name of an image, labels, points or shapes element of ``sdata``.

    Returns
    -------
    str or None
        The coordinate system with Harpy metadata to which the element has a
        transformation, or ``None`` if it has none. Transformations to
        coordinate systems without Harpy metadata, such as one added to align
        samples, are ignored.

    Raises
    ------
    ValueError
        If ``element_name`` is a table, which has no transformations, or not an
        element of ``sdata``; or if the element has transformations to two or
        more coordinate systems with Harpy metadata. It checks only what
        concerns this element; validate the whole store with
        :func:`harpy.validate_coordinate_system_metadata`.

    Examples
    --------
    The mosaic of a table's labels, and the images of that mosaic, found
    without parsing element names:

    .. code-block:: python

        # Labels segmented on a crop of the morphology image of mosaic 1 of sample s1.
        coordinate_system = hp.get_element_coordinate_system(sdata, "cellpose_labels")  # "s1_global_1"
        hp.get_coordinate_system_metadata(sdata).loc[coordinate_system, "mosaic"]  # 1
        # The images of that mosaic: its morphology image, and any copy derived from it.
        [name for name in sdata.images if hp.get_element_coordinate_system(sdata, name) == coordinate_system]
        # ["s1_morphology_image_mosaic_1", "s1_morphology_image_mosaic_1_normalized"]
    """
    if element_name in sdata.tables:
        raise ValueError(
            f"{element_name!r} is a table, which has no transformations. Look up the labels elements that it "
            "annotates, its regions, instead."
        )
    if element_name not in sdata:
        raise ValueError(f"{element_name!r} is not an element of sdata.")
    records = _coordinate_system_records(sdata)
    matches = sorted(set(get_transformation(sdata[element_name], get_all=True)) & set(records))
    if len(matches) > 1:
        raise ValueError(
            f"Element {element_name!r} has transformations to several coordinate systems with Harpy metadata, "
            f"{matches}, so it is ambiguous which one describes it. Keep its transformation to only one of them; "
            "to align elements across them, use a coordinate system without Harpy metadata."
        )
    return matches[0] if matches else None


def get_element_microns_per_pixel(sdata: SpatialData, element_name: str) -> dict[str, float]:
    """Return the pixel size of an element in micrometers, along y and x.

    The record of the element's coordinate system, the one that
    :func:`harpy.get_element_coordinate_system` returns, holds
    ``microns_per_unit``, the micrometers per unit of that coordinate system.
    The element's transformation to it gives the units per pixel, and their
    product is the pixel size. It differs from ``microns_per_unit`` for an
    element that is not on the coordinate system's pixel grid, such as labels
    at 1 µm per pixel in a coordinate system in pixels of 0.172 µm::

        labels  s1_cell_labels   {"s1": Scale([5.814, 5.814])}
        record  "s1"             {"microns_per_unit": 0.172, ...}
            -> {"y": 1.0, "x": 1.0}

    Parameters
    ----------
    sdata
        SpatialData object with the element.
    element_name
        Name of an image, labels, points or shapes element of ``sdata``. For
        points and shapes, a pixel is a unit of their coordinates.

    Returns
    -------
    dict[str, float]
        The micrometers per pixel along ``"y"`` and ``"x"``, of the
        full-resolution scale of a multiscale element. A rotation in the
        transformation does not change them.

    Raises
    ------
    ValueError
        If the element has no transformation to a coordinate system with Harpy
        metadata, or that metadata has no positive, finite
        ``microns_per_unit``; and in the cases that
        :func:`harpy.get_element_coordinate_system` raises.

    Examples
    --------
    .. code-block:: python

        hp.get_element_microns_per_pixel(sdata, "s1_cell_labels")  # {"y": 1.0, "x": 1.0}
    """
    coordinate_system = get_element_coordinate_system(sdata, element_name)
    if coordinate_system is None:
        raise ValueError(
            f"Element {element_name!r} has no transformation to a coordinate system with Harpy metadata, so its "
            "pixel size is unknown. Give it the transformations of the element it was derived from, or a "
            f"transformation to a coordinate system whose Harpy metadata records {_MICRONS_PER_UNIT_KEY!r}."
        )
    microns_per_unit = _coordinate_system_records(sdata)[coordinate_system].get(_MICRONS_PER_UNIT_KEY)
    if (
        isinstance(microns_per_unit, bool)
        or not isinstance(microns_per_unit, Real)
        or not np.isfinite(microns_per_unit)
        or microns_per_unit <= 0
    ):
        raise ValueError(
            f"The Harpy metadata of coordinate system {coordinate_system!r}, to which element {element_name!r} has "
            f"a transformation, holds {_MICRONS_PER_UNIT_KEY!r} {microns_per_unit!r}, but the pixel size needs a "
            f"positive, finite number. Record it in sdata.attrs[{_HARPY_METADATA_KEY!r}]"
            f"[{_COORDINATE_SYSTEMS_METADATA_KEY!r}][{coordinate_system!r}][{_MICRONS_PER_UNIT_KEY!r}]."
        )
    matrix = get_transformation(sdata[element_name], to_coordinate_system=coordinate_system).to_affine_matrix(
        input_axes=("x", "y"), output_axes=("x", "y")
    )
    # Column j of the linear part is the step in the coordinate system of one pixel along axis j of
    # the element; its length is the units per pixel along that axis, also under a rotation.
    units_per_pixel_x, units_per_pixel_y = np.linalg.norm(matrix[:2, :2], axis=0)
    return {"y": float(microns_per_unit * units_per_pixel_y), "x": float(microns_per_unit * units_per_pixel_x)}


def validate_coordinate_system_metadata(sdata: SpatialData) -> None:
    """Validate the Harpy metadata of the coordinate systems of ``sdata``, without modifying it.

    A reader records metadata for the coordinate systems it writes, such as
    one per CosMx mosaic, in ``sdata.attrs["harpy"]["coordinate_systems"]``.
    Whoever writes it, the metadata follows these rules:

    1. ``sdata.attrs["harpy"]["coordinate_systems"]`` maps names of
       coordinate systems to mappings of their fields.
    2. Every coordinate system with Harpy metadata exists in ``sdata``: some
       element has a transformation to it. Renaming the coordinate system, or
       deleting its last element, leaves metadata that describes nothing.
    3. Every image, labels, points and shapes element, read or derived, has
       transformations to at most one coordinate system with Harpy metadata,
       which :func:`harpy.get_element_coordinate_system` then returns. To
       align elements across such coordinate systems, use a coordinate system
       without Harpy metadata.

    The fields of the metadata belong to its writer, which validates them:
    :func:`harpy.io.validate_cosmx_store` calls this function, then checks the
    fields that :func:`harpy.io.cosmx` writes. One field has a meaning that
    Harpy defines: a record that gives a pixel size records it as
    ``microns_per_unit``, the micrometers per unit of its coordinate system,
    which :func:`harpy.get_element_microns_per_pixel` reads. Without Harpy
    metadata of coordinate systems, ``sdata`` is valid.

    Parameters
    ----------
    sdata
        SpatialData object, in memory or backed.

    Raises
    ------
    ValueError
        If a rule is broken. The message names the coordinate systems or
        elements that break it, and how to fix them.

    Examples
    --------
    .. code-block:: python

        hp.validate_coordinate_system_metadata(sdata)
    """
    records = _coordinate_system_records(sdata)
    if not records:
        return
    existing_coordinate_systems = set(sdata.coordinate_systems)
    stale = [name for name in records if name not in existing_coordinate_systems]
    if stale:
        paths = ", ".join(f"{_HARPY_METADATA_KEY}.{_COORDINATE_SYSTEMS_METADATA_KEY}[{name!r}]" for name in stale)
        raise ValueError(
            f"Harpy metadata {paths} records coordinate system {', '.join(repr(name) for name in stale)}, to which "
            "no element of sdata has a transformation. Restore its elements, rename the coordinate system back, "
            "or remove its metadata."
        )
    ambiguous = {}
    for _, element_name, element in sdata.gen_spatial_elements():
        matches = sorted(set(get_transformation(element, get_all=True)) & set(records))
        if len(matches) > 1:
            ambiguous[element_name] = matches
    if ambiguous:
        described = "; ".join(f"{name!r} to {matches}" for name, matches in ambiguous.items())
        raise ValueError(
            f"Elements have transformations to several coordinate systems with Harpy metadata: {described}. Keep "
            "each element's transformation to only one of them; to align elements across them, use a coordinate "
            "system without Harpy metadata."
        )


def _coordinate_system_records(sdata: SpatialData) -> Mapping[str, Any]:
    """Return ``sdata.attrs["harpy"]["coordinate_systems"]``, or an empty mapping if it is absent.

    Raises
    ------
    ValueError
        If ``sdata.attrs["harpy"]``, its ``coordinate_systems``, or the metadata of a coordinate system is
        present but not a mapping.
    """
    harpy_metadata = sdata.attrs.get(_HARPY_METADATA_KEY)
    if harpy_metadata is None:
        return {}
    if not isinstance(harpy_metadata, Mapping):
        raise ValueError(f"SpatialData attribute {_HARPY_METADATA_KEY!r} must be a mapping.")
    records = harpy_metadata.get(_COORDINATE_SYSTEMS_METADATA_KEY)
    if records is None:
        return {}
    if not isinstance(records, Mapping):
        raise ValueError(
            f"SpatialData attribute '{_HARPY_METADATA_KEY}.{_COORDINATE_SYSTEMS_METADATA_KEY}' must be a mapping."
        )
    for name, record in records.items():
        if not isinstance(record, Mapping):
            raise ValueError(
                f"SpatialData attribute '{_HARPY_METADATA_KEY}.{_COORDINATE_SYSTEMS_METADATA_KEY}' must map each "
                f"coordinate system to a mapping, found {type(record).__name__} for {name!r}."
            )
    return records

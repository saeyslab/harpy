"""Shared, validated spatial bounds independent of a particular Harpy operation."""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True, kw_only=True)
class SpatialBounds:
    """Axis-aligned spatial bounds with named x/y and optional z intervals.

    Parameters
    ----------
    x
        ``(xmin, xmax)`` bounds for the x axis.
    y
        ``(ymin, ymax)`` bounds for the y axis.
    z
        Optional ``(zmin, zmax)`` bounds. None leaves z unrestricted.

    Notes
    -----
    The x and y axes are required; all axes must be supplied by keyword.
    Construction validates that each supplied axis has two finite bounds with
    minimum strictly less than maximum. Bounds are normalized to immutable
    float tuples, so changing an input list cannot change the bounds later.

    This type describes coordinate bounds, not integer raster slices. The
    consuming function defines their coordinate system and boundary behavior.
    :func:`harpy.qc.summarize_points` applies all bounds in
    ``to_coordinate_system`` units, after the full coordinate transformation,
    with minima included and maxima excluded. Its output grid remains XY, even
    when z bounds restrict which points are counted.

    The ``crd`` parameter of other Harpy functions, such as
    :func:`harpy.im.segment`, :func:`harpy.pl.plot_sdata` and
    :func:`harpy.io.read_transcripts`, accepts this type too, as well as a
    tuple ``(xmin, xmax, ymin, ymax)``. These functions apply the x and y
    bounds only and reject z bounds; their docstrings describe how they apply
    the bounds.

    Examples
    --------
    >>> bounds = SpatialBounds(x=(0, 1000), y=(200, 800))
    >>> bounds.as_tuple()
    (0.0, 1000.0, 200.0, 800.0)
    >>> SpatialBounds(x=(0, 1000), y=(200, 800), z=(9, 11)).as_tuple()
    (0.0, 1000.0, 200.0, 800.0, 9.0, 11.0)
    """

    x: tuple[float, float]
    y: tuple[float, float]
    z: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        for axis in ("x", "y", "z"):
            bounds = getattr(self, axis)
            if axis == "z" and bounds is None:
                continue
            message = f"Spatial bounds for axis {axis!r} must be two finite numbers with minimum < maximum."
            if isinstance(bounds, (str, bytes)):
                raise ValueError(message)
            try:
                lower, upper = bounds
                lower, upper = float(lower), float(upper)
            except (TypeError, ValueError, OverflowError) as e:
                raise ValueError(message) from e
            if not isfinite(lower) or not isfinite(upper) or lower >= upper:
                raise ValueError(message)
            object.__setattr__(self, axis, (lower, upper))

    def as_tuple(self) -> tuple[float, ...]:
        """Return ``(xmin, xmax, ymin, ymax)`` with ``zmin, zmax`` appended when present."""
        return (*self.x, *self.y, *(self.z if self.z is not None else ()))


def _normalize_spatial_bounds(crd: SpatialBounds | tuple[float, ...] | None) -> SpatialBounds | None:
    """Normalize four/six-value extents to validated, named axis bounds."""
    if crd is None:
        return None
    if isinstance(crd, SpatialBounds):
        return crd
    try:
        if isinstance(crd, (str, bytes)):
            raise ValueError("String extents are not supported.")
        values = tuple(crd)
        if len(values) not in (4, 6):
            raise ValueError("Expected four XY bounds or six XYZ bounds.")
        return SpatialBounds(x=values[:2], y=values[2:4], z=values[4:] if len(values) == 6 else None)
    except (TypeError, ValueError) as e:
        raise ValueError(f"Invalid crd: expected SpatialBounds or (xmin, xmax, ymin, ymax[, zmin, zmax]). {e}") from e


def _normalize_xy_spatial_bounds(crd: SpatialBounds | tuple[float, ...] | None, function: str) -> SpatialBounds | None:
    """Normalize `crd` as `_normalize_spatial_bounds` does, for a function that applies x and y bounds only.

    Raises a `ValueError` if `crd` has z bounds, rather than ignoring them.
    """
    bounds = _normalize_spatial_bounds(crd)
    if bounds is not None and bounds.z is not None:
        raise ValueError(
            f"crd has z bounds {bounds.z[0]:g}..{bounds.z[1]:g}, but {function} applies x and y bounds only. Leave "
            f"out z, for example hp.SpatialBounds(x={bounds.x}, y={bounds.y})."
        )
    return bounds


def _xy_crd_tuple(
    crd: SpatialBounds | tuple[float, ...] | None, function: str
) -> tuple[float, float, float, float] | None:
    """Return `crd` as a validated tuple `(xmin, xmax, ymin, ymax)`, for a function that indexes into the bounds.

    Accepts the same input as `_normalize_xy_spatial_bounds`, and raises for the same reasons.
    """
    bounds = _normalize_xy_spatial_bounds(crd, function=function)
    return None if bounds is None else bounds.as_tuple()

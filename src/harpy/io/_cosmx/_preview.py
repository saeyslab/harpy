from __future__ import annotations

from harpy.io._cosmx._models import (
    _PRODUCTS,
    _CosmxFovPosition,
    _CosmxManifest,
    _CosmxMosaicGeometry,
    _CosmxPreview,
)
from harpy.io._cosmx._sections import _group_fovs


def _preview_cosmx(
    manifest: _CosmxManifest,
    *,
    fovs: tuple[int, ...] | list[int] | set[int] | None = None,
    products: tuple[str, ...] = _PRODUCTS,
    sections: int,
    min_section_fovs: int = 5,
) -> _CosmxPreview:
    """Select usable FOVs and group them into sections, one mosaic each.

    A FOV is included only when it was requested, has a known morphology
    position, and has source files for every enabled product. The included FOVs
    are grouped into ``sections`` sections, and stray sections, by
    :func:`~harpy.io._cosmx._sections._group_fovs`; each group becomes one
    mosaic, in the grouping's order. The function also records excluded and
    unpositioned FOVs, and collects the diagnostics and warnings of the
    selection and the grouping. The returned preview calculates aggregate
    raster-size estimates from its mosaic geometries and validates that the
    planned instance-ID encoding fits in ``uint32``. No raster pixels or
    transcript contents are loaded.

    Parameters
    ----------
    manifest
        Discovered files, positions, and validated run metadata.
    fovs
        Optional requested FOV subset. By default, all manifest FOVs are
        requested. IDs absent from the manifest raise; known requested FOVs
        that lack a position or an enabled-product source are excluded from the
        returned common selection.
    products
        Non-empty subset of products enabled for this read. FOV availability
        is intersected only across this subset.
    sections
        Number of tissue sections of the included FOVs, at least 1.
    min_section_fovs
        Smallest number of FOVs of a section, at least 1.

    Returns
    -------
    _CosmxPreview
        The validated FOV selection, mosaic geometries, aggregate size
        estimates, diagnostics and warnings.

    Raises
    ------
    ValueError
        If a requested FOV ID is absent from the manifest, if the included FOVs
        cannot be grouped into ``sections`` sections, or if the planned raster
        outputs and instance-ID encoding cannot be represented consistently.
        An empty common selection is represented by an empty preview; the
        public reader is responsible for rejecting it.
    """
    all_fovs = set(manifest.fov_ids)
    requested = all_fovs if fovs is None else {int(fov) for fov in fovs}
    unknown = requested - all_fovs
    if unknown:
        raise ValueError(f"Requested FOVs are not present in the manifest: {sorted(unknown)}")

    products = tuple(products)
    if not products or len(set(products)) != len(products):
        raise ValueError(f"CosMx preview products must be non-empty and unique, found {products}.")
    unknown_products = set(products) - set(_PRODUCTS)
    if unknown_products:
        raise ValueError(
            f"Unknown CosMx preview products {sorted(unknown_products)}; expected a subset of {_PRODUCTS}."
        )

    positions_by_fov = manifest.positions_by_fov
    positioned = set(positions_by_fov)
    # A usable FOV must be positioned and have a source for every enabled product.
    common = set(positioned)
    for product in products:
        common &= set(manifest.available_fovs(product))
    included = tuple(sorted(requested & common))
    excluded = tuple(sorted(all_fovs - set(included)))
    unpositioned = tuple(sorted(all_fovs - positioned))

    selected_positions = {fov: positions_by_fov[fov] for fov in included}
    tile_shape = manifest.run.tile_shape
    grouping = _group_fovs(
        selected_positions,
        tile_shape=tile_shape,
        sections=sections,
        min_section_fovs=min_section_fovs,
    )
    mosaics = tuple(
        _mosaic_geometry(mosaic, {fov: selected_positions[fov] for fov in group}, tile_shape=tile_shape)
        for mosaic, group in enumerate(grouping.groups, start=1)
    )
    diagnostics = [*manifest.diagnostics, *grouping.diagnostics]
    if excluded:
        diagnostics.append(
            f"Selected {len(included)} common positioned FOV(s); excluded FOVs {list(excluded)} without reading "
            "transcript contents."
        )

    return _CosmxPreview(
        manifest=manifest,
        included_fovs=included,
        excluded_fovs=excluded,
        unpositioned_fovs=unpositioned,
        mosaics=mosaics,
        diagnostics=tuple(diagnostics),
        sections=sections,
        min_section_fovs=min_section_fovs,
        warnings=grouping.warnings,
        products=products,
    )


def _mosaic_geometry(
    mosaic: int,
    positions: dict[int, _CosmxFovPosition],
    *,
    tile_shape: tuple[int, int],
) -> _CosmxMosaicGeometry:
    """Place FOVs on one canvas whose upper-left corner is their bounding corner."""
    origin_x = min(position.x_px for position in positions.values())
    origin_y = min(position.y_px for position in positions.values())
    return _CosmxMosaicGeometry(
        mosaic=mosaic,
        origin_x_px=origin_x,
        origin_y_px=origin_y,
        tile_origins={fov: (position.y_px - origin_y, position.x_px - origin_x) for fov, position in positions.items()},
        tile_shape=tile_shape,
    )

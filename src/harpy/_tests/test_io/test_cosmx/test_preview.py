from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from harpy.io._cosmx._discovery import _discover_cosmx
from harpy.io._cosmx._preview import _preview_cosmx

# The fixture's FOVs are 8 x 8 px tiles: FOVs 1 and 2 touch, and FOV 3 lies 40 px from FOV 2. With
# min_section_fovs=1, every group counts, so sections=2 cuts FOV 3 off.


@pytest.mark.parametrize(
    ("x_px", "y_px"),
    [
        pytest.param(8, 0, id="edge-contact"),
        pytest.param(8, 8, id="corner-contact"),
        pytest.param(9, 0, id="one-pixel-gap"),
    ],
)
def test_preview_accepts_non_overlapping_fov_relationships(decoded_cosmx_path: Path, x_px: int, y_px: int) -> None:
    manifest = _discover_cosmx(decoded_cosmx_path)
    positions = tuple(
        replace(position, x_px=x_px, y_px=y_px) if position.fov == 2 else position for position in manifest.positions
    )

    preview = _preview_cosmx(replace(manifest, positions=positions), sections=2, min_section_fovs=1)

    # FOVs that touch at a corner, or lie a pixel apart, are close: FOVs 1 and 2 form one section.
    assert tuple(mosaic.fovs for mosaic in preview.mosaics) == ((1, 2), (3,))


def test_preview_rejects_positive_area_fov_overlap(decoded_cosmx_path: Path) -> None:
    manifest = _discover_cosmx(decoded_cosmx_path)
    positions = tuple(
        replace(position, x_px=7, y_px=0) if position.fov == 2 else position for position in manifest.positions
    )

    with pytest.raises(ValueError, match=r"overlap between FOVs 1 and 2.*x=\[7, 8\)"):
        _preview_cosmx(replace(manifest, positions=positions), sections=2, min_section_fovs=1)


def test_preview_selects_common_positioned_fovs(decoded_cosmx_path: Path) -> None:
    preview = _preview_cosmx(_discover_cosmx(decoded_cosmx_path), sections=2, min_section_fovs=1)

    assert preview.included_fovs == (1, 2, 3)
    assert preview.excluded_fovs == (4,)
    assert preview.unpositioned_fovs == (4,)
    assert [mosaic.fovs for mosaic in preview.mosaics] == [(1, 2), (3,)]
    assert [mosaic.shape for mosaic in preview.mosaics] == [(8, 16), (8, 8)]
    pixels = 8 * 16 + 8 * 8
    assert preview.estimated_image_nbytes == pixels * 5 * np.dtype(np.uint16).itemsize
    assert preview.estimated_instance_labels_nbytes == pixels * np.dtype(np.uint32).itemsize
    assert preview.estimated_compartment_labels_nbytes == pixels * np.dtype(np.uint8).itemsize
    assert (preview.sections, preview.min_section_fovs, preview.warnings) == (2, 1, ())
    assert "Grouped 3 FOVs into 2 sections and 0 stray sections, cut at a section gap of 40 px." in preview.diagnostics
    assert any("without reading transcript contents" in message for message in preview.diagnostics)


def test_preview_with_one_section_places_all_fovs_in_one_mosaic(decoded_cosmx_path: Path) -> None:
    preview = _preview_cosmx(_discover_cosmx(decoded_cosmx_path), sections=1)

    assert len(preview.mosaics) == 1
    assert preview.mosaics[0].fovs == (1, 2, 3)
    assert preview.mosaics[0].shape == (48, 48)
    assert (preview.sections, preview.min_section_fovs) == (1, 5)
    assert any(
        "Largest gap bridged: 40 px, between 1 FOV (FOV 3) and 2 FOVs" in message for message in preview.diagnostics
    )


def test_preview_returns_the_grouping_warnings(decoded_cosmx_path: Path) -> None:
    # FOV 2 lies 22 px from FOV 1, and FOV 3 32 px from FOV 2: the margin is 32 / 22, below 2.
    manifest = _discover_cosmx(decoded_cosmx_path)
    positions = tuple(replace(position, x_px=30) if position.fov == 2 else position for position in manifest.positions)

    preview = _preview_cosmx(replace(manifest, positions=positions), sections=2, min_section_fovs=1)

    assert [mosaic.fovs for mosaic in preview.mosaics] == [(1, 2), (3,)]
    assert len(preview.warnings) == 1
    assert preview.warnings[0].startswith("The section gap, 32 px, is only 1.5 times the largest gap bridged")


def test_preview_raises_when_the_fovs_cannot_form_the_sections(decoded_cosmx_path: Path) -> None:
    # The default min_section_fovs is 5, and the fixture has 3 FOVs.
    with pytest.raises(ValueError, match=r"into 2 sections of at least min_section_fovs=5 FOVs"):
        _preview_cosmx(_discover_cosmx(decoded_cosmx_path), sections=2)


def test_preview_cell_label_estimate_is_uint32_for_fov_subset(decoded_cosmx_path: Path) -> None:
    preview = _preview_cosmx(_discover_cosmx(decoded_cosmx_path), fovs=(1,), sections=1)

    pixels = np.prod(preview.mosaics[0].shape)
    assert preview.estimated_instance_labels_nbytes == pixels * np.dtype(np.uint32).itemsize

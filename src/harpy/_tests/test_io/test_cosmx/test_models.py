from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from harpy.io._cosmx._discovery import _discover_cosmx
from harpy.io._cosmx._models import (
    CosmxSample,
    _CosmxChannel,
    _CosmxFovFiles,
    _CosmxFovPosition,
    _CosmxManifest,
    _CosmxMosaicGeometry,
    _CosmxPreview,
    _CosmxRunMetadata,
    _MorphologyPosition,
)
from harpy.io._cosmx._preview import _preview_cosmx


def test_cosmx_sample_copies_sequences() -> None:
    fovs = [2, 1]
    channels = ["U", "B"]

    sample = CosmxSample(path="sample", sections=2, fovs=fovs, channels=channels)
    fovs.append(3)
    channels.append("G")

    assert sample.fovs == (2, 1)
    assert sample.channels == ("U", "B")
    assert (sample.sections, sample.min_section_fovs) == (2, 5)


def test_cosmx_sample_requires_sections_as_a_keyword() -> None:
    with pytest.raises(TypeError, match="missing 1 required keyword-only argument: 'sections'"):
        CosmxSample(path="sample")  # type: ignore[call-arg]
    with pytest.raises(TypeError, match="takes 2 positional arguments"):
        CosmxSample("sample", 2)  # type: ignore[misc]


@pytest.mark.parametrize(
    ("updates", "name"),
    [
        ({"sections": 0}, "sections"),
        ({"sections": True}, "sections"),
        ({"sections": 1.5}, "sections"),
        ({"min_section_fovs": 0}, "min_section_fovs"),
    ],
)
def test_cosmx_sample_rejects_invalid_grouping_settings(updates: dict[str, object], name: str) -> None:
    values = {"path": "sample", "sections": 2, **updates}

    with pytest.raises(ValueError, match=rf"CosMx {name} must be a positive integer"):
        CosmxSample(**values)  # type: ignore[arg-type]


@pytest.mark.parametrize("coordinate_system", ["", "global-name", "1global", " global"])
def test_cosmx_sample_rejects_invalid_coordinate_system_base(coordinate_system: str) -> None:
    with pytest.raises(ValueError, match="coordinate-system base name must match"):
        CosmxSample(path="sample", sections=1, coordinate_system=coordinate_system)


def _run_metadata(**updates: object) -> _CosmxRunMetadata:
    values = {
        "declared_fov_count": 2,
        "acquisition_timestamp": "20240101_100000_S2",
        "channels": (_CosmxChannel(channel_id="U", name="DNA"),),
        "pixel_size_um": 1.0,
        "tile_shape": (8, 8),
        "morphology_dtype": "uint16",
        "instance_labels_dtype": "uint16",
        "compartment_labels_dtype": "uint8",
    }
    values.update(updates)
    return _CosmxRunMetadata(**values)


def _manifest() -> _CosmxManifest:
    return _CosmxManifest(
        root=Path("/dataset"),
        fovs=(
            _CosmxFovFiles(
                fov=1,
                morphology=Path("/dataset/fov_1.TIF"),
                instance_labels=Path("/dataset/fov_1_instance.TIF"),
                compartment_labels=Path("/dataset/fov_1_compartment.TIF"),
                transcripts=Path("/dataset/fov_1_tx.csv"),
            ),
            _CosmxFovFiles(fov=2),
        ),
        positions=(_CosmxFovPosition(fov=1, x_px=0, y_px=0, x_mm=0.0, y_mm=0.0),),
        run=_run_metadata(),
        diagnostics=(),
    )


def _geometry(**updates: object) -> _CosmxMosaicGeometry:
    values = {
        "mosaic": 1,
        "origin_x_px": 0,
        "origin_y_px": 0,
        "tile_origins": {1: (0, 0)},
        "tile_shape": (8, 8),
    }
    values.update(updates)
    return _CosmxMosaicGeometry(**values)


def _preview() -> _CosmxPreview:
    return _CosmxPreview(
        manifest=_manifest(),
        included_fovs=(1,),
        excluded_fovs=(2,),
        unpositioned_fovs=(2,),
        mosaics=(_geometry(),),
        diagnostics=(),
        sections=1,
        min_section_fovs=5,
    )


@pytest.mark.parametrize(
    ("updates", "message"),
    [
        ({"declared_fov_count": 0}, "Declared CosMx FOV count must be positive"),
        ({"acquisition_timestamp": ""}, "acquisition timestamp must be a non-empty trimmed string"),
        ({"channels": ()}, "at least one channel"),
        (
            {
                "channels": (
                    _CosmxChannel(channel_id="U", name="DNA"),
                    _CosmxChannel(channel_id="U", name="DNA duplicate"),
                )
            },
            "channel IDs must be unique",
        ),
        ({"pixel_size_um": float("nan")}, "pixel size must be finite and positive"),
        ({"tile_shape": (0, 8)}, "tile shape must contain two positive dimensions"),
        ({"morphology_dtype": "not-a-dtype"}, "Invalid CosMx morphology dtype"),
        ({"instance_labels_dtype": "int16"}, "instance labels dtype must be unsigned integer"),
        ({"compartment_labels_dtype": "float32"}, "compartment labels dtype must be unsigned integer"),
    ],
)
def test_run_metadata_rejects_invalid_structure(updates: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _run_metadata(**updates)


def test_run_metadata_allows_geometry_without_morphology_image_metadata() -> None:
    run = _run_metadata(channels=(), morphology_dtype=None)

    assert run.channels == ()
    assert run.morphology_dtype is None


def test_run_metadata_rejects_channels_without_morphology_dtype() -> None:
    with pytest.raises(ValueError, match="morphology channels require a morphology dtype"):
        _run_metadata(morphology_dtype=None)


def test_leaf_models_reject_invalid_identifiers_and_coordinates() -> None:
    with pytest.raises(ValueError, match="FOV number must be positive"):
        _CosmxFovFiles(fov=0)
    with pytest.raises(ValueError, match="stage position.*must be finite"):
        _CosmxFovPosition(fov=1, x_px=0, y_px=0, x_mm=float("nan"), y_mm=0.0)
    with pytest.raises(ValueError, match="stage position.*must be finite"):
        _MorphologyPosition(fov=1, x_mm=0.0, y_mm=float("inf"))
    with pytest.raises(ValueError, match="channel ID must not be empty"):
        _CosmxChannel(channel_id="", name="DNA")


def test_manifest_rejects_inconsistent_fov_records() -> None:
    run_without_declared_count = _run_metadata(declared_fov_count=None)
    with pytest.raises(ValueError, match="manifest FOVs must be sorted and unique"):
        _CosmxManifest(
            root=Path("/dataset"),
            fovs=(_CosmxFovFiles(fov=1), _CosmxFovFiles(fov=1)),
            positions=(),
            run=run_without_declared_count,
            diagnostics=(),
        )
    with pytest.raises(ValueError, match="positions reference unknown FOVs"):
        _CosmxManifest(
            root=Path("/dataset"),
            fovs=(_CosmxFovFiles(fov=1),),
            positions=(_CosmxFovPosition(fov=2, x_px=0, y_px=0, x_mm=0.0, y_mm=0.0),),
            run=run_without_declared_count,
            diagnostics=(),
        )
    with pytest.raises(ValueError, match="must match the declared range"):
        _CosmxManifest(
            root=Path("/dataset"),
            fovs=(_CosmxFovFiles(fov=1),),
            positions=(),
            run=_run_metadata(),
            diagnostics=(),
        )


def test_mosaic_geometry_derives_fovs_shape_and_fov_bounds_from_tiles() -> None:
    # FOVs 1 and 2 share an edge; row 6 is a gap between FOV 1 and FOV 3.
    mosaic = _geometry(
        origin_x_px=100,
        origin_y_px=50,
        tile_origins={3: (7, 0), 2: (0, 8), 1: (0, 0)},
        tile_shape=(6, 8),
    )

    assert mosaic.fovs == (1, 2, 3)
    assert mosaic.shape == (13, 16)
    assert mosaic.fov_bounds_px == {
        "1": {"y0": 0, "x0": 0, "y1": 6, "x1": 8},
        "2": {"y0": 0, "x0": 8, "y1": 6, "x1": 16},
        "3": {"y0": 7, "x0": 0, "y1": 13, "x1": 8},
    }
    assert list(mosaic.fov_bounds_px) == ["1", "2", "3"]


def test_mosaic_model_rejects_invalid_geometry() -> None:
    with pytest.raises(ValueError, match="at least one FOV"):
        _geometry(tile_origins={})
    with pytest.raises(ValueError, match="FOV number must be positive"):
        _geometry(tile_origins={0: (0, 0)})
    with pytest.raises(ValueError, match="tile shape must contain two positive dimensions"):
        _geometry(tile_shape=(0, 8))
    with pytest.raises(ValueError, match=r"tile origins must start at \(0, 0\), found \(0, 1\)"):
        _geometry(tile_origins={1: (0, 1)})


def test_preview_rejects_inconsistent_fov_and_mosaic_relationships() -> None:
    preview = _preview()

    with pytest.raises(ValueError, match="disjoint partition"):
        replace(preview, excluded_fovs=(1, 2))
    with pytest.raises(ValueError, match="unpositioned FOVs must be"):
        replace(preview, unpositioned_fovs=())
    with pytest.raises(ValueError, match="exactly one mosaic"):
        replace(preview, mosaics=(_geometry(tile_origins={2: (0, 0)}),))


@pytest.mark.parametrize(
    ("updates", "name"),
    [({"sections": 0}, "sections"), ({"sections": True}, "sections"), ({"min_section_fovs": 0}, "min_section_fovs")],
)
def test_preview_rejects_invalid_grouping_settings(updates: dict[str, object], name: str) -> None:
    with pytest.raises(ValueError, match=rf"CosMx {name} must be a positive integer"):
        replace(_preview(), **updates)


@pytest.mark.parametrize(
    ("updates", "message"),
    [
        ({"sections": 3}, r"sections=3 must have at least 3 mosaics, found 2"),
        ({"sections": 1}, r"sections=1 must have one mosaic, found 2"),
        (
            {"min_section_fovs": 2},
            r"mosaics \[2\] are sections, numbered up to sections=2, but have fewer than min_section_fovs=2 FOVs",
        ),
    ],
)
def test_preview_rejects_mosaics_inconsistent_with_the_sections(
    decoded_cosmx_path: Path, updates: dict[str, object], message: str
) -> None:
    # The fixture's FOVs 1 and 2 form section 1, and FOV 3 section 2.
    preview = _preview_cosmx(_discover_cosmx(decoded_cosmx_path), sections=2, min_section_fovs=1)

    with pytest.raises(ValueError, match=message):
        replace(preview, **updates)


def test_preview_rejects_a_stray_section_as_large_as_a_section(decoded_cosmx_path: Path) -> None:
    # With FOV 2 moved 12 px away from FOV 1, each of the fixture's three FOVs is a section of its own.
    manifest = _discover_cosmx(decoded_cosmx_path)
    positions = tuple(replace(position, x_px=20) if position.fov == 2 else position for position in manifest.positions)
    preview = _preview_cosmx(replace(manifest, positions=positions), sections=3, min_section_fovs=1)
    assert [mosaic.fovs for mosaic in preview.mosaics] == [(1,), (2,), (3,)]

    # With sections=2, mosaic 3 would be a stray section, but it has min_section_fovs FOVs.
    with pytest.raises(ValueError, match=r"mosaics \[3\] are stray sections, numbered after sections=2"):
        replace(preview, sections=2)


def test_preview_rejects_geometry_inconsistent_with_manifest() -> None:
    preview = _preview()

    missing_morphology = replace(preview.manifest.fovs[0], morphology=None)
    with pytest.raises(ValueError, match="FOVs have no morphology sources"):
        replace(
            preview,
            manifest=replace(preview.manifest, fovs=(missing_morphology, preview.manifest.fovs[1])),
        )
    with pytest.raises(ValueError, match=r"tile origin of FOV 1 must be \(0, -1\), found \(0, 0\)"):
        replace(preview, mosaics=(_geometry(origin_x_px=1),))
    with pytest.raises(ValueError, match=r"tile shape must be \(8, 8\), found \(9, 8\)"):
        replace(preview, mosaics=(_geometry(tile_shape=(9, 8)),))

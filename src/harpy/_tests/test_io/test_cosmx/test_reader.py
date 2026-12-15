from __future__ import annotations

import json
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tifffile
from loguru import logger
from spatialdata import SpatialData, read_zarr
from spatialdata.transformations import Identity, get_transformation

from harpy import __version__, get_coordinate_system_metadata, get_element_coordinate_system
from harpy.image._image import get_dataarray
from harpy.io import CosmxSample, cosmx
from harpy.io._cosmx import _reader
from harpy.io._cosmx._models import _TRANSCRIPTS_PRODUCT


@pytest.fixture
def ingestible_cosmx_path(decoded_cosmx_path: Path) -> Path:
    """Populate positioned synthetic FOVs with minimal valid transcripts."""
    preview = _reader._preview_cosmx(_reader._discover_cosmx(decoded_cosmx_path), sections=2, min_section_fovs=1)
    for fov in preview.included_fovs:
        path = preview.manifest.fovs_by_id[fov].transcripts
        assert path is not None
        pd.DataFrame(
            {
                "V1": [fov],
                "CellComp": ["Nuclear"],
                "codeclass": ["Endogenous"],
                "target": [f"Gene{fov}"],
                "x": [1.0],
                "y": [2.0],
                "z": [0],
            }
        ).to_csv(path, index=False)
    return decoded_cosmx_path


def test_cosmx_reads_one_sample_with_sample_scoped_names_and_metadata(
    ingestible_cosmx_path: Path,
    tmp_path: Path,
) -> None:
    output = tmp_path / "cosmx.zarr"

    sdata = cosmx(
        {"sample_a": CosmxSample(path=ingestible_cosmx_path, sections=2, min_section_fovs=1)},
        output,
        image_chunks=(1, 4, 4),
        labels_chunks=(4, 4),
        points_blocksize=64,
    )

    assert Path(sdata.path) == output
    assert set(sdata.images) == {"sample_a_morphology_image_mosaic_1", "sample_a_morphology_image_mosaic_2"}
    assert set(sdata.labels) == {
        "sample_a_instance_labels_mosaic_1",
        "sample_a_instance_labels_mosaic_2",
        "sample_a_compartment_labels_mosaic_1",
        "sample_a_compartment_labels_mosaic_2",
    }
    assert set(sdata.points) == {"sample_a_transcripts_mosaic_1", "sample_a_transcripts_mosaic_2"}
    assert get_dataarray(sdata, "sample_a_instance_labels_mosaic_1").dtype == np.dtype(np.uint32)
    assert sum(len(points.compute()) for points in sdata.points.values()) == 3

    # Every element of a mosaic lies unscaled in the mosaic's one coordinate system.
    for element_name in (
        "sample_a_morphology_image_mosaic_1",
        "sample_a_instance_labels_mosaic_1",
        "sample_a_compartment_labels_mosaic_1",
        "sample_a_transcripts_mosaic_1",
    ):
        assert get_transformation(sdata[element_name], get_all=True) == {"sample_a_global_1": Identity()}

    metadata = sdata.attrs["harpy"]
    assert metadata["provenance"] == {"reader": "cosmx", "reader_version": __version__}
    # One record per mosaic, keyed by its coordinate system, holds the facts of the mosaic once.
    records = metadata["coordinate_systems"]
    assert list(records) == ["sample_a_global_1", "sample_a_global_2"]
    expected_bounds = {
        1: {"1": {"y0": 0, "x0": 0, "y1": 8, "x1": 8}, "2": {"y0": 0, "x0": 8, "y1": 8, "x1": 16}},
        2: {"3": {"y0": 0, "x0": 0, "y1": 8, "x1": 8}},
    }
    for mosaic, bounds in expected_bounds.items():
        record = records[f"sample_a_global_{mosaic}"]
        assert record["sample_id"] == "sample_a"
        assert record["mosaic"] == mosaic
        assert record["fovs"] == [int(fov) for fov in bounds]
        assert record["fov_bounds"] == bounds
        assert record["mosaic_grouping"] == {"sections": 2, "min_section_fovs": 1}
    # Element records hold only their own fields.
    assert metadata["images"]["sample_a_morphology_image_mosaic_1"].keys() == {"channels"}
    assert metadata["labels"]["sample_a_instance_labels_mosaic_1"].keys() == {"instance_id_encoding"}
    assert metadata["labels"]["sample_a_compartment_labels_mosaic_1"].keys() == {"categories"}
    panel_names = set(metadata["feature_panels"])
    assert len(panel_names) == 1
    panel_name = panel_names.pop()
    assert panel_name.startswith("feature_panel_")
    assert list(metadata["points"].values()) == [{"feature_panel": panel_name}] * 2

    # Downstream code reads the same facts with the public functions, without names or attrs.
    table = get_coordinate_system_metadata(sdata)
    assert table.index.tolist() == ["sample_a_global_1", "sample_a_global_2"]
    assert table["sample_id"].tolist() == ["sample_a", "sample_a"]
    assert table["mosaic"].tolist() == [1, 2]
    assert table["microns_per_unit"].tolist() == [records[name]["microns_per_unit"] for name in table.index]
    assert table.loc["sample_a_global_2", "fov_bounds"] == expected_bounds[2]
    assert {
        name: get_element_coordinate_system(sdata, name) for name in (*sdata.images, *sdata.labels, *sdata.points)
    } == {
        f"sample_a_{product}_mosaic_{mosaic}": f"sample_a_global_{mosaic}"
        for product in ("morphology_image", "instance_labels", "compartment_labels", "transcripts")
        for mosaic in (1, 2)
    }
    assert not _generated_siblings(output)


def test_cosmx_writes_two_samples_with_independent_configuration(
    ingestible_cosmx_path: Path,
    tmp_path: Path,
) -> None:
    output = tmp_path / "multi.zarr"

    sdata = cosmx(
        {
            "sample_a": CosmxSample(
                path=ingestible_cosmx_path,
                sections=1,
                min_section_fovs=2,
                fovs=[1, 2],
                channels=["U"],
                coordinate_system="pixels",
                flip_x=False,
            ),
            "sample_b": CosmxSample(
                path=ingestible_cosmx_path,
                sections=1,
                fovs=[3],
                channels=["B"],
                flip_y=True,
            ),
        },
        output,
        instance_labels=False,
        compartment_labels=False,
        points=False,
        image_chunks=(1, 4, 4),
    )

    assert set(sdata.images) == {
        "sample_a_morphology_image_mosaic_1",
        "sample_b_morphology_image_mosaic_1",
    }
    assert get_dataarray(sdata, "sample_a_morphology_image_mosaic_1").coords["c"].values.tolist() == ["DNA"]
    assert get_dataarray(sdata, "sample_b_morphology_image_mosaic_1").coords["c"].values.tolist() == ["Histone"]
    assert set(get_transformation(sdata.images["sample_a_morphology_image_mosaic_1"], get_all=True)) == {
        "sample_a_pixels_1"
    }
    assert set(get_transformation(sdata.images["sample_b_morphology_image_mosaic_1"], get_all=True)) == {
        "sample_b_global_1"
    }
    metadata = sdata.attrs["harpy"]["coordinate_systems"]
    assert set(metadata) == {"sample_a_pixels_1", "sample_b_global_1"}
    assert metadata["sample_a_pixels_1"]["sample_id"] == "sample_a"
    assert metadata["sample_a_pixels_1"]["orientation"] == {"flip_x": False, "flip_y": False}
    assert metadata["sample_a_pixels_1"]["mosaic_grouping"] == {"sections": 1, "min_section_fovs": 2}
    assert metadata["sample_b_global_1"]["sample_id"] == "sample_b"
    assert metadata["sample_b_global_1"]["orientation"] == {"flip_x": True, "flip_y": True}
    assert metadata["sample_b_global_1"]["mosaic_grouping"] == {"sections": 1, "min_section_fovs": 5}


def test_cosmx_deduplicates_identical_feature_panels_across_samples(
    ingestible_cosmx_path: Path,
    tmp_path: Path,
) -> None:
    sdata = cosmx(
        {
            "sample_a": CosmxSample(path=ingestible_cosmx_path, sections=1, fovs=[1]),
            "sample_b": CosmxSample(path=ingestible_cosmx_path, sections=1, fovs=[2]),
        },
        tmp_path / "panels.zarr",
        images=False,
        instance_labels=False,
        compartment_labels=False,
        points=True,
        points_blocksize=64,
    )

    panels = sdata.attrs["harpy"]["feature_panels"]
    references = {record["feature_panel"] for record in sdata.attrs["harpy"]["points"].values()}
    assert len(panels) == 1
    assert references == set(panels)


def test_planned_panels_compare_contracts_without_changing_existing_registry(decoded_cosmx_path, tmp_path):
    prepared = _reader._prepare_cosmx_samples(
        {"sample": CosmxSample(path=decoded_cosmx_path, sections=2, min_section_fovs=1)},
        output=tmp_path / "output.zarr",
        products=(_TRANSCRIPTS_PRODUCT,),
    )
    panel = prepared[0].preview.manifest.feature_panel
    assert panel is not None
    panels = {panel.storage_key: panel}

    _reader._validate_planned_panels(prepared, existing_panels=panels)

    assert panels == {panel.storage_key: panel}
    panels[panel.storage_key] = replace(panel, feature_key="different_feature_key")
    with pytest.raises(ValueError, match="hash collision"):
        _reader._validate_planned_panels(prepared, existing_panels=panels)


def test_cosmx_keeps_different_feature_panels_separate(
    ingestible_cosmx_path: Path,
    tmp_path: Path,
) -> None:
    second_path = tmp_path / "second_sample"
    shutil.copytree(ingestible_cosmx_path, second_path)
    plex = second_path / "plex-analysis.txt"
    plex.write_text(plex.read_text().replace("SystemControl1,SystemControl", "SystemControl2,SystemControl"))

    sdata = cosmx(
        {
            "sample_a": CosmxSample(path=ingestible_cosmx_path, sections=1, fovs=[1]),
            "sample_b": CosmxSample(path=second_path, sections=1, fovs=[1]),
        },
        tmp_path / "different_panels.zarr",
        images=False,
        instance_labels=False,
        compartment_labels=False,
        points=True,
        points_blocksize=64,
    )

    panels = sdata.attrs["harpy"]["feature_panels"]
    references = {record["feature_panel"] for record in sdata.attrs["harpy"]["points"].values()}
    assert len(panels) == 2
    assert references == set(panels)


def test_cosmx_intersects_fovs_only_across_enabled_modalities(
    decoded_cosmx_path: Path,
    tmp_path: Path,
) -> None:
    (decoded_cosmx_path / "CellStatsDir" / "FOV00002" / "CellLabels_F00002.tif").unlink()

    morphology_only = cosmx(
        {"sample": CosmxSample(path=decoded_cosmx_path, sections=2, min_section_fovs=1)},
        tmp_path / "morphology.zarr",
        instance_labels=False,
        compartment_labels=False,
        points=False,
        image_chunks=(1, 4, 4),
    )
    represented = {
        fov for record in morphology_only.attrs["harpy"]["coordinate_systems"].values() for fov in record["fovs"]
    }
    assert represented == {1, 2, 3}

    with_instance_labels = cosmx(
        {"sample": CosmxSample(path=decoded_cosmx_path, sections=2, min_section_fovs=1)},
        tmp_path / "labels.zarr",
        compartment_labels=False,
        points=False,
        image_chunks=(1, 4, 4),
        labels_chunks=(4, 4),
    )
    represented = {
        fov for record in with_instance_labels.attrs["harpy"]["coordinate_systems"].values() for fov in record["fovs"]
    }
    assert represented == {1, 3}


@pytest.mark.parametrize(
    ("inconsistency", "error_message"),
    [
        ("channel_order", "Contradictory morphology metadata for ChannelOrder"),
        ("dtype", "Contradictory morphology raster metadata"),
    ],
)
def test_cosmx_transcript_only_ignores_morphology_image_inconsistencies(
    ingestible_cosmx_path: Path,
    tmp_path: Path,
    inconsistency: str,
    error_message: str,
) -> None:
    morphology = next((ingestible_cosmx_path / "CellStatsDir" / "Morphology2D").glob("*F00002.TIF"))
    with tifffile.TiffFile(morphology) as tif:
        metadata = json.loads(tif.pages[0].description)
        data = tif.asarray()
    if inconsistency == "channel_order":
        metadata["ChannelOrder"] = "UGYRB"
    else:
        data = data.astype(np.uint8)
    tifffile.imwrite(
        morphology,
        data,
        description=json.dumps(metadata),
        metadata=None,
        photometric="minisblack",
    )

    with pytest.raises(ValueError, match=error_message):
        _reader._discover_cosmx(ingestible_cosmx_path)

    sdata = cosmx(
        {"sample": CosmxSample(path=ingestible_cosmx_path, sections=2, min_section_fovs=1)},
        tmp_path / f"transcripts_{inconsistency}.zarr",
        images=False,
        instance_labels=False,
        compartment_labels=False,
        points=True,
        points_blocksize=64,
    )

    assert set(sdata.points) == {
        "sample_transcripts_mosaic_1",
        "sample_transcripts_mosaic_2",
    }


def test_cosmx_names_the_sample_in_grouping_errors(decoded_cosmx_path: Path, tmp_path: Path) -> None:
    # The fixture has 3 FOVs, fewer than the default min_section_fovs of 5 for two sections.
    with pytest.raises(
        ValueError,
        match=r"^CosMx sample 's1': Cannot group 3 FOVs into 2 sections of at least min_section_fovs=5 FOVs",
    ):
        cosmx({"s1": CosmxSample(decoded_cosmx_path, sections=2)}, tmp_path / "out.zarr", points=False)
    assert not (tmp_path / "out.zarr").exists()


def test_cosmx_logs_the_grouping_warnings_after_the_diagnostics(decoded_cosmx_path: Path) -> None:
    # The fixture's sections bridge no gap, so the grouping gives no margin to warn about: set a warning.
    config = CosmxSample(decoded_cosmx_path, sections=2, min_section_fovs=1)
    preview = _reader._preview_cosmx(_reader._discover_cosmx(decoded_cosmx_path), sections=2, min_section_fovs=1)
    warning = "Margin: 1.5, the section gap, 30 px, over the largest gap bridged inside a section, 20 px."
    preview = replace(preview, warnings=(warning,))
    records = []
    sink_id = logger.add(
        records.append, level="INFO", filter=lambda record: record["name"] == "harpy.io._cosmx._reader"
    )
    try:
        _reader._log_prepared_samples((_reader._PreparedCosmxSample("s1", config, preview),))
    finally:
        logger.remove(sink_id)

    logged = [(record.record["level"].name, record.record["message"]) for record in records]
    assert preview.excluded_fovs == (4,)
    assert logged == [
        *(("INFO", f"CosMx sample 's1': {message}") for message in preview.diagnostics),
        ("WARNING", f"CosMx sample 's1': {warning}"),
        ("WARNING", "CosMx sample 's1' excludes FOVs [4]."),
    ]


def test_cosmx_rejects_configuration_errors_before_staging(decoded_cosmx_path: Path, tmp_path: Path) -> None:
    output = tmp_path / "invalid.zarr"

    with pytest.raises(ValueError, match="non-empty mapping"):
        cosmx({}, output)
    with pytest.raises(ValueError, match="sample identifier must match"):
        cosmx(
            {"invalid-id": CosmxSample(path=decoded_cosmx_path, sections=2, min_section_fovs=1)}, output, points=False
        )
    with pytest.raises(ValueError, match="planned by both"):
        cosmx(
            {
                "Sample": CosmxSample(path=decoded_cosmx_path, sections=2, min_section_fovs=1),
                "sample": CosmxSample(path=decoded_cosmx_path, sections=2, min_section_fovs=1),
            },
            output,
            instance_labels=False,
            compartment_labels=False,
            points=False,
        )
    with pytest.raises(ValueError, match="at least one enabled modality"):
        cosmx(
            {"sample": CosmxSample(path=decoded_cosmx_path, sections=2, min_section_fovs=1)},
            output,
            images=False,
            instance_labels=False,
            compartment_labels=False,
            points=False,
        )
    with pytest.raises(ValueError, match="planned by both"):
        cosmx(
            {"sample": CosmxSample(path=decoded_cosmx_path, sections=2, min_section_fovs=1)},
            output,
            output_image_name="shared",
            output_instance_labels_name="shared",
            compartment_labels=False,
            points=False,
        )

    assert not output.exists()
    assert not _generated_siblings(output)


@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
def test_cosmx_failure_while_writing_later_sample_preserves_existing_store(
    decoded_cosmx_path: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    error: type[BaseException],
) -> None:
    output = tmp_path / "existing.zarr"
    cosmx(
        {"original": CosmxSample(path=decoded_cosmx_path, sections=2, min_section_fovs=1)},
        output,
        instance_labels=False,
        compartment_labels=False,
        points=False,
        image_chunks=(1, 4, 4),
    )
    before = _store_snapshot(output)
    original = _reader._add_morphology_images
    calls = 0

    def fail_second(*args: object, **kwargs: object) -> SpatialData:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise error("planned second-sample failure")
        return original(*args, **kwargs)

    monkeypatch.setattr(_reader, "_add_morphology_images", fail_second)
    with pytest.raises(error, match="planned second-sample failure"):
        cosmx(
            {
                "sample_a": CosmxSample(path=decoded_cosmx_path, sections=2, min_section_fovs=1),
                "sample_b": CosmxSample(path=decoded_cosmx_path, sections=2, min_section_fovs=1),
            },
            output,
            instance_labels=False,
            compartment_labels=False,
            points=False,
            image_chunks=(1, 4, 4),
            overwrite=True,
        )

    assert _store_snapshot(output) == before
    assert not _generated_siblings(output)


def test_cosmx_rejects_source_output_alias_and_unrecognized_overwrite(
    decoded_cosmx_path: Path,
    tmp_path: Path,
) -> None:
    nested_output = decoded_cosmx_path / "nested-output.zarr"
    with pytest.raises(ValueError, match="must not equal or contain one another"):
        cosmx(
            {"sample": CosmxSample(path=decoded_cosmx_path, sections=2, min_section_fovs=1)},
            nested_output,
            points=False,
        )

    output = tmp_path / "unrecognized.zarr"
    SpatialData().write(output)
    with pytest.raises(ValueError, match="not created by the CosMx reader"):
        cosmx(
            {"sample": CosmxSample(path=decoded_cosmx_path, sections=2, min_section_fovs=1)},
            output,
            points=False,
            overwrite=True,
        )
    assert read_zarr(output).attrs.get("harpy") is None


def test_cosmx_rejects_existing_output_before_source_discovery(
    decoded_cosmx_path: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_discovery(*args: object, **kwargs: object) -> None:
        raise AssertionError("Existing-output preflight reached source discovery.")

    monkeypatch.setattr(_reader, "_discover_cosmx", fail_discovery)

    existing = tmp_path / "existing.zarr"
    existing.mkdir()
    with pytest.raises(FileExistsError, match="already exists"):
        cosmx({"sample": CosmxSample(path=decoded_cosmx_path, sections=2, min_section_fovs=1)}, existing, points=False)

    unrecognized = tmp_path / "unrecognized.zarr"
    SpatialData().write(unrecognized)
    with pytest.raises(ValueError, match="not created by the CosMx reader"):
        cosmx(
            {"sample": CosmxSample(path=decoded_cosmx_path, sections=2, min_section_fovs=1)},
            unrecognized,
            points=False,
            overwrite=True,
        )


def _generated_siblings(output: Path) -> list[Path]:
    return list(output.parent.glob(f".{output.name}.cosmx-*"))


def _store_snapshot(path: Path) -> dict[Path, bytes]:
    return {file.relative_to(path): file.read_bytes() for file in path.rglob("*") if file.is_file()}

import importlib.util
import os
from importlib.metadata import version
from pathlib import Path
from urllib.error import URLError

import dask
import dask.array as da
import numpy as np
import pytest
from spatialdata import SpatialData, read_zarr
from spatialdata.models import Image2DModel

from harpy import SpatialBounds
from harpy.image._image import _get_spatial_element
from harpy.image.segmentation._segmentation import segment
from harpy.image.segmentation.segmentation_models._cellpose import cellpose_callable


@pytest.fixture(scope="module")
def cellpose_nuclei_model() -> None:
    """Download cellpose 3's ``nuclei`` model once, in the main process; skip the test if the download fails.

    The segmentation tests load the model in Dask worker processes, where a
    download error cannot be pickled back to the main process and surfaces as
    ``BrokenProcessPool``. Only network errors skip; any other error fails the
    test. Cellpose 4 downloads its own model, from Hugging Face, when loading it.
    """
    if int(version("cellpose").split(".")[0]) >= 4:
        return
    from cellpose.models import model_path

    try:
        model_path("nuclei")
    except URLError as error:
        pytest.skip(f"Could not download cellpose's 'nuclei' model: {error}")


def _channel_selection_model(
    img: np.ndarray,
    expected_channel_values: tuple[int, ...],
    channels: list[int],
) -> np.ndarray:
    assert channels == [1, 0]
    assert img.shape[-1] == len(expected_channel_values)
    for channel, expected_value in enumerate(expected_channel_values):
        assert np.all(img[..., channel] == expected_value)
    return np.zeros((*img.shape[:-1], 1), dtype=np.uint32)


def _channel_selection_sdata(scale_factors=None) -> SpatialData:
    image = da.stack([da.full((8, 8), value, chunks=(8, 8), dtype=np.uint8) for value in (1, 2, 3)])
    return SpatialData(
        images={
            "image": Image2DModel.parse(
                image,
                dims=("c", "y", "x"),
                c_coords=["first", "second", "third"],
                scale_factors=scale_factors,
            )
        }
    )


@pytest.mark.parametrize(
    ("scale_factors", "image_channels", "expected_channel_values"),
    [
        (None, None, (1, 2, 3)),
        ([2], "second", (2,)),
        ([2], ["third", "first"], (3, 1)),
    ],
)
def test_segment_selects_image_channels_and_preserves_model_channels(
    scale_factors,
    image_channels,
    expected_channel_values,
):
    sdata = _channel_selection_sdata(scale_factors=scale_factors)

    sdata = segment(
        sdata,
        image_name="image",
        image_channels=image_channels,
        model=_channel_selection_model,
        output_labels_name="labels",
        output_shapes_name=None,
        trim=True,
        depth=1,
        channels=[1, 0],
        expected_channel_values=expected_channel_values,
    )

    assert "labels" in sdata.labels


def _backed_image_sdata(tmp_path: Path) -> SpatialData:
    _channel_selection_sdata().write(tmp_path / "sdata.zarr")
    return read_zarr(tmp_path / "sdata.zarr")


def _workspaces(parent: Path) -> list[Path]:
    """The workspaces of harpy functions beside the store `sdata.zarr` in `parent`."""
    return list(parent.glob(".sdata.zarr.harpy-*"))


def _one_object_per_block(img: np.ndarray, n_channels: int, store_parent: str) -> np.ndarray:
    # The model runs while the segmentation is written to the workspace.
    assert len(list(Path(store_parent).glob(".sdata.zarr.harpy-segment-*"))) == 1
    return np.ones((*img.shape[:-1], n_channels), dtype=np.uint32)


def _failing_model(img: np.ndarray) -> np.ndarray:
    raise RuntimeError("model failed")


@pytest.mark.parametrize(
    ("output_labels_name", "labels_name_align"),
    [("labels", None), (["labels_1", "labels_2"], "labels_1")],
    ids=["one labels channel", "two labels channels"],
)
def test_segment_backed_writes_to_workspace_and_removes_it(
    tmp_path: Path, output_labels_name: str | list[str], labels_name_align: str | None
) -> None:
    sdata = _backed_image_sdata(tmp_path)
    labels_names = [output_labels_name] if isinstance(output_labels_name, str) else output_labels_name

    sdata = segment(
        sdata,
        image_name="image",
        model=_one_object_per_block,
        output_labels_name=output_labels_name,
        output_shapes_name=None,
        labels_name_align=labels_name_align,
        depth=2,
        chunks=4,
        n_channels=len(labels_names),
        store_parent=str(tmp_path),
    )

    # Every 4 x 4 chunk returns one object, and linking joins them into one object.
    for labels_name in labels_names:
        labels = _get_spatial_element(sdata, element_name=labels_name).data.compute()
        assert np.unique(labels).size == 1
        assert labels.min() > 0
    assert _workspaces(tmp_path) == []


def test_segment_backed_removes_workspace_after_failure(tmp_path: Path) -> None:
    sdata = _backed_image_sdata(tmp_path)

    with pytest.raises(RuntimeError, match="model failed"):
        segment(
            sdata,
            image_name="image",
            model=_failing_model,
            output_labels_name="labels",
            output_shapes_name=None,
            depth=2,
            chunks=4,
        )

    assert _workspaces(tmp_path) == []


def _one_object_model(img: np.ndarray) -> np.ndarray:
    # No `**kwargs`: a keyword argument that reaches the model fails the segmentation.
    return np.ones((*img.shape[:-1], 1), dtype=np.uint32)


@pytest.mark.parametrize("iou", [True, False])
def test_segment_warns_that_iou_is_deprecated_and_keeps_it_from_the_model(iou: bool) -> None:
    sdata = _channel_selection_sdata()

    with pytest.warns(FutureWarning, match=r"The iou parameter of harpy\.im\.segment is deprecated"):
        sdata = segment(
            sdata,
            image_name="image",
            model=_one_object_model,
            output_labels_name="labels",
            output_shapes_name=None,
            depth=2,
            chunks=4,
            iou=iou,
        )

    labels = _get_spatial_element(sdata, element_name="labels").data.compute()
    assert labels.min() > 0


def test_segment_crops_to_spatial_bounds() -> None:
    sdata = _channel_selection_sdata()

    sdata = segment(
        sdata,
        image_name="image",
        model=_one_object_model,
        output_labels_name="labels",
        output_shapes_name=None,
        depth=2,
        crd=SpatialBounds(x=(2, 7), y=(1, 4)),
    )

    assert _get_spatial_element(sdata, element_name="labels").shape == (3, 5)


@pytest.mark.parametrize(
    "crd", [(100, 110, 100, 110), SpatialBounds(x=(100, 110), y=(100, 110))], ids=["tuple", "SpatialBounds"]
)
def test_segment_rejects_crd_outside_the_image(crd: tuple[int, int, int, int] | SpatialBounds) -> None:
    sdata = _channel_selection_sdata()

    with pytest.raises(ValueError, match=r"does not overlap image element 'image', which spans x 0\.\.8 and y 0\.\.8"):
        segment(
            sdata,
            image_name="image",
            model=_one_object_model,
            output_labels_name="labels",
            output_shapes_name=None,
            crd=crd,
        )

    assert "labels" not in sdata.labels


@pytest.mark.parametrize("image_channels", [[], ["missing"]])
def test_segment_rejects_invalid_image_channels(image_channels):
    sdata = _channel_selection_sdata()

    with pytest.raises(ValueError, match="image_channels|Image channels"):
        segment(
            sdata,
            image_name="image",
            image_channels=image_channels,
            model=_channel_selection_model,
            output_labels_name="labels",
            output_shapes_name=None,
            channels=[1, 0],
            expected_channel_values=(1,),
        )


@pytest.mark.skipif(not importlib.util.find_spec("cellpose"), reason="requires the cellpose library")
@pytest.mark.usefixtures("cellpose_nuclei_model")
def test_segment(sdata_multi_c_no_backed: SpatialData):
    import torch

    with dask.config.set(scheduler="processes"):
        sdata_multi_c_no_backed = segment(
            sdata_multi_c_no_backed,
            image_name="combine",
            model=cellpose_callable,
            output_labels_name="masks_cellpose",
            output_shapes_name="masks_cellpose_boundaries",
            trim=False,
            chunks=50,
            overwrite=True,
            depth=30,
            crd=[10, 110, 0, 100],
            scale_factors=[2, 2, 2, 2],
            diameter=50,
            cellprob_threshold=-4,
            flow_threshold=0.9,
            pretrained_model="nuclei",
            do_3D=False,
            channels=[1, 0],
            device="cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu",
        )

        assert "masks_cellpose" in sdata_multi_c_no_backed.labels
        assert "masks_cellpose_boundaries" in sdata_multi_c_no_backed.shapes
        assert isinstance(sdata_multi_c_no_backed, SpatialData)


@pytest.mark.skipif(not importlib.util.find_spec("cellpose"), reason="requires the cellpose library")
@pytest.mark.usefixtures("cellpose_nuclei_model")
def test_segment_pseudo_3D(sdata_multi_c_no_backed: SpatialData):
    import torch

    with dask.config.set(scheduler="processes"):
        sdata_multi_c_no_backed = segment(
            sdata_multi_c_no_backed,
            image_name="combine_z",
            model=cellpose_callable,
            output_labels_name="masks_cellpose_3D",
            output_shapes_name="masks_cellpose_3D_boundaries",
            trim=False,
            chunks=(50, 50),
            overwrite=True,
            depth=(20, 20),
            crd=[50, 80, 10, 70],
            scale_factors=[2],
            diameter=None,  # specifying diameter is bugged in cellpose>=4.0.6 when running pseudo 3D segmentation.
            cellprob_threshold=-4,
            flow_threshold=0.9,
            pretrained_model="nuclei",
            channels=[1, 0],
            do_3D=False,  # pseudo 3D
            stitch_threshold=0.5,  # pseudo 3D, we stitch in 3D
            anisotropy=1,
            device="cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu",
        )

        assert "masks_cellpose_3D" in sdata_multi_c_no_backed.labels
        assert isinstance(sdata_multi_c_no_backed, SpatialData)


@pytest.mark.skip(reason="Skipping: 3D segmentation test is time-consuming.")
@pytest.mark.skipif(not importlib.util.find_spec("cellpose"), reason="requires the cellpose library")
@pytest.mark.usefixtures("cellpose_nuclei_model")
def test_segment_3D(sdata_multi_c_no_backed: SpatialData):
    import torch

    with dask.config.set(scheduler="processes"):
        sdata_multi_c_no_backed = segment(
            sdata_multi_c_no_backed,
            image_name="combine_z",
            model=cellpose_callable,
            output_labels_name="masks_cellpose_3D",
            output_shapes_name="masks_cellpose_3D_boundaries",
            trim=False,
            chunks=(50, 50),
            overwrite=True,
            depth=(20, 20),
            crd=[50, 80, 10, 70],
            scale_factors=[2],
            diameter=20,
            cellprob_threshold=-4,
            flow_threshold=0.9,
            pretrained_model="nuclei",
            channels=[1, 0],
            do_3D=True,  #  full 3D
            stitch_threshold=0.0,  # we segment in full 3D
            anisotropy=1,
            device="cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu",
        )

        assert "masks_cellpose_3D" in sdata_multi_c_no_backed.labels
        assert isinstance(sdata_multi_c_no_backed, SpatialData)


@pytest.mark.skipif(not importlib.util.find_spec("instanseg"), reason="requires the instanseg library")
def test_segment_instanseg(sdata_multi_c_no_backed: SpatialData):
    import torch
    from instanseg import InstanSeg

    from harpy.image.segmentation.segmentation_models._instanseg import instanseg_callable

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

    _ = InstanSeg("fluorescence_nuclei_and_cells", verbosity=1, device=device)

    path_model = os.path.join(
        os.environ.get("INSTANSEG_BIOIMAGEIO_PATH"), "fluorescence_nuclei_and_cells/0.1.1/instanseg.pt"
    )

    output_labels_name = ["labels_nuclei_instanseg", "labels_cells_instanseg"]
    output_shapes_name = ["shapes_nuclei_instanseg", "shapes_cells_instanseg"]
    with dask.config.set(scheduler="processes"):
        sdata_multi_c_no_backed = segment(
            sdata_multi_c_no_backed,
            image_name="combine",
            model=instanseg_callable,
            output_labels_name=output_labels_name,
            output_shapes_name=output_shapes_name,
            labels_name_align="labels_cells_instanseg",
            trim=False,
            chunks=50,
            overwrite=True,
            depth=30,
            crd=[10, 110, 0, 100],
            scale_factors=[2, 2, 2, 2],
            device=device,
            instanseg_model=path_model,
            output="all_outputs",
        )

    for _output_labels_name in output_labels_name:
        assert _output_labels_name in sdata_multi_c_no_backed.labels
    for _output_shapes_name in output_shapes_name:
        assert _output_shapes_name in sdata_multi_c_no_backed.shapes

    for _output_labels_name in output_labels_name:
        se = _get_spatial_element(sdata_multi_c_no_backed, element_name=output_labels_name[0])
        assert da.any(se.data).compute()

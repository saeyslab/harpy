from pathlib import Path
from types import SimpleNamespace

import dask.array as da
import numpy as np
import pytest
from spatialdata import SpatialData, read_zarr

from harpy._storage._workspace import _checkpoint, _staging_workspace


def _backed_sdata(tmp_path: Path) -> SpatialData:
    SpatialData().write(tmp_path / "sdata.zarr")
    return read_zarr(tmp_path / "sdata.zarr")


def test_staging_workspace_without_backing_store_yields_none() -> None:
    with _staging_workspace(SpatialData(), function="harpy.im.segment") as workspace:
        assert workspace is None


def test_staging_workspace_lies_beside_the_store_and_is_removed(tmp_path: Path) -> None:
    sdata = _backed_sdata(tmp_path)

    with _staging_workspace(sdata, function="harpy.im.segment") as workspace:
        assert workspace.is_dir()
        assert workspace.parent == tmp_path
        assert workspace.name.startswith(".sdata.zarr.harpy-segment-")

    assert not workspace.exists()


def test_staging_workspace_is_removed_after_an_exception(tmp_path: Path) -> None:
    sdata = _backed_sdata(tmp_path)

    with pytest.raises(RuntimeError, match="computation failed"):
        with _staging_workspace(sdata, function="harpy.im.segment") as workspace:
            (workspace / "labels.zarr").mkdir()
            raise RuntimeError("computation failed")

    assert not workspace.exists()


def test_staging_workspace_rejects_remote_store() -> None:
    # Only `is_backed` and `path` are used, so a stand-in avoids a real remote store.
    sdata = SimpleNamespace(is_backed=lambda: True, path="s3://bucket/sdata.zarr")

    with pytest.raises(ValueError, match=r"harpy\.im\.segment .* remote store 's3://bucket/sdata\.zarr'"):
        with _staging_workspace(sdata, function="harpy.im.segment"):
            pass


@pytest.mark.parametrize("use_workspace", [False, True], ids=["in memory", "in workspace"])
def test_checkpoint_keeps_values_and_chunks(tmp_path: Path, use_workspace: bool) -> None:
    # Irregular chunks, which Zarr can not store as they are.
    array = da.from_array(np.arange(80).reshape(8, 10), chunks=((3, 5), (4, 6)))
    workspace = tmp_path if use_workspace else None

    result = _checkpoint(array, workspace, name="labels")

    assert np.array_equal(result.compute(), array.compute())
    assert result.chunks == array.chunks
    assert (tmp_path / "labels.zarr").is_dir() == use_workspace

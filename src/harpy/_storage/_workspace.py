"""Temporary workspaces beside a SpatialData Zarr store for intermediate results.

Long lazy computations, such as segmentation, write intermediate arrays to disk
instead of holding them in memory. The workspace is a hidden directory beside
the backing store, so on the same filesystem, and is removed when the
computation ends, also after a failure. For example, for ``harpy.im.segment``
on ``/data/sdata.zarr``::

    /data/
    ├── sdata.zarr/                         SpatialData store
    └── .sdata.zarr.harpy-segment-<token>/  Workspace of one call
        └── labels.zarr/                    Intermediate array
"""

from __future__ import annotations

import tempfile
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

import dask.array as da
from spatialdata import SpatialData

from harpy._storage._publication import _cleanup_owned_path


@contextmanager
def _staging_workspace(sdata: SpatialData, function: str) -> Generator[Path | None, None, None]:
    """
    Yield a temporary workspace beside the backing store of `sdata`, removed when the block ends.

    The workspace is removed after success and after an exception. If `sdata`
    is not backed, `None` is yielded, and callers keep intermediate results in
    memory instead.

    Parameters
    ----------
    sdata
        The SpatialData object whose backing store sets the location of the workspace.
    function
        Public name of the function that uses the workspace, such as `"harpy.im.segment"`. Its last part names the
        workspace, and the full name appears in the error for remote stores.

    Raises
    ------
    ValueError
        If `sdata` is backed by a remote store.
    """
    if not sdata.is_backed():
        yield None
        return
    if "://" in str(sdata.path):
        raise ValueError(
            f"{function} writes intermediate results beside the SpatialData Zarr store, which requires a local store, "
            f"but sdata is backed by the remote store '{sdata.path}'. Use a SpatialData object backed by a local Zarr "
            "store, or one that is not backed, which keeps intermediate results in memory."
        )
    root = Path(sdata.path)
    operation = function.rsplit(".", 1)[-1]
    workspace = Path(tempfile.mkdtemp(prefix=f".{root.name}.harpy-{operation}-", dir=root.parent))
    try:
        yield workspace
    finally:
        _cleanup_owned_path(workspace)


def _checkpoint(array: da.Array, workspace: Path | None, name: str) -> da.Array:
    """
    Compute `array` once, so that later steps read the result instead of computing it again.

    With a workspace, the result is written to `workspace / f"{name}.zarr"` and
    read back with the chunks of `array`. Without one, it is persisted in memory.
    """
    if workspace is None:
        return array.persist()
    path = str(workspace / f"{name}.zarr")
    # Zarr stores regular chunks only.
    array.rechunk(array.chunksize).to_zarr(path)
    return da.from_zarr(path).rechunk(array.chunks)

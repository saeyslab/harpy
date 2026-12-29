"""Write a reader's store into a hidden staging store, and publish it only once it is complete.

A reader that writes a whole store writes it into a staging store next to ``output``, and renames it to
``output`` only after every element is written. A failed read then leaves no partial store at ``output``,
and an existing store at ``output`` is replaced only by a complete one.
"""

from __future__ import annotations

import shutil
import uuid
from pathlib import Path

import zarr
from spatialdata import SpatialData

from harpy.io._read_zarr import read_zarr
from harpy.metadata._registry import _HARPY_METADATA_KEY, _PROVENANCE_METADATA_KEY


def _validate_replaceable_output(output: Path, *, reader: str, reader_name: str) -> None:
    """Require the existing store at ``output`` to be created by ``reader``, before it is replaced.

    Only the root attributes are read, for ``harpy.provenance.reader``, so that the check does not load
    the store's elements. ``reader_name`` names the reader in the error messages.
    """
    try:
        attrs = zarr.open_group(output, mode="r").attrs.asdict()
    except Exception as error:
        raise ValueError(
            f"Refusing to replace unreadable or non-SpatialData output: {output}. Choose another output, or "
            "remove it yourself if it may be deleted."
        ) from error
    harpy_metadata = attrs.get(_HARPY_METADATA_KEY)
    provenance = harpy_metadata.get(_PROVENANCE_METADATA_KEY) if isinstance(harpy_metadata, dict) else None
    if not isinstance(provenance, dict) or provenance.get("reader") != reader:
        raise ValueError(
            f"Refusing to replace SpatialData output not created by the {reader_name} reader: {output}. Choose "
            "another output, or remove it yourself if it may be deleted."
        )


def _unique_sibling(output: Path, *, reader: str, purpose: str) -> Path:
    """Return an unused hidden sibling of ``output`` for the staging or backup store of ``reader``."""
    while True:
        candidate = output.with_name(f".{output.name}.{reader}-{uuid.uuid4().hex}.{purpose}")
        if not candidate.exists():
            return candidate


def _publish_staging_store(staging: Path, output: Path, *, reader: str, replace_existing: bool) -> SpatialData:
    """Rename a complete staging store to ``output``, and return it reopened, with lazy tables.

    An existing store at ``output`` is moved to a backup first, and restored if the rename or the
    reopening fails; the staging store is then back in place, for the caller to remove.
    """
    if output.exists() != replace_existing:
        raise RuntimeError(
            f"{output} was created or removed by another process while the reader wrote it. Read again once no "
            "other process writes to it."
        )

    backup = _unique_sibling(output, reader=reader, purpose="backup") if replace_existing else None
    if backup is not None:
        output.replace(backup)
    try:
        staging.replace(output)
        result = read_zarr(output)
    except Exception:
        if output.exists() and not staging.exists():
            output.replace(staging)
        if backup is not None and backup.exists() and not output.exists():
            backup.replace(output)
        raise
    else:
        if backup is not None:
            _remove_generated_path(backup)
        return result


def _remove_generated_path(path: Path) -> None:
    """Remove a reader's staging or backup store if it exists."""
    if path.is_dir():
        shutil.rmtree(path)
    elif path.exists():
        path.unlink()

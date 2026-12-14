"""Private storage infrastructure shared by Harpy readers and writers.

``_publication`` owns filesystem publication, backups, rollback and cleanup;
it does not serialize or reopen payloads. ``_spatialdata`` writes and reopens
whole SpatialData elements through SpatialData's I/O APIs. ``_anndata``
encodes AnnData components in Zarr and decodes them lazily, eagerly or as
storage-backed handles. ``_workspace`` provides temporary workspaces beside a
store for intermediate results of long computations.

Format-specific callers use the shared publisher and remain responsible for
restoring their affected in-memory objects and metadata after a failure.

See ``docs/development/storage.md`` ("Storage writes and overwrite guarantees")
for replacement scopes, the staging lifecycle and recovery responsibilities.
"""

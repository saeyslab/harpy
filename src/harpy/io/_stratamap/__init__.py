"""Read the DRAGEN output of an Illumina StrataMap experiment into a SpatialData object."""

# Only the reader is public, as in Harpy's hp.io: the docstring of stratamap() gives the names of
# the elements, tables, coordinate systems and keys that it writes.
from harpy.io._stratamap._reader import stratamap

__all__ = ["stratamap"]

"""Define package version"""

import importlib.metadata
import os
from importlib.metadata import PackageNotFoundError, version

from packaging.version import Version

__version__ = importlib.metadata.version("harpy-analysis")

# see geopandas https://geopandas.org/en/stable/ and https://github.com/geopandas/geopandas/releases/tag/v1.0.0
# removing this could mean only supporting gepandas >=1.0.0 and shapely 2
os.environ["USE_PYGEOS"] = "0"


DASK_THRESHOLD = Version("2024.11.2")

try:
    dask_ver = Version(version("dask"))
except PackageNotFoundError:
    dask_ver = None

if dask_ver is not None and dask_ver > DASK_THRESHOLD:
    os.environ["DASK_DATAFRAME__QUERY_PLANNING"] = "True"
else:
    os.environ["DASK_DATAFRAME__QUERY_PLANNING"] = (
        "False"  # avoid newer dataframe backends, see  https://github.com/dask/dask/issues/11146
    )


# import submodules in specific order to avoid circular imports
# use aliases from more convenient names
# isort: off
from harpy import utils  # noqa: E402
from harpy import aggregation  # noqa: E402
from harpy import externals  # noqa: E402
from harpy import io  # noqa: E402
from harpy import datasets  # noqa: E402
from harpy import image as im  # noqa: E402
from harpy import plot as pl  # noqa: E402
from harpy import points as pt  # noqa: E402
from harpy import qc  # noqa: E402
from harpy import shape as sh  # noqa: E402
from harpy import table as tb  # noqa: E402
from harpy._spatial_bounds import SpatialBounds  # noqa: E402
from harpy.metadata import (  # noqa: E402
    get_coordinate_system_metadata,
    get_element_coordinate_system,
    get_element_microns_per_pixel,
    validate_coordinate_system_metadata,
)
# isort: on

__all__ = [
    "SpatialBounds",
    "get_coordinate_system_metadata",
    "get_element_coordinate_system",
    "get_element_microns_per_pixel",
    "validate_coordinate_system_metadata",
    "utils",
    "aggregation",
    "externals",
    "io",
    "datasets",
    "im",
    "pl",
    "pt",
    "qc",
    "sh",
    "tb",
    "__version__",
]

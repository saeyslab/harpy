# The imports below come after setting numba's cache directory, which has to precede them.
# ruff: noqa: E402
import os
import tempfile

import numba

# Each pytest-xdist worker (``pytest -n auto``) gets its own numba cache directory, which later runs
# with the same worker id reuse. numba updates the cache index of a ``cache=True`` function without
# a lock: workers that compile the same function for different dtypes at the same time can leave an
# entry that points at code compiled for another dtype, and later runs then fail or return wrong
# values. numba fixes where a function caches when the function is decorated, that is when its
# module is imported, so this comes before the imports below, which import Harpy's kernels. Without
# pytest-xdist nothing changes.
_WORKER = os.environ.get("PYTEST_XDIST_WORKER")
if _WORKER is not None:
    _NUMBA_CACHE_DIR = os.path.join(
        os.environ.get("NUMBA_CACHE_DIR") or os.path.join(tempfile.gettempdir(), "harpy-numba-cache"), _WORKER
    )
    # numba reads NUMBA_CACHE_DIR when it is imported, which a pytest plugin may have done already,
    # and again when it reloads its configuration
    os.environ["NUMBA_CACHE_DIR"] = _NUMBA_CACHE_DIR
    numba.config.CACHE_DIR = _NUMBA_CACHE_DIR

import dask
import pytest
from spatialdata import read_zarr
from spatialdata.datasets import blobs

from harpy.aggregation.moments._aggregator import _image_kernel
from harpy.datasets.cluster_blobs import cluster_blobs
from harpy.datasets.pixie_example import pixie_example
from harpy.datasets.proteomics import mibi_example
from harpy.datasets.registry import get_registry
from harpy.datasets.transcriptomics import (
    resolve_example,
    resolve_example_multiple_coordinate_systems,
    visium_hd_example_custom_binning,
)
from harpy.table._allocation_intensity import aggregate_image


def pytest_configure(config):
    """Limit Dask's threads in each pytest-xdist worker, and check that Harpy's kernels cache in its own directory.

    Every worker process runs Dask's threaded scheduler, which by default starts
    one thread per CPU core; with one worker per core that oversubscribes the
    machine. Tests that set a scheduler or ``num_workers`` themselves override
    this locally.
    """
    if _WORKER is not None:
        dask.config.set(num_workers=2)
        cache_path = _image_kernel._cache.cache_path
        if not cache_path.startswith(_NUMBA_CACHE_DIR):
            raise pytest.UsageError(
                f"numba caches Harpy's kernels in '{cache_path}', not in the directory of pytest-xdist worker "
                f"'{_WORKER}', '{_NUMBA_CACHE_DIR}': Harpy was imported before conftest.py set NUMBA_CACHE_DIR. "
                "Import Harpy, in conftest.py or a pytest plugin, only after that setting at the top of conftest.py."
            )


@pytest.fixture
def sdata_multi_c(tmpdir):
    sdata = mibi_example()
    # backing store for specific unit test
    sdata.write(os.path.join(tmpdir, "sdata.zarr"))
    sdata = read_zarr(os.path.join(tmpdir, "sdata.zarr"))
    yield sdata


@pytest.fixture
def sdata_multi_c_no_backed():
    sdata = mibi_example()
    yield sdata


@pytest.fixture
def sdata_transcripts(tmpdir):
    sdata = resolve_example()
    # backing store for specific unit test
    sdata.write(os.path.join(tmpdir, "sdata_transcriptomics.zarr"))
    sdata = read_zarr(os.path.join(tmpdir, "sdata_transcriptomics.zarr"))
    yield sdata


@pytest.fixture
def sdata_transcripts_no_backed():
    sdata = resolve_example()
    yield sdata


@pytest.fixture
def sdata_transcripts_mul_coord(tmpdir):
    sdata = resolve_example_multiple_coordinate_systems()
    # backing store for specific unit test
    sdata.write(os.path.join(tmpdir, "sdata_transcriptomics.zarr"))
    sdata = read_zarr(os.path.join(tmpdir, "sdata_transcriptomics.zarr"))
    yield sdata


@pytest.fixture
def sdata_bin():
    sdata = visium_hd_example_custom_binning()
    yield sdata


@pytest.fixture
def sdata_blobs():
    sdata = cluster_blobs(
        shape=(512, 512), n_cell_types=10, n_cells=100, noise_level_channels=1.2, noise_level_nuclei=1.2, seed=10
    )
    yield sdata


@pytest.fixture
def sdata():
    yield blobs(length=1000, n_channels=3)


@pytest.fixture
def sdata_pixie():
    sdata = pixie_example()
    yield sdata


@pytest.fixture
def sdata_pixie_intensities():
    sdata = pixie_example()
    sdata = aggregate_image(
        sdata,
        image_name="raw_image_fov0",
        labels_name="label_whole_fov0",
        to_coordinate_system="fov0",
        mode="sum",
        output_table_name="table_intensities",
        overwrite=True,
    )
    sdata = aggregate_image(
        sdata,
        image_name="raw_image_fov1",
        labels_name="label_whole_fov1",
        to_coordinate_system="fov1",
        mode="sum",
        output_table_name="table_intensities",
        append=True,
        overwrite=True,
    )
    yield sdata


@pytest.fixture
def path_dataset_markers():
    registry = get_registry()
    return registry.fetch("transcriptomics/resolve/mouse/dummy_markers.csv")


@pytest.fixture
def path_transcripts():
    registry = get_registry()
    return registry.fetch("transcriptomics/resolve/mouse/20272_slide1_A1-1_results_4288_2144.txt")

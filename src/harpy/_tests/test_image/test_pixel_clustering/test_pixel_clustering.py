import importlib.util
from contextlib import ExitStack

import dask
import numpy as np
import pytest
from dask.distributed import Client, LocalCluster

from harpy.utils._keys import _SPATIAL


@pytest.mark.skipif(not importlib.util.find_spec("flowsom"), reason="requires the flowSOM library")
@pytest.mark.parametrize("client", [True, False])
def test_flowsom(sdata_blobs, client):
    import flowsom as fs

    from harpy.image.pixel_clustering._clustering import flowsom

    image_name = "blobs_image"
    channels = ["lineage_0", "lineage_1", "lineage_5", "lineage_9"]
    fraction = 0.1

    batch_model = fs.models.BatchFlowSOMEstimator

    with ExitStack() as stack:
        dask_client = None
        if client:
            # Closed when the block ends, also if flowsom raises: otherwise the client stays Dask's default
            # scheduler for the later tests of this process.
            cluster = stack.enter_context(LocalCluster(n_workers=1, threads_per_worker=4))
            dask_client = stack.enter_context(Client(cluster))

        sdata_blobs, fsom, mapping = flowsom(
            sdata_blobs,
            image_name=[image_name],
            output_cluster_labels_name=[f"{image_name}_clusters"],
            output_metacluster_labels_name=[f"{image_name}_metaclusters"],
            channels=channels,
            fraction=fraction,
            n_clusters=20,
            random_state=100,
            chunks=(1, 200, 200),
            model=batch_model,
            client=dask_client,
            overwrite=True,
        )

    assert f"{image_name}_clusters" in sdata_blobs.labels
    assert f"{image_name}_metaclusters" in sdata_blobs.labels
    assert fsom.model._is_fitted
    assert int(fraction * np.prod(sdata_blobs[image_name].shape[1:])) == fsom.get_cell_data().shape[0]
    assert (fsom.get_cell_data().var.index == channels).all()

    # sanity check for consistency between flowsom object and sdata object.
    coord = fsom.get_cell_data().obsm[_SPATIAL][-2]
    assert (
        fsom.get_cell_data()[-2].to_df()["lineage_9"].values[0]
        == sdata_blobs[image_name].sel(c=["lineage_9"]).data[0, coord[0], coord[1]].compute()
    )


@pytest.mark.skipif(not importlib.util.find_spec("flowsom"), reason="requires the flowSOM library")
def test_flowsom_multi_c(sdata_multi_c_no_backed):
    import flowsom as fs

    from harpy.image.pixel_clustering._clustering import flowsom

    batch_model = fs.models.BatchFlowSOMEstimator

    image_name = "raw_image"
    fraction = 0.1

    with dask.config.set(scheduler="threads"):
        sdata_multi_c_no_backed, fsom, mapping = flowsom(
            sdata_multi_c_no_backed,
            image_name=[image_name],
            output_cluster_labels_name=[f"{image_name}_clusters"],
            output_metacluster_labels_name=[f"{image_name}_metaclusters"],
            fraction=fraction,
            n_clusters=20,
            random_state=100,
            chunks=(1, 200, 200),
            model=batch_model,
            overwrite=True,
        )

    assert f"{image_name}_clusters" in sdata_multi_c_no_backed.labels
    assert f"{image_name}_metaclusters" in sdata_multi_c_no_backed.labels
    assert fsom.model._is_fitted
    assert int(fraction * np.prod(sdata_multi_c_no_backed[image_name].shape[1:])) == fsom.get_cell_data().shape[0]

    # sanity check for consistency between flowsom object and sdata object.
    coord = fsom.get_cell_data().obsm[_SPATIAL][-2]
    assert (
        fsom.get_cell_data()[-2].to_df()["0"].values[0]
        == sdata_multi_c_no_backed[image_name].sel(c=[0]).data[0, coord[0], coord[1]].compute()
    )


@pytest.mark.skipif(not importlib.util.find_spec("flowsom"), reason="requires the flowSOM library")
def test_flowsom_algo(sdata_multi_c_no_backed):
    from flowsom import FlowSOM

    adata = sdata_multi_c_no_backed.tables["table_intensities"]
    fsom = FlowSOM(adata, cols_to_use=[0, 1], xdim=10, ydim=10, n_clusters=10, seed=10)

    assert len(fsom.get_cell_data()) == len(adata)

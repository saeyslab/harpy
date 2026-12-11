import importlib
import os

import dask
import dask.array as da
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest
from spatialdata import SpatialData
from spatialdata.models import Labels2DModel

from harpy import SpatialBounds
from harpy.plot._flowsom import pixel_clusters, pixel_clusters_heatmap


def test_plot_pixel_clusters_rejects_crd_outside_the_labels() -> None:
    labels = Labels2DModel.parse(da.ones((30, 40), dtype=np.uint32), dims=("y", "x"))
    sdata = SpatialData(labels={"clusters": labels})

    with pytest.raises(ValueError, match=r"does not overlap labels element 'clusters', which spans x 0\.\.40"):
        pixel_clusters(sdata, labels_name="clusters", crd=SpatialBounds(x=(100, 200), y=(100, 200)))


@pytest.mark.skipif(not importlib.util.find_spec("flowsom"), reason="requires the flowSOM library")
def test_plot_pixel_clusters(sdata_blobs, tmp_path):
    import flowsom as fs

    from harpy.image.pixel_clustering._clustering import flowsom
    from harpy.table.pixel_clustering._cluster_intensity import cluster_intensity_SOM

    batch_model = fs.models.BatchFlowSOMEstimator

    matplotlib.use("Agg")

    image_name = "blobs_image"
    channels = ["lineage_0", "lineage_1", "lineage_5", "lineage_9"]
    fraction = 0.1

    with dask.config.set(scheduler="threads"):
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
            overwrite=True,
        )

    assert f"{image_name}_clusters" in sdata_blobs.labels
    assert f"{image_name}_metaclusters" in sdata_blobs.labels
    assert fsom.model._is_fitted

    pixel_clusters(
        sdata_blobs,
        labels_name=f"{image_name}_metaclusters",
        figsize=(10, 10),
        coordinate_systems="global",
        crd=(100, 300, 100, 300),
        output=os.path.join(tmp_path, "pixel_metaclusters.png"),
    )

    fig, axes = plt.subplots(1, 2, figsize=(20, 5))

    pixel_clusters(
        sdata_blobs,
        labels_name=f"{image_name}_clusters",
        crd=(100, 300, 100, 300),
        ax=axes[0],
    )

    pixel_clusters(
        sdata_blobs,
        labels_name=f"{image_name}_metaclusters",
        crd=SpatialBounds(x=(100, 300), y=(100, 300)),
        ax=axes[1],
    )

    fig.savefig(os.path.join(tmp_path, "pixel_clusters_metaclusters"), bbox_inches="tight")
    plt.close()

    sdata_blobs = cluster_intensity_SOM(
        sdata_blobs,
        mapping=mapping,
        image_name=[image_name],
        labels_name=[f"{image_name}_clusters"],
        to_coordinate_system=["global"],
        output_table_name="counts_clusters",
        chunks="auto",
        overwrite=True,
    )

    fig, axes = plt.subplots(2, 1, figsize=(30, 40))

    pixel_clusters_heatmap(
        sdata_blobs,
        table_name="counts_clusters",
        ax=axes[0],
        metaclusters=True,
        linewidths=0.01,
        z_score=True,
    )

    pixel_clusters_heatmap(
        sdata_blobs,
        table_name="counts_clusters",
        ax=axes[1],
        metaclusters=False,
        linewidths=0.01,
        z_score=True,
    )

    fig.savefig(os.path.join(tmp_path, "pixel_clusters_heatmap"), bbox_inches="tight")
    plt.close()

import dask.array as da
import numpy as np
import pandas as pd
import pytest
import zarr
from anndata import AnnData
from scipy import ndimage
from spatialdata import SpatialData, read_zarr
from spatialdata.models import Image2DModel, Image3DModel, Labels2DModel, Labels3DModel, TableModel
from spatialdata.transformations import Translation
from xrspatial import zonal_stats

import harpy as hp
import harpy._storage._anndata as anndata_storage
import harpy.table._allocation_intensity as image_aggregation_module
from harpy.aggregation import DistributionAggregator, MomentAggregator
from harpy.image.segmentation._align_masks import align_labels
from harpy.table._allocation_intensity import aggregate_image
from harpy.table._regionprops import add_regionprops
from harpy.utils._keys import _CELLSIZE_KEY, _INSTANCE_KEY, _REGION_KEY, _SPATIAL


def test_allocate_intensity_import_warns_and_resolves_to_aggregate_image():
    message = r"harpy\.tb\.allocate_intensity is deprecated .* Use harpy\.tb\.aggregate_image, which takes the same arguments\."
    for namespace in (hp.tb, image_aggregation_module):
        with pytest.warns(FutureWarning, match=message) as record:
            assert namespace.allocate_intensity is aggregate_image
        assert [warning.filename for warning in record] == [__file__]


def test_integration_aggregate_image(sdata_multi_c_no_backed: SpatialData):
    # Integration test for aligning masks, aggregating image intensities, and adding region properties to
    # sdata.tables["table_intensities"].obs

    sdata_multi_c_no_backed = align_labels(
        sdata_multi_c_no_backed,
        labels_name_1="masks_nuclear",
        labels_name_2="masks_whole",
        output_labels_name="masks_nuclear_aligned",
        output_shapes_name=None,
        overwrite=True,
        chunks=256,
        depth=100,
    )

    assert "masks_nuclear_aligned" in sdata_multi_c_no_backed.labels

    sdata_multi_c_no_backed = aggregate_image(
        sdata_multi_c_no_backed,
        image_name="raw_image",
        labels_name="masks_whole",
        output_table_name="table_intensities",
        obs_stats=("max"),
        chunks=100,
        append=False,
        overwrite=True,
    )

    sdata_multi_c_no_backed = aggregate_image(
        sdata_multi_c_no_backed,
        image_name="raw_image",
        labels_name="masks_nuclear_aligned",
        output_table_name="table_intensities",
        obs_stats=("max"),
        chunks=100,
        append=True,
        overwrite=True,
    )

    sdata_multi_c_no_backed = add_regionprops(
        sdata_multi_c_no_backed,
        labels_name=["masks_whole", "masks_nuclear_aligned"],
        table_name="table_intensities",
        output_table_name="table_intensities",
        overwrite=True,
    )

    assert isinstance(sdata_multi_c_no_backed, SpatialData)

    assert isinstance(sdata_multi_c_no_backed.tables["table_intensities"], AnnData)

    assert sdata_multi_c_no_backed.tables["table_intensities"].shape == (1299, 22)

    channel_0 = sdata_multi_c_no_backed["raw_image"].c.data[0]
    assert f"max_{channel_0}" in sdata_multi_c_no_backed.tables["table_intensities"].obs.columns


def test_aggregate_image(sdata_multi_c_no_backed: SpatialData):
    sdata_multi_c_no_backed = aggregate_image(
        sdata_multi_c_no_backed,
        image_name="raw_image",
        labels_name="masks_whole",
        output_table_name="table_intensities",
        mode="mean",
        chunks=100,
        append=False,
        channels=[0, 4, 5],
        overwrite=True,
    )

    assert isinstance(sdata_multi_c_no_backed, SpatialData)

    # check if calculated values are same as the ones obtained via zonal_stats (used by spatialdata)
    # ``zonal_stats`` is much slower than the ``aggregate_image`` implementation.
    df = zonal_stats(
        sdata_multi_c_no_backed["masks_whole"],
        sdata_multi_c_no_backed["raw_image"][0],
        stats_funcs=["mean"],
    ).compute()
    assert np.allclose(df["mean"].values[1:], sdata_multi_c_no_backed["table_intensities"].to_df()["0"].values)

    assert isinstance(sdata_multi_c_no_backed.tables["table_intensities"], AnnData)


def test_aggregate_image_rechunks_labels_when_chunks_differ(sdata_multi_c_no_backed: SpatialData):
    # Reference values computed when image and labels share chunks.
    reference = (
        aggregate_image(
            sdata_multi_c_no_backed,
            image_name="raw_image",
            labels_name="masks_whole",
            output_table_name="table_reference",
            mode="mean",
            append=False,
            channels=[0],
            overwrite=True,
        )
        .tables["table_reference"]
        .to_df()["0"]
        .values
    )

    # Give the labels a different spatial chunk size than the image.
    sdata_multi_c_no_backed["masks_whole"] = sdata_multi_c_no_backed["masks_whole"].chunk({"y": 256, "x": 256})

    # Previously this raised in RasterAggregator ("Please rechunk"); now the aggregator's
    # labels are auto-aligned onto the image's spatial chunks.
    sdata_multi_c_no_backed = aggregate_image(
        sdata_multi_c_no_backed,
        image_name="raw_image",
        labels_name="masks_whole",
        output_table_name="table_mismatched_chunks",
        mode="mean",
        append=False,
        channels=[0],
        overwrite=True,
    )

    values = sdata_multi_c_no_backed.tables["table_mismatched_chunks"].to_df()["0"].values

    # Rechunking must not change the computed values.
    assert np.allclose(values, reference)


def test_aggregate_image_rechunks_labels_with_other_chunk_boundaries(sdata_multi_c_no_backed: SpatialData):
    reference = (
        aggregate_image(
            sdata_multi_c_no_backed,
            image_name="raw_image",
            labels_name="masks_whole",
            output_table_name="table_reference",
            channels=[0],
            overwrite=True,
        )
        .tables["table_reference"]
        .to_df()["0"]
        .values
    )

    # Same chunk size, other chunk boundaries, as a crop that does not start on the chunk grid gives.
    shifted = (100, 256, 156)
    sdata_multi_c_no_backed["raw_image"] = sdata_multi_c_no_backed["raw_image"].chunk({"y": shifted, "x": shifted})
    sdata_multi_c_no_backed["masks_whole"] = sdata_multi_c_no_backed["masks_whole"].chunk({"y": 256, "x": 256})

    sdata_multi_c_no_backed = aggregate_image(
        sdata_multi_c_no_backed,
        image_name="raw_image",
        labels_name="masks_whole",
        output_table_name="table_shifted_chunks",
        channels=[0],
        overwrite=True,
    )

    values = sdata_multi_c_no_backed.tables["table_shifted_chunks"].to_df()["0"].values
    np.testing.assert_allclose(values, reference, rtol=1e-6)


def test_aggregate_image_places_statistics_and_centers(sdata_multi_c_no_backed: SpatialData):
    # The values of the statistics are tested in test_moments.py; this checks where aggregate_image puts them:
    # which channels, which columns of .X and .obs, which rows, and the (x, y) order in .obsm. Channels out of
    # order catch a sorted order; "max" first in obs_stats checks that max and min come last in .obs.
    channels = [4, 0]
    sdata_multi_c_no_backed = aggregate_image(
        sdata_multi_c_no_backed,
        image_name="raw_image",
        labels_name="masks_whole",
        output_table_name="table_intensities",
        channels=channels,
        mode="mean",
        obs_stats=["max", "count", "sum"],
        chunks=100,
        overwrite=True,
    )
    adata = sdata_multi_c_no_backed.tables["table_intensities"]
    assert list(adata.var_names) == ["4", "0"]
    statistics = [_CELLSIZE_KEY, "sum_4", "sum_0", "max_4", "max_0"]
    assert [column for column in adata.obs.columns if column in statistics] == statistics

    image = sdata_multi_c_no_backed["raw_image"].data.compute()
    mask = sdata_multi_c_no_backed["masks_whole"].data.compute()
    labels = adata.obs[_INSTANCE_KEY].to_numpy()

    def per_channel(statistic):
        return np.column_stack([statistic(image[channel], labels=mask, index=labels) for channel in channels])

    np.testing.assert_allclose(np.asarray(adata.X), per_channel(ndimage.mean), rtol=1e-6)
    np.testing.assert_allclose(adata.obs[["sum_4", "sum_0"]], per_channel(ndimage.sum_labels), rtol=1e-6)
    np.testing.assert_array_equal(adata.obs[["max_4", "max_0"]], per_channel(ndimage.maximum))
    np.testing.assert_array_equal(adata.obs[_CELLSIZE_KEY], ndimage.sum_labels(np.ones(mask.shape), mask, labels))
    # .obsm holds (x, y); ndimage gives (y, x)
    centers = np.array(ndimage.center_of_mass(np.ones(mask.shape), mask, labels))
    np.testing.assert_allclose(adata.obsm[_SPATIAL], centers[:, ::-1], rtol=1e-12)


@pytest.mark.parametrize(
    ("obs_stats", "expected_columns"),
    [(["mean", "count"], [_CELLSIZE_KEY]), (["mean"], []), ([], [])],
)
def test_aggregate_image_obs_stats_containing_the_mode(
    sdata_multi_c_no_backed: SpatialData, obs_stats: list[str], expected_columns: list[str]
):
    # the mode goes to .X only; the other statistics in obs_stats still go to .obs
    sdata_multi_c_no_backed = aggregate_image(
        sdata_multi_c_no_backed,
        image_name="raw_image",
        labels_name="masks_whole",
        output_table_name="table_intensities",
        mode="mean",
        obs_stats=obs_stats,
        channels=[0],
        overwrite=True,
    )
    obs = sdata_multi_c_no_backed.tables["table_intensities"].obs
    assert [column for column in obs.columns if column not in (_INSTANCE_KEY, _REGION_KEY)] == expected_columns
    if expected_columns:
        mask = sdata_multi_c_no_backed["masks_whole"].data.compute()
        assert obs[_CELLSIZE_KEY].sum() == np.count_nonzero(mask)


_CHANNELS = ["DAPI", "CD3", "CD8"]


def _small_sdata(ndim, with_nan):
    """Labels ``cells`` of 12 instances that cross chunk borders, and a float32 image ``image``, both translated."""
    rng = np.random.default_rng(0)
    mask = np.zeros((4, 24, 32) if ndim == 3 else (24, 32), dtype=np.uint32)
    for i in range(12):
        y, x = 8 * (i // 4), 8 * (i % 4)
        mask[..., y : y + 6, x : x + 4 + i % 4] = 3 * i + 5
    image = rng.normal(size=(3, *mask.shape)).astype(np.float32)
    if with_nan:
        image[1][mask == 0] = np.nan  # background, which no policy reports
        image[1, ..., 2, 2] = np.nan  # some pixels of instance 5
        image[2][mask == 11] = np.nan  # every pixel of instance 11
    chunks = (3, 10, 12)[-ndim:]
    labels_model, image_model = (Labels3DModel, Image3DModel) if ndim == 3 else (Labels2DModel, Image2DModel)
    dims = ("z", "y", "x")[-ndim:]
    transformations = {"global": Translation([100.0, 1000.0], axes=("x", "y"))}
    return SpatialData(
        images={
            "image": image_model.parse(
                da.from_array(image, (2, *chunks)),
                dims=("c", *dims),
                c_coords=_CHANNELS,
                transformations=transformations.copy(),
            )
        },
        labels={
            "cells": labels_model.parse(da.from_array(mask, chunks), dims=dims, transformations=transformations.copy())
        },
    )


@pytest.mark.parametrize("nan_policy", ["propagate", "omit"])
@pytest.mark.parametrize("mode", ["mean", "median"])
@pytest.mark.parametrize("ndim", [2, 3])
def test_aggregate_image_distribution_statistics(ndim, mode, nan_policy):
    """Mixed with moment statistics, everything holds the output of its aggregator, per instance."""
    sdata = _small_sdata(ndim, with_nan=True)
    channels = ["CD8", "CD3"]  # not in the order of the image
    aggregate_image(
        sdata,
        image_name="image",
        labels_name="cells",
        output_table_name="table",
        channels=channels,
        mode=mode,
        obs_stats=["q0.9", "max", "median", "mean", "count", "q0.10", "mad", "min", "sum", "iqr", "q.1"],
        nan_policy=nan_policy,
    )
    adata = sdata.tables["table"]

    # the moment statistics with max and min last, then the distribution statistics as requested, without the mode
    moment_stats = [stat for stat in ("mean", "sum", "max", "min") if stat != mode]
    distribution_stats = [stat for stat in ("q0.9", "median", "q0.1", "mad", "iqr") if stat != mode]
    columns = {stat: [f"{stat}_{channel}" for channel in channels] for stat in (*moment_stats, *distribution_stats)}
    before_count = columns["mean"] if mode == "median" else []
    assert list(adata.obs.columns) == [
        _INSTANCE_KEY,
        _REGION_KEY,
        *before_count,
        _CELLSIZE_KEY,
        *(column for stat in columns if stat != "mean" for column in columns[stat]),
    ]
    assert list(adata.var_names) == channels
    assert adata.X.dtype == np.float32

    mask = sdata["cells"].data
    image = sdata["image"].data[[_CHANNELS.index(channel) for channel in channels]]
    expected = DistributionAggregator(mask, image).aggregate_stats(
        ("median", "quantiles", "iqr", "mad"), q=(0.1, 0.9), nan_policy=nan_policy
    )
    if ndim == 2:  # MomentAggregator takes 3D arrays only
        mask, image = mask[None], image[:, None]
    names = ("mean", "sum", "max", "min", "count", "center_of_mass")
    moments = MomentAggregator(mask.rechunk(image.chunks[1:]), image).aggregate_stats(names, nan_policy=nan_policy)
    expected.update(zip(names, moments, strict=True))
    ids = adata.obs[_INSTANCE_KEY].to_numpy()
    np.testing.assert_array_equal(ids, 3 * np.arange(12) + 5)
    expected = {name: frame.set_index(_INSTANCE_KEY).loc[ids].to_numpy() for name, frame in expected.items()}

    np.testing.assert_array_equal(adata.X, expected[mode])
    for stat in columns:
        np.testing.assert_array_equal(adata.obs[columns[stat]], expected[stat], err_msg=stat)
    np.testing.assert_array_equal(adata.obs[_CELLSIZE_KEY], expected["count"][:, 0])
    z, y, x = expected["center_of_mass"].T
    centers = np.column_stack([x + 100, y + 1000] if ndim == 2 else [z, x + 100, y + 1000])
    np.testing.assert_allclose(adata.obsm[_SPATIAL], centers, rtol=1e-12)
    # the policy reached both aggregators: instance 5 has some NaN pixels in CD3, instance 11 only NaN in CD8
    values = np.column_stack([adata.X, adata.obs[[column for stat in columns for column in columns[stat]]]])
    cd8, cd3 = values[:, ::2], values[:, 1::2]
    assert (np.isnan(cd3[ids == 5]) == (nan_policy == "propagate")).all()
    assert np.isnan(cd8[ids == 11]).all()
    assert np.isfinite(values[~np.isin(ids, (5, 11))]).all()


@pytest.mark.parametrize("mode", ["mean", "median"])
def test_aggregate_image_nan_policy_raise(mode):
    kwargs = {"image_name": "image", "labels_name": "cells", "output_table_name": "table", "mode": mode}
    with pytest.raises(ValueError, match="nan_policy='raise' allows no NaN pixels"):
        aggregate_image(_small_sdata(2, with_nan=True), nan_policy="raise", **kwargs)
    # NaN pixels in the background only
    sdata = _small_sdata(2, with_nan=False)
    image, mask = sdata["image"], sdata["cells"].data
    sdata["image"] = image.copy(data=da.where(mask == 0, np.float32(np.nan), image.data))
    aggregate_image(sdata, nan_policy="raise", **kwargs)
    assert np.isfinite(sdata.tables["table"].X).all()


@pytest.mark.parametrize("ndim", [2, 3])
def test_aggregate_image_count_with_the_median_only(ndim, monkeypatch):
    """The count then comes from DistributionAggregator, without a pass of MomentAggregator."""
    sdata = _small_sdata(ndim, with_nan=True)
    kwargs = {"image_name": "image", "labels_name": "cells", "obs_stats": "count", "calculate_center_of_mass": False}
    aggregate_image(sdata, output_table_name="expected", mode="mean", **kwargs)

    def fail(*args, **kwargs):
        raise AssertionError("MomentAggregator was created")

    monkeypatch.setattr(image_aggregation_module, "MomentAggregator", fail)
    aggregate_image(sdata, output_table_name="table", mode="median", **kwargs)

    obs, expected = (sdata.tables[name].obs.reset_index(drop=True) for name in ("table", "expected"))
    pd.testing.assert_frame_equal(obs, expected)
    assert _SPATIAL not in sdata.tables["table"].obsm


def test_aggregate_image_appends_distribution_statistics():
    sdata = _small_sdata(2, with_nan=False)
    # other instance ids, and one instance less
    more = sdata["cells"].data
    sdata["more"] = sdata["cells"].copy(data=da.where(more == 5, 0, more * 2).astype(more.dtype))
    kwargs = {"image_name": "image", "mode": "median", "obs_stats": ["q0.1", "mad", "count"]}
    for labels_name in ("cells", "more"):
        aggregate_image(sdata, labels_name=labels_name, output_table_name=f"only_{labels_name}", **kwargs)
        aggregate_image(sdata, labels_name=labels_name, output_table_name="both", append=True, **kwargs)

    both = sdata.tables["both"]
    assert both.uns[TableModel.ATTRS_KEY][TableModel.REGION_KEY] == ["cells", "more"]
    assert both.n_obs == 12 + 11
    for labels_name in ("cells", "more"):
        rows, expected = both[both.obs[_REGION_KEY] == labels_name], sdata.tables[f"only_{labels_name}"]
        np.testing.assert_array_equal(rows.X, expected.X)
        np.testing.assert_array_equal(rows.obsm[_SPATIAL], expected.obsm[_SPATIAL])
        columns = [column for column in expected.obs.columns if column != _REGION_KEY]
        assert {"q0.1_DAPI", "mad_CD8", _CELLSIZE_KEY} <= set(columns)
        np.testing.assert_array_equal(rows.obs[columns], expected.obs[columns])


def test_aggregate_image_stores_quantile_columns(tmp_path):
    """The dot in the name of a column such as ``q0.1_CD3`` survives in the Zarr store."""
    path = tmp_path / "sdata.zarr"
    _small_sdata(2, with_nan=False).write(path)
    sdata = aggregate_image(
        read_zarr(path), image_name="image", labels_name="cells", output_table_name="table", obs_stats=["q0.1", "iqr"]
    )
    columns = [f"{stat}_{channel}" for stat in ("q0.1", "iqr") for channel in _CHANNELS]
    stored = read_zarr(path).tables["table"].obs
    assert list(stored.columns)[-6:] == columns
    np.testing.assert_array_equal(stored[columns], sdata.tables["table"].obs[columns])


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"mode": "max"}, r"'mode' is 'max'; choose from \['sum', 'mean', 'median'\]"),
        (
            {"obs_stats": ["mean", "quantiles", "q1.5", "center_of_mass"]},
            r"'obs_stats': \['quantiles', 'q1\.5', 'center_of_mass'\]\. .*'count'.*'min', 'median', 'iqr', 'mad'\], "
            r"or 'q<value>'",
        ),
        ({"nan_policy": "ignore"}, "'nan_policy' is 'ignore'"),
    ],
)
def test_aggregate_image_rejects_invalid_arguments(kwargs, message):
    # an empty SpatialData: the arguments are checked before anything is read
    with pytest.raises(ValueError, match=message):
        aggregate_image(SpatialData(), image_name="image", labels_name="cells", **kwargs)


def test_aggregate_image_overwrite(sdata_multi_c: SpatialData):
    sdata_multi_c = aggregate_image(
        sdata_multi_c,
        image_name="raw_image",
        labels_name="masks_whole",
        output_table_name="table_intensities",
        append=False,
        overwrite=True,
    )

    with pytest.raises(
        ValueError,
        # match=r"Attempting to overwrite 'sdata\.tables\[\\"table_intensities\\"\]', but overwrite is set to False\. Set overwrite to True to overwrite the \.zarr store\.",
        match=r'Attempting to overwrite \'sdata\.tables\["table_intensities"\]\', but overwrite is set to False. Set overwrite to True to overwrite the \.zarr store.',
    ):
        # unit test with append to True, and overwrite to False, which should not be allowed
        sdata_multi_c = aggregate_image(
            sdata_multi_c,
            image_name="raw_image",
            labels_name="masks_nuclear_aligned",
            output_table_name="table_intensities",
            chunks=512,
            append=True,
            overwrite=False,
        )


def test_aggregate_image_stores_intensities_in_row_only_chunks(sdata_multi_c: SpatialData, monkeypatch):
    """aggregate_image writes through add_table, so its dense table gets row-only stored chunks."""
    monkeypatch.setattr(anndata_storage, "_STORED_CHUNK_BYTES", 1024)

    sdata_multi_c = aggregate_image(
        sdata_multi_c,
        image_name="raw_image",
        labels_name="masks_whole",
        output_table_name="table_intensities",
        append=False,
        overwrite=True,
    )

    matrix = zarr.open_group(str(sdata_multi_c.path / "tables" / "table_intensities"), mode="r")["X"]
    bytes_per_row = matrix.shape[1] * matrix.dtype.itemsize
    assert matrix.shape[0] > 1024 // bytes_per_row
    assert matrix.chunks == (max(1024 // bytes_per_row, 1), matrix.shape[1])


def test_aggregate_image_raises_instance_key(sdata_pixie: SpatialData):
    instance_key = "my_instance_key"
    region_key = "my_region_key"
    instance_size_key = "instance_size"
    sdata_pixie = aggregate_image(
        sdata_pixie,
        image_name="raw_image_fov0",
        labels_name="label_whole_fov0",
        to_coordinate_system="fov0",
        output_table_name="my_table",
        mode="sum",
        obs_stats="count",
        region_key=region_key,
        instance_key=instance_key,
        instance_size_key=instance_size_key,
        overwrite=True,
    )

    assert instance_key == sdata_pixie.tables["my_table"].uns[TableModel.ATTRS_KEY][TableModel.INSTANCE_KEY]
    assert region_key == sdata_pixie.tables["my_table"].uns[TableModel.ATTRS_KEY][TableModel.REGION_KEY_KEY]
    assert instance_size_key in sdata_pixie.tables["my_table"].obs.columns

    instance_key = f"{instance_key}_test"

    with pytest.raises(
        ValueError,
        match=f"Provided instance key '{instance_key}' is different than the instance key of the AnnData object you wish to append to.*This is not allowed",
    ):
        sdata_pixie = aggregate_image(
            sdata_pixie,
            image_name="raw_image_fov1",
            labels_name="label_whole_fov1",
            to_coordinate_system="fov1",
            output_table_name="my_table",
            mode="sum",
            obs_stats="count",
            region_key=region_key,
            instance_key=instance_key,
            append=True,
            overwrite=True,
        )


def test_aggregate_image_raises_region_key(sdata_pixie: SpatialData):
    instance_key = "my_instance_key"
    region_key = "my_region_key"
    instance_size_key = "instance_size"
    sdata_pixie = aggregate_image(
        sdata_pixie,
        image_name="raw_image_fov0",
        labels_name="label_whole_fov0",
        to_coordinate_system="fov0",
        output_table_name="my_table",
        mode="sum",
        obs_stats="count",
        region_key=region_key,
        instance_key=instance_key,
        instance_size_key=instance_size_key,
        overwrite=True,
    )

    assert instance_key == sdata_pixie.tables["my_table"].uns[TableModel.ATTRS_KEY][TableModel.INSTANCE_KEY]
    assert region_key == sdata_pixie.tables["my_table"].uns[TableModel.ATTRS_KEY][TableModel.REGION_KEY_KEY]
    assert instance_size_key in sdata_pixie.tables["my_table"].obs.columns

    region_key = f"{region_key}_test"

    with pytest.raises(
        ValueError,
        match=f"Provided region key '{region_key}' is different than the region key of the AnnData object you wish to append to.*This is not allowed",
    ):
        sdata_pixie = aggregate_image(
            sdata_pixie,
            image_name="raw_image_fov1",
            labels_name="label_whole_fov1",
            to_coordinate_system="fov1",
            output_table_name="my_table",
            mode="sum",
            obs_stats="count",
            region_key=region_key,
            instance_key=instance_key,
            instance_size_key=instance_size_key,
            append=True,
            overwrite=True,
        )

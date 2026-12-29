import os

import dask.array as da
import numpy as np
import pytest
from loguru import logger
from spatialdata import SpatialData
from spatialdata.models import Labels2DModel, TableModel

from harpy import SpatialBounds
from harpy.utils._query import _crd_to_iterable_of_iterables, bounding_box_query


@pytest.mark.parametrize(
    ("crd", "expected"),
    [
        (None, [None]),
        ((0, 10, 20, 30), [(0.0, 10.0, 20.0, 30.0)]),
        (SpatialBounds(x=(0, 10), y=(20, 30)), [(0.0, 10.0, 20.0, 30.0)]),
        (
            [SpatialBounds(x=(0, 10), y=(20, 30)), None, (1, 2, 3, 4)],
            [(0.0, 10.0, 20.0, 30.0), None, (1.0, 2.0, 3.0, 4.0)],
        ),
    ],
    ids=["None", "tuple", "SpatialBounds", "one per labels element"],
)
def test_crd_to_iterable_of_iterables_gives_one_tuple_per_labels_element(crd, expected) -> None:
    assert _crd_to_iterable_of_iterables(crd) == expected


def test_crd_to_iterable_of_iterables_rejects_z_bounds() -> None:
    with pytest.raises(ValueError, match=r"but harpy\.utils\.bounding_box_query applies x and y bounds only"):
        _crd_to_iterable_of_iterables([SpatialBounds(x=(0, 10), y=(20, 30), z=(0, 1))])


@pytest.mark.parametrize("crd", [[2000, 3000, 3000, 4000], SpatialBounds(x=(2000, 3000), y=(3000, 4000)), None])
def test_bounding_box_query(sdata_transcripts, tmpdir, crd):
    labels_name = "segmentation_mask"

    sdata_transcripts_queried = bounding_box_query(
        sdata_transcripts,
        labels_name=labels_name,
        to_coordinate_system=None,
        crd=crd,
        output=os.path.join(tmpdir, "sdata_queried.zarr"),
    )
    assert isinstance(sdata_transcripts_queried, SpatialData)
    for _table_name in [*sdata_transcripts_queried.tables]:
        adata = sdata_transcripts_queried.tables[_table_name]
        region_key = adata.uns[TableModel.ATTRS_KEY][TableModel.REGION_KEY_KEY]
        instance_key = adata.uns[TableModel.ATTRS_KEY][TableModel.INSTANCE_KEY]
        ids = adata[adata.obs[region_key] == labels_name].obs[instance_key].values
        labels_queried = da.unique(sdata_transcripts_queried.labels[labels_name].data).compute()
        labels_queried = labels_queried[labels_queried != 0]

        assert np.all(np.isin(ids, labels_queried))


def test_bounding_box_query_no_annotate(sdata_transcripts, tmpdir):
    labels_name = "segmentation_mask_expanded"

    sdata_transcripts_queried = bounding_box_query(
        sdata_transcripts,
        labels_name=labels_name,
        to_coordinate_system=None,
        crd=None,
        output=os.path.join(tmpdir, "sdata_queried.zarr"),
    )
    assert isinstance(sdata_transcripts_queried, SpatialData)
    assert labels_name in [*sdata_transcripts_queried.labels]
    # because "segmentation_mask_expanded" does not annotate any tables, no tables will be present in resulting spatialdata object.
    assert not sdata_transcripts_queried.tables


@pytest.mark.parametrize("backed", [True, False])
def test_bounding_box_query_multiple_coordinate_systems(sdata_transcripts_mul_coord, tmpdir, backed):
    labels_name = [
        "labels_a1_1",
        "labels_a1_2",
    ]
    to_coordinate_system = [
        "a1_1",
        "a1_2",
    ]
    crd = [
        (600, 1000, 2300, 3000),
        (700, 1000, 2300, 2500),
    ]

    sdata_transcripts_queried = bounding_box_query(
        sdata_transcripts_mul_coord,
        labels_name=labels_name,
        to_coordinate_system=to_coordinate_system,
        crd=crd,
        output=os.path.join(tmpdir, "sdata_queried.zarr") if backed else None,
    )

    assert isinstance(sdata_transcripts_queried, SpatialData)
    for _labels_name in labels_name:
        for _table_name in [*sdata_transcripts_queried.tables]:
            adata = sdata_transcripts_queried.tables[_table_name]
            region_key = adata.uns[TableModel.ATTRS_KEY][TableModel.REGION_KEY_KEY]
            instance_key = adata.uns[TableModel.ATTRS_KEY][TableModel.INSTANCE_KEY]
            ids = adata[adata.obs[region_key] == _labels_name].obs[instance_key].values
            labels_queried = da.unique(sdata_transcripts_queried.labels[_labels_name].data).compute()
            labels_queried = labels_queried[labels_queried != 0]

            assert np.all(np.isin(ids, labels_queried))


def test_bounding_box_query_multiple_coordinate_systems_crd_none(sdata_transcripts_mul_coord, tmpdir):
    labels_name = [
        "labels_a1_1",
        "labels_a1_2",
    ]
    to_coordinate_system = [
        "a1_1",
        "a1_2",
    ]
    crd = [
        (
            0,
            50,
            0,
            50,
        ),  # Query will be empty for this crd for labels_name 'labels_a1_1' -> so all elements that are annoted by labels_a1_1  will be removed from resulting sdata tables.
        None,  # keep all elements annotated by 'labels_a1_2'
    ]

    sdata_transcripts_queried = bounding_box_query(
        sdata_transcripts_mul_coord,
        labels_name=labels_name,
        to_coordinate_system=to_coordinate_system,
        crd=crd,
        output=os.path.join(tmpdir, "sdata_queried.zarr"),
    )

    assert isinstance(sdata_transcripts_queried, SpatialData)
    _labels_name = "labels_a1_1"
    assert _labels_name not in sdata_transcripts_queried.labels
    for _table_name in [*sdata_transcripts_queried.tables]:
        # check that all elements that are annoted by labels_a1_1  will be removed from resulting sdata tables.
        region = sdata_transcripts_queried.tables[_table_name].uns[TableModel.ATTRS_KEY][TableModel.REGION_KEY]
        assert _labels_name not in region
        assert (
            _labels_name
            not in sdata_transcripts_queried.tables[_table_name].uns[TableModel.ATTRS_KEY][TableModel.REGION_KEY]
        )
    _labels_name = "labels_a1_2"
    for _table_name in [*sdata_transcripts_queried.tables]:
        adata = sdata_transcripts_queried.tables[_table_name]
        region_key = adata.uns[TableModel.ATTRS_KEY][TableModel.REGION_KEY_KEY]
        instance_key = adata.uns[TableModel.ATTRS_KEY][TableModel.INSTANCE_KEY]
        ids = adata[adata.obs[region_key] == _labels_name].obs[instance_key].values
        labels_queried = da.unique(sdata_transcripts_queried.labels[_labels_name].data).compute()
        labels_queried = labels_queried[labels_queried != 0]

        assert np.all(np.isin(ids, labels_queried))


def test_bounding_box_query_warns_for_the_labels_element_that_crd_misses() -> None:
    labels = Labels2DModel.parse(da.ones((30, 40), dtype=np.uint32), dims=("y", "x"))
    sdata = SpatialData(labels={"labels_a": labels, "labels_b": labels})
    messages = []
    sink_id = logger.add(
        messages.append,
        format="{message}",
        level="WARNING",
        filter=lambda record: record["name"] == "harpy.utils._query",
    )
    try:
        sdata_queried = bounding_box_query(
            sdata,
            labels_name=["labels_a", "labels_b"],
            to_coordinate_system=["global", "global"],
            crd=[None, SpatialBounds(x=(100, 200), y=(100, 200))],
        )
    finally:
        logger.remove(sink_id)

    assert [*sdata_queried.labels] == ["labels_a"]
    assert len(messages) == 1
    assert messages[0].strip() == (
        "Querying labels element 'labels_b' with crd x 100..200, y 100..200 in coordinate system 'global' resulted "
        "in an empty labels element. Therefore labels element 'labels_b' will not be present in the resulting "
        "SpatialData object, and instances in tables annotated by 'labels_b' are removed from the tables."
    )

"""Tests of the options of `stratamap()`: what to read, the spot radius, the zarr output, chunks."""

import json
import shutil
from pathlib import Path

import dask.array as da
import numpy as np
import pandas as pd
import pytest
from scipy.spatial import KDTree
from spatialdata import SpatialData, read_zarr
from spatialdata.transformations import Identity, get_transformation

from harpy._tests.test_io.test_stratamap.helpers import (
    DATASET_ID,
    affine,
    bin_table_name,
    element_names,
    expected_element_names,
    pixel_centres,
    read,
    scales,
    values,
)
from harpy._tests.test_io.test_stratamap.synthetic import BIN_SIZES, FULL_PIXEL_SIZE, LEFT, make_sample
from harpy.io._stratamap import _reader, stratamap
from harpy.io._stratamap._reader import _bin_dirs

# Expected for the degenerate contours of the synthetic sample (see synthetic.py).
# test_reader.py::test_missing_contours_warn checks these warnings.
pytestmark = pytest.mark.filterwarnings("ignore:.* contours in .* are missing from:UserWarning")

D = DATASET_ID
NOTHING = {  # read only the images and the tissue mask
    "spot_table": False,
    "transcripts": False,
    "cell_table": False,
    "cell_boundaries": False,
    "nucleus_boundaries": False,
    "bin_table": False,
}

# id -> (options, the flags as applied, whether the ICM archive is needed)
FLAG_CASES = {
    "no_transcripts": ({"transcripts": False}, {"transcripts": False}, True),
    "transcripts_need_spot_table": ({"spot_table": False}, {}, True),
    "no_spots": (
        {"spot_table": False, "transcripts": False},
        {"spot_table": False, "transcripts": False},
        True,
    ),
    "no_cell_table": ({"cell_table": False}, {"cell_table": False}, True),
    "no_cells": (
        {"cell_table": False, "cell_boundaries": False},
        {"cell_table": False, "cell_boundaries": False},
        True,
    ),
    "cell_table_needs_cell_boundaries": ({"cell_boundaries": False}, {}, True),
    "no_nuclei": ({"nucleus_boundaries": False}, {"nucleus_boundaries": False}, True),
    "no_bin_table": ({"bin_table": False}, {"bin_table": False}, True),
    "no_clusters": ({"clusters": False}, {}, False),
    "clusters_need_a_cell_or_bin_table": (
        {"cell_table": False, "bin_table": False},
        {"cell_table": False, "bin_table": False},
        False,
    ),
    "nothing": (NOTHING, NOTHING, False),
}


@pytest.mark.parametrize("options, applied, needs_icm", FLAG_CASES.values(), ids=FLAG_CASES.keys())
def test_flags(sample_copy, options, applied, needs_icm):
    if not needs_icm:
        sample_copy.icm.unlink()
    sdata = read(sample_copy, **options)
    assert element_names(sdata) == expected_element_names(BIN_SIZES, **applied)

    clusters = options.get("clusters", True)
    for table_name, table in sdata.tables.items():
        assert ("dragen_leiden" in table.obs) == (clusters and table_name != "spot"), table_name
    if "spot" in sdata.tables:
        assert ("cell" in sdata.tables["spot"].obs) == ("cell" in sdata.tables)
    if "cell" in sdata.tables:
        cells = sdata.tables["cell"]
        has_nuclei = applied.get("nucleus_boundaries", True)
        assert ("nucleus_area" in cells.obs) == has_nuclei
        assert ("degenerate_nucleus_contour" in cells.obs) == has_nuclei


def test_spot_radius_is_ignored_without_spots(sample):
    sdata = read(sample, spot_radius=float("nan"), **NOTHING)
    assert "spot" not in sdata.tables


def test_spot_radius(sample):
    radius = 0.45  # less than half the smallest distance between spots in the synthetic sample
    sdata = read(sample, spot_radius=radius, **{**NOTHING, "spot_table": True})
    np.testing.assert_allclose(sdata.shapes[f"{D}_spot"]["radius"] * FULL_PIXEL_SIZE, radius)
    labels = sdata.labels[f"{D}_spot_labels"]
    arr = values(labels)
    row, col, centres = pixel_centres(labels, arr.shape)
    distance, _ = KDTree(sample.tables["raw"].xy).query(centres)
    labelled = arr[row, col] > 0
    assert (distance[labelled] <= radius).all()
    assert (distance[~labelled] > radius).all()
    assert distance[labelled].max() > 0.275  # larger than with the default radius


def test_backed(backed_read):
    output, returned, _ = backed_read
    assert returned.is_backed()
    assert returned.path.resolve() == output.resolve()
    # Harpy attaches the tables that it writes to a store lazily.
    for name, table in returned.tables.items():
        assert isinstance(table.X, da.Array), name
        assert isinstance(table.obsm["spatial"], da.Array), name


def test_backed_equals_in_memory(sdata, backed_read):
    """The SpatialData object that `stratamap()` returns, and the store read back, are the same
    as the object read in memory."""
    _, returned, reopened = backed_read
    for other in (returned, reopened):
        assert element_names(other) == element_names(sdata)
        for kind in ("images", "labels", "shapes", "points"):
            for name, element in getattr(sdata, kind).items():
                # Written to zarr, the transformations of images get a 'c' axis, so compare their
                # matrices in (x, y).
                other_element = getattr(other, kind)[name]
                coordinate_systems = set(get_transformation(element, get_all=True))
                assert set(get_transformation(other_element, get_all=True)) == coordinate_systems
                for coordinate_system in coordinate_systems:
                    np.testing.assert_array_equal(
                        affine(other_element, coordinate_system),
                        affine(element, coordinate_system),
                        err_msg=name,
                    )
        # Harpy's points functions check for an Identity, not for its matrix.
        points = other.points[f"{D}_transcripts"]
        assert isinstance(get_transformation(points, to_coordinate_system=D), Identity)
        for kind in ("images", "labels"):
            for name, element in getattr(sdata, kind).items():
                other_scales = scales(getattr(other, kind)[name])
                assert len(other_scales) == len(scales(element)), name
                for scale, other_scale in zip(scales(element), other_scales, strict=True):
                    np.testing.assert_array_equal(scale.values, other_scale.values)
        for name, shapes in sdata.shapes.items():
            other_shapes = other.shapes[name]
            np.testing.assert_array_equal(other_shapes.index, shapes.index)
            assert other_shapes.geometry.geom_equals_exact(shapes.geometry, tolerance=0).all()
            pd.testing.assert_frame_equal(
                pd.DataFrame(other_shapes.drop(columns="geometry")),
                pd.DataFrame(shapes.drop(columns="geometry")),
            )
        for name, points in sdata.points.items():
            # Read back from zarr, the gene categories are unknown until computed, and the index
            # is no longer a RangeIndex.
            pd.testing.assert_frame_equal(other.points[name].compute(), points.compute(), check_index_type=False)
        for name, table in sdata.tables.items():
            # The tables that `stratamap()` returns are lazy (see test_backed).
            other_table = other.tables[name].to_memory()
            assert other_table.X.dtype == table.X.dtype
            np.testing.assert_array_equal(other_table.X.toarray(), table.X.toarray())
            pd.testing.assert_frame_equal(other_table.obs, table.obs)
            pd.testing.assert_frame_equal(other_table.var, table.var)
            assert set(other_table.obsm) == set(table.obsm)
            for key in table.obsm:
                np.testing.assert_array_equal(other_table.obsm[key], table.obsm[key])
            assert _plain(other_table.uns) == _plain(table.uns)
        # Written as JSON, so tuples come back as lists.
        assert _plain(other.attrs) == _plain(sdata.attrs)


def _plain(obj):
    """`obj` with numpy arrays and tuples as lists, as JSON would have it."""
    return json.loads(json.dumps(obj, default=lambda o: o.tolist()))


def test_existing_output_needs_overwrite(sample, tmp_path):
    output = tmp_path / "existing.zarr"
    read(sample, output=output, **NOTHING)
    with pytest.raises(FileExistsError, match="already exists.*Pass overwrite=True"):
        read(sample, output=output, **NOTHING)
    sdata = read(sample, output=output, overwrite=True, **NOTHING)
    assert sdata.is_backed()
    assert Path(sdata.path) == output.resolve()
    assert f"{D}_full_image" in sdata.images
    assert _generated_siblings(output) == []


def test_overwrite_replaces_only_a_store_of_the_reader(sample, tmp_path):
    other = tmp_path / "other.zarr"
    SpatialData().write(other)
    with pytest.raises(ValueError, match="not created by the StrataMap reader"):
        read(sample, output=other, overwrite=True, **NOTHING)
    assert set(read_zarr(other).images) == set()

    folder = tmp_path / "folder"
    folder.mkdir()
    (folder / "notes.txt").write_text("keep")
    with pytest.raises(ValueError, match="unreadable or non-SpatialData output"):
        read(sample, output=folder, overwrite=True, **NOTHING)
    assert (folder / "notes.txt").read_text() == "keep"


# A KeyboardInterrupt stands for Ctrl-C, which is not an Exception.
@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
def test_failed_read_leaves_no_partial_store(sample, tmp_path, monkeypatch, error):
    output = tmp_path / "sample.zarr"
    read(sample, output=output, **NOTHING)
    existing = sorted(output.rglob("*"))

    def fail(*args, **kwargs):
        raise error("Writing the table failed.")

    # The reader adds the tables last, after every other element is written.
    monkeypatch.setattr(_reader, "add_table", fail)
    with pytest.raises(error, match="Writing the table failed"):
        read(sample, output=output, overwrite=True)
    assert sorted(output.rglob("*")) == existing  # the existing store is kept as it was
    assert _generated_siblings(output) == []

    new = tmp_path / "new.zarr"
    with pytest.raises(error, match="Writing the table failed"):
        read(sample, output=new)
    assert not new.exists()
    assert _generated_siblings(new) == []


def test_sample_id_with_glob_characters(tmp_path):
    # With a dataset_id of its own, the sample ID that names the files may hold characters that glob
    # reads as a pattern.
    sample = make_sample(tmp_path / "dragen", prefix="0000ABCDE_sample[1]")
    sdata = read(sample)
    assert set(sdata.tables) == {"spot", "cell", *(bin_table_name(bin_size) for bin_size in BIN_SIZES)}
    assert {f"{D}_cell", f"{D}_nucleus"} <= set(sdata.shapes)


def _generated_siblings(output: Path) -> list[Path]:
    """The staging and backup stores that the reader writes next to `output`."""
    return list(output.parent.glob(f".{output.name}.stratamap-*"))


@pytest.mark.parametrize("dataset_id", ["other_id", None])
def test_dataset_id_names_elements_and_coordinate_system(sample, dataset_id):
    """Without `dataset_id`, the reader uses the sample ID, the prefix of the file names."""
    kwargs = {} if dataset_id is None else {"dataset_id": dataset_id}
    sdata = stratamap(sample.path, chunks=48, **kwargs, **NOTHING)
    d = sample.prefix if dataset_id is None else dataset_id
    assert set(sdata.images) == {f"{d}_full_image", f"{d}_1um_image"}
    assert set(sdata.labels) == {f"{d}_tissue_mask"}
    assert sorted(sdata.coordinate_systems) == [d, f"{d}_micron"]
    assert list(sdata.attrs["harpy"]["coordinate_systems"]) == [d]
    assert sdata.attrs["harpy"]["coordinate_systems"][d]["sample_id"] == d


def test_keys(sdata, sample):
    """The tables and the shapes are as with the default keys, but use the keys given."""
    other = read(sample, transcripts=False, instance_key="instance_id", region_key="region", spatial_key="xy")
    assert set(other.tables) == set(sdata.tables)
    for table_name, table in other.tables.items():
        default = sdata.tables[table_name]
        attrs = table.uns["spatialdata_attrs"]
        assert (attrs["instance_key"], attrs["region_key"]) == ("instance_id", "region"), table_name
        pd.testing.assert_frame_equal(
            table.obs, default.obs.rename(columns={"cell_ID": "instance_id", "fov_labels": "region"})
        )
        assert set(table.obsm) == set(default.obsm) - {"spatial"} | {"xy"}, table_name
        np.testing.assert_array_equal(table.obsm["xy"], default.obsm["spatial"])
    assert set(other.shapes) == set(sdata.shapes)
    for name, shapes in other.shapes.items():
        pd.testing.assert_index_equal(shapes.index, sdata.shapes[name].index.rename("instance_id"))


@pytest.mark.xfail(
    strict=True,
    reason="hp.im.rasterize clips the contours at the borders of its chunks, and gives the parts "
    "of a degenerate contour on a border some pixels, so the labels depend on `chunks`",
)
def test_contour_labels_do_not_depend_on_chunks(sdata, sample):
    # The chunks of hp.im.rasterize start at the rounded top-left corner of all contours, in pixels
    # of the 1 µm labels. Choose the chunk size so that a chunk border passes through the
    # degenerate cell 20.
    x_min = round(min(polygon.bounds[0] for polygon in sample.cells.values()) - LEFT)
    x_cell_20 = round(sample.cells[20].centroid.x - LEFT)
    options = {**NOTHING, "cell_boundaries": True}
    other = stratamap(sample.path, dataset_id=D, chunks=x_cell_20 - x_min, **options)
    np.testing.assert_array_equal(
        values(other.labels[f"{D}_cell_labels"]),
        values(sdata.labels[f"{D}_cell_labels"]),
    )


def test_bin_dirs(sample_copy):
    prefix = sample_copy.prefix
    # Not grid folders: a name with a bin size that is not an integer, and a file.
    shutil.copytree(sample_copy.grid_dir(8), sample_copy.path / f"{prefix}_grid_binned_8.5um")
    (sample_copy.path / f"{prefix}_grid_binned_32um").write_text("")
    assert _bin_dirs(sample_copy.path, prefix) == {
        bin_size: sample_copy.grid_dir(bin_size) for bin_size in sorted(BIN_SIZES)
    }
    assert list(_bin_dirs(sample_copy.path, prefix)) == [8, 16]  # in numeric order

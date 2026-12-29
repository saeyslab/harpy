"""Tests of the errors and warnings of `stratamap()` for missing, inconsistent or unusual inputs."""

import gzip
import re
import shutil
import tarfile

import numpy as np
import pytest

from harpy._tests.test_io.test_stratamap.helpers import read
from harpy._tests.test_io.test_stratamap.synthetic import BIN_SIZES, FULL_PIXEL_SIZE, LEFT, TOP
from harpy.io._stratamap import stratamap

# Expected for the degenerate contours of the synthetic sample (see synthetic.py).
# test_reader.py::test_missing_contours_warn checks these warnings.
pytestmark = pytest.mark.filterwarnings("ignore:.* contours in .* are missing from:UserWarning")


def _remove(path):
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink()


@pytest.mark.parametrize(
    "attr, flags",
    [
        ("raw_dir", "'spot_table' and 'transcripts'"),
        ("cell_dir", "'cell_table'"),
        ("cell_contours", "'cell_table' and 'cell_boundaries'"),
        ("nucleus_contours", "'nucleus_boundaries'"),
        ("icm", "'clusters'"),
    ],
)
def test_missing_input(sample_copy, attr, flags):
    _remove(getattr(sample_copy, attr))
    with pytest.raises(FileNotFoundError, match=f"Set {flags} to False"):
        read(sample_copy)


@pytest.mark.parametrize(
    "attr, option, flags",
    [
        ("raw_dir", "spot_table", "'spot_table' and 'transcripts'"),
        ("cell_contours", "cell_boundaries", "'cell_table' and 'cell_boundaries'"),
    ],
)
def test_missing_input_of_a_flag_turned_back_on(sample_copy, attr, option, flags):
    """Turning off only `option` is not enough: `transcripts` or `cell_table` turns it back on."""
    _remove(getattr(sample_copy, attr))
    with pytest.raises(FileNotFoundError, match=f"Set {flags} to False"):
        read(sample_copy, **{option: False})


def test_missing_grid_folders(sample_copy):
    for bin_size in BIN_SIZES:
        _remove(sample_copy.grid_dir(bin_size))
    with pytest.raises(FileNotFoundError, match="Set 'bin_table' to False"):
        read(sample_copy)


def test_two_cell_contour_files(sample_copy):
    other = sample_copy.path / f"{sample_copy.prefix}_Expanded_10um_cell_contour_coords.csv"
    shutil.copy(sample_copy.cell_contours, other)
    with pytest.raises(FileNotFoundError, match="Set 'cell_table' and 'cell_boundaries' to False"):
        read(sample_copy)


def test_missing_tiff(sample_copy):
    sample_copy.tiff.unlink()
    with pytest.raises(FileNotFoundError, match=r"Expected one '\*_registered.ome.tiff'"):
        read(sample_copy)


def test_two_tiffs(sample_copy):
    shutil.copy(sample_copy.tiff, sample_copy.path / "other_registered.ome.tiff")
    with pytest.raises(FileNotFoundError, match=r"Expected one '\*_registered.ome.tiff'"):
        read(sample_copy)


def test_clusters_missing_from_icm(sample_copy):
    """
    The ICM archive has no clusters of the 16 µm bins. The error names the file by its DRAGEN name,
    not by the table name 'square_016um'.
    """
    archive = sample_copy.icm
    original = archive.with_suffix(".orig")
    archive.rename(original)
    with tarfile.open(original) as src, tarfile.open(archive, "w:gz") as dst:
        for member in src:
            if "grid_binned_16um" not in member.name:
                dst.addfile(member, src.extractfile(member) if member.isfile() else None)
    prefix = sample_copy.prefix
    with pytest.raises(FileNotFoundError, match=f"{prefix}_grid_binned_16um_clustered"):
        read(sample_copy)


@pytest.mark.parametrize("spot_radius", [0, -0.1, float("nan"), float("inf")])
def test_invalid_spot_radius(sample, spot_radius):
    with pytest.raises(ValueError, match="spot_radius must be finite and positive"):
        read(sample, spot_radius=spot_radius)


@pytest.mark.parametrize(
    "prefix, dataset_id, message",
    [
        ("0000ABCDE_sample1", "my sample", "dataset_id 'my sample' is not valid"),
        ("0000ABCDE_sample1", "__sample1", "dataset_id '__sample1' is not valid"),
        ("my sample", None, "The sample ID 'my sample', the prefix of the file names, is not a valid dataset_id"),
    ],
)
def test_invalid_dataset_id(tmp_path, prefix, dataset_id, message):
    """
    `dataset_id`, given or inferred, is checked before anything is read or written: the OME-TIFF
    here is an empty file, and the output store is not created.
    """
    folder = tmp_path / "dragen"
    folder.mkdir()
    (folder / f"{prefix}_registered.ome.tiff").touch()
    output = tmp_path / "out.zarr"
    with pytest.raises(ValueError, match=re.escape(message)):
        stratamap(folder, dataset_id=dataset_id, output=output)
    assert not output.exists()


def test_instance_key_and_region_key_must_differ(sample):
    with pytest.raises(ValueError, match="instance_key and region_key must differ"):
        read(sample, instance_key="id", region_key="id")


# The columns that the reader writes itself are taken from the tables of the default read, so that
# a column added to the reader without a check of the keys against it fails these tests.


@pytest.mark.parametrize("key", ["instance_key", "region_key"])
def test_key_clashes_with_a_column_of_obs(sdata, sample, key):
    columns = {column for table in sdata.tables.values() for column in table.obs.columns}
    columns -= {"cell_ID", "fov_labels"}  # the default keys
    assert columns
    for column in sorted(columns):
        with pytest.raises(ValueError, match=f"{key} '{column}' would replace"):
            read(sample, **{key: column})


def test_spatial_key_clashes_with_a_key_of_obsm(sdata, sample):
    keys = {key for table in sdata.tables.values() for key in table.obsm} - {"spatial"}
    assert keys
    for key in sorted(keys):
        with pytest.raises(ValueError, match=f"spatial_key '{key}' would replace"):
            read(sample, spatial_key=key)


def test_tables_with_different_genes(sample_copy):
    features = sample_copy.grid_dir(16) / "features.tsv.gz"
    with gzip.open(features, "rt") as f:
        lines = f.readlines()
    lines[0] = lines[0].replace("ENSG00000000001.1", "ENSG00000000001.2")
    with gzip.open(features, "wt") as f:
        f.writelines(lines)
    with pytest.raises(ValueError, match="do not have the same genes"):
        read(sample_copy)


def test_contours_of_other_cells(sample_copy):
    """The nuclei CSV lacks the nucleus of cell 3."""
    path = sample_copy.nucleus_contours
    lines = path.read_text().splitlines(keepends=True)
    path.write_text("".join(line for line in lines if not line.startswith("3,")))
    with pytest.raises(ValueError, match="nucleus contours and the cell barcodes have different"):
        read(sample_copy)


def test_bin_size_of_folder_differs_from_barcodes(sample_copy):
    """A folder '<prefix>_grid_binned_4um' with the barcodes 'bin8:<y>:<x>' of 8 µm bins."""
    sample_copy.grid_dir(8).rename(sample_copy.grid_dir(4))
    with pytest.raises(ValueError, match="Expected bin barcodes of the form 'bin4:<y>:<x>'"):
        read(sample_copy, clusters=False)


def test_spot_warning_points_at_the_caller(sample_copy):
    """
    Two spots in the same pixel of the full-resolution image: only one of them can label it. The
    warning points at the caller of `stratamap()`, not at the reader's own code.
    """
    # Move spot 1 to the centre of the pixel that spot 0 lies in. Only the spot table is read, so
    # the cell key and the bins need not follow.
    raw = sample_copy.tables["raw"]
    col, row = np.floor((raw.xy[0] - [LEFT, TOP]) / FULL_PIXEL_SIZE)
    x, y = LEFT + (col + 0.5) * FULL_PIXEL_SIZE, TOP + (row + 0.5) * FULL_PIXEL_SIZE
    barcodes = list(raw.barcodes)
    barcodes[1] = f"SBC:{y:.3f}:{x:.3f}"
    with gzip.open(sample_copy.raw_dir / "barcodes.tsv.gz", "wt") as f:
        f.writelines(f"{barcode}\n" for barcode in barcodes)

    only_spots = {
        "transcripts": False,
        "cell_table": False,
        "cell_boundaries": False,
        "nucleus_boundaries": False,
        "bin_table": False,
    }
    with pytest.warns(UserWarning, match="1 spots are not the nearest spot") as record:
        read(sample_copy, **only_spots)
    [warning] = [w for w in record if "are not the nearest spot" in str(w.message)]
    assert warning.filename == read.__code__.co_filename

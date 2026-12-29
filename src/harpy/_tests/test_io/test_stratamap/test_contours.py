"""Tests of `harpy.io._stratamap._contours`: reading DRAGEN contour CSVs."""

import numpy as np
import pytest
import shapely

from harpy.io._stratamap._contours import read_contours

HEADER = "cell_id,vertex_x,vertex_y\n"
TRIANGLE = "5,0,0\n5,2,0\n5,2,1\n5,0,0\n"
SQUARE = "3,10.5,20.25\n3,11.5,20.25\n3,11.5,21.25\n3,10.5,21.25\n3,10.5,20.25\n"


def test_read_contours(tmp_path):
    path = tmp_path / "contours.csv"
    path.write_text(HEADER + TRIANGLE + SQUARE)
    polygons = read_contours(path)
    assert polygons.index.name == "cell_ID"
    assert polygons.index.dtype == np.uint32
    assert list(polygons.index) == [5, 3]  # in the order of the file
    assert polygons.geometry[5].equals(shapely.Polygon([(0, 0), (2, 0), (2, 1)]))
    assert polygons.geometry[3].equals(shapely.box(10.5, 20.25, 11.5, 21.25))
    np.testing.assert_allclose(polygons.area, [1, 1])


def test_vertices_not_contiguous(tmp_path):
    path = tmp_path / "contours.csv"
    path.write_text(HEADER + "5,0,0\n5,2,0\n3,1,1\n5,2,1\n5,0,0\n")
    with pytest.raises(ValueError, match="not contiguous"):
        read_contours(path)


def test_polygon_not_closed(tmp_path):
    path = tmp_path / "contours.csv"
    path.write_text(HEADER + "5,0,0\n5,2,0\n5,2,1\n" + SQUARE)
    with pytest.raises(ValueError, match="not closed"):
        read_contours(path)

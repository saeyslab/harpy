from typing import Any

import dask.array as da
import numpy as np
import pytest
from numpy.typing import NDArray
from spatialdata import SpatialData
from spatialdata.models import Image2DModel
from spatialdata.transformations import Translation

from harpy import SpatialBounds
from harpy.image import _precondition, map_image


def _multiply(image: NDArray, parameter: Any):
    image = parameter * image
    return image


def _add(image: NDArray, parameter_add: Any):
    image = image + parameter_add
    return image


def test_precondition():
    fn_kwargs = {"parameter": 4}
    func = _multiply

    fn_kwargs_post, func_post = _precondition(
        fn_kwargs=fn_kwargs,
        func=func,
        combine_c=True,
        combine_z=True,
        channels=[0, 1],
        z_slices=[0.5, 1.5],
    )

    assert fn_kwargs_post == fn_kwargs
    assert func_post == func

    fn_kwargs_post, func_post = _precondition(
        fn_kwargs=fn_kwargs,
        func=func,
        combine_c=False,
        combine_z=True,
        channels=[0, 1],
        z_slices=[0.5, 1.5],
    )

    assert fn_kwargs_post == {0: {"parameter": 4}, 1: {"parameter": 4}}
    assert func_post == {0: _multiply, 1: _multiply}

    fn_kwargs_post, func_post = _precondition(
        fn_kwargs=fn_kwargs,
        func=func,
        combine_c=True,
        combine_z=False,
        channels=[0, 1],
        z_slices=[0.5, 1.5],
    )

    assert fn_kwargs_post == {0.5: {"parameter": 4}, 1.5: {"parameter": 4}}
    assert func_post == {0.5: _multiply, 1.5: _multiply}

    fn_kwargs_post, func_post = _precondition(
        fn_kwargs=fn_kwargs,
        func=func,
        combine_c=False,
        combine_z=False,
        channels=[0, 1],
        z_slices=[0.5, 1.5],
    )

    assert fn_kwargs_post == {
        0: {0.5: {"parameter": 4}, 1.5: {"parameter": 4}},
        1: {0.5: {"parameter": 4}, 1.5: {"parameter": 4}},
    }
    assert func_post == {
        0: {0.5: _multiply, 1.5: _multiply},
        1: {0.5: _multiply, 1.5: _multiply},
    }

    fn_kwargs_post, func_post = _precondition(
        fn_kwargs=fn_kwargs,
        func=func,
        combine_c=False,
        combine_z=False,
        channels=[0],
        z_slices=[0.5, 1.5],
    )

    assert fn_kwargs_post == {
        0: {0.5: {"parameter": 4}, 1.5: {"parameter": 4}},
    }
    assert func_post == {
        0: {0.5: _multiply, 1.5: _multiply},
    }

    fn_kwargs_post, func_post = _precondition(
        fn_kwargs=fn_kwargs,
        func=func,
        combine_c=False,
        combine_z=False,
        channels=[0, 1],
        z_slices=[0.5],
    )

    assert fn_kwargs_post == {
        0: {
            0.5: {"parameter": 4},
        },
        1: {
            0.5: {"parameter": 4},
        },
    }
    assert func_post == {
        0: {
            0.5: _multiply,
        },
        1: {
            0.5: _multiply,
        },
    }


def test_precondition_multiple_func():
    fn_kwargs = {0: {"parameter": 4}, 1: {"parameter_add": 10}}
    func = {0: _multiply, 1: _add}

    with pytest.raises(ValueError):
        _, _ = _precondition(
            fn_kwargs=fn_kwargs,
            func=func,
            combine_c=True,
            combine_z=True,
            channels=[0, 1],
            z_slices=[0.5, 1.5],
        )

    fn_kwargs_post, func_post = _precondition(
        fn_kwargs=fn_kwargs,
        func=func,
        combine_c=False,
        combine_z=True,
        channels=[0, 1],
        z_slices=[0.5, 1.5],
    )

    assert fn_kwargs_post == {0: {"parameter": 4}, 1: {"parameter_add": 10}}
    assert func_post == {0: _multiply, 1: _add}

    fn_kwargs_post, func_post = _precondition(
        fn_kwargs=fn_kwargs,
        func=func,
        combine_c=False,
        combine_z=False,
        channels=[0, 1],
        z_slices=[0.5, 1.5],
    )

    assert fn_kwargs_post == {
        0: {0.5: {"parameter": 4}, 1.5: {"parameter": 4}},
        1: {0.5: {"parameter_add": 10}, 1.5: {"parameter_add": 10}},
    }
    assert func_post == {0: {0.5: _multiply, 1.5: _multiply}, 1: {0.5: _add, 1.5: _add}}

    fn_kwargs = {0.5: {"parameter": 4}, 1.5: {"parameter_add": 10}}
    func = {0.5: _multiply, 1.5: _add}

    fn_kwargs_post, func_post = _precondition(
        fn_kwargs=fn_kwargs,
        func=func,
        combine_c=False,
        combine_z=False,
        channels=[0, 1],
        z_slices=[0.5, 1.5],
    )

    assert fn_kwargs_post == {
        0: {0.5: {"parameter": 4}, 1.5: {"parameter_add": 10}},
        1: {0.5: {"parameter": 4}, 1.5: {"parameter_add": 10}},
    }
    assert func_post == {0: {0.5: _multiply, 1.5: _add}, 1: {0.5: _multiply, 1.5: _add}}

    # if conflicts in channels/z_slices specified in fn_kwargs/func and channels/z_slices,
    # then raise a ValueError to prevent unwanted behaviour.
    fn_kwargs = {0.5: {"parameter": 4}, 1.5: {"parameter_add": 10}}
    func = {0.5: _multiply, 1.5: _add}

    with pytest.raises(ValueError):
        fn_kwargs_post, func_post = _precondition(
            fn_kwargs=fn_kwargs,
            func=func,
            combine_c=False,
            combine_z=False,
            channels=[0, 1],
            z_slices=[0.5],
        )

    # fn_kwargs and func should match with keys, if func is a mapping
    fn_kwargs = {0.5: {"parameter": 4}, 1.5: {"parameter_add": 10}}
    func = {0.5: _multiply}

    with pytest.raises(AssertionError):
        fn_kwargs_post, func_post = _precondition(
            fn_kwargs=fn_kwargs,
            func=func,
            combine_c=False,
            combine_z=False,
            channels=[0, 1],
            z_slices=[0.5],
        )


def test_precondition_empty_fn_kwargs():
    fn_kwargs = {}
    func = _multiply

    fn_kwargs_post, func_post = _precondition(
        fn_kwargs=fn_kwargs,
        func=func,
        combine_c=False,
        combine_z=False,
        channels=[0, 1],
        z_slices=[0.5],
    )

    assert fn_kwargs_post == {0: {0.5: {}}, 1: {0.5: {}}}
    assert func_post == {0: {0.5: _multiply}, 1: {0.5: _multiply}}

    fn_kwargs = {}
    func = {0.5: _multiply, 1.5: _add}

    fn_kwargs_post, func_post = _precondition(
        fn_kwargs=fn_kwargs,
        func=func,
        combine_c=False,
        combine_z=False,
        channels=[0, 1],
        z_slices=[0.5, 1.5],
    )

    assert fn_kwargs_post == {0: {0.5: {}, 1.5: {}}, 1: {0.5: {}, 1.5: {}}}
    assert func_post == {0: {0.5: _multiply, 1.5: _add}, 1: {0.5: _multiply, 1.5: _add}}

    fn_kwargs = {}
    func = {0: {0.5: _multiply}, 1: {0.5: _add}}

    fn_kwargs_post, func_post = _precondition(
        fn_kwargs=fn_kwargs,
        func=func,
        combine_c=False,
        combine_z=False,
        channels=[0, 1],
        z_slices=[0.5],
    )

    assert fn_kwargs_post == {0: {0.5: {}}, 1: {0.5: {}}}
    assert func_post == {0: {0.5: _multiply}, 1: {0.5: _add}}

    fn_kwargs = {}
    func = {0.5: _multiply, 1.5: _add}

    # if keys specified they should be in channels or z_slices, otherwise raise ValueError.
    with pytest.raises(ValueError):
        fn_kwargs_post, func_post = _precondition(
            fn_kwargs=fn_kwargs,
            func=func,
            combine_c=False,
            combine_z=False,
            channels=[0, 1],
            z_slices=[0.5],
        )

    fn_kwargs = {}
    func = {0: {0.5: _multiply, 1.5: _add}, 1: {0.5: _add, 1.5: _add}}
    # keys for channels can not be specified if combine_c is set to True.
    with pytest.raises(ValueError):
        fn_kwargs_post, func_post = _precondition(
            fn_kwargs=fn_kwargs,
            func=func,
            combine_c=True,
            combine_z=False,
            channels=[0, 1],
            z_slices=[0.5, 1.5],
        )


def test_apply(sdata_multi_c_no_backed: SpatialData):
    fn_kwargs = {
        0: {0.5: {"parameter": 4}, 1.5: {"parameter": 8}},
        1: {0.5: {"parameter": 10}, 1.5: {"parameter": 20}},
    }
    func = _multiply

    sdata_multi_c_no_backed = map_image(
        sdata_multi_c_no_backed,
        image_name="combine_z",
        output_image_name="combine_z_apply",
        func=func,
        fn_kwargs=fn_kwargs,
        chunks=212,
        overwrite=True,
    )

    res = sdata_multi_c_no_backed["combine_z"].sel(c=0, z=0.5).compute()
    res2 = sdata_multi_c_no_backed["combine_z_apply"].sel(c=0, z=0.5).compute()
    assert np.array_equal(res * fn_kwargs[0][0.5]["parameter"], res2)

    res = sdata_multi_c_no_backed["combine_z"].sel(c=0, z=1.5).compute()
    res2 = sdata_multi_c_no_backed["combine_z_apply"].sel(c=0, z=1.5).compute()
    assert np.array_equal(res * fn_kwargs[0][1.5]["parameter"], res2)

    res = sdata_multi_c_no_backed["combine_z"].sel(c=1, z=0.5).compute()
    res2 = sdata_multi_c_no_backed["combine_z_apply"].sel(c=1, z=0.5).compute()
    assert np.array_equal(res * fn_kwargs[1][0.5]["parameter"], res2)

    res = sdata_multi_c_no_backed["combine_z"].sel(c=1, z=1.5).compute()
    res2 = sdata_multi_c_no_backed["combine_z_apply"].sel(c=1, z=1.5).compute()
    assert np.array_equal(res * fn_kwargs[1][1.5]["parameter"], res2)


def _translated_image_sdata() -> SpatialData:
    """An image of 40 x 30 pixels with values 0, 1, 2, ..., translated to x = 100..140 and y = 50..80."""
    image = Image2DModel.parse(
        da.arange(30 * 40, dtype=np.uint16).reshape(1, 30, 40),
        dims=("c", "y", "x"),
        transformations={"global": Translation([100, 50], axes=("x", "y"))},
    )
    return SpatialData(images={"image": image})


def _map_image_crop(sdata: SpatialData, crd: Any) -> SpatialData:
    return map_image(
        sdata,
        image_name="image",
        output_image_name="image_mapped",
        func=_multiply,
        fn_kwargs={"parameter": 2},
        crd=crd,
        overwrite=True,
    )


def test_map_image_crops_the_same_with_spatial_bounds_as_with_a_tuple() -> None:
    # The region x = 110..150, y = 60..75 reaches beyond the image at x = 140, so the crop ends there:
    # 30 pixels in x and 15 in y.
    crd_tuple = (110, 150, 60, 75)
    crd_bounds = SpatialBounds(x=(110, 150), y=(60, 75))

    from_tuple = _map_image_crop(_translated_image_sdata(), crd_tuple)["image_mapped"]
    from_bounds = _map_image_crop(_translated_image_sdata(), crd_bounds)["image_mapped"]

    assert from_bounds.shape == from_tuple.shape == (1, 15, 30)
    assert np.array_equal(from_bounds.data.compute(), from_tuple.data.compute())


@pytest.mark.parametrize("crd", [(0, 10, 0, 10), SpatialBounds(x=(0, 10), y=(0, 10))], ids=["tuple", "SpatialBounds"])
def test_map_image_rejects_crd_outside_the_image(crd: Any) -> None:
    sdata = _translated_image_sdata()

    with pytest.raises(
        ValueError, match=r"does not overlap image element 'image', which spans x 100\.\.140 and y 50\.\.80"
    ):
        _map_image_crop(sdata, crd)

    assert "image_mapped" not in sdata.images


@pytest.mark.parametrize(
    "crd", [(110, 120, 60, 70, 0, 1), SpatialBounds(x=(110, 120), y=(60, 70), z=(0, 1))], ids=["tuple", "SpatialBounds"]
)
def test_map_image_rejects_z_bounds_in_crd(crd: Any) -> None:
    sdata = _translated_image_sdata()

    with pytest.raises(
        ValueError, match=r"crd has z bounds 0\.\.1, but harpy\.im\.map_image applies x and y bounds only"
    ):
        _map_image_crop(sdata, crd)

    assert "image_mapped" not in sdata.images

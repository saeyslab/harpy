import numpy as np
import pytest
from spatialdata import SpatialData
from spatialdata.models import Image2DModel

from harpy.image.pixel_clustering._preprocess import pixel_clustering_preprocess


def test_pixel_clustering_preprocess_blobs(sdata_blobs):
    image_name = "blobs_image"
    channels = ["lineage_0", "lineage_1", "lineage_5", "lineage_9"]

    sdata_blobs = pixel_clustering_preprocess(
        sdata_blobs,
        image_name=[image_name],
        output_image_name=[f"{image_name}_preprocessed"],
        channels=channels,
        p=99,
        p_sum=5,
        p_post=99.9,
        sigma=2.0,
        norm_sum=True,
        chunks=200,
        overwrite=True,
    )

    assert f"{image_name}_preprocessed" in sdata_blobs.images
    assert (sdata_blobs[f"{image_name}_preprocessed"].c.data == channels).all()


def _kept(values: np.ndarray) -> np.ndarray:
    flat = values.ravel()
    return flat[(flat != 0) & ~np.isnan(flat)]


def _mean_percentile(arrays: list[np.ndarray], q: float) -> np.ndarray:
    """The percentile of the non-zero, non-NaN values of each channel, averaged over the images, as float32."""
    per_image = [[np.percentile(_kept(array[channel]), q) for channel in range(array.shape[0])] for array in arrays]
    return np.mean(per_image, axis=0).astype(np.float32)


def _preprocess_in_numpy(images: list[np.ndarray], p: float, p_sum: float, p_post: float) -> list[np.ndarray]:
    """The steps of pixel_clustering_preprocess without the blur, on (c, y, x) float32 images."""
    arrays = [image[:, None] for image in images]  # the trivial z axis that the preprocessing adds
    arrays = [array / _mean_percentile(arrays, p)[:, None, None, None] for array in arrays]
    sums = [array.sum(axis=0) for array in arrays]
    sum_percentile = np.float32(np.mean([np.percentile(_kept(total), p_sum) for total in sums]))
    normalized = []
    for array, total in zip(arrays, sums, strict=True):
        array = np.where(~np.isnan(total), array, np.nan)
        array = np.where(total > sum_percentile, array, np.nan)
        norm = np.nansum(array, axis=0)
        normalized.append(np.where(norm > 0, array / norm, np.nan))
    post = _mean_percentile(normalized, p_post)
    return [(array / post[:, None, None, None])[:, 0] for array in normalized]


def test_pixel_clustering_preprocess_values_of_two_images():
    # Without the blur, the steps can be redone in NumPy. Two images, so that each percentile is the mean of the
    # images' percentiles; all channels of a tile in one chunk, so that each sum over the channels is one NumPy sum.
    rng = np.random.default_rng(0)
    images = []
    for scale in (1.0, 3.0):
        image = (rng.gamma(2.0, 100.0, size=(3, 48, 40)) * scale).astype(np.float32)
        image[rng.random(image.shape) < 0.1] = 0
        images.append(image)
    sdata = SpatialData(
        images={
            name: Image2DModel.parse(image, dims=("c", "y", "x"), c_coords=["a", "b", "c"], chunks=(3, 16, 16))
            for name, image in zip(["first", "second"], images, strict=True)
        }
    )

    sdata = pixel_clustering_preprocess(
        sdata,
        image_name=["first", "second"],
        output_image_name=["first_preprocessed", "second_preprocessed"],
        p=99,
        p_sum=5,
        p_post=99.9,
        sigma=None,
        norm_sum=True,
        overwrite=True,
    )

    expected = _preprocess_in_numpy(images, p=99, p_sum=5, p_post=99.9)
    for name, values in zip(["first_preprocessed", "second_preprocessed"], expected, strict=True):
        # Up to the last digit of float32, as dask and NumPy may order the float32 operations differently; the NaN
        # of the threshold and the normalization must match exactly.
        np.testing.assert_allclose(sdata[name].data.compute(), values, rtol=1e-6, atol=0, equal_nan=True)


def test_pixel_clustering_preprocess_keeps_percentiles_of_integer_images_as_floats():
    # A uint16 image is preprocessed in float32: the median of its non-zero values, 10.5, is not truncated to 10.
    values = np.tile(np.array([0, 10, 11], dtype=np.uint16), (2, 16, 16))
    sdata = SpatialData(images={"image": Image2DModel.parse(values, dims=("c", "y", "x"), chunks=(2, 16, 16))})

    sdata = pixel_clustering_preprocess(
        sdata,
        image_name="image",
        output_image_name="preprocessed",
        p=50,
        p_sum=None,
        p_post=None,
        sigma=None,
        norm_sum=False,
        overwrite=True,
    )

    preprocessed = sdata["preprocessed"].data.compute()
    assert preprocessed.dtype == np.float32
    np.testing.assert_array_equal(preprocessed, values.astype(np.float32) / np.float32(10.5))


def test_pixel_clustering_preprocess_no_longer_takes_cast_dtype(sdata_blobs):
    with pytest.raises(TypeError, match="cast_dtype"):
        pixel_clustering_preprocess(
            sdata_blobs, image_name="blobs_image", output_image_name="preprocessed", cast_dtype=np.float64
        )

import numpy as np
import pytest
from spatialdata import SpatialData
from spatialdata.models import Image2DModel, Image3DModel

from harpy.image._normalize import normalize


def _expected(values: np.ndarray, p_min: float, p_max: float, eps: float = 1e-20) -> np.ndarray:
    """``values`` scaled between the percentiles of its non-zero, non-NaN values, cast to float32, as normalize."""
    flat = values.ravel()
    kept = flat[(flat != 0) & ~np.isnan(flat)]
    mi, ma = np.percentile(kept, [p_min, p_max]).astype(np.float32)
    return np.clip((values - mi) / (ma - mi + np.float32(eps)), 0, 1)


def test_normalize(sdata_blobs):
    eps = 1e-20
    p_min = 5
    p_max = 95
    sdata_blobs = normalize(
        sdata_blobs,
        image_name="blobs_image",
        output_image_name="blobs_image_normalized",
        p_min=p_min,
        p_max=p_max,
        eps=eps,
    )
    arr_original = sdata_blobs["blobs_image"].data.compute()
    arr_normalized = sdata_blobs["blobs_image_normalized"].data.compute()

    # With single values, the percentiles are taken over all channels together.
    np.testing.assert_array_equal(arr_normalized, _expected(arr_original, p_min, p_max, eps))


def test_normalize_channels(sdata_blobs):
    # test for normalization on each channel individually
    p_min = 5
    p_max = 95
    n_channels = sdata_blobs["blobs_image"].c.data.shape[0]
    sdata_blobs = normalize(
        sdata_blobs,
        image_name="blobs_image",
        output_image_name="blobs_image_normalized",
        p_min=n_channels * [p_min],
        p_max=n_channels * [p_max],
    )
    arr_original = sdata_blobs["blobs_image"].data.compute()
    arr_normalized = sdata_blobs["blobs_image_normalized"].data.compute()

    for channel in range(n_channels):
        np.testing.assert_array_equal(arr_normalized[channel], _expected(arr_original[channel], p_min, p_max))


def test_normalize_excludes_zeros_and_nan_from_the_percentiles():
    # With 30 % zeros, the 5th percentile would be 0 if the zeros were counted.
    rng = np.random.default_rng(0)
    values = rng.gamma(2.0, 100.0, size=(2, 64, 64)).astype(np.float32)
    values[rng.random(values.shape) < 0.3] = 0
    values[rng.random(values.shape) < 0.05] = np.nan
    sdata = SpatialData(images={"image": Image2DModel.parse(values, dims=("c", "y", "x"), chunks=(1, 32, 32))})

    sdata = normalize(sdata, image_name="image", output_image_name="normalized", p_min=5, p_max=95)

    np.testing.assert_array_equal(sdata["normalized"].data.compute(), _expected(values, 5, 95))


def test_normalize_channels_of_a_z_stack_per_z_slice():
    # Each z-slice has its own scale, so that per-slice percentiles differ from those of the whole channel.
    rng = np.random.default_rng(1)
    values = rng.gamma(2.0, 100.0, size=(2, 3, 32, 32)).astype(np.float32)
    values *= np.array([1.0, 10.0, 100.0], dtype=np.float32)[None, :, None, None]
    image = Image3DModel.parse(values, dims=("c", "z", "y", "x"), chunks=(1, 1, 16, 16))
    sdata = SpatialData(images={"stack": image})
    percentiles = [(5, 95), (10, 90)]

    sdata = normalize(
        sdata,
        image_name="stack",
        output_image_name="normalized",
        p_min=[p_min for p_min, _ in percentiles],
        p_max=[p_max for _, p_max in percentiles],
    )

    normalized = sdata["normalized"].data.compute()
    for channel, (p_min, p_max) in enumerate(percentiles):
        for z in range(values.shape[1]):
            np.testing.assert_array_equal(normalized[channel, z], _expected(values[channel, z], p_min, p_max))


@pytest.mark.parametrize(
    ("p_min", "p_max", "found"),
    [([5] * 11, 95, "found list and int"), (5, [95] * 11, "found int and list")],
)
def test_normalize_rejects_a_single_value_with_a_list(sdata_blobs, p_min, p_max, found):
    with pytest.raises(
        ValueError, match=f"must both be single values, or both lists with one value per channel; {found}"
    ):
        normalize(sdata_blobs, image_name="blobs_image", output_image_name="normalized", p_min=p_min, p_max=p_max)


def test_normalize_rejects_lists_without_one_value_per_channel(sdata_blobs):
    with pytest.raises(
        ValueError,
        match=r"'p_min' and 'p_max' have 2 and 2 values, but image element 'blobs_image' has 11 channels: give one",
    ):
        normalize(sdata_blobs, image_name="blobs_image", output_image_name="normalized", p_min=[5, 5], p_max=[95, 95])


def test_normalize_no_longer_takes_internal_method(sdata_blobs):
    with pytest.raises(TypeError, match="internal_method"):
        normalize(sdata_blobs, image_name="blobs_image", output_image_name="normalized", internal_method="tdigest")

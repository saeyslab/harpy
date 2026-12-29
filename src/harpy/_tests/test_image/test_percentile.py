from __future__ import annotations

import dask
import dask.array as da
import numpy as np
import pandas as pd
import pytest
from dask.callbacks import Callback
from spatialdata import SpatialData
from spatialdata.models import Image2DModel, Image3DModel

import harpy as hp
from harpy.image._image import get_dataarray
from harpy.image._percentile import _count, _percentile

_Q = [0.0, 0.5, 5.0, 33.3, 50.0, 95.0, 99.9, 100.0]
_DTYPES = ["uint8", "uint16", "uint32", "uint64", "int8", "int16", "int32", "int64", "float16", "float32", "float64"]


class _Computes(Callback):
    """Count the calls of dask.compute."""

    def __init__(self):
        super().__init__()
        self.count = 0

    def _start(self, dsk):
        self.count += 1


def _kept(values: np.ndarray, *, exclude_zeros: bool = True) -> np.ndarray:
    flat = values.ravel()
    keep = ~np.isnan(flat) if flat.dtype.kind == "f" else np.ones(flat.shape, dtype=bool)
    if exclude_zeros:
        keep &= flat != 0
    return flat[keep]


def _random_values(dtype: str, shape=(40, 50), seed: int = 0) -> np.ndarray:
    """Values with ties, negative values for signed types, zeros, and NaN for floats."""
    rng = np.random.default_rng(seed)
    dtype = np.dtype(dtype)
    if dtype.kind == "f":
        values = rng.normal(0, 100, size=shape).astype(dtype)
        values.ravel()[rng.random(values.size) < 0.02] = np.nan
    else:
        info = np.iinfo(dtype)
        values = rng.integers(max(info.min, -1000), min(info.max, 1000), size=shape, endpoint=True).astype(dtype)
    values.ravel()[rng.random(values.size) < 0.05] = 0
    return values


def test_percentile_docstring_example():
    # The example drawn in the docstring of _percentile: nine uint32 values, whose two 16-bit digits read in hex.
    values = np.array(
        [
            0x0004_0002,
            0x0001_0007,
            0x0004_0005,
            0x0001_0003,
            0x0004_0008,
            0x0004_0001,
            0x0009_0000,
            0x0001_0005,
            0x0009_0003,
        ],
        dtype=np.uint32,
    )
    array = da.from_array(values, chunks=4)

    # Pass 0: all values, by their top digit.
    (counts,) = dask.compute(_count(array, 0, None, exclude_zeros=True))
    assert {digit: int(count) for digit, count in enumerate(counts) if count} == {0x0001: 3, 0x0004: 4, 0x0009: 2}
    # Pass 1: the values with top digit 0x0004, by their bottom digit; sparse counts, for the one bucket (slot 0).
    ((digits, counts),) = dask.compute(_count(array, 1, np.array([0x0004], dtype=np.uint64), exclude_zeros=True))
    assert {int(digit): int(count) for digit, count in zip(digits, counts, strict=True)} == {
        0x0001: 1,
        0x0002: 1,
        0x0005: 1,
        0x0008: 1,
    }

    found = _percentile([array], [50.0])

    assert found[0, 0] == 0x0004_0002 == 262_146 == np.percentile(values, 50)


@pytest.mark.parametrize("dtype", _DTYPES)
def test_percentile_equals_numpy_for_every_dtype(dtype):
    values = _random_values(dtype)

    found = _percentile([da.from_array(values, chunks=(16, 20))], _Q)

    np.testing.assert_array_equal(found[0], np.percentile(_kept(values), _Q))


@pytest.mark.parametrize("dtype", [dtype for dtype in _DTYPES if np.dtype(dtype).itemsize > 1])
def test_percentile_does_not_depend_on_the_byte_order(dtype):
    # An array read from a big-endian file keeps that byte order, which is not the one of the machine.
    values = _random_values(dtype)
    swapped = values.astype(values.dtype.newbyteorder("S"))
    assert not swapped.dtype.isnative

    found = _percentile([da.from_array(swapped, chunks=(16, 20))], _Q)

    np.testing.assert_array_equal(found[0], np.percentile(_kept(values), _Q))


@pytest.mark.parametrize("dtype", ["uint16", "float32", "float64"])
def test_percentile_equals_numpy_on_many_values(dtype):
    # 200,000 values, negative and positive for floats, with zeros and NaN, in irregular chunks; 601 percentiles:
    # every quarter percent, and 200 drawn at random.
    rng = np.random.default_rng(1)
    if np.dtype(dtype).kind == "f":
        values = (rng.gamma(2.0, 400.0, size=(400, 500)) * rng.choice([-1, 1], size=(400, 500))).astype(dtype)
        values[rng.random(values.shape) < 0.01] = np.nan
    else:
        values = rng.integers(0, 60_000, size=(400, 500), endpoint=True).astype(dtype)
    values[rng.random(values.shape) < 0.05] = 0
    q = np.concatenate([np.linspace(0, 100, 401), rng.uniform(0, 100, 200)])

    found = _percentile([da.from_array(values, chunks=((150, 250), (128, 128, 128, 116)))], q)

    np.testing.assert_array_equal(found[0], np.percentile(_kept(values), q))


@pytest.mark.parametrize("dtype", ["int64", "uint64"])
def test_percentile_finds_exact_order_statistics_of_64_bit_integers_beyond_2_to_the_53(dtype):
    # 101 distinct values above 2**53, where float64 cannot hold every integer: at q = 0, 25, ..., 100 the
    # virtual index is a whole number, so the percentile is an order statistic, as float64.
    values = (np.arange(101, dtype=np.uint64) * np.uint64(3) + np.uint64(2**60 + 1)).astype(dtype)
    np.random.default_rng(0).shuffle(values)
    q = [0.0, 25.0, 50.0, 75.0, 100.0]

    found = _percentile([da.from_array(values, chunks=17)], q)

    expected = [float(value) for value in np.sort(values)[[0, 25, 50, 75, 100]]]
    np.testing.assert_array_equal(found[0], expected)
    np.testing.assert_array_equal(found[0], np.percentile(values, q))


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_percentile_interpolates_as_numpy(dtype):
    # numpy computes from the upper value when the weight is at least 0.5: here, the naive
    # a + t * (b - a) differs from numpy in the last digits. Floats subtract in their own dtype, as numpy.
    values = np.array([-13.21048632913019, 12.57302210933933], dtype=dtype)

    found = _percentile([da.from_array(values)], [52.0, 95.6, 13.0])

    np.testing.assert_array_equal(found[0], np.percentile(values, [52.0, 95.6, 13.0]))
    if dtype == "float64":
        naive = float(values[0]) + (float(values[1]) - float(values[0])) * 0.52
        assert found[0, 0] != naive


@pytest.mark.filterwarnings("ignore:overflow encountered:RuntimeWarning:numpy")
def test_percentile_interpolates_integers_in_float64_where_numpy_overflows():
    values = np.array([-30000, 30000], dtype=np.int16)

    found = _percentile([da.from_array(values)], [25.0, 50.0])

    np.testing.assert_array_equal(found[0], [-15000.0, 0.0])
    # numpy subtracts in int16, which overflows.
    assert np.percentile(values, 50) == 32768.0


def test_percentile_handles_special_float_values_as_numpy():
    negative_nan = np.array([0xFFC00000], dtype=np.uint32).view(np.float32)[0]
    assert np.isnan(negative_nan) and np.signbit(negative_nan)
    values = np.array(
        [3.0, -0.0, 0.0, np.nan, negative_nan, 1.0, 1.0, 1.0, -2.5, 1e30, 7.0, -1e30, 2.0, 2.0],
        dtype=np.float32,
    )

    found = _percentile([da.from_array(values, chunks=5)], _Q)

    np.testing.assert_array_equal(found[0], np.percentile(_kept(values), _Q))


@pytest.mark.filterwarnings("ignore:invalid value encountered:RuntimeWarning:numpy")
@pytest.mark.parametrize(
    ("values", "q"),
    [
        ([1.0, 2.0, np.inf], [0.0, 50.0, 75.0, 100.0]),
        ([-np.inf, 1.0, 2.0], [0.0, 50.0, 100.0]),
        ([1.0, np.inf, np.inf], [50.0, 100.0]),
        ([-np.inf, np.inf], [0.0, 50.0, 100.0]),
    ],
)
def test_percentile_follows_numpy_with_infinite_values(values, q):
    values = np.array(values, dtype=np.float64)

    found = _percentile([da.from_array(values)], q)

    # NaN where the interpolation involves an infinite value, as numpy: assert_array_equal treats NaN as equal.
    np.testing.assert_array_equal(found[0], np.percentile(values, q))


def test_percentile_with_a_single_value():
    values = np.array([0.0, 4.0, 0.0, np.nan], dtype=np.float32)

    found = _percentile([da.from_array(values)], _Q)

    np.testing.assert_array_equal(found[0], [4.0] * len(_Q))


@pytest.mark.parametrize("dtype", ["float32", "int16"])
def test_percentile_keeps_zeros_on_request(dtype):
    values = _random_values(dtype)
    if np.dtype(dtype).kind == "f":
        values.ravel()[:7] = -0.0

    found = _percentile([da.from_array(values, chunks=(16, 20))], _Q, exclude_zeros=False)

    np.testing.assert_array_equal(found[0], np.percentile(_kept(values, exclude_zeros=False), _Q))


def test_percentile_takes_q_unsorted_duplicated_and_scalar():
    values = _random_values("float32")
    array = da.from_array(values, chunks=(16, 20))
    q = [99.0, 1.0, 50.0, 1.0, 100.0, 0.0]

    found = _percentile([array], q)

    np.testing.assert_array_equal(found[0], np.percentile(_kept(values), q))
    assert _percentile([array], 50.0).shape == (1, 1)
    assert _percentile([array], []).shape == (1, 0)


@pytest.mark.parametrize("dtype", ["uint16", "float32", "float64"])
def test_percentile_does_not_depend_on_the_chunking(dtype):
    values = _random_values(dtype, shape=(3, 30, 41))
    chunkings = [(3, 30, 41), (1, 7, 9), ((1, 2), (5, 25), (40, 1))]

    found = [_percentile([da.from_array(values, chunks=chunks)], _Q)[0] for chunks in chunkings]

    expected = np.percentile(_kept(values), _Q)
    for result in found:
        np.testing.assert_array_equal(result, expected)


def test_percentile_computes_each_array_on_its_own():
    first, second = _random_values("float32", seed=1), _random_values("float32", seed=2)

    found = _percentile([da.from_array(first, chunks=16), da.from_array(second, chunks=16), first], _Q)

    for row, values in zip(found, (first, second, first), strict=True):
        np.testing.assert_array_equal(row, np.percentile(_kept(values), _Q))


@pytest.mark.parametrize(
    "values",
    [
        np.zeros((10, 10), dtype=np.uint16),
        np.full((10, 10), np.nan, dtype=np.float32),
        np.zeros((0, 10), dtype=np.float32),
    ],
    ids=["zeros", "nan", "empty"],
)
def test_percentile_gives_nan_without_values(values):
    found = _percentile([da.from_array(values, chunks=5)], [5.0, 95.0])

    assert np.isnan(found).all()


@pytest.mark.parametrize("q", [-1.0, 100.5, np.nan, [5.0, 101.0]])
def test_percentile_rejects_q_outside_0_to_100(q):
    with pytest.raises(ValueError, match=r"Percentiles must be in the range \[0, 100\]"):
        _percentile([da.zeros(4)], q)


def test_percentile_rejects_q_of_more_than_one_dimension():
    with pytest.raises(ValueError, match=r"a number or a sequence of numbers, found an array of shape \(1, 2\)"):
        _percentile([da.zeros(4)], [[5.0, 95.0]])


@pytest.mark.parametrize("dtype", ["bool", "complex64"])
def test_percentile_rejects_arrays_that_are_not_integers_or_floats(dtype):
    with pytest.raises(TypeError, match=f"found dtype '{dtype}'. Cast a boolean array to uint8 first"):
        _percentile([da.zeros(4, dtype=dtype)], [50.0])


@pytest.mark.parametrize(("dtypes", "computes"), [(["uint16"], 1), (["float32"] * 3, 2), (["float64"], 4)])
def test_percentile_computes_once_per_pass_for_all_arrays(dtypes, computes):
    arrays = [da.from_array(_random_values(dtype, seed=index), chunks=16) for index, dtype in enumerate(dtypes)]

    with _Computes() as counter:
        _percentile(arrays, [5.0, 50.0, 95.0])

    assert counter.count == computes


def test_percentile_shares_passes_between_dtypes():
    arrays = [da.from_array(_random_values("uint16"), chunks=16), da.from_array(_random_values("float32"), chunks=16)]

    with _Computes() as counter:
        found = _percentile(arrays, _Q)

    # The uint16 array takes one pass, the float32 array two; they share the first.
    assert counter.count == 2
    np.testing.assert_array_equal(found[0], np.percentile(_kept(_random_values("uint16")), _Q))
    np.testing.assert_array_equal(found[1], np.percentile(_kept(_random_values("float32")), _Q))


# --- hp.im.percentile ------------------------------------------------------------------------------------------


def _sdata(scale_factors=None) -> tuple[SpatialData, np.ndarray]:
    values = np.stack([_random_values("float32", shape=(32, 48), seed=seed) for seed in range(3)])
    values[2] = 0.0  # a channel without values when zeros are excluded
    image = Image2DModel.parse(
        values, dims=("c", "y", "x"), c_coords=["a", "b", "c"], chunks=(1, 16, 16), scale_factors=scale_factors
    )
    return SpatialData(images={"image": image}), values


def test_hp_im_percentile_returns_a_table_of_channels_by_q():
    sdata, values = _sdata()

    table = hp.im.percentile(sdata, image_name="image", q=[95.0, 5.0])

    assert isinstance(table, pd.DataFrame)
    assert table.index.tolist() == ["a", "b", "c"]
    assert table.index.name == "channel"
    assert table.columns.tolist() == [95.0, 5.0]
    assert table.columns.name == "q"
    for name, channel in zip(["a", "b"], values[:2], strict=True):
        np.testing.assert_array_equal(table.loc[name].to_numpy(), np.percentile(_kept(channel), [95.0, 5.0]))
    assert table.loc["c"].isna().all()


def test_hp_im_percentile_with_a_scalar_q_gives_one_column():
    sdata, values = _sdata()

    table = hp.im.percentile(sdata, image_name="image", q=50)

    assert table.columns.tolist() == [50.0]
    assert table.loc["a", 50.0] == np.percentile(_kept(values[0]), 50)


@pytest.mark.parametrize(
    ("channel", "expected"),
    [("b", ["b"]), (0, ["a"]), (["b", 0, "b"], ["b", "a"]), (None, ["a", "b", "c"])],
)
def test_hp_im_percentile_selects_channels(channel, expected):
    sdata, _ = _sdata()

    table = hp.im.percentile(sdata, image_name="image", q=[5.0], channel=channel)

    assert table.index.tolist() == expected


def test_hp_im_percentile_keeps_zeros_on_request():
    sdata, values = _sdata()

    table = hp.im.percentile(sdata, image_name="image", q=[5.0, 50.0], exclude_zeros=False)

    np.testing.assert_array_equal(
        table.loc["a"].to_numpy(), np.percentile(_kept(values[0], exclude_zeros=False), [5.0, 50.0])
    )
    np.testing.assert_array_equal(table.loc["c"].to_numpy(), [0.0, 0.0])


def test_hp_im_percentile_uses_the_requested_scale():
    sdata, values = _sdata(scale_factors=[2])
    downsampled = get_dataarray(sdata, element_name="image", scale="scale1").data.compute()

    full = hp.im.percentile(sdata, image_name="image", q=[50.0], channel="a")
    coarse = hp.im.percentile(sdata, image_name="image", q=[50.0], channel="a", scale="scale1")

    assert full.loc["a", 50.0] == np.percentile(_kept(values[0]), 50)
    assert coarse.loc["a", 50.0] == np.percentile(_kept(downsampled[0]), 50)


def test_hp_im_percentile_of_a_z_stack():
    values = np.stack([_random_values("uint16", shape=(4, 16, 16), seed=seed) for seed in range(2)])
    image = Image3DModel.parse(values, dims=("c", "z", "y", "x"), c_coords=["a", "b"], chunks=(1, 2, 8, 8))
    sdata = SpatialData(images={"stack": image})

    table = hp.im.percentile(sdata, image_name="stack", q=_Q)

    for name, channel in zip(["a", "b"], values, strict=True):
        np.testing.assert_array_equal(table.loc[name].to_numpy(), np.percentile(_kept(channel), _Q))


def test_hp_im_percentile_rejects_an_unknown_image_element():
    sdata, _ = _sdata()

    with pytest.raises(
        ValueError, match=r"Image element 'missing' not found in 'sdata.images'. Available .*\['image'\]"
    ):
        hp.im.percentile(sdata, image_name="missing", q=50)


def test_hp_im_percentile_rejects_an_unknown_channel():
    sdata, _ = _sdata()

    with pytest.raises(ValueError, match=r"Channel 'd' was not found in image element 'image'"):
        hp.im.percentile(sdata, image_name="image", q=50, channel="d")
    with pytest.raises(ValueError, match=r"Channel index '3' is out of range for image element 'image'"):
        hp.im.percentile(sdata, image_name="image", q=50, channel=3)


def test_hp_im_percentile_rejects_q_outside_0_to_100():
    sdata, _ = _sdata()

    with pytest.raises(ValueError, match=r"Percentiles must be in the range \[0, 100\], found \[150.0\]"):
        hp.im.percentile(sdata, image_name="image", q=150)

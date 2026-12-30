"""
Values of every statistic of `MomentAggregator` and `DistributionAggregator`, against scipy.

These are the only tests that compare the values of the statistics with another implementation.
`test_moments.py` and `test_distribution.py` compare each aggregator with itself, and test its
messages, errors and components. Each aggregator has one test here, whose parameters are the grid:
2D and 3D masks; images of every dtype, under ``"propagate"`` and, for float images, ``"omit"``; and
the two engines of `MomentAggregator`, or the eager and lazy methods of `DistributionAggregator`, from
tiles, from histograms, and from histograms whose counts are split over several tasks.

The quantiles of an instance with infinite values are compared with NumPy instead, whose interpolation
Harpy follows there (`_numpy_distribution_stats`).
"""

import warnings
from functools import cache

import dask.array as da
import numpy as np
import pytest
from scipy import ndimage, stats

from harpy.aggregation import DistributionAggregator, MomentAggregator
from harpy.aggregation.distribution import _histogram_plan
from harpy.aggregation.distribution._histogram import n_bins

QUANTILES = {"q0": 0.0, "q0.1": 0.1, "q0.25": 0.25, "q0.9": 0.9, "q1": 1.0}

# intensity statistic: scipy on the values of one instance, shape (c, n), under nan_policy p
SCIPY = {
    # scipy.stats has no sum; this gives NaN for a channel without valid values under both policies, as Harpy
    "sum": lambda x, p: stats.tmean(x, axis=1, nan_policy=p) * np.count_nonzero(~np.isnan(x), axis=1),
    "mean": lambda x, p: stats.tmean(x, axis=1, nan_policy=p),
    # not stats.tvar(ddof=0), which gives inf for an infinite value, where Harpy and np.var give NaN
    "var": lambda x, p: stats.moment(x, order=2, axis=1, nan_policy=p),
    "skew": lambda x, p: stats.skew(x, axis=1, bias=True, nan_policy=p),
    "kurtosis": lambda x, p: stats.kurtosis(x, axis=1, fisher=True, bias=True, nan_policy=p),
    "min": lambda x, p: stats.tmin(x, axis=1, nan_policy=p),
    "max": lambda x, p: stats.tmax(x, axis=1, nan_policy=p),
    # method="linear", the default of stats.quantile, is NumPy's
    "median": lambda x, p: stats.quantile(x, 0.5, axis=1, nan_policy=p),
    **{name: (lambda x, p, v=v: stats.quantile(x, v, axis=1, nan_policy=p)) for name, v in QUANTILES.items()},
    "iqr": lambda x, p: stats.iqr(x, axis=1, nan_policy=p),
    # scale=1.0, the default: unscaled, as Harpy's
    "mad": lambda x, p: stats.median_abs_deviation(x, axis=1, nan_policy=p),
}
MOMENT_STATS = ("count", "sum", "mean", "var", "skew", "kurtosis", "min", "max", "center_of_mass")
DISTRIBUTION_STATS = ("median", *QUANTILES, "iqr", "mad")

# compared exactly, min and max in the image dtype; the others are float32, but the center of mass float64
EXACT = ("count", "min", "max")
RTOL = {"center_of_mass": 1e-10}

# instances of the mask besides the cells 1..N_CELLS, and what they test
N_CELLS = 60
BAR = 1000  # along x, across every chunk column
RING = 2000  # the midpoint of its bounding box lies outside it
SINGLE = 3000  # one pixel
NOISE = 4000  # 4001..4020: the label changes at nearly every pixel, runs of one pixel in the numba kernel
STRIPES = 5000  # 5001..5004: two full rows each, runs across rows

SHAPE = (96, 120)
CHUNKS = (32, 40)  # (y, x) chunks of the mask
MASK_CHUNKS = {2: (1, *CHUNKS), 3: (2, *CHUNKS)}  # (z, y, x)

IMAGES = (
    *("bool", "int8", "uint8", "int16", "uint16", "int32", "uint32"),
    *("float16", "float32", "float32_offset", "float64"),
)
# images that cannot hold NaN give the same values under every policy, which test_moments.py checks
CASES = [
    pytest.param(name, policy, id=f"{name}-{policy}")
    for name in IMAGES
    for policy in (("propagate", "omit") if name.startswith("float") else ("propagate",))
]


@cache
def _mask(ndim: int) -> tuple[np.ndarray, dict[str, int]]:
    """Labels of shape ``(z, y, x)``, with z = 1 for 2D, and the cells that hold special values in float images."""
    shape = (1 if ndim == 2 else 4, *SHAPE)
    rng = np.random.default_rng(0)
    seeds = np.zeros(shape, dtype=np.int32)
    seeds[tuple(rng.integers(0, s, N_CELLS) for s in shape)] = np.arange(1, N_CELLS + 1)
    distance, indices = ndimage.distance_transform_edt(seeds == 0, return_indices=True)
    mask = seeds[tuple(indices)]
    mask[distance > 6] = 0
    yy, xx = np.ogrid[: SHAPE[0], : SHAPE[1]]
    radius = np.hypot(yy - 30, xx - 30)
    mask[:, (radius >= 12) & (radius < 15)] = RING
    mask[:, 46:49, 4:116] = BAR
    mask[:, 70:82, 88:112] = NOISE + rng.integers(1, 21, size=(12, 24))
    mask[:, 86:94, :] = STRIPES + np.repeat(np.arange(1, 5), 2)[:, None]
    mask[0, 60, 10] = SINGLE
    cells = [label for label in range(1, N_CELLS + 1) if (mask == label).sum() >= 10]
    special = dict(zip(("some_nan", "all_nan", "constant", "inf"), cells, strict=False))
    mask.setflags(write=False)
    return mask, special


@cache
def _image(ndim: int, name: str) -> np.ndarray:
    """Three channels, of shape ``(c, z, y, x)``; float images also hold NaN and infinite values."""
    mask, special = _mask(ndim)
    shape = (3, *mask.shape)
    rng = np.random.default_rng(1)
    dtype = np.dtype(name.removesuffix("_offset"))
    if dtype.kind != "f":
        if dtype.kind == "b":
            image = rng.random(shape) < 0.4
        else:
            info = np.iinfo(dtype)
            image = rng.integers(max(info.min, -3000), min(info.max, 3000), size=shape, endpoint=True).astype(dtype)
        image.setflags(write=False)
        return image
    values = rng.normal(100, 30, size=shape)
    if name.endswith("_offset"):
        values += 1e5  # large values with a small spread: the numerical stability of the moments
    image = values.astype(dtype)
    image[0][tuple(np.argwhere(mask == special["some_nan"])[:3].T)] = np.nan
    image[2][mask == special["all_nan"]] = np.nan  # in one channel only
    image[0][mask == special["constant"]] = 5.0
    image[0][tuple(np.argwhere(mask == special["constant"])[0])] = np.nan  # variance 0 only under "omit"
    image[1][(mask == BAR) & (np.arange(SHAPE[1]) < CHUNKS[1])] = np.nan  # the bar's first chunk column only
    with_inf = np.argwhere(mask == special["inf"])
    image[2][tuple(with_inf[0])] = np.inf  # its largest value only
    image[1][tuple(with_inf[: with_inf.shape[0] * 6 // 10].T)] = -np.inf  # its median too, but not q0.9
    image[1][tuple(np.argwhere(mask == 0)[:5].T)] = np.nan  # background
    image.setflags(write=False)
    return image


def _harpy_conventions(expected: dict[str, np.ndarray]) -> None:
    """Where Harpy departs from scipy: skew and kurtosis are 0, not NaN, for a variance of 0 over valid values."""
    zero_variance = expected["var"] == 0  # the variance is NaN without valid values
    expected["skew"][zero_variance] = 0.0
    expected["kurtosis"][zero_variance] = 0.0


def _numpy_distribution_stats(values: np.ndarray) -> dict[str, np.ndarray]:
    """
    The statistics of `DistributionAggregator` from `np.quantile`, for `values` of shape ``(c, n)`` without NaN.

    For the instance with infinite values. At or next to one, the interpolation of `np.quantile` can give NaN
    where scipy's gives an infinite value, and Harpy follows NumPy.
    """
    with np.errstate(invalid="ignore"):  # for inf - inf
        out = {name: np.quantile(values, q, axis=1) for name, q in {"median": 0.5, **QUANTILES}.items()}
        out["iqr"] = np.quantile(values, 0.75, axis=1) - out["q0.25"]
        out["mad"] = np.quantile(np.abs(values - out["median"][:, None]), 0.5, axis=1)
    return out


@cache
def _expected(ndim: int, image_name: str, nan_policy: str) -> dict[str, np.ndarray]:
    """Every statistic of both aggregators, for every label of the mask, background included."""
    mask, special = _mask(ndim)
    image = _image(ndim, image_name)
    ids = np.unique(mask)
    out = {
        name: np.empty((ids.size, image.shape[0]), dtype=image.dtype if name in ("min", "max") else np.float64)
        for name in SCIPY
    }
    with warnings.catch_warnings():
        # scipy warns for instances of one value, constant values and channels without valid values
        warnings.simplefilter("ignore")
        for i, label in enumerate(ids):
            values = image[:, mask == label]
            as_float = values.astype(np.float64)
            for name, statistic in SCIPY.items():
                out[name][i] = statistic(values if name in ("min", "max") else as_float, nan_policy)
            if image.dtype.kind == "f" and label == special["inf"]:
                for name, value in _numpy_distribution_stats(as_float).items():
                    out[name][i] = value
    _harpy_conventions(out)
    ones = np.ones(mask.shape)
    out["count"] = ndimage.sum_labels(ones, mask, ids)[:, None]
    out["center_of_mass"] = np.array(ndimage.center_of_mass(ones, mask, ids))
    return out


def _assert_matches(actual: np.ndarray, expected: np.ndarray, name: str) -> None:
    if name in EXACT:
        np.testing.assert_array_equal(actual, expected, err_msg=name, strict=name != "count")
        return
    rtol = RTOL.get(name, 1e-6)
    finite = np.abs(expected[np.isfinite(expected)])
    # also relative to the largest value, for values near 0 such as a skewness
    atol = rtol * (finite.max() if finite.size else 1.0)
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol, err_msg=name)


@pytest.mark.parametrize("engine", ["numba", "numpy"])
@pytest.mark.parametrize(("image_name", "nan_policy"), CASES)
@pytest.mark.parametrize("ndim", [2, 3], ids=["2d", "3d"])
def test_moment_aggregator_matches_scipy(ndim, image_name, nan_policy, engine):
    mask, _ = _mask(ndim)
    image = _image(ndim, image_name)
    aggregator = MomentAggregator(
        da.from_array(mask, chunks=MASK_CHUNKS[ndim]),
        da.from_array(image, chunks=(2, *MASK_CHUNKS[ndim])),
        engine=engine,
    )
    ids = np.unique(mask)  # background included, whose values follow the policy
    dfs = aggregator.aggregate_stats(MOMENT_STATS, index=ids, nan_policy=nan_policy)
    expected = _expected(ndim, image_name, nan_policy)
    for name, df in zip(MOMENT_STATS, dfs, strict=True):
        np.testing.assert_array_equal(df["cell_ID"].to_numpy(), ids, err_msg=name)
        _assert_matches(df.drop(columns="cell_ID").to_numpy(), expected[name], name)


@pytest.mark.parametrize(
    ("method", "rows_per_task"),
    [("tiles", None), ("histogram", None), ("histogram", 30)],  # 30: fewer than the instances of the mask
    ids=["tiles", "histogram", "histogram-split"],
)
@pytest.mark.parametrize("lazy", [False, True], ids=["eager", "lazy"])
@pytest.mark.parametrize(("image_name", "nan_policy"), CASES)
@pytest.mark.parametrize("ndim", [2, 3], ids=["2d", "3d"])
# where a quantile falls on an infinite value, NumPy warns, but Harpy must not; see `_lerp`
@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_distribution_aggregator_matches_scipy(ndim, image_name, nan_policy, lazy, method, rows_per_task, monkeypatch):
    if method == "histogram" and image_name == "float64":
        pytest.skip("the histograms are for images of 32 bits or less")
    mask, _ = _mask(ndim)
    image = _image(ndim, image_name)
    if rows_per_task is not None:  # room for the uint32 counts of this many instances in one channel
        budget = 3 * rows_per_task * n_bins(image.dtype) * 4
        monkeypatch.setattr(_histogram_plan, "MAX_TASK_BYTES", budget)
    if ndim == 2:  # a mask of shape (y, x)
        mask_da = da.from_array(mask[0], chunks=CHUNKS)
        image_da = da.from_array(image[:, 0], chunks=(2, *CHUNKS))
    else:  # image chunks other than those of the mask
        mask_da = da.from_array(mask, chunks=MASK_CHUNKS[3])
        image_da = da.from_array(image, chunks=(1, 3, 24, 70))
    aggregator = DistributionAggregator(mask_dask_array=mask_da, image_dask_array=image_da, method=method)
    kwargs = {"stats_funcs": ("median", "quantiles", "iqr", "mad"), "q": tuple(QUANTILES.values())}
    if lazy:
        ids, values, names = aggregator.aggregate_stats_lazy(**kwargs, nan_policy=nan_policy)
        order = np.argsort(ids)
        ids, values = ids[order], values.compute()[order]
        actual = {name: values[:, :, s] for s, name in enumerate(names)}
    else:
        dfs = aggregator.aggregate_stats(**kwargs, nan_policy=nan_policy)
        ids = dfs["median"]["cell_ID"].to_numpy()
        actual = {name: df.drop(columns="cell_ID").to_numpy() for name, df in dfs.items()}
    assert tuple(actual) == DISTRIBUTION_STATS

    expected = _expected(ndim, image_name, nan_policy)
    all_ids = np.unique(mask)
    np.testing.assert_array_equal(ids, all_ids[1:])  # no background
    for name in DISTRIBUTION_STATS:
        _assert_matches(actual[name], expected[name][1:], name)

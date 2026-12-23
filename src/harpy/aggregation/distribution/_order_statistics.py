"""Per-instance order statistics of one tile and one channel: one sort, then values read at positions.

An order statistic is a value at a given rank in the sorted values; the median, the quantiles and
the IQR are read from them, and the MAD from those of the deviations from the median.

The statistics task of a tile, `_tile_statistics` in `_aggregator.py`, uses this module for each
channel. The steps, in order:

1. `build_stat_spec`, once per graph: which quantiles to read, and how each requested statistic
   derives from them (the median is q0.5, the IQR q0.75 - q0.25, the MAD needs q0.5).
2. `sort_by_instance`: sorts the pixel values of all owned instances by ``(instance, value)``, in
   one sort.
3. `compute_instance_stats`: evaluates the spec on the sorted values. It calls
   `instance_quantiles` once for all quantiles, subtracts for the IQR, and calls `instance_mad` for
   the MAD.

   - `instance_quantiles` reads each quantile at its position, with NumPy's linear interpolation
     (`_lerp`). It does not sort.
   - `instance_mad` computes the deviations from the median, sorts them with `sort_by_instance`
     (the second sort) and reads their median with `instance_quantiles`.

This module never sees the mask: `_group_tile` in `_aggregator.py` has already turned it into the
instance index of each owned pixel, and `_tile_statistics` has gathered the values of those pixels.

Terms shared by the functions here. The instance id of an instance is its label in the mask. Its
instance index ``k = 0 .. K-1`` is its position among the instances of the tile, those its chunk
owns, in ascending order of their ids, and its row in the output. `instance_index` holds the instance index of each
pixel. After step 2, the values of instance ``k`` are contiguous and ascending::

    sorted_values    3  5  9  nan | 1  2 | 4  4  7  8
    instance index   0  0  0  0   | 1  1 | 2  2  2  2
    position         0  1  2  3   | 4  5 | 6  7  8  9

    offsets = [0, 4, 6]   position where each instance starts: the cumulative sum of counts
    counts  = [4, 2, 4]   pixels per instance, NaN included
    n_valid = [3, 2, 4]   pixels that are not NaN

NaN sorts last within its instance, so the first ``n_valid[k]`` values are the valid ones, and
every statistic reads only those, without a Python loop over instances. Applying `nan_policy` is
the caller's job.

For dtypes of at most 32 bits, the sort packs the instance index and an order-preserving
``uint32`` encoding of the value into one ``uint64`` key, so that the grouped sort is a plain
:func:`numpy.sort`, several times faster than :func:`numpy.lexsort`. Wider dtypes use
:func:`numpy.lexsort`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

SUPPORTED_STATS = ("median", "quantiles", "iqr", "mad")

_LOW_32_BITS = np.uint64(0xFFFFFFFF)
_SIGN_BIT_32 = np.uint32(0x80000000)
_ALL_BITS_32 = np.uint32(0xFFFFFFFF)


def _packable(dtype: np.dtype) -> bool:
    return dtype.kind in "biuf" and dtype.itemsize <= 4


def _to_sortable_uint32(values: NDArray) -> NDArray[np.uint32]:
    """Encode values of a dtype with at most 32 bits as ``uint32`` keys with the same order; NaN sorts last."""
    kind = values.dtype.kind
    if kind in "bu":
        return values.astype(np.uint32, copy=False)
    if kind == "i":
        return values.astype(np.int32, copy=False).view(np.uint32) ^ _SIGN_BIT_32
    values = values.astype(np.float32, copy=False)
    bits = values.view(np.uint32)
    keys = np.where((bits & _SIGN_BIT_32) != 0, ~bits, bits | _SIGN_BIT_32)
    keys[np.isnan(values)] = _ALL_BITS_32
    return keys


def _from_sortable_uint32(keys: NDArray[np.uint32], dtype: np.dtype) -> NDArray:
    """Inverse of :func:`_to_sortable_uint32`."""
    kind = dtype.kind
    if kind in "bu":
        return keys.astype(dtype)
    if kind == "i":
        return (keys ^ _SIGN_BIT_32).view(np.int32).astype(dtype)
    bits = np.where((keys & _SIGN_BIT_32) != 0, keys & ~_SIGN_BIT_32, ~keys)
    return bits.view(np.float32).astype(dtype)


def sort_by_instance(instance_index: NDArray[np.integer], values: NDArray) -> NDArray:
    """
    Sort `values` by ``(instance_index, values)``.

    `instance_index` holds the instance index (``0 <= k < 2**32``) of each value, in any order.
    Returns the values only, grouped by ascending instance index, so instance ``k`` starts at
    ``offsets[k]``, the sum of the counts of the instances before it: the layout of the module
    docstring. NaN values sort last within their instance. Exact for every dtype; dtypes of at
    most 32 bits take the fast packed-key path, wider dtypes fall back to :func:`numpy.lexsort`.
    """
    if values.size == 0:
        return values.copy()
    if _packable(values.dtype):
        keys = instance_index.astype(np.uint64) << np.uint64(32)
        keys |= _to_sortable_uint32(values).astype(np.uint64)
        keys.sort()
        return _from_sortable_uint32((keys & _LOW_32_BITS).astype(np.uint32), values.dtype)
    return values[np.lexsort((values, instance_index))]


def _lerp(a: NDArray, b: NDArray, t: NDArray) -> NDArray:
    # The formula of NumPy's quantile interpolation, so that the results equal np.quantile(method="linear"),
    # also next to an infinite value, where `inf - inf` or `inf * 0` makes the quantile NaN, as the class
    # docstring of DistributionAggregator says. `instance_quantiles` passes the sorted values `a` and `b`
    # around the position `(n - 1) * q`; at the last position both are the last value. For [0, 1, 8, inf]:
    #
    #   q     position  a, b      computes                       result
    #   0.75  2.25      8, inf    8 + inf * 0.25                 inf
    #   0.9   2.7       8, inf    inf - inf * 0.3 = inf - inf    NaN
    #   1     3         inf, inf  inf + (inf - inf) * 0          NaN
    #
    # This silences only NumPy's warning for creating NaN, which np.quantile does give. The same in
    # `_chunk_image_stats` and `_merge` of `moments/_aggregator.py`.
    with np.errstate(invalid="ignore"):
        diff = b - a
        out = a + diff * t
        upper = t >= 0.5
        out[upper] = (b - diff * (1 - t))[upper]
    return out


def instance_quantiles(
    sorted_values: NDArray,
    offsets: NDArray[np.intp],
    n_valid: NDArray[np.integer],
    q: Sequence[float] | NDArray,
) -> NDArray[np.float64]:
    """
    Quantiles (numpy's default ``"linear"`` method) of every instance in `sorted_values`.

    Does not sort: `sorted_values` has the layout of the module docstring, as
    :func:`sort_by_instance` returns it. Instance ``k`` starts at ``offsets[k]``; its first
    ``n_valid[k]`` values are used (NaN values are sorted after them). Each quantile is read at
    its position ``(n_valid[k] - 1) * q``, between the two values around it. Instances without
    valid values give NaN. Returns shape ``(K, len(q))``.
    """
    q = np.asarray(q, dtype=np.float64)
    out = np.full((n_valid.size, q.size), np.nan, dtype=np.float64)
    has_values = n_valid > 0
    if not has_values.any():
        return out
    n = n_valid[has_values][:, None]
    position = (n - 1) * q[None, :]
    below = np.floor(position).astype(np.intp)
    above = np.minimum(below + 1, n - 1)
    base = offsets[has_values][:, None]
    a = sorted_values[base + below].astype(np.float64)
    b = sorted_values[base + above].astype(np.float64)
    out[has_values] = _lerp(a, b, position - below)
    return out


def instance_mad(
    sorted_values: NDArray,
    offsets: NDArray[np.intp],
    counts: NDArray[np.integer],
    n_valid: NDArray[np.integer],
    median: NDArray[np.float64],
) -> NDArray[np.float64]:
    """
    Median absolute deviation from the median (unscaled) of every instance.

    `sorted_values` has the layout of the module docstring. `median` is the median of each
    instance, which :func:`compute_instance_stats` has already read with the other quantiles. The
    absolute deviations from it are no longer in order, so they are sorted a second time with
    :func:`sort_by_instance`; their median, read with :func:`instance_quantiles`, is the MAD. As
    the values are already grouped, the instance index of each value is ``0 .. K-1`` repeated by
    `counts`.

    Integer data of at most 16 bits is exact. Other dtypes sort the deviations as
    ``float32``, which is exact up to float32 rounding (the precision of the output).
    """
    instance_index = np.repeat(np.arange(counts.size), counts)
    if sorted_values.dtype.kind in "biu" and sorted_values.dtype.itemsize <= 2:
        # 2 * |x - median| is an integer below 2**18, so uint32 keys are exact
        deviation = np.abs(2.0 * sorted_values - 2.0 * median[instance_index]).astype(np.uint32)
        scale = 0.5
    else:
        deviation = np.abs(sorted_values.astype(np.float64) - median[instance_index]).astype(np.float32)
        scale = 1.0
    deviation = sort_by_instance(instance_index, deviation)
    return instance_quantiles(deviation, offsets, n_valid, [0.5])[:, 0] * scale


@dataclass(frozen=True)
class StatSpec:
    """Which statistics to compute, and how each output feature is derived from the quantile table."""

    names: tuple[str, ...]
    quantiles: tuple[float, ...]
    # per output feature: ("quantile", (i,)) | ("iqr", (i_q25, i_q75)) | ("mad", (i_median,))
    sources: tuple[tuple[str, tuple[int, ...]], ...]


def _quantile_name(value: float) -> str:
    """Name of the quantile `value`, e.g. ``"q0.1"``, unique per value: the shortest decimal that reads back as it."""
    # + 0.0 turns -0.0 into 0.0
    return f"q{np.format_float_positional(float(value) + 0.0, trim='-')}"


def build_stat_spec(stats_funcs: str | Sequence[str], q: float | Sequence[float] | None = None) -> StatSpec:
    """
    Validate the requested statistics and collect every quantile they need.

    Step 1 of the module docstring, run once when the graph is built. Each quantile is read once,
    even when several statistics need it: the median and the MAD both use q0.5.
    """
    if isinstance(stats_funcs, str):
        stats_funcs = (stats_funcs,)
    stats_funcs = tuple(stats_funcs)
    invalid = [s for s in stats_funcs if s not in SUPPORTED_STATS]
    if invalid:
        raise ValueError(f"Unsupported statistic(s) {invalid} in 'stats_funcs'. Choose from {list(SUPPORTED_STATS)}.")
    if not stats_funcs:
        raise ValueError(f"'stats_funcs' is empty. Choose one or more of {list(SUPPORTED_STATS)}.")
    if "quantiles" in stats_funcs:
        if q is None:
            raise ValueError(
                "'stats_funcs' contains 'quantiles', but 'q' is None. Pass the quantiles, e.g. 'q=(0.1, 0.9)'."
            )
        q = tuple(float(v) for v in np.atleast_1d(q))
        out_of_range = [v for v in q if not 0.0 <= v <= 1.0]
        if out_of_range:
            raise ValueError(f"Quantiles {out_of_range} in 'q' are outside [0, 1].")
    else:
        q = ()

    quantiles: list[float] = []

    def index_of(value: float) -> int:
        if value not in quantiles:
            quantiles.append(value)
        return quantiles.index(value)

    names: list[str] = []
    sources: list[tuple[str, tuple[int, ...]]] = []
    for stat in stats_funcs:
        if stat == "median":
            names.append("median")
            sources.append(("quantile", (index_of(0.5),)))
        elif stat == "quantiles":
            for value in q:
                names.append(_quantile_name(value))
                sources.append(("quantile", (index_of(value),)))
        elif stat == "iqr":
            names.append("iqr")
            sources.append(("iqr", (index_of(0.25), index_of(0.75))))
        elif stat == "mad":
            names.append("mad")
            sources.append(("mad", (index_of(0.5),)))
    if len(set(names)) != len(names):
        raise ValueError(f"Duplicate statistics requested: {names}. Request each statistic once.")
    return StatSpec(names=tuple(names), quantiles=tuple(quantiles), sources=tuple(sources))


def compute_instance_stats(
    sorted_values: NDArray,
    offsets: NDArray[np.intp],
    counts: NDArray[np.integer],
    n_valid: NDArray[np.integer],
    spec: StatSpec,
) -> NDArray[np.float64]:
    """
    Evaluate `spec` on every instance in `sorted_values`: step 3 of the module docstring.

    The function the statistics task calls after :func:`sort_by_instance`. It reads every quantile
    of `spec` in one call to :func:`instance_quantiles`, takes the IQR as the difference of two of
    them, and computes the MAD with :func:`instance_mad`. Returns shape ``(K, len(spec.names))``.
    """
    table = instance_quantiles(sorted_values, offsets, n_valid, spec.quantiles)
    out = np.empty((counts.size, len(spec.names)), dtype=np.float64)
    for j, (kind, idx) in enumerate(spec.sources):
        if kind == "quantile":
            out[:, j] = table[:, idx[0]]
        elif kind == "iqr":
            out[:, j] = table[:, idx[1]] - table[:, idx[0]]
        elif kind == "mad":
            out[:, j] = instance_mad(sorted_values, offsets, counts, n_valid, table[:, idx[0]])
    return out

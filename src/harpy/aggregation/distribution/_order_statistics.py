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
   - `instance_mad` reads the median of the deviations from the median without a second sort:
     in the sorted values, the deviations are two ascending runs, which a numba kernel walks
     from the median outwards.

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

`sort_by_instance` packs instance and value into one integer key and sorts the keys with a radix
sort in numba, 3 to 6 times faster than :func:`numpy.sort`; its Notes draw the key. Values of 64
bits do not fit in the key and are sorted with :func:`numpy.lexsort`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numba
import numpy as np
from numpy.typing import NDArray

SUPPORTED_STATS = ("median", "quantiles", "iqr", "mad")

_LOW_32_BITS = np.uint64(0xFFFFFFFF)
_SIGN_BIT_32 = np.uint32(0x80000000)
_ALL_BITS_32 = np.uint32(0xFFFFFFFF)
_DIGIT_BITS = 16  # bits of the value sorted per pass of `_radix_sort`: 65,536 buckets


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


@numba.njit(nogil=True, cache=True)
def _counting_pass(
    source: NDArray[np.uint64], target: NDArray[np.uint64], shift: int, mask: int, n_buckets: int
) -> bool:
    """
    One pass of `_radix_sort`: copy `source` into `target`, stably ordered by ``(key >> shift) & mask``.

    Counts the keys per digit, turns the counts into the start of each digit in `target`, and
    copies every key to the next free place of its digit. Returns False, without copying, when all
    keys have the same digit: the pass would not change their order.
    """
    shift = np.uint64(shift)
    mask = np.uint64(mask)
    starts = np.zeros(n_buckets + 1, dtype=np.int64)
    for i in range(source.size):
        starts[np.int64((source[i] >> shift) & mask) + 1] += 1
    for digit in range(n_buckets):
        if starts[digit + 1] == source.size:
            return False
    for digit in range(n_buckets):
        starts[digit + 1] += starts[digit]
    for i in range(source.size):
        digit = np.int64((source[i] >> shift) & mask)
        target[starts[digit]] = source[i]
        starts[digit] += 1
    return True


@numba.njit(nogil=True, cache=True)
def _radix_sort(keys: NDArray[np.uint64], n_value_bits: int, n_instances: int) -> NDArray[np.uint64]:
    """
    Sort the packed keys of `sort_by_instance`, ``instance index << 32 | value``, ascending.

    A least-significant-digit radix sort: one `_counting_pass` per `_DIGIT_BITS` bits of the value,
    lowest first, then one by instance index, with a bucket per instance. Each pass keeps the order
    of the keys with the same digit, so the last pass groups the keys by instance and keeps them
    ordered by value within each instance. For keys ``(instance, value)``::

        keys                (1, 5)  (0, 3)  (1, 2)  (0, 9)  (2, 4)
        pass by value       (1, 2)  (0, 3)  (2, 4)  (1, 5)  (0, 9)
        pass by instance    (0, 3)  (0, 9)  (1, 2)  (1, 5)  (2, 4)

    Values of up to 16 bits take one pass by value, others two. The keys and one buffer of the
    same size alternate as source and target; returns the one that holds the sorted keys, and may
    overwrite `keys`.
    """
    source = keys
    target = np.empty_like(keys)
    for shift in range(0, n_value_bits, _DIGIT_BITS):
        if _counting_pass(source, target, shift, (1 << _DIGIT_BITS) - 1, 1 << _DIGIT_BITS):
            source, target = target, source
    if _counting_pass(source, target, 32, 0xFFFFFFFF, n_instances):
        source, target = target, source
    return source


def sort_by_instance(instance_index: NDArray[np.integer], values: NDArray) -> NDArray:
    """
    Sort the pixel values of a tile per instance: grouped by instance, ascending within each.

    Every statistic of this module is read at positions in the sorted values of an instance, so it
    needs the values of each instance next to each other and in order. One sort of all values gives
    that for every instance at once, without a Python loop over instances::

        values              4   3   1 nan   8   5   2   9   4   7     as gathered, in pixel order
        instance_index      2   0   1   0   2   0   1   0   2   2

        returned            3   5   9 nan |   1   2 |   4   4   7   8
        (instance)          0   0   0   0 |   1   1 |   2   2   2   2
        (offsets)           0             |   4     |   6

    NaN sorts last within its instance, after inf, so the first ``n_valid[k]`` values of instance
    ``k`` are its valid ones.

    Parameters
    ----------
    instance_index
        The instance index ``k`` of each value, ``0 <= k < 2**32``, in any order.
    values
        One value per entry of `instance_index`, of a bool, integer or float dtype.

    Returns
    -------
    The values, with their dtype, in the order above. Only the values are returned: instance ``k``
    starts at ``offsets[k]``, the sum of the counts of the instances before it, which the caller
    computes from the counts of `_group_tile`.

    Notes
    -----
    Dtypes of at most 32 bits (bool, int8 to int32, uint8 to uint32, float16, float32) take four
    steps. Each value becomes one ``uint64`` key, with the instance index in the high bits, so that
    sorting the keys as plain integers sorts by instance first and by value second::

        key     | instance index: bits 63..32 | encoded value: bits 31..0 |
        e.g.    instance 2, value 5 of uint16  ->  0x00000002_00000005

        1. encode   `_to_sortable_uint32`: each value as a uint32 in the same order; NaN becomes
                    the largest uint32, so it sorts last
        2. pack     key = instance index << 32 | encoded value
        3. sort     `_radix_sort`
        4. unpack   the low 32 bits of each sorted key, decoded by `_from_sortable_uint32`

    The encoding loses nothing (float16 goes through float32 exactly), so the result equals a sort
    of the values themselves. 64-bit dtypes do not fit beside the instance index and fall back to
    :func:`numpy.lexsort`, several times slower.
    """
    if values.size == 0:
        return values.copy()
    if _packable(values.dtype):
        keys = instance_index.astype(np.uint64) << np.uint64(32)
        keys |= _to_sortable_uint32(values).astype(np.uint64)
        # unsigned values of up to 16 bits leave the high 16 bits of their uint32 encoding at 0
        n_value_bits = 16 if values.dtype.kind in "bu" and values.dtype.itemsize <= 2 else 32
        keys = _radix_sort(keys, n_value_bits, int(instance_index.max()) + 1)
        return _from_sortable_uint32((keys & _LOW_32_BITS).astype(np.uint32), values.dtype)
    return values[np.lexsort((values, instance_index))]


def ranks_around(
    n_valid: NDArray[np.integer], q: float | NDArray[np.float64]
) -> tuple[NDArray[np.intp], NDArray[np.intp], NDArray[np.float64]]:
    """
    The ranks a quantile is read at: `below`, `above`, and the weight of `above` in `_lerp`.

    The quantile `q` of ``n_valid > 0`` values lies at position ``(n_valid - 1) * q`` of the sorted
    values, between the ranks `below` and `above`. `n_valid` and `q` broadcast. Shared by the sort and
    by the histograms of `_histogram.py`, so that both read the same ranks.
    """
    position = (n_valid - 1) * q
    below = np.floor(position).astype(np.intp)
    return below, np.minimum(below + 1, n_valid - 1), position - below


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
    below, above, weight = ranks_around(n_valid[has_values][:, None], q[None, :])
    base = offsets[has_values][:, None]
    a = sorted_values[base + below].astype(np.float64)
    b = sorted_values[base + above].astype(np.float64)
    out[has_values] = _lerp(a, b, weight)
    return out


@numba.njit(nogil=True, cache=True)
def _middle_deviations(
    sorted_values: NDArray,
    starts: NDArray[np.intp],
    n_valid: NDArray[np.integer],
    median: NDArray[np.float64],
    below: NDArray[np.intp],
    above: NDArray[np.intp],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    The `below`-th and the `above`-th smallest absolute deviation from the median, per instance.

    Instance ``k`` holds ``n_valid[k] > 0`` ascending values from ``starts[k]`` on, and a finite
    median. The walk of the docstring of :func:`instance_mad`: ``above[k] + 1`` steps, no sort.
    """
    a = np.empty(n_valid.size, dtype=np.float64)
    b = np.empty(n_valid.size, dtype=np.float64)
    for k in range(n_valid.size):
        start = starts[k]
        n = n_valid[k]
        m = median[k]
        # binary search for the first value >= m: the run to the left starts before it, the run to
        # the right at it
        low = 0
        high = n
        while low < high:
            probe = (low + high) // 2
            if np.float64(sorted_values[start + probe]) < m:
                low = probe + 1
            else:
                high = probe
        left = low - 1
        right = low
        deviation = 0.0
        for rank in range(above[k] + 1):
            if left >= 0 and (
                right >= n
                or m - np.float64(sorted_values[start + left]) <= np.float64(sorted_values[start + right]) - m
            ):
                deviation = m - np.float64(sorted_values[start + left])
                left -= 1
            else:
                deviation = np.float64(sorted_values[start + right]) - m
                right += 1
            if rank == below[k]:
                a[k] = deviation
        b[k] = deviation
    return a, b


def instance_mad(
    sorted_values: NDArray,
    offsets: NDArray[np.intp],
    n_valid: NDArray[np.integer],
    median: NDArray[np.float64],
) -> NDArray[np.float64]:
    """
    Median absolute deviation from the median (unscaled) of every instance.

    `sorted_values` has the layout of the module docstring. `median` is the median of each
    instance, which :func:`compute_instance_stats` has already read with the other quantiles. The
    deviations need no second sort: in the sorted values of an instance, the values below the
    median, read to the left, and the values from the median on, read to the right, give two
    ascending runs of deviations. `_middle_deviations` walks both runs from the median outwards,
    smallest deviation first, to the two ranks around the middle, where :func:`instance_quantiles`
    would read the median of the deviations; the MAD interpolates between them as it does. For
    the values of one instance::

        sorted values       1  2 | 4  7  9   median 4: the runs split at the first value >= 4
        deviations          3  2 | 0  3  5   each run ascends from the split outwards
        walk                0  2  3  3  5    smallest first; the middle, rank 2, is the MAD: 3

    The deviations are computed in float64, as :func:`instance_quantiles` reads values: exact for
    every dtype but 64-bit integers beyond ``2**53``. An instance without valid values, or whose
    median is not finite (an infinite value next to it), gets NaN, as its deviations are NaN.
    """
    out = np.full(n_valid.size, np.nan, dtype=np.float64)
    has_values = (n_valid > 0) & np.isfinite(median)
    if not has_values.any():
        return out
    n = n_valid[has_values]
    below, above, weight = ranks_around(n, 0.5)
    # numba has no float16; float32 holds every float16 value exactly
    values = sorted_values.astype(np.float32) if sorted_values.dtype == np.float16 else sorted_values
    a, b = _middle_deviations(values, offsets[has_values], n, median[has_values], below, above)
    out[has_values] = _lerp(a, b, weight)
    return out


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


def derive_stats(
    spec: StatSpec, table: NDArray[np.float64], mad: Callable[[NDArray[np.float64]], NDArray[np.float64]]
) -> NDArray[np.float64]:
    """
    The statistics of `spec` from `table`, the quantiles ``spec.quantiles`` of every instance.

    `mad` gives the MAD of every instance from its median, and is called only when `spec` asks for it.
    Shared by the sort and by the histograms of `_histogram.py`. Returns shape ``(K, len(spec.names))``.
    """
    out = np.empty((table.shape[0], len(spec.names)), dtype=np.float64)
    for j, (kind, idx) in enumerate(spec.sources):
        if kind == "quantile":
            out[:, j] = table[:, idx[0]]
        elif kind == "iqr":
            out[:, j] = table[:, idx[1]] - table[:, idx[0]]
        elif kind == "mad":
            out[:, j] = mad(table[:, idx[0]])
    return out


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
    of `spec` in one call to :func:`instance_quantiles`; :func:`derive_stats` takes the IQR as the
    difference of two of them, and the MAD from :func:`instance_mad`. Returns shape
    ``(K, len(spec.names))``.
    """
    table = instance_quantiles(sorted_values, offsets, n_valid, spec.quantiles)
    return derive_stats(spec, table, lambda median: instance_mad(sorted_values, offsets, n_valid, median))

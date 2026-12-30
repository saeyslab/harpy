"""Per-instance order statistics of one tile: one sort per channel, then values read at positions.

An order statistic is a value at a given rank in the sorted values; the median, the quantiles and
the IQR are read from them, and the MAD from those of the deviations from the median.

`build_stat_spec` runs once per graph: which quantiles to read, and how each requested statistic
derives from them (the median is q0.5, the IQR q0.75 - q0.25, the MAD needs q0.5). The statistics
task of a tile, `_tile_statistics` in `_aggregator.py`, then calls `compute_instance_stats`, which takes
steps 1 to 3 for each channel, and step 4 once:

1. `sort_instances` of `_instance_sort.py`: the values of every instance in ascending order.
2. `instance_quantiles`: reads each quantile at its position, with NumPy's linear interpolation
   (`_lerp`). It does not sort.
3. `instance_mad`, when the MAD is asked for: reads the median of the deviations from the median
   without a second sort: in the sorted values, the deviations are two ascending runs, which a numba
   kernel walks from the median outwards.
4. `derive_stats`: puts the statistics in the order of the request, and subtracts two quantiles for the
   IQR.

When the statistics need one quantile only, as the median does, `select_ranks` replaces the sort: it
finds the two values around that quantile without sorting the others.

This module never sees the mask: `_group_tile` in `_aggregator.py` has already turned it into the
`Runs` of the owned instances.

Terms shared by the functions here. The instance id of an instance is its label in the mask. Its
instance index ``k = 0 .. K-1`` is its position among the instances of the tile, those its chunk
owns, in ascending order of their ids, and its row in the output. After step 1, the values of instance
``k`` are contiguous and ascending::

    sorted_values    3  5  9  nan | 1  2 | 4  4  7  8
    instance index   0  0  0  0   | 1  1 | 2  2  2  2
    position         0  1  2  3   | 4  5 | 6  7  8  9

    offsets = [0, 4, 6]   position where each instance starts: the cumulative sum of counts
    counts  = [4, 2, 4]   pixels per instance, NaN included
    n_valid = [3, 2, 4]   pixels that are not NaN

NaN comes last within its instance, so the first ``n_valid[k]`` values are the valid ones, and
every statistic reads only those, without a Python loop over instances. Applying `nan_policy` is
the caller's job.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

import numba
import numpy as np
from numpy.typing import NDArray

from harpy.aggregation.distribution._instance_sort import Runs, rank_position, select_ranks, sort_instances

SUPPORTED_STATS = ("median", "quantiles", "iqr", "mad")


def ranks_around(
    n_valid: NDArray[np.integer], q: float | NDArray[np.float64]
) -> tuple[NDArray[np.intp], NDArray[np.intp], NDArray[np.float64]]:
    """
    The ranks a quantile is read at: `below`, `above`, and the weight of `above` in `_lerp`.

    The quantile `q` of ``n_valid > 0`` values lies at position ``(n_valid - 1) * q`` of the sorted
    values, between the ranks `below` and `above`. `n_valid` and `q` broadcast. The histograms of
    `_histogram.py` use this function and `_lerp`. The sort uses compiled versions for one instance at
    a time, `rank_position` of `_instance_sort.py` and `_interpolate`, which give the same bits.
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
    out: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """
    Quantiles (numpy's default ``"linear"`` method) of every instance in `sorted_values`.

    Does not sort: `sorted_values` has the layout of the module docstring, as
    `sort_instances` returns it. Instance ``k`` starts at ``offsets[k]``; its first
    ``n_valid[k]`` values are used (NaN values are sorted after them). Each quantile is read at
    its position ``(n_valid[k] - 1) * q``, between the two values around it. Instances without
    valid values give NaN. Returns shape ``(K, len(q))``, in `out` if given.
    """
    out = np.empty((n_valid.size, len(q)), dtype=np.float64) if out is None else out
    _quantiles(_without_float16(sorted_values), offsets, n_valid, np.asarray(q, dtype=np.float64), out)
    return out


def _without_float16(values: NDArray) -> NDArray:
    """`values`, as float32 if they are float16, which numba does not have: float32 holds every float16 value exactly."""
    return values.astype(np.float32) if values.dtype == np.float16 else values


@numba.njit(nogil=True, cache=True)
def _interpolate(a, b, t):  # pragma: no cover (compiled)
    # `_lerp` for one pair of values
    diff = b - a
    if t >= 0.5:
        return b - diff * (1 - t)
    return a + diff * t


@numba.njit(nogil=True, cache=True)
def _quantiles(sorted_values, offsets, n_valid, q, out):  # pragma: no cover (compiled)
    out[:] = np.nan
    for k in range(n_valid.size):
        if n_valid[k] > 0:
            for i in range(q.size):
                below, above, weight = rank_position(n_valid[k], q[i])
                a = np.float64(sorted_values[offsets[k] + below])
                b = np.float64(sorted_values[offsets[k] + above])
                out[k, i] = _interpolate(a, b, weight)


@numba.njit(nogil=True, cache=True)
def _selected_quantiles(below, above, n_valid, q, out):  # pragma: no cover (compiled)
    # the quantile `q` of every instance, from the two values that `select_ranks` gives
    out[:] = np.nan
    for k in range(n_valid.size):
        if n_valid[k] > 0:
            _, _, weight = rank_position(n_valid[k], q)
            out[k, 0] = _interpolate(np.float64(below[k]), np.float64(above[k]), weight)


@numba.njit(nogil=True, cache=True)
def _mads(sorted_values, offsets, n_valid, median, out):  # pragma: no cover (compiled)
    # The walk of the docstring of `instance_mad`, to the rank above the middle, without a sort.
    out[:] = np.nan
    for k in range(n_valid.size):
        start = offsets[k]
        n = n_valid[k]
        m = median[k]
        if n == 0 or not np.isfinite(m):
            continue
        below, above, weight = rank_position(n, 0.5)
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
        deviation_below = 0.0
        for rank in range(above + 1):
            if left >= 0 and (
                right >= n
                or m - np.float64(sorted_values[start + left]) <= np.float64(sorted_values[start + right]) - m
            ):
                deviation = m - np.float64(sorted_values[start + left])
                left -= 1
            else:
                deviation = np.float64(sorted_values[start + right]) - m
                right += 1
            if rank == below:
                deviation_below = deviation
        out[k] = _interpolate(deviation_below, deviation, weight)


def instance_mad(
    sorted_values: NDArray,
    offsets: NDArray[np.intp],
    n_valid: NDArray[np.integer],
    median: NDArray[np.float64],
    out: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """
    Median absolute deviation from the median (unscaled) of every instance, in `out` if given.

    `sorted_values` has the layout of the module docstring. `median` is the median of each
    instance, which :func:`compute_instance_stats` has already read with the other quantiles. The
    deviations need no second sort: in the sorted values of an instance, the values below the
    median, read to the left, and the values from the median on, read to the right, give two
    ascending runs of deviations. `_mads` walks both runs from the median outwards,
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
    out = np.empty(n_valid.size, dtype=np.float64) if out is None else out
    _mads(_without_float16(sorted_values), offsets, n_valid, median, out)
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
    The statistics of `spec` from `table`, the quantiles ``spec.quantiles`` along its last axis.

    `mad` gives the MADs from the medians, both in the shape of `table` without its last axis, and is
    called only when `spec` asks for it. Shared by the sort and by the histograms of `_histogram.py`.
    Returns the shape of `table` with ``len(spec.names)`` as its last axis.
    """
    if table.shape[-1] == 1 and [kind for kind, _ in spec.sources] == ["quantile"]:
        return table  # the one statistic is the one quantile
    out = np.empty((*table.shape[:-1], len(spec.names)), dtype=np.float64)
    for j, (kind, idx) in enumerate(spec.sources):
        if kind == "quantile":
            out[..., j] = table[..., idx[0]]
        elif kind == "iqr":
            out[..., j] = table[..., idx[1]] - table[..., idx[0]]
        elif kind == "mad":
            out[..., j] = mad(table[..., idx[0]])
    return out


def compute_instance_stats(
    channels: Iterable[NDArray], n_channels: int, runs: Runs, spec: StatSpec
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    r"""
    Evaluate `spec` on every instance of a tile in every channel: the steps of the module docstring.

    `channels` gives the `n_channels` channels one by one, each flattened as the mask that `runs` come
    from; with a generator, they need not all be in memory. Returns the statistics, of shape
    ``(K, n_channels, len(spec.names))``, over the values that are not NaN, and the number of those
    values, of shape ``(K, n_channels)``.

    The work has two parts:

    1. Numba, per channel: sort the values, read the quantiles, and compute the MAD if asked for. The
       results go straight into arrays with room for all channels.
    2. NumPy, once for all channels together: derive the statistics from those arrays, such as the IQR.

    ::

        channel 0    sort -> quantiles, MAD   \
        channel 1    sort -> quantiles, MAD    >  arrays for all channels  ->  statistics
        channel 2    sort -> quantiles, MAD   /
                     (numba, per channel)                                      (NumPy, once)

    `channels` may do NumPy work of its own in between: `_tile_statistics` passes a generator that stitches
    the tile a few channels at a time, when the loop asks for them.

    Part 2 is outside the loop because of the GIL. Numba and NumPy both release it while they calculate, so
    that other threads can run, and the thread may then have to wait to get it back. For the long numba
    calls that wait is small compared to the work. For short NumPy steps it is not, so they are done once,
    not for every channel.
    """
    one_quantile = len(spec.quantiles) == 1 and all(kind == "quantile" for kind, _ in spec.sources)
    q = np.asarray(spec.quantiles, dtype=np.float64)
    # the position of the median in `q`, if the MAD needs it
    median_index = next((idx[0] for kind, idx in spec.sources if kind == "mad"), None)
    if not one_quantile:
        offsets = np.zeros(runs.counts.size, dtype=np.intp)
        np.cumsum(runs.counts[:-1], out=offsets[1:])
    # the channels first, so that the compiled code writes into contiguous arrays
    tables = np.empty((n_channels, runs.counts.size, q.size), dtype=np.float64)
    n_valid = np.empty((n_channels, runs.counts.size), dtype=np.int64)
    mads = None if median_index is None else np.empty(n_valid.shape, dtype=np.float64)
    # part 1: numba, per channel
    # `channels` is a generator: every few channels, this `for` first stitches the next ones, with NumPy. Stitching
    # them all before the loop would take more memory: a copy of every channel of the tile at once.
    for c, flat in enumerate(channels):
        if flat.dtype.kind not in "biuf" or flat.dtype.itemsize > 8:
            # the kernels take no other dtypes, such as longdouble; the statistics are float64 anyway
            flat = flat.astype(np.float64)
        if one_quantile:
            below, above, _ = select_ranks(flat, runs, spec.quantiles[0], n_valid[c])
            _selected_quantiles(
                _without_float16(below), _without_float16(above), n_valid[c], spec.quantiles[0], tables[c]
            )
        else:
            sorted_values, _ = sort_instances(flat, runs, n_valid[c])
            instance_quantiles(sorted_values, offsets, n_valid[c], q, out=tables[c])
            if median_index is not None:
                instance_mad(sorted_values, offsets, n_valid[c], tables[c, :, median_index], out=mads[c])
    # part 2: NumPy, once for all channels
    stats = derive_stats(spec, tables, lambda median: mads)
    return stats.transpose(1, 0, 2), n_valid.T

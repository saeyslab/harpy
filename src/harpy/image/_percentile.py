from __future__ import annotations

import math
from collections.abc import Sequence

import dask
import dask.array as da
import numpy as np
import pandas as pd
from loguru import logger as log
from spatialdata import SpatialData
from xarray import DataTree

from harpy.image._image import _resolve_channels, get_dataarray

# Bits counted per pass. A pass keeps 2**16 counters per bucket, and an 8-bit type takes 2**8.
_DIGIT_BITS = 16
# Number of per-block counts that a task of the reduction sums.
_SPLIT_EVERY = 16


def percentile(
    sdata: SpatialData,
    image_name: str,
    q: float | Sequence[float],
    *,
    channel: int | str | Sequence[int | str] | None = None,
    scale: str | None = None,
    exclude_zeros: bool = True,
) -> pd.DataFrame:
    """
    Compute exact percentiles of the intensities of an image element, per channel.

    The percentiles equal :func:`numpy.percentile` with its default linear method, applied to the values
    of each channel that are not NaN and, by default, not zero. Unlike :func:`dask.array.percentile`, they
    are exact, whatever the chunking, and need no t-digest.

    Parameters
    ----------
    sdata
        The ``SpatialData`` object containing the image element.
    image_name
        The name of the image element in ``sdata.images``.
    q
        Percentile or sequence of percentiles to compute, in the interval ``[0, 100]``.
    channel
        Channel name or index, or a sequence of channel names and/or indices. If ``None``, all channels
        of the image element, in their order.
    scale
        Pyramid level to use when ``image_name`` is multiscale. If ``None``, the percentiles are computed
        from ``"scale0"``. A lower-resolution scale is faster, but its percentiles are those of the
        downsampled image, not of the full-resolution one.
    exclude_zeros
        If ``True``, exclude zero-valued pixels. NaN values are always excluded.

    Returns
    -------
    A :class:`pandas.DataFrame` with one row per selected channel, indexed by channel name (index name
    ``"channel"``), and one column per value of ``q``, in the order given (column index name ``"q"``).
    A channel without values left gives NaN.

    Raises
    ------
    ValueError
        If ``image_name`` is not an image element of ``sdata``, a channel is not found, or a value of
        ``q`` lies outside ``[0, 100]``.
    TypeError
        If the image has a dtype other than integers or floats, such as bool.

    Notes
    -----
    The function computes at once, unlike most functions of :mod:`harpy.im`, which add a lazy element to
    ``sdata``. Each value is mapped to an unsigned integer key that sorts like the values, and each pass
    reads the selected channels once, to count the keys 16 bits at a time: one pass for 8- and 16-bit
    images, two for 32-bit images, such as float32, and four for 64-bit images. All channels and all
    values of ``q`` share each pass.

    As in :func:`numpy.percentile`, a percentile whose interpolation involves an infinite value is NaN,
    for example the 100th percentile of a channel whose maximum is ``inf``. Integer images are
    interpolated in float64, where :func:`numpy.percentile` subtracts in the integer dtype, which can
    overflow for signed types.

    Examples
    --------
    .. code-block:: python

        import harpy as hp

        sdata = hp.datasets.pixie_example()

        table = hp.im.percentile(sdata, image_name="raw_image_fov0", q=[0.1, 99.9])
    """
    if image_name not in sdata.images:
        raise ValueError(
            f"Image element '{image_name}' not found in 'sdata.images'. "
            f"Available image elements are {list(sdata.images)}."
        )
    if scale is not None and not isinstance(sdata.images[image_name], DataTree):
        log.warning(
            f"Parameter 'scale={scale}' was ignored for image element '{image_name}' because it is not multiscale; "
            "percentiles will be computed at full resolution."
        )
    image = get_dataarray(sdata, element_name=image_name, scale=scale)
    channel_names, channel_indices = _resolve_channels(image, channel, element_name=image_name)
    q = _validate_q(q)
    values = _percentile(
        [image.isel(c=index).data for index in channel_indices],
        q,
        exclude_zeros=exclude_zeros,
    )
    return pd.DataFrame(
        values,
        index=pd.Index(channel_names, name="channel"),
        columns=pd.Index(q, name="q"),
    )


def _percentile(
    arrays: Sequence[da.Array | np.ndarray],
    q: float | Sequence[float],
    *,
    exclude_zeros: bool = True,
) -> np.ndarray:
    """
    Exact percentiles of each array's non-NaN (and, by default, non-zero) values.

    The percentiles follow from a few order statistics, the values of given ranks, which a radix selection
    finds without sorting: it narrows down the key of each, 16 bits at a time::

        array ──► keys: unsigned integers that sort like the values (_keys)
          │
          ├─ pass 0: count all kept keys by their top 16 bits
          │          → n, and for each rank needed, the bucket that holds it and its rank inside
          ├─ pass 1: count only the keys in those buckets, by their next 16 bits
          │          → narrower buckets
          │   ...    one pass per 16 bits of the key: 1 for 8- and 16-bit types, 2 for 32-bit, 4 for 64-bit
          └─ after the last pass, each bucket is a whole key ──► value (_from_key)
                     ──► interpolation between the two ranks around each q, as numpy (_lerp)

    For example, the median (``q=50``) of nine uint32 values, in hex, with their two 16-bit digits.
    Unsigned integers are their own keys; floats and signed integers get theirs from ``_keys``::

        0x0004_0002  0x0001_0007  0x0004_0005  0x0001_0003  0x0004_0008
        0x0004_0001  0x0009_0000  0x0001_0005  0x0009_0003

        n = 9, so the median is rank (9 - 1) * 0.5 = 4, counting from 0.

        pass 0: count all values by their top digit
            top digit    0x0001  0x0004  0x0009
            count             3       4       2
            cumulative        3       7       9     rank 4 lies in 0x0004, after 3 values: rank 1 inside it

        pass 1: count the values with top digit 0x0004 by their bottom digit
            bottom digit 0x0001  0x0002  0x0005  0x0008
            count             1       1       1       1
            cumulative        1       2       3       4     rank 1 lies in 0x0002

        key 0x0004_0002: the median is 262,146.

    As ``np.percentile(values, q)`` with ``q`` a sequence, linear method: the virtual index is
    ``(q / 100) * (n - 1)`` in float64, interpolated between its floor and the next order statistic with
    numpy's ``_lerp``, which computes from the upper value when the weight is at least 0.5. At or beyond
    the last index, both are the last value and the weight is the virtual index plus one, as in numpy.
    Floats take the difference of the two values in their own dtype, as numpy; integers in float64, where
    numpy's subtraction in the integer dtype can overflow.

    Returns an array of shape ``(len(arrays), len(q))``, float64, with NaN for an array without values.
    One ``dask.compute`` per pass: 1 for 8- and 16-bit types, 2 for 32-bit, 4 for 64-bit. Every pass
    covers all arrays and all q, so that a pass reads their common upstream work once.

    Each pass is computed on its own, rather than chained into one lazy graph, for two reasons. A pass
    counts only the buckets that the previous pass found, so it depends on that pass's result. And a lazy
    result would hold the arrays in memory: a computation that depends on both an array and its
    percentiles starts reading the array's chunks before the percentiles are known, and keeps them until
    they are, up to the whole array. Computed pass by pass, a compute holds only the chunks in progress,
    and the result is plain numbers. The cost is that each pass reads its arrays again, and recomputes the
    operations that they are derived from.
    """
    q = _validate_q(q)
    arrays = [da.asarray(array) for array in arrays]
    for array in arrays:
        _check_dtype(array.dtype)
    results = np.full((len(arrays), len(q)), np.nan)

    # Per array: the order statistics still to find, as {rank: (key prefix found so far, rank inside it)}.
    statistics: list[dict[int, tuple[int, int]]] = [{} for _ in arrays]
    counts_of_values: list[int] = [0] * len(arrays)
    n_passes = max((_n_passes(array.dtype) for array in arrays), default=0)
    for pass_index in range(n_passes):
        jobs = []  # (array index, prefixes of the buckets counted, delayed counts)
        for index, array in enumerate(arrays):
            if pass_index >= _n_passes(array.dtype):
                continue
            if pass_index and not statistics[index]:
                continue  # no values left in this array
            prefixes = (
                None
                if pass_index == 0
                else np.array(sorted({prefix for prefix, _ in statistics[index].values()}), dtype=np.uint64)
            )
            jobs.append((index, prefixes, _count(array, pass_index, prefixes, exclude_zeros=exclude_zeros)))
        if not jobs:
            break
        # One compute per pass, not one lazy graph: the next pass counts only the buckets that this one finds.
        computed = dask.compute(*(counts for _, _, counts in jobs))
        for (index, prefixes, _), counts in zip(jobs, computed, strict=True):
            digit_bits = _digit_bits(arrays[index].dtype)
            if prefixes is None:
                # The first pass: dense counts, one per top digit.
                counts = np.asarray(counts)
                counts_of_values[index] = int(counts.sum())
                ranks = {rank for pair in _ranks_needed(q, counts_of_values[index]) for rank in pair}
                statistics[index] = {
                    rank: _narrow(0, rank, np.arange(len(counts)), counts, digit_bits) for rank in ranks
                }
                continue
            # A later pass, only for types wider than 16 bits. Each rank needed now lies in a bucket: the values
            # whose higher digits equal its prefix. The pass counted all buckets of this array together, by their
            # next digit, under one index, slot * 2**digit_bits + digit, where slot is the position of the
            # bucket's prefix in prefixes. The counts are sparse, the sorted indexes that occur with their counts,
            # as the buckets hold few values while dense counts would take 2**digit_bits counters per bucket.
            # For each rank: take the entries of its own bucket, a contiguous range since the indexes are sorted,
            # turn them back into digits, and narrow the rank down to the digit that holds it.
            indexes, counts = counts
            for rank, (prefix, rank_in_bucket) in statistics[index].items():
                slot = int(np.searchsorted(prefixes, np.uint64(prefix)))
                start, stop = np.searchsorted(indexes, [slot << digit_bits, (slot + 1) << digit_bits])
                digits = indexes[start:stop] - (slot << digit_bits)
                statistics[index][rank] = _narrow(prefix, rank_in_bucket, digits, counts[start:stop], digit_bits)

    for index, array in enumerate(arrays):
        n = counts_of_values[index]
        if not n:
            continue
        values = {rank: _from_key(prefix, array.dtype) for rank, (prefix, _) in statistics[index].items()}
        for column, quantile in enumerate(q):
            previous, following, gamma = _interpolation_points(quantile, n)
            results[index, column] = _lerp(values[previous], values[following], gamma)
    return results


def _validate_q(q: float | Sequence[float]) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    if q.ndim > 1:
        raise ValueError(f"Percentiles must be a number or a sequence of numbers, found an array of shape {q.shape}.")
    q = np.atleast_1d(q)
    if not ((q >= 0) & (q <= 100)).all():
        raise ValueError(f"Percentiles must be in the range [0, 100], found {q.tolist()}.")
    return q


def _check_dtype(dtype: np.dtype) -> None:
    if np.dtype(dtype).kind not in "uif":
        raise TypeError(
            f"Percentiles need an array of integers or floats, found dtype '{dtype}'. "
            "Cast a boolean array to uint8 first."
        )


def _digit_bits(dtype: np.dtype) -> int:
    return min(_DIGIT_BITS, 8 * np.dtype(dtype).itemsize)


def _n_passes(dtype: np.dtype) -> int:
    return 8 * np.dtype(dtype).itemsize // _digit_bits(dtype)


def _interpolation_points(quantile: float, n: int) -> tuple[int, int, float]:
    """The ranks of the two order statistics to interpolate between, and the weight, as numpy's linear method.

    In Python floats, which are float64 as numpy's virtual index, but do not warn when ``_lerp`` meets an
    infinite value.
    """
    virtual = (n - 1) * (float(quantile) / 100)
    if virtual >= n - 1:
        # numpy takes the last value twice, with the weight computed from the index -1.
        return n - 1, n - 1, virtual + 1
    previous = math.floor(virtual)
    return previous, previous + 1, virtual - previous


def _narrow(prefix: int, rank: int, digits: np.ndarray, counts: np.ndarray, digit_bits: int) -> tuple[int, int]:
    """Find the digit that holds ``rank`` within a bucket; return the longer prefix and the rank inside it.

    ``digits`` are the digits that occur in the bucket, in increasing order, and ``counts`` their counts.
    """
    cumulative = np.cumsum(counts)
    position = int(np.searchsorted(cumulative, rank, side="right"))
    before = int(cumulative[position - 1]) if position else 0
    return (prefix << digit_bits) | int(digits[position]), rank - before


def _ranks_needed(q: np.ndarray, n: int) -> list[tuple[int, int]]:
    if not n:
        return []
    return [_interpolation_points(quantile, n)[:2] for quantile in q]


def _lerp(a: np.generic, b: np.generic, gamma: float) -> float:
    """Numpy's ``_lerp``: computed from the upper value when ``gamma >= 0.5``, in float64.

    Floats take the difference in their own dtype, as numpy; integers in float64. An infinite value gives
    NaN, as in numpy, without its warning.
    """
    if np.dtype(type(a)).kind == "f":
        with np.errstate(invalid="ignore", over="ignore"):
            diff = float(b - a)
    else:
        diff = float(b) - float(a)
    if gamma >= 0.5:
        return float(b) - diff * (1 - gamma)
    return float(a) + diff * gamma


def _key_dtype(dtype: np.dtype) -> np.dtype:
    return np.dtype(f"u{np.dtype(dtype).itemsize}")


def _keys(values: np.ndarray) -> np.ndarray:
    """Unsigned keys of the same width that sort as the values.

    Unsigned integers are their own keys. Signed integers flip the sign bit. Floats flip all bits of a
    negative value, and only the sign bit of the others; NaN must be excluded before.
    """
    if values.dtype.kind == "u":
        return values
    key_dtype = _key_dtype(values.dtype)
    sign = key_dtype.type(1) << key_dtype.type(8 * key_dtype.itemsize - 1)
    bits = values.view(key_dtype)
    if values.dtype.kind == "i":
        return bits ^ sign
    return np.where(bits & sign, ~bits, bits | sign)


def _from_key(key: int, dtype: np.dtype) -> np.generic:
    """The value of a key, as a NumPy scalar of ``dtype``."""
    dtype = np.dtype(dtype)
    key_dtype = _key_dtype(dtype)
    keys = np.array([key], dtype=key_dtype)
    if dtype.kind == "u":
        return keys.astype(dtype)[0]
    sign = key_dtype.type(1) << key_dtype.type(8 * key_dtype.itemsize - 1)
    if dtype.kind == "i":
        return (keys ^ sign).view(dtype)[0]
    return np.where(keys & sign, keys ^ sign, ~keys).view(dtype)[0]


def _count(array: da.Array, pass_index: int, prefixes: np.ndarray | None, *, exclude_zeros: bool):
    """The counts of one pass over ``array``, delayed.

    Each block is counted on its own, and the counts are summed in a tree, so that no block is raveled,
    rechunked or compressed.

    - In the first pass, ``prefixes`` is ``None``: all kept values are counted by their top digit, in a
      dense array with one counter per digit.
    - In a later pass, only the kept values whose higher digits equal one of the ``prefixes`` are counted,
      by their next digit. These counts are sparse, a pair of arrays: the sorted indexes
      ``slot * 2**digit_bits + digit`` that occur, with ``slot`` the position of the prefix in ``prefixes``,
      and their counts. Dense counts would take a row of counters per prefix, two per percentile, while
      the values left in the buckets are few.
    """
    digit_bits = _digit_bits(array.dtype)
    shift = 8 * array.dtype.itemsize - digit_bits * (pass_index + 1)
    blocks = array.to_delayed(optimize_graph=False).ravel().tolist()
    if not blocks:
        empty = np.zeros(0, dtype=np.int64)
        return np.zeros(1 << digit_bits, dtype=np.int64) if prefixes is None else (empty, empty)
    parts = [
        dask.delayed(_count_block, pure=True)(
            block, exclude_zeros=exclude_zeros, digit_bits=digit_bits, shift=shift, prefixes=prefixes
        )
        for block in blocks
    ]
    merge = _sum_counts if prefixes is None else _merge_sparse_counts
    while len(parts) > 1:
        parts = [
            dask.delayed(merge, pure=True)(*parts[start : start + _SPLIT_EVERY])
            for start in range(0, len(parts), _SPLIT_EVERY)
        ]
    return parts[0]


def _count_block(
    block: np.ndarray,
    *,
    exclude_zeros: bool,
    digit_bits: int,
    shift: int,
    prefixes: np.ndarray | None,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    values = np.asarray(block).ravel()
    keep = ~np.isnan(values) if values.dtype.kind == "f" else None
    if exclude_zeros:
        keep = values != 0 if keep is None else keep & (values != 0)
    if keep is not None:
        values = values[keep]
    keys = _keys(values)
    digits = ((keys >> shift) & ((1 << digit_bits) - 1)).astype(np.int64)
    if prefixes is None:
        return np.bincount(digits, minlength=1 << digit_bits)
    high = (keys >> (shift + digit_bits)).astype(np.uint64)
    slots = np.minimum(np.searchsorted(prefixes, high), len(prefixes) - 1)
    match = prefixes[slots] == high
    return np.unique((slots[match].astype(np.int64) << digit_bits) + digits[match], return_counts=True)


def _sum_counts(*counts: np.ndarray) -> np.ndarray:
    return np.sum(counts, axis=0)


def _merge_sparse_counts(*counts: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Sum sparse counts: sorted indexes, each with its count."""
    indexes = np.concatenate([index for index, _ in counts])
    totals = np.concatenate([total for _, total in counts]).astype(np.int64)
    if not indexes.size:
        return indexes.astype(np.int64), totals
    order = np.argsort(indexes, kind="stable")
    indexes, totals = indexes[order], totals[order]
    starts = np.flatnonzero(np.concatenate(([True], indexes[1:] != indexes[:-1])))
    return indexes[starts], np.add.reduceat(totals, starts)

"""The pixels of every instance of a tile, and their values in ascending order: compiled, one instance at a time.

The tasks of a tile use three functions of this module:

1. `find_runs`, once per tile: the runs of every owned instance. A run is a series of neighbouring
   pixels of one instance in the flattened mask, so that the pixels of an instance are a few ranges
   instead of a list of positions::

       position       0  1  2  3  4  5  6  7
       flat mask      4  4  0  7  7  7  4  9        owned instances 4 and 7

       instance 4     starts 0 and 6, lengths 2 and 1
       instance 7     start 3, length 3

2. Then one of these two, per channel. `compute_instance_stats` of `_order_statistics.py` chooses:

   - `sort_instances` sorts all values of every instance. Every statistic can be read from the sorted values, so
     one sort serves a request for several, such as the median, the IQR and the MAD.
   - `select_ranks` is a faster way for a request that needs one quantile only, such as the median alone. A
     quantile depends on at most two values, those at the ranks just below and above its position, so sorting
     the others is wasted work. It finds these two values, and the result is the same as after a sort.

**One instance at a time.** Both functions of step 2 copy the values of an instance into a small buffer, and
order only those. A sort of all values of the tile at once needs arrays of the size of the tile, and
its threads slow each other down. The buffer of an instance usually fits in the cache of one core.

**Codes.** The kernels order the values by their codes, the unsigned integers of `harpy.utils._encode`,
which have the order of the values. A code is computed from the bits of a value when the value is copied into
the buffer, and turned back into those bits at the end. So one kernel serves all dtypes of the same width, float16
included, which numba does not have. NaN values are left out and counted.

**The sort**, `_sort_codes`, is a least-significant-digit radix sort. It sorts the codes minus the smallest code of
the instance, which have fewer bits than the dtype. With digits of 2 bits, for the uint16 values 21, 14, 19, 12::

    minus 12                     9 = 10 01    2 = 00 10    7 = 01 11    0 = 00 00
    pass by the low digit        0 = 00 00    9 = 10 01    2 = 00 10    7 = 01 11
    pass by the high digit       0 = 00 00    2 = 00 10    7 = 01 11    9 = 10 01
    plus 12                      12           14           19           21

Each pass keeps the order of the codes with the same digit. `_digits` chooses the size of the digits per instance.

**The selection**, `_select_ranks`, divides the range of an instance into buckets of equal width, at most 256, and
counts the values per bucket. The counts tell which bucket holds the ranks it needs, and it sorts only the values of
that bucket, or of two if the ranks are in different ones. The median of the 8 values 12, 45, 18, 71, 33, 39, 52 and
35 lies between the ranks 3 and 4, counted from 0. With 4 buckets::

    bucket     values        count    ranks
    12 to 27   12 18         2        0 and 1
    28 to 43   33 39 35      3        2 to 4     holds both ranks: sorted, 33 35 39
    44 to 59   45 52         2        5 and 6
    60 to 75   71            1        7

Rank 3 is 35 and rank 4 is 39. `_order_statistics.py` then interpolates between the two: the median is 37.
"""

from __future__ import annotations

from typing import NamedTuple

import numba
import numpy as np
from numpy.typing import NDArray

_MAX_DIGIT_BITS = 14  # of the radix sort: at most 16,384 counts
_SELECT_BITS = 8  # `select_ranks` uses at most 256 buckets
_INSERTION_SORT_SIZE = 24  # an insertion sort takes over for this many values or fewer


class Runs(NamedTuple):
    """The pixels of the ``K`` owned instances of a tile, as runs of neighbouring pixels in the flattened tile."""

    starts: NDArray[np.signedinteger]  # position of the first pixel of each run; the runs of instance 0 come first
    lengths: NDArray[np.signedinteger]  # pixels of each run
    runs_per_instance: NDArray[np.int64]  # (K,)
    counts: NDArray[np.int64]  # (K,), pixels per instance


def _index_dtype(n_pixels: int) -> np.dtype:
    """
    The dtype of the starts and lengths of the runs in a tile of `n_pixels` pixels.

    int32 below 2**31 pixels, int64 from 2**31 on. Every statistics task of the tile receives the runs, one
    per chunk of channels, and int32 halves them. A start is below `n_pixels`, and a length at most `n_pixels`.
    """
    return np.dtype(np.int32) if n_pixels < 2**31 else np.dtype(np.int64)


def find_runs(flat: NDArray[np.integer], owned_ids: NDArray[np.integer]) -> Runs:
    """
    The runs of the instances `owned_ids` in `flat`, the flattened mask of a tile.

    `owned_ids` holds at least one id, ascending, without 0, in the dtype of `flat`. The runs are ordered by
    instance, and by position within an instance. Background and instances that are not in `owned_ids` have no runs.

    The label of each run is looked up once, in a table over the range of `owned_ids`. When that range is larger than
    the number of pixels, a binary search in `owned_ids` replaces the table, which would need too much memory.
    """
    # Python integers, as the difference of two int64 ids can overflow
    id_range = int(owned_ids[-1]) - int(owned_ids[0]) + 1
    table_size = id_range if id_range <= flat.size else 0
    like = np.empty(0, dtype=_index_dtype(flat.size))
    return Runs(*_find_runs(np.ascontiguousarray(flat), owned_ids, table_size, like))


@numba.njit(nogil=True, cache=True)
def _find_runs(flat, owned_ids, table_size, like):  # pragma: no cover (compiled)
    # `like` only gives the dtype of the starts and lengths; with a `table_size` of 0, there is no table
    n_owned = owned_ids.size
    table = np.full(table_size, -1, dtype=like.dtype)  # per id from the smallest owned id on: its position, or -1
    if table_size > 0:
        for k in range(n_owned):
            table[owned_ids[k] - owned_ids[0]] = k
    counts = np.zeros(n_owned, dtype=np.int64)
    runs_per_instance = np.zeros(n_owned, dtype=np.int64)
    n_runs = min(flat.size, 1)  # of all labels, owned or not
    for i in range(1, flat.size):
        n_runs += flat[i] != flat[i - 1]
    # the owned runs, in the order of the pixels
    starts = np.empty(n_runs, dtype=like.dtype)
    ends = np.empty(n_runs, dtype=like.dtype)
    instances = np.empty(n_runs, dtype=like.dtype)
    n_runs = 0
    end = 0
    while end < flat.size:
        start = end
        label = flat[start]
        end += 1
        while end < flat.size and flat[end] == label:
            end += 1
        if label < owned_ids[0] or label > owned_ids[-1]:
            continue
        if table_size > 0:
            k = np.int64(table[label - owned_ids[0]])
            if k < 0:
                continue
        else:
            # the position of the first id >= label, which exists
            k = 0
            high = n_owned - 1
            while k < high:
                middle = (k + high) // 2
                if owned_ids[middle] < label:
                    k = middle + 1
                else:
                    high = middle
            if owned_ids[k] != label:
                continue
        starts[n_runs] = start
        ends[n_runs] = end
        instances[n_runs] = k
        n_runs += 1
        runs_per_instance[k] += 1
        counts[k] += end - start
    # the same runs, ordered by instance
    next_run = np.zeros(n_owned, dtype=np.int64)
    for k in range(1, n_owned):
        next_run[k] = next_run[k - 1] + runs_per_instance[k - 1]
    ordered_starts = np.empty(n_runs, dtype=like.dtype)
    lengths = np.empty(n_runs, dtype=like.dtype)
    for run in range(n_runs):
        position = next_run[instances[run]]
        ordered_starts[position] = starts[run]
        lengths[position] = ends[run] - starts[run]
        next_run[instances[run]] += 1
    return ordered_starts, lengths, runs_per_instance, counts


def _bits(flat: NDArray) -> tuple[NDArray[np.unsignedinteger], np.unsignedinteger, np.unsignedinteger]:
    """
    The bits of the values `flat` as unsigned integers, their sign bit, and the bits of infinity.

    The last two tell the kernels how to encode the bits: the sign bit is 0 for bool and unsigned integers, whose
    bits are their codes, and the bits of infinity are 0 for all dtypes but floats.
    """
    unsigned = np.dtype(f"u{flat.dtype.itemsize}")
    kind = flat.dtype.kind
    sign_bit = unsigned.type(0 if kind in "bu" else 1 << (8 * unsigned.itemsize - 1))
    infinity = np.array(np.inf, dtype=flat.dtype).view(unsigned)[()] if kind == "f" else unsigned.type(0)
    return np.ascontiguousarray(flat).view(unsigned), sign_bit, infinity


def sort_instances(
    flat: NDArray, runs: Runs, n_valid: NDArray[np.int64] | None = None
) -> tuple[NDArray, NDArray[np.int64]]:
    """
    The values of every instance in ascending order, and how many of them are not NaN, in `n_valid` if given.

    `flat` holds one channel of the tile, flattened as the mask that `runs` come from, of a bool, integer or
    float dtype of at most 64 bits. The values of instance ``k`` follow those of instance ``k - 1``, in
    the dtype of `flat`, and its NaN values come last::

        flat             4  1  9  8  5  2  nan  3
        runs             instance 0: positions 0, 1 and 6; instance 1: positions 3 to 5

        sorted values    1  4  nan | 2  5  8
        n_valid          2         | 3
    """
    n_valid = np.empty(runs.counts.size, dtype=np.int64) if n_valid is None else n_valid
    sorted_bits = _sort_instances(*_bits(flat), *runs, n_valid)
    return sorted_bits.view(flat.dtype), n_valid


def select_ranks(
    flat: NDArray, runs: Runs, q: float, n_valid: NDArray[np.int64] | None = None
) -> tuple[NDArray, NDArray, NDArray[np.int64]]:
    """
    The two values of every instance that its quantile `q` lies between, and how many values are not NaN.

    `flat`, `runs` and `n_valid` as in :func:`sort_instances`. The two values are at the ranks `below` and `above` that
    `ranks_around` of `_order_statistics.py` gives, in the dtype of `flat`. For an instance without valid
    values, both are 0.
    """
    n_valid = np.empty(runs.counts.size, dtype=np.int64) if n_valid is None else n_valid
    below, above = _select_ranks(*_bits(flat), *runs, float(q), n_valid)
    return below.view(flat.dtype), above.view(flat.dtype), n_valid


@numba.njit(nogil=True, cache=True)
def _gather(bits, sign_bit, infinity, starts, lengths, first, last, codes):  # pragma: no cover (compiled)
    # Writes the codes of the values in the runs from `first` up to `last` into `codes`, without NaN. Returns their
    # number, the smallest and the largest. The encoding is that of `harpy.utils._encode`.
    unsigned = bits.dtype.type
    n = 0
    smallest = unsigned(~unsigned(0))
    largest = unsigned(0)
    for run in range(first, last):
        start = starts[run]
        if infinity == 0:
            for i in range(lengths[run]):
                code = unsigned(bits[start + i] ^ sign_bit)
                codes[n + i] = code
                smallest = min(smallest, code)
                largest = max(largest, code)
            n += lengths[run]
        else:
            for i in range(lengths[run]):
                value = bits[start + i]
                magnitude = unsigned(value & ~sign_bit)
                code = unsigned(~value) if value != magnitude else unsigned(value | sign_bit)
                codes[n] = code  # the next value overwrites a NaN
                if magnitude <= infinity:
                    n += 1
                    smallest = min(smallest, code)
                    largest = max(largest, code)
    return n, smallest, largest


@numba.njit(nogil=True, cache=True)
def _decode(code, sign_bit, infinity):  # pragma: no cover (compiled)
    # the inverse of the encoding in `_gather`; the caller stores the result in the width of the dtype
    if infinity != 0 and (code & sign_bit) == 0:
        return ~code
    return code ^ sign_bit


@numba.njit(nogil=True, cache=True)
def rank_position(n, q):  # pragma: no cover (compiled)
    # `ranks_around` of `_order_statistics.py` for one instance with `n` values: the ranks below and above the
    # quantile `q`, and the weight of the one above
    position = (n - 1) * q
    below = np.int64(np.floor(position))
    return below, min(below + 1, n - 1), position - below


@numba.njit(nogil=True, cache=True)
def _bit_length(spread):  # pragma: no cover (compiled)
    n_bits = 0
    while spread != 0:
        spread = np.uint64(spread) >> np.uint64(1)
        n_bits += 1
    return n_bits


@numba.njit(nogil=True, cache=True)
def _digits(n, n_bits):  # pragma: no cover (compiled)
    # The number of passes and the bits per digit that sort `n` codes of `n_bits` bits with the least work: a pass
    # reads the codes twice, and goes through one count per value of the digit. A few hundred codes get digits of up
    # to 8 bits, more codes get larger digits and fewer passes.
    least_work = np.int64(np.iinfo(np.int64).max)
    best = (0, 0)
    for passes in range(1, n_bits + 1):
        digit_bits = (n_bits + passes - 1) // passes
        if digit_bits <= _MAX_DIGIT_BITS:
            work = passes * (2 * n + (1 << digit_bits))
            if work < least_work:
                least_work = work
                best = (passes, digit_bits)
    return best


@numba.njit(nogil=True, cache=True)
def _sort_codes(codes, target, n, smallest, spread, ends):  # pragma: no cover (compiled)
    # Sorts the first `n` codes, which lie from `smallest` to `smallest + spread`, and returns the array that holds
    # them in order: `codes` or `target`, a buffer of the same size. `ends` has room for the counts.
    if n <= _INSERTION_SORT_SIZE:
        for i in range(1, n):
            code = codes[i]
            j = i - 1
            while j >= 0 and codes[j] > code:
                codes[j + 1] = codes[j]
                j -= 1
            codes[j + 1] = code
        return codes
    passes, digit_bits = _digits(n, _bit_length(spread))
    n_digits = 1 << digit_bits
    mask = np.uint64(n_digits - 1)
    for i in range(passes):
        shift = np.uint64(i * digit_bits)
        # `ends[d]` first counts the codes with digit d - 1, then is where the next code with digit d goes
        ends[: n_digits + 1] = 0
        for j in range(n):
            ends[np.int64((np.uint64(codes[j] - smallest) >> shift) & mask) + 1] += 1
        for digit in range(n_digits):
            ends[digit + 1] += ends[digit]
        for j in range(n):
            digit = np.int64((np.uint64(codes[j] - smallest) >> shift) & mask)
            target[ends[digit]] = codes[j]
            ends[digit] += 1
        codes, target = target, codes
    return codes


@numba.njit(nogil=True, cache=True)
def _sort_instances(
    bits, sign_bit, infinity, starts, lengths, runs_per_instance, counts, n_valid
):  # pragma: no cover (compiled)
    unsigned = bits.dtype.type
    out = np.empty(counts.sum(), dtype=bits.dtype)
    # one more than the largest instance, as `_gather` writes a NaN value after the last valid one
    codes = np.empty(counts.max() + 1, dtype=bits.dtype)
    buffer = np.empty(counts.max() + 1, dtype=bits.dtype)
    ends = np.empty((1 << _MAX_DIGIT_BITS) + 1, dtype=starts.dtype)
    first = 0
    offset = 0
    for k in range(counts.size):
        last = first + runs_per_instance[k]
        n, smallest, largest = _gather(bits, sign_bit, infinity, starts, lengths, first, last, codes)
        first = last
        n_valid[k] = n
        if n > 0:
            ordered = _sort_codes(codes, buffer, n, smallest, largest - smallest, ends)
            if sign_bit == 0:
                for i in range(n):
                    out[offset + i] = ordered[i]
            else:
                for i in range(n):
                    out[offset + i] = unsigned(_decode(ordered[i], sign_bit, infinity))
        out[offset + n : offset + counts[k]] = unsigned(infinity | unsigned(1))  # NaN
        offset += counts[k]
    return out


@numba.njit(nogil=True, cache=True)
def _select_ranks(
    bits, sign_bit, infinity, starts, lengths, runs_per_instance, counts, q, n_valid
):  # pragma: no cover (compiled)
    unsigned = bits.dtype.type
    below = np.zeros(counts.size, dtype=bits.dtype)
    above = np.zeros(counts.size, dtype=bits.dtype)
    codes = np.empty(counts.max() + 1, dtype=bits.dtype)  # as in `_sort_instances`
    selected = np.empty(counts.max() + 1, dtype=bits.dtype)
    ends = np.empty((1 << _MAX_DIGIT_BITS) + 1, dtype=starts.dtype)
    sizes = np.empty(1 << _SELECT_BITS, dtype=starts.dtype)
    first = 0
    for k in range(counts.size):
        last = first + runs_per_instance[k]
        n, smallest, largest = _gather(bits, sign_bit, infinity, starts, lengths, first, last, codes)
        first = last
        n_valid[k] = n
        if n == 0:
            continue
        rank_below, rank_above, _ = rank_position(n, q)
        # a bucket is 2**shift codes wide
        shift = np.uint64(max(_bit_length(largest - smallest) - _SELECT_BITS, 0))
        sizes[:] = 0
        for i in range(n):
            sizes[np.int64(np.uint64(codes[i] - smallest) >> shift)] += 1
        # the buckets of the two ranks, usually the same
        bucket_below = 0
        n_before = 0
        while n_before + sizes[bucket_below] <= rank_below:
            n_before += sizes[bucket_below]
            bucket_below += 1
        bucket_above = bucket_below
        n_until = n_before + sizes[bucket_below]
        while n_until <= rank_above:
            bucket_above += 1
            n_until += sizes[bucket_above]
        if shift == 0:  # a bucket holds one code
            code_below = unsigned(smallest + bucket_below)
            code_above = unsigned(smallest + bucket_above)
        else:
            n_selected = 0
            low = unsigned(~unsigned(0))
            high = unsigned(0)
            for i in range(n):
                bucket = np.int64(np.uint64(codes[i] - smallest) >> shift)
                if bucket == bucket_below or bucket == bucket_above:
                    selected[n_selected] = codes[i]
                    n_selected += 1
                    low = min(low, codes[i])
                    high = max(high, codes[i])
            # every value of `codes` that is still needed is in `selected`, so `codes` can be the buffer
            ordered = _sort_codes(selected, codes, n_selected, low, high - low, ends)
            code_below = ordered[rank_below - n_before]
            code_above = ordered[rank_above - n_before]
        below[k] = unsigned(_decode(code_below, sign_bit, infinity))
        above[k] = unsigned(_decode(code_above, sign_bit, infinity))
    return below, above

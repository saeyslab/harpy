"""Per-instance order statistics from histograms, for images of 32 bits or less.

The sort of `_order_statistics.py` needs all pixel values of an instance in one task. A histogram
does not: the histograms of the parts of an instance, one per chunk, add up to the histogram of the
whole instance. The chunks are therefore counted one by one, and the memory of a task depends on the
number of instances and bins, not on how far an instance is spread over the image.

Images of 16 bits or less, in one pass over the image:

1. `encode`: every value becomes a code, an unsigned integer in the order of the values. A dtype of
   16 bits or less has at most 65,536 codes, so every code gets a bin of its own, and a histogram
   holds the values themselves: nothing is rounded.
2. `count_chunk`: in one chunk, the histogram of the codes per instance and channel.
3. `merge_histograms`: adds the counts of the same instance from several chunks.
4. `histogram_stats`: reads the statistics from the merged counts.

The value at rank r, the r-th smallest from 0, is in the first bin whose cumulative count exceeds r.
For an instance with the uint8 values 5 and 9 in one chunk, and 3 and 5 in the next::

    bin                  3   5   9
    chunk 0              .   1   1
    chunk 1              1   1   .
    merged               1   2   1
    cumulative count     1   3   4

    rank 1               the first bin whose cumulative count exceeds 1: bin 5, the value 5
    rank 2               the first bin whose cumulative count exceeds 2: bin 5, the value 5
    median               position 1.5, between ranks 1 and 2: 5

Images of 32 bits, in several passes. Their codes have too many values for a bin each, so a pass reads
16 bits of the codes, the highest first, and the next pass counts only the codes that start with the
bits found so far: a radix search. For the uint32 values 3, 65541, 65543 and 131072, whose codes are
``high * 65536 + low``::

    value                3        65541    65543    131072
    high, low            0, 3     1, 5     1, 7     2, 0

    pass 1, high         bin 0: 1     bin 1: 2     bin 2: 1
    ranks 1 and 2        both in bin 1, at ranks 0 and 1 within it
    pass 2, low of the   bin 5: 1     bin 7: 1
    codes in bin 1
    ranks 0 and 1        bins 5 and 7: the values 65541 and 65543, so the median is 65542

Pass 1 is `count_chunk`, as for 16 bits. A `RankSearch` then holds the ranks that are searched and the
bits found so far, and each further pass is `count_search` per chunk, `merge_histograms`, and
`next_search`, until every rank is found. In order:

1. `start_quantile_search`, from the counts of pass 1; one more pass; `finish_quantiles`.
2. For the MAD, `start_mad_search`, whose codes are the bits of the absolute deviations from the
   median, as float64; at most four passes of 16 bits; `finish_mad`.
3. `derive_stats` of `_order_statistics.py`.

The values found at the ranks are those that the sort puts there, and both read the same ranks
(`ranks_around`), interpolate with the same `_lerp` and derive the statistics with the same
`derive_stats`. The results of the two are therefore equal, not only close.

NaN is encoded as the largest code. No other value has it, nor its high 16 bits, so the last bin of
pass 1 of a float image counts the NaN pixels, and the bins before it the valid ones. Applying
`nan_policy` is the caller's job.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numba
import numpy as np
from numpy.typing import NDArray

from harpy.aggregation._index import find_ids
from harpy.aggregation.distribution._order_statistics import StatSpec, _lerp, derive_stats, ranks_around

_DIGIT_BITS = 16  # bits of the codes read per pass
_DIGIT_BINS = 1 << _DIGIT_BITS

PIXELS_CHANGED = (
    "The mask or the image gave other pixels in a later pass than in the first. The histograms read both "
    "several times, so they must give the same values each time: check that their source does not change, "
    "or call 'persist()' on both first."
)


def n_bins(dtype: np.dtype) -> int:
    """The number of bins of the first pass: 2 for bool, 256 for 8 bits, and 65,536 for 16 and 32 bits."""
    return 2 if dtype.kind == "b" else 1 << min(8 * dtype.itemsize, _DIGIT_BITS)


def encode(values: NDArray) -> NDArray[np.unsignedinteger]:
    """
    Encode `values` as unsigned integers of the same width, in the order of the values; NaN gets the largest.

    A signed integer gets its sign bit flipped. A float has its sign bit set when it is positive, and
    all its bits flipped when it is negative, whose bits alone ascend away from 0. The same encoding as
    `_to_sortable_uint32`, which the sort uses, at the width of the dtype instead of at 32 bits::

        int8      -128 -> 0        -1 -> 127       0 -> 128      127 -> 255
        float16   -inf -> 0x03FF   -0.0 -> 0x7FFF  0.0 -> 0x8000  inf -> 0xFC00   NaN -> 0xFFFF
    """
    if values.dtype.kind == "b":
        return values.astype(np.uint8)
    # the byte order of the machine, which the view below and numba rely on
    values = values.astype(values.dtype.newbyteorder("="), copy=False)
    if values.dtype.kind == "u":
        return values
    unsigned = np.dtype(f"u{values.dtype.itemsize}")
    sign_bit = unsigned.type(1 << (8 * unsigned.itemsize - 1))
    bits = values.view(unsigned)
    if values.dtype.kind == "i":
        return bits ^ sign_bit
    codes = np.where((bits & sign_bit) != 0, ~bits, bits | sign_bit)
    codes[np.isnan(values)] = np.iinfo(unsigned).max
    return codes


def _decode(codes: NDArray[np.unsignedinteger], dtype: np.dtype) -> NDArray[np.float64]:
    """The values of `codes`, as float64: the inverse of `encode` for images of `dtype`."""
    if dtype.kind in "bu":
        return codes.astype(np.float64)
    sign_bit = codes.dtype.type(1 << (8 * codes.dtype.itemsize - 1))
    if dtype.kind == "i":
        bits = codes ^ sign_bit
    else:
        bits = np.where((codes & sign_bit) != 0, codes & ~sign_bit, ~codes)
    # NumPy warns when it casts a signaling NaN, which some of the codes that no value has decode to
    with np.errstate(invalid="ignore"):
        return bits.view(dtype.newbyteorder("=")).astype(np.float64)


@dataclass(frozen=True)
class Histograms:
    """
    The histograms of the instances present in a part of the mask, or in a `RankSearch`, of its rows.

    A row of a search is one instance in one channel, so its histograms have one channel.
    """

    ids: NDArray  # (k,), ascending: instance ids, or row numbers of a search
    counts: NDArray[np.unsignedinteger]  # (k, channels, bins)
    # in a search over deviations: the smallest and the largest deviation counted in each row
    smallest: NDArray[np.float64] | None = None  # (k,)
    largest: NDArray[np.float64] | None = None  # (k,)


def count_chunk(
    group: tuple[NDArray, NDArray[np.intp], NDArray[np.intp]],
    image_chunk: NDArray,
    requested_ids: NDArray,
    count_dtype: np.dtype,
) -> Histograms:
    """
    Count the codes of the values in one chunk, per instance and channel: the first pass.

    The bins are the codes, or for 32-bit images their high 16 bits.

    Parameters
    ----------
    group
        The pixels of the mask chunk grouped by label, as `_group_labels` returns them.
    image_chunk
        The image in the same pixels, of shape ``(c, *mask chunk)``.
    requested_ids
        The ids to count, sorted, in the dtype of the mask. The background and the other instances are
        skipped.
    count_dtype
        uint32, or uint64 when an instance has 2**32 pixels or more.
    """
    labels, _, instance_index = group
    _, requested = find_ids(requested_ids, labels)
    # the row in `counts` of each label present in the chunk, or -1 for a label that is not counted
    row_of_label = np.where(requested, np.cumsum(requested) - 1, -1)
    counts = np.zeros((np.count_nonzero(requested), image_chunk.shape[0], n_bins(image_chunk.dtype)), dtype=count_dtype)
    if counts.shape[0] > 0:
        for c in range(image_chunk.shape[0]):
            codes = encode(image_chunk[c].reshape(-1))
            if codes.dtype.itemsize == 4:
                codes = (codes >> np.uint32(_DIGIT_BITS)).astype(np.uint16)
            _count_codes(instance_index, row_of_label, codes, c, counts)
    return Histograms(labels[requested], counts)


@numba.njit(nogil=True, cache=True)
def _count_codes(instance_index, row_of_label, codes, c, counts):  # pragma: no cover (compiled)
    for i in range(codes.size):
        row = row_of_label[instance_index[i]]
        if row >= 0:
            counts[row, c, codes[i]] += 1


def merge_histograms(*parts: Histograms) -> Histograms:
    """
    Add the counts of `parts`, per instance or row of a search, for the merge tasks of a pass.

    The parts have the same channels, bins and count dtype. Each holds the instances of its own part of
    the mask, and the result those of all of them. The parts are not changed, as Dask may use them again.
    """
    searches_deviations = parts[0].smallest is not None
    ids = np.unique(np.concatenate([part.ids for part in parts]))
    counts = np.zeros((ids.size, *parts[0].counts.shape[1:]), dtype=parts[0].counts.dtype)
    smallest = np.full(ids.size, np.inf) if searches_deviations else None
    largest = np.full(ids.size, -np.inf) if searches_deviations else None
    for part in parts:
        rows = np.searchsorted(ids, part.ids)
        _add_counts(rows, part.counts, counts)
        if searches_deviations:
            smallest[rows] = np.minimum(smallest[rows], part.smallest)
            largest[rows] = np.maximum(largest[rows], part.largest)
    return Histograms(ids, counts, smallest, largest)


@numba.njit(nogil=True, cache=True)
def _add_counts(rows, part, counts):  # pragma: no cover (compiled)
    # counts[rows] += part, without the copy of counts[rows] that NumPy makes
    for k in range(rows.size):
        for c in range(part.shape[1]):
            for b in range(part.shape[2]):
                counts[rows[k], c, b] += part[k, c, b]


def histogram_stats(
    counts: NDArray[np.unsignedinteger], dtype: np.dtype, spec: StatSpec
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """
    The statistics of `spec` of every instance and channel, from the merged counts of an image of 16 bits or less.

    Parameters
    ----------
    counts
        The merged counts of every instance, of shape ``(instances, channels, bins)``.
    dtype
        The dtype of the image.
    spec
        The statistics, from `build_stat_spec`.

    Returns
    -------
    The statistics of the pixels that are not NaN, of shape ``(instances, channels, len(spec.names))``,
    and the number of NaN pixels, of shape ``(instances, channels)``. An instance without a valid pixel
    in a channel gets NaN there.
    """
    n_instances, n_channels, bins = counts.shape
    n_valid, n_nan = _count_pixels(counts, dtype)
    # one row per instance and channel
    rows = counts.reshape(n_instances * n_channels, bins)
    n_valid = n_valid.reshape(-1)
    n_value_bins = _n_value_bins(dtype)
    values = _decode(np.arange(bins, dtype=np.uint8 if dtype.itemsize == 1 else np.uint16), dtype)
    table = _histogram_quantiles(rows, n_valid, values, np.asarray(spec.quantiles, dtype=np.float64))
    stats = derive_stats(spec, table, lambda median: _histogram_mad(rows, n_value_bins, n_valid, values, median))
    return stats.reshape(n_instances, n_channels, len(spec.names)), n_nan


def _n_value_bins(dtype: np.dtype) -> int:
    """The number of bins of the first pass that hold values: all, or all but the last, of NaN, for floats."""
    return n_bins(dtype) - (dtype.kind == "f")


def _count_pixels(counts: NDArray[np.unsignedinteger], dtype: np.dtype) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """The valid and the NaN pixels per instance and channel, from the counts of the first pass."""
    n_instances, n_channels, bins = counts.shape
    n_valid = _count_values(counts.reshape(n_instances * n_channels, bins), _n_value_bins(dtype))
    n_nan = np.zeros((n_instances, n_channels), dtype=np.int64)
    if dtype.kind == "f":
        n_nan[:] = counts[:, :, -1]
    return n_valid.reshape(n_instances, n_channels), n_nan


@numba.njit(nogil=True, cache=True)
def _count_values(rows, n_value_bins):  # pragma: no cover (compiled)
    n_valid = np.zeros(rows.shape[0], dtype=np.int64)
    for k in range(rows.shape[0]):
        for b in range(n_value_bins):
            n_valid[k] += np.int64(rows[k, b])
    return n_valid


def _histogram_quantiles(
    rows: NDArray[np.unsignedinteger], n_valid: NDArray[np.int64], values: NDArray[np.float64], q: NDArray[np.float64]
) -> NDArray[np.float64]:
    """The quantiles `q` of every row of counts, as `instance_quantiles` gives them from sorted values."""
    out = np.full((n_valid.size, q.size), np.nan, dtype=np.float64)
    has_values = np.flatnonzero(n_valid > 0)
    if has_values.size == 0:
        return out
    below, above, weight = ranks_around(n_valid[has_values][:, None], q[None, :])
    codes, _ = _bins_at_ranks(rows, has_values, np.concatenate([below, above], axis=1))
    out[has_values] = _lerp(values[codes[:, : q.size]], values[codes[:, q.size :]], weight)
    return out


@numba.njit(nogil=True, cache=True)
def _bins_at_ranks(rows, selected, ranks):  # pragma: no cover (compiled)
    # Per selected row k, the bin that holds each of ranks[k], the first whose cumulative count exceeds the
    # rank, and the rank within that bin. The ranks are visited in ascending order, so one walk over the
    # bins finds them all, and the cumulative counts are not stored. Every rank is below the number of
    # values of its row, so the walk ends before the bin of the NaN pixels.
    bins = np.empty(ranks.shape, dtype=np.intp)
    within = np.empty(ranks.shape, dtype=np.intp)
    for k in range(selected.size):
        row = selected[k]
        b = 0
        cumulative = np.int64(rows[row, 0])
        for r in np.argsort(ranks[k]):
            while cumulative <= ranks[k, r]:
                b += 1
                cumulative += np.int64(rows[row, b])
            bins[k, r] = b
            within[k, r] = ranks[k, r] - (cumulative - np.int64(rows[row, b]))
    return bins, within


def _histogram_mad(
    rows: NDArray[np.unsignedinteger],
    n_value_bins: int,
    n_valid: NDArray[np.int64],
    values: NDArray[np.float64],
    median: NDArray[np.float64],
) -> NDArray[np.float64]:
    """
    The MAD of every row of counts, as `instance_mad` gives it from sorted values.

    The same walk, over bins instead of values: from the median outwards, the bins to the left and the
    bins to the right each give ascending deviations, and the walk takes the smaller of the two, with
    all its pixels at once, until it has passed the two middle ranks::

        value               1   2   4   7   9    median 4
        count               1   1   1   1   1
        deviation           3   2   0   3   5
        walk                0, 2, 3, 3, 5        the middle, rank 2, is the MAD: 3

    A row without values, or whose median is not finite, gets NaN.
    """
    out = np.full(n_valid.size, np.nan, dtype=np.float64)
    selected = np.flatnonzero((n_valid > 0) & np.isfinite(median))
    if selected.size == 0:
        return out
    below, above, weight = ranks_around(n_valid[selected], 0.5)
    a, b = _middle_deviations_of_bins(rows, n_value_bins, selected, values, median[selected], below, above)
    out[selected] = _lerp(a, b, weight)
    return out


@numba.njit(nogil=True, cache=True)
def _middle_deviations_of_bins(
    rows, n_value_bins, selected, values, median, below, above
):  # pragma: no cover (compiled)
    # The below-th and the above-th smallest deviation from the median, per selected row. `below` is also
    # the lower of the two ranks around the median, so the bin that holds it has a value of at most the
    # median, and the next bin with a count one of at least the median: the two runs start there.
    a = np.empty(selected.size, dtype=np.float64)
    b = np.empty(selected.size, dtype=np.float64)
    for k in range(selected.size):
        row = selected[k]
        m = median[k]
        left = 0
        cumulative = np.int64(rows[row, 0])
        while cumulative <= below[k]:
            left += 1
            cumulative += np.int64(rows[row, left])
        right = left + 1
        passed = 0  # pixels whose deviation the walk has passed
        while passed <= above[k]:
            while left >= 0 and rows[row, left] == 0:
                left -= 1
            while right < n_value_bins and rows[row, right] == 0:
                right += 1
            before = passed
            if left >= 0 and (right >= n_value_bins or m - values[left] <= values[right] - m):
                deviation = m - values[left]
                passed += np.int64(rows[row, left])
                left -= 1
            else:
                deviation = values[right] - m
                passed += np.int64(rows[row, right])
                right += 1
            if before <= below[k] < passed:
                a[k] = deviation
            if before <= above[k] < passed:
                b[k] = deviation
    return a, b


@dataclass(frozen=True)
class RankSearch:
    """
    The ranks searched in the passes after the first, and what the passes so far have found.

    Every rank is searched in one group: the valid pixels of one instance in one channel, numbered
    ``channel * n_instances + instance``. The codes are those of the values, of 32 bits, or with
    `median` the bits of the deviations ``|value - median|`` as float64, whose order as unsigned
    integers is that of the deviations. A pass reads 16 bits of the codes, those above the lowest
    `shift`.

    `prefix` holds the bits found so far, those above the ones the next pass reads, and `rank` the rank
    among the codes of the group that start with them. When `found`, `prefix` is the whole code.
    """

    n_instances: int
    n_channels: int
    group: NDArray[np.intp]  # (ranks,)
    rank: NDArray[np.intp]  # (ranks,)
    prefix: NDArray[np.uint64]  # (ranks,)
    found: NDArray[np.bool_]  # (ranks,)
    shift: int
    median: NDArray[np.float64] | None = None  # (groups,)

    @property
    def done(self) -> bool:
        """Whether every rank is found, and no pass is left."""
        return bool(self.found.all())

    def rows(self) -> tuple[NDArray[np.intp], NDArray[np.uint64], NDArray[np.intp]]:
        """
        The histograms the next pass needs, its rows: one per group and prefix, shared by the ranks in it.

        Returns `starts`, `prefix` and `row`. The rows of group g are ``starts[g]`` to ``starts[g + 1]``,
        and `prefix` holds the prefix of each. `row` is the row of every rank that is not found yet.
        """
        group, prefix = self.group[~self.found], self.prefix[~self.found]
        order = np.lexsort((prefix, group))
        group, prefix = group[order], prefix[order]
        first = np.ones(group.size, dtype=bool)
        first[1:] = (group[1:] != group[:-1]) | (prefix[1:] != prefix[:-1])
        row = np.empty(group.size, dtype=np.intp)
        row[order] = np.cumsum(first) - 1
        starts = np.searchsorted(group[first], np.arange(self.n_instances * self.n_channels + 1))
        return starts, prefix[first], row


def _by_group(per_instance_and_channel: NDArray) -> NDArray:
    """An array of shape ``(instances, channels)`` as one value per group of a `RankSearch`."""
    return per_instance_and_channel.T.reshape(-1)


def start_quantile_search(
    counts: NDArray[np.unsignedinteger], dtype: np.dtype, spec: StatSpec
) -> tuple[RankSearch, NDArray[np.int64], NDArray[np.int64]]:
    """
    The search for the quantiles of `spec` in a 32-bit image, from the merged counts of `count_chunk`.

    Returns the search, which one pass completes, and the number of valid and of NaN pixels, both of
    shape ``(instances, channels)``.
    """
    n_instances, n_channels, bins = counts.shape
    n_valid, n_nan = _count_pixels(counts, dtype)
    group = np.flatnonzero(_by_group(n_valid) > 0)
    below, above, _ = ranks_around(_by_group(n_valid)[group][:, None], np.asarray(spec.quantiles)[None, :])
    ranks = np.concatenate([below, above], axis=1)
    channel, instance = np.divmod(group, n_instances)
    prefix, within = _bins_at_ranks(
        counts.reshape(n_instances * n_channels, bins), instance * n_channels + channel, ranks
    )
    search = RankSearch(
        n_instances=n_instances,
        n_channels=n_channels,
        group=np.repeat(group, ranks.shape[1]),
        rank=within.reshape(-1),
        prefix=prefix.reshape(-1).astype(np.uint64),
        found=np.zeros(ranks.size, dtype=bool),
        shift=0,
    )
    return search, n_valid, n_nan


def finish_quantiles(
    search: RankSearch, n_valid: NDArray[np.int64], dtype: np.dtype, spec: StatSpec
) -> NDArray[np.float64]:
    """The quantiles of `spec`, of shape ``(groups, len(spec.quantiles))``, from a search that is done."""
    n_valid = _by_group(n_valid)
    out = np.full((n_valid.size, len(spec.quantiles)), np.nan, dtype=np.float64)
    has_values = n_valid > 0
    _, _, weight = ranks_around(n_valid[has_values][:, None], np.asarray(spec.quantiles)[None, :])
    values = _decode(search.prefix.astype(np.uint32), dtype).reshape(-1, 2, len(spec.quantiles))
    out[has_values] = _lerp(values[:, 0], values[:, 1], weight)
    return out


def start_mad_search(n_valid: NDArray[np.int64], median: NDArray[np.float64]) -> RankSearch:
    """
    The search for the MAD in a 32-bit image: for the two middle deviations from `median`, one per group.

    At most four passes complete it. A group without values, or whose median is not finite, is left out,
    as its MAD is NaN.
    """
    n_instances, n_channels = n_valid.shape
    group = np.flatnonzero((_by_group(n_valid) > 0) & np.isfinite(median))
    below, above, _ = ranks_around(_by_group(n_valid)[group], 0.5)
    return RankSearch(
        n_instances=n_instances,
        n_channels=n_channels,
        group=np.repeat(group, 2),
        rank=np.stack([below, above], axis=1).reshape(-1),
        prefix=np.zeros(2 * group.size, dtype=np.uint64),  # nothing found yet: every code starts with it
        found=np.zeros(2 * group.size, dtype=bool),
        shift=64 - _DIGIT_BITS,
        median=median,
    )


def finish_mad(search: RankSearch, n_valid: NDArray[np.int64]) -> NDArray[np.float64]:
    """The MAD of every group, from a search that is done; NaN for the groups it leaves out."""
    out = np.full(search.n_instances * search.n_channels, np.nan, dtype=np.float64)
    group = search.group[::2]
    _, _, weight = ranks_around(_by_group(n_valid)[group], 0.5)
    deviations = search.prefix.view(np.float64).reshape(-1, 2)
    out[group] = _lerp(deviations[:, 0], deviations[:, 1], weight)
    return out


def count_search(
    group: tuple[NDArray, NDArray[np.intp], NDArray[np.intp]],
    image_chunk: NDArray,
    first_channel: int,
    requested_ids: NDArray,
    search: RankSearch,
    count_dtype: np.dtype,
) -> Histograms:
    """
    Count, in one chunk, the next 16 bits of the codes that start with a prefix of `search`.

    `group`, `image_chunk`, `requested_ids` and `count_dtype` as in `count_chunk`, with `requested_ids`
    the instances of the search. `first_channel` is the position of the first channel of the chunk along
    ``c``. Returns the rows of the search (see :meth:`RankSearch.rows`) whose instance is present in the
    chunk, and for deviations the smallest and the largest in each.
    """
    labels, _, instance_index = group
    instance_of_label, requested = find_ids(requested_ids, labels)
    starts, prefix, _ = search.rows()
    n_channels = image_chunk.shape[0]
    in_chunk = np.zeros((search.n_channels, search.n_instances), dtype=bool)
    in_chunk[first_channel : first_channel + n_channels, instance_of_label[requested]] = True
    rows = np.flatnonzero(np.repeat(in_chunk.reshape(-1), np.diff(starts)))
    # the place of each row of the search among those of this chunk
    place = np.full(prefix.size, -1, dtype=np.intp)
    place[rows] = np.arange(rows.size)
    counts = np.zeros((rows.size, 1, _DIGIT_BINS), dtype=count_dtype)
    smallest = largest = None
    if search.median is not None:
        smallest, largest = np.full(rows.size, np.inf), np.full(rows.size, -np.inf)
    if rows.size == 0:
        return Histograms(rows, counts, smallest, largest)
    instance_of_label = np.where(requested, instance_of_label, -1)
    for c in range(n_channels):
        values = image_chunk[c].reshape(-1)
        # the first row of each instance in this channel, and the end of the last
        first = (first_channel + c) * search.n_instances
        rows_of_instance = starts[first : first + search.n_instances + 1]
        if rows_of_instance[0] == rows_of_instance[-1]:
            continue
        where = (instance_index, instance_of_label, rows_of_instance, prefix, place, search.shift)
        if search.median is None:
            _count_values_in_rows(encode(values), *where, counts)
        else:
            values = values.astype(values.dtype.newbyteorder("="), copy=False)
            median = search.median[first : first + search.n_instances]
            _count_deviations_in_rows(values, median, *where, counts, smallest, largest)
    return Histograms(rows, counts, smallest, largest)


@numba.njit(nogil=True, cache=True)
def _place_of_code(code, instance, rows_of_instance, prefix, place, shift):  # pragma: no cover (compiled)
    # The place of the row that counts `code`, or -1 when no rank is searched among the codes that start as
    # it does. An instance has a few rows at most, two per quantile, so they are tried in turn. The shift is
    # in two steps, as a shift of a uint64 by 64 bits, in the first pass over deviations, is undefined.
    code_prefix = (code >> np.uint64(shift)) >> np.uint64(_DIGIT_BITS)
    for row in range(rows_of_instance[instance], rows_of_instance[instance + 1]):
        if prefix[row] == code_prefix:
            return place[row]
    return -1


@numba.njit(nogil=True, cache=True)
def _count_values_in_rows(
    codes, instance_index, instance_of_label, rows_of_instance, prefix, place, shift, counts
):  # pragma: no cover (compiled)
    # NaN needs no test: its high 16 bits are those of no value, so no row has them as its prefix
    for i in range(codes.size):
        instance = instance_of_label[instance_index[i]]
        if instance < 0:
            continue
        code = np.uint64(codes[i])
        k = _place_of_code(code, instance, rows_of_instance, prefix, place, shift)
        if k >= 0:
            counts[k, 0, (code >> np.uint64(shift)) & np.uint64(_DIGIT_BINS - 1)] += 1


@numba.njit(nogil=True, cache=True)
def _count_deviations_in_rows(
    values, median, instance_index, instance_of_label, rows_of_instance, prefix, place, shift, counts, smallest, largest
):  # pragma: no cover (compiled)
    for i in range(values.size):
        instance = instance_of_label[instance_index[i]]
        if instance < 0:
            continue
        deviation = np.abs(np.float64(values[i]) - median[instance])
        if np.isnan(deviation):
            continue
        code = np.float64(deviation).view(np.uint64)
        k = _place_of_code(code, instance, rows_of_instance, prefix, place, shift)
        if k >= 0:
            counts[k, 0, (code >> np.uint64(shift)) & np.uint64(_DIGIT_BINS - 1)] += 1
            smallest[k] = min(smallest[k], deviation)
            largest[k] = max(largest[k], deviation)


def next_search(search: RankSearch, merged: Histograms) -> RankSearch:
    """
    The search after a pass, from the merged counts of `count_search`.

    Every rank moves into the bin that holds it: the bin number is the next 16 bits of its code. The
    ranks are found when those are the lowest bits. A deviation is found earlier when it is the smallest
    or the largest of its row, which the pass has kept, or when all deviations of the row are equal.
    """
    _, row_prefix, row = search.rows()
    searched = ~search.found
    rank = search.rank[searched]
    counts = merged.counts[:, 0]
    n_in_row = _count_values(counts, counts.shape[1])
    if merged.ids.size != row_prefix.size or (n_in_row[row] <= rank).any():
        raise RuntimeError(PIXELS_CHANGED)
    bins, within = _bins_at_ranks(counts, row, rank[:, None])
    prefix = (search.prefix[searched] << np.uint64(_DIGIT_BITS)) | bins[:, 0].astype(np.uint64)
    found = np.full(rank.size, search.shift == 0)
    if search.median is not None and search.shift > 0:
        is_smallest = (rank == 0) | (merged.smallest[row] == merged.largest[row])
        is_largest = rank == n_in_row[row] - 1
        prefix[is_largest] = merged.largest[row[is_largest]].view(np.uint64)
        prefix[is_smallest] = merged.smallest[row[is_smallest]].view(np.uint64)
        found = is_smallest | is_largest
    all_ranks, all_prefixes, all_found = search.rank.copy(), search.prefix.copy(), search.found.copy()
    all_ranks[searched] = within[:, 0]
    all_prefixes[searched] = prefix
    all_found[searched] = found
    return replace(
        search,
        rank=all_ranks,
        prefix=all_prefixes,
        found=all_found,
        shift=max(search.shift - _DIGIT_BITS, 0),
    )

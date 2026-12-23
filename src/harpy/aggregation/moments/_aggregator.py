"""Per-label statistics of an image and a labels mask in one pass: :class:`MomentAggregator`.

The first two design choices keep this fast and its memory low; the third handles NaN values:

1. All statistics in one pass. Each chunk returns, per label present in it, the count, the
   mean and the centered sums ``M2, M3, M4`` of every channel, plus the minimum, the maximum
   and the sum of the pixel coordinates when requested. Partial results are combined exactly.
   Minimum, maximum and coordinate sums combine trivially; the moments combine with the
   binomial expansion of ``sum((x - mean)**p)``: for partitions ``i`` with
   ``delta_i = mean_i - mean``,

   - ``M2 = sum(M2_i + n_i * delta_i**2)``
   - ``M3 = sum(M3_i + 3 * delta_i * M2_i + n_i * delta_i**3)``
   - ``M4 = sum(M4_i + 4 * delta_i * M3_i + 6 * delta_i**2 * M2_i + n_i * delta_i**4)``

   Every term is centered, so this is as numerically stable as the two-pass algorithm, but
   the image is read once instead of once per statistic.
2. Cheap and sparse per-chunk work. Labels are grouped with a lookup table over the label
   range of the chunk (``O(n)``) instead of a sort, and each chunk only returns the labels
   present in it, not a row for every label in the mask. A task handles one spatial
   chunk and as many of its channel chunks as fit in ``max_task_bytes``. The per-pixel kernels
   and the merge of partial results are compiled loops that release the GIL; the merge adds
   every partial straight into the output arrays, without temporaries of the output size.
3. One code path for every ``nan_policy``. The kernels leave NaN values out and count the
   values that are not NaN per label and channel; the moments above are taken over those
   values, and ``n_i`` is their number. A label without valid values in a chunk gets mean and
   centered sums 0 there, so that it adds nothing to the merge. The policy is applied to the
   merged result. Where the valid count equals the pixel count, which is always the case for
   images whose dtype cannot hold NaN, it is not stored.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Literal

import dask
import dask.array as da
import numba
import numpy as np
import pandas as pd
from dask.utils import parse_bytes
from loguru import logger as log
from numpy.typing import NDArray

from harpy.aggregation._nan_policy import NanPolicy, check_nan_policy, report_nan_pixels
from harpy.utils._keys import _INSTANCE_KEY

_MOMENT_ORDER = {"count": 0, "sum": 1, "mean": 1, "var": 2, "skew": 3, "kurtosis": 4}
SUPPORTED_STATS = (*_MOMENT_ORDER, "min", "max", "center_of_mass")
_MASK_STATS = ("count", "center_of_mass")  # computed from the mask alone


@dataclass(frozen=True)
class _Request:
    """What every chunk computes."""

    order: int  # highest centered moment; 0 means only pixel counts
    minimum: bool
    maximum: bool
    center_of_mass: bool

    @classmethod
    def from_stats(cls, stats_funcs: Sequence[str]) -> _Request:
        return cls(
            order=max(_MOMENT_ORDER.get(s, 0) for s in stats_funcs),
            minimum="min" in stats_funcs,
            maximum="max" in stats_funcs,
            center_of_mass="center_of_mass" in stats_funcs,
        )

    @property
    def reads_image(self) -> bool:
        return self.order > 0 or self.minimum or self.maximum


@dataclass
class _Partial:
    """Statistics of the labels present in a part of the mask, one row per label (sorted)."""

    labels: NDArray
    counts: NDArray
    # (k, c), int64: the values that are not NaN; None where it equals `counts` for every channel
    valid: NDArray | None = None
    mean: NDArray | None = None  # (k, c), float64; 0 where no value is valid
    m2: NDArray | None = None  # centered sums of powers, (k, c), float64
    m3: NDArray | None = None
    m4: NDArray | None = None
    minimum: NDArray | None = None  # (k, c), image dtype; float32 for float16 under numba
    maximum: NDArray | None = None
    coordinate_sum: NDArray | None = None  # (k, 3): sum of global z, y, x, float64


_CHANNEL_FIELDS = ("mean", "m2", "m3", "m4", "minimum", "maximum")
_IMAGE_STATS = ("sum", "mean", "var", "skew", "kurtosis", "min", "max")  # statistics `nan_policy` applies to


class MomentAggregator:
    """
    Per-label statistics of an image and a labels mask, in one pass over both.

    For every label, it computes the pixel count, the center of mass, and the sum, mean,
    variance, skewness, kurtosis, minimum and maximum of each channel. All statistics that one
    :meth:`aggregate_stats` call requests come from one pass over the image and the labels, with
    Dask, on the CPU. Without an image, only the mask statistics ``"count"`` and
    ``"center_of_mass"`` are available.

    NaN pixels are handled as the `nan_policy` of :meth:`aggregate_stats` says, per label and
    channel. The count and the center of mass come from the mask alone and include them. Label 0
    is background: its statistics follow the policy, but it is never reported, and
    ``nan_policy="raise"`` does not raise for it. Infinite values are not NaN: a label with one
    gets an infinite mean and a NaN variance, skewness and kurtosis.

    Each task reads the mask of one spatial chunk and at most `max_task_bytes` of image data:
    the channel chunks of a spatial chunk are split into batches of consecutive chunks, and
    each batch groups the labels again. A channel chunk larger than `max_task_bytes` forms a
    batch on its own. The image is never rechunked, so its chunks are best aligned with the
    chunks on disk.

    Parameters
    ----------
    mask_dask_array
        Integer labels of shape ``('z', 'y', 'x')``.
    image_dask_array
        Image of shape ``('c', 'z', 'y', 'x')``, with the same spatial chunks as the mask. If
        `None`, only ``"count"`` and ``"center_of_mass"`` can be computed.
    instance_key
        Name of the label id column in the returned DataFrames.
    split_every
        Number of partial results merged per task in the tree reduction.
    engine
        Per-chunk kernels and merge of partial results. ``"numba"`` (default) runs compiled
        loops that release the GIL, so Dask threads run them in parallel. numba has no float16,
        so a task copies the float16 image blocks it reads to float32, which needs twice their
        size in extra memory; the statistics are the same. ``"numpy"`` uses
        :func:`numpy.bincount` and :func:`numpy.minimum.at`, which hold the GIL and allocate
        temporaries per channel, and merges with numpy expressions, which allocate temporaries
        of the size of the merged result.
    max_task_bytes
        Most image data one task reads, as a number of bytes or a string such as ``"256MiB"``.
        Smaller values lower the memory per task when a spatial chunk holds many channels, but
        every extra batch groups the labels of the spatial chunk again, which costs time.

    See Also
    --------
    harpy.aggregation.DistributionAggregator : median, quantiles, interquartile range and median
        absolute deviation of every instance, which cannot be merged from per-chunk results.

    Notes
    -----
    How the statistics are computed chunk by chunk and how the partial results are merged is
    drawn on :doc:`/development/moments`, with a flowchart and a worked example on a small mask.

    The kernels are compiled with numba on first use and cached on disk, so later processes
    load them instead of compiling again. numba looks for a writable cache directory when this
    module is imported: the ``__pycache__`` directory of the installed package, then the user's
    cache directory. If neither is writable, as in some read-only containers, the import raises
    a ``RuntimeError`` ("cannot cache function ... no locator available"). Set the environment
    variable ``NUMBA_CACHE_DIR`` to a writable directory before importing Harpy, e.g.
    ``NUMBA_CACHE_DIR=/tmp/numba-cache``.

    Examples
    --------
    .. code-block:: python

        import harpy as hp

        sdata = hp.datasets.pixie_example()
        image = hp.im.get_dataarray(sdata, element_name="raw_image_fov0").data[:, None]  # ('c', 'z', 'y', 'x')
        labels = hp.im.get_dataarray(sdata, element_name="label_whole_fov0").data[None]  # ('z', 'y', 'x')

        aggregator = hp.aggregation.MomentAggregator(
            mask_dask_array=labels.rechunk(image.chunks[1:]),  # same spatial chunks as the image
            image_dask_array=image,
        )
        mean, count, center = aggregator.aggregate_stats(("mean", "count", "center_of_mass"))
    """

    def __init__(
        self,
        mask_dask_array: da.Array,
        image_dask_array: da.Array | None = None,
        instance_key: str = _INSTANCE_KEY,
        split_every: int = 8,
        engine: Literal["numba", "numpy"] = "numba",
        max_task_bytes: int | str = "256MiB",
    ):
        if engine not in ("numba", "numpy"):
            raise ValueError(f"'engine' is '{engine}'; choose 'numba' or 'numpy'.")
        task_bytes = parse_bytes(max_task_bytes)
        if task_bytes <= 0:
            raise ValueError(f"'max_task_bytes' is {max_task_bytes!r}; pass a positive size, e.g. '256MiB'.")
        if not np.issubdtype(mask_dask_array.dtype, np.integer):
            raise ValueError(
                f"'mask_dask_array' has dtype '{mask_dask_array.dtype}', but labels need an integer dtype. "
                "Cast it, e.g. 'mask_dask_array.astype(np.int32)'."
            )
        if mask_dask_array.ndim != 3:
            raise ValueError(f"Expected a mask of shape ('z', 'y', 'x'), got shape {mask_dask_array.shape}.")
        if image_dask_array is not None:
            _check_image(image_dask_array, mask_dask_array)
        self._mask = mask_dask_array
        self._image = image_dask_array
        self._instance_key = instance_key
        self._split_every = split_every
        self._engine = engine
        self._max_task_bytes = task_bytes

    def aggregate_stats(
        self,
        stats_funcs: str | Sequence[str] = ("sum", "mean", "count", "var", "kurtosis", "skew"),
        index: NDArray | None = None,
        nan_policy: NanPolicy = "propagate",
    ) -> list[pd.DataFrame]:
        """
        Compute the requested statistics for every label in one pass over the image.

        Parameters
        ----------
        stats_funcs
            Any of ``"sum"``, ``"mean"``, ``"count"``, ``"var"``, ``"kurtosis"``, ``"skew"``,
            ``"min"``, ``"max"`` and ``"center_of_mass"``.
        index
            Labels to return. If `None`, every label in the mask, including background.
        nan_policy
            What NaN pixels do to the statistics of a label, per channel:

            - ``"propagate"`` (default): every statistic of a channel in which the label has a
              NaN pixel is NaN. A warning reports the labels.
            - ``"omit"``: the statistics over the values that are not NaN, as NumPy's ``nan*``
              functions, so ``"sum"`` covers only those values. A label whose values in a
              channel are all NaN gets NaN for every statistic there, ``"sum"`` included. An info
              message reports the labels.
            - ``"raise"``: a ``ValueError``. It is raised after the pass over the image, which is
              what finds the NaN pixels.

            Label 0, the background, follows ``"propagate"`` and ``"omit"`` but is never
            reported; under ``"raise"`` it gets the statistics of ``"propagate"``. ``"count"`` and
            ``"center_of_mass"`` include NaN pixels under every policy. Images whose dtype cannot
            hold NaN give the same statistics under every policy.

        Returns
        -------
        One DataFrame per statistic, in the order of `stats_funcs`, with a row per label of
        `index` and a column `instance_key` with the label id:

        - ``"sum"``, ``"mean"``, ``"var"``, ``"skew"`` and ``"kurtosis"``: one float32 column per
          channel, ``0, 1, ...``. With ``m_p`` the ``p``-th central moment of a label, the
          variance is ``m_2``, the skewness ``m_3 / m_2**1.5`` and the kurtosis the excess
          kurtosis ``m_4 / m_2**2 - 3``. A label with zero variance over at least one value gets
          skewness and kurtosis 0, with a warning.
        - ``"count"``: one float32 column ``0`` with the number of pixels.
        - ``"min"`` and ``"max"``: one column per channel, in the image dtype.
        - ``"center_of_mass"``: columns ``0, 1, 2`` with the mean ``z, y, x`` pixel coordinate,
          in float64.

        A label of `index` that is absent from the mask gets count and sum 0, NaN for the mean,
        variance and center of mass, 0 for skewness and kurtosis, and the largest (``"min"``)
        or smallest (``"max"``) value of the image dtype.
        """
        check_nan_policy(nan_policy)
        if isinstance(stats_funcs, str):
            stats_funcs = (stats_funcs,)
        invalid = [s for s in stats_funcs if s not in SUPPORTED_STATS]
        if invalid:
            raise ValueError(
                f"Unsupported statistic(s) {invalid} in 'stats_funcs'. Choose from {list(SUPPORTED_STATS)}."
            )
        request = _Request.from_stats(stats_funcs)
        if request.reads_image and self._image is None:
            image_stats = [s for s in stats_funcs if s not in _MASK_STATS]
            raise ValueError(
                f"Statistic(s) {image_stats} in 'stats_funcs' need an image, but this MomentAggregator has none. "
                f"Pass 'image_dask_array' when creating it, or request only {list(_MASK_STATS)}."
            )

        mask_blocks = self._mask.to_delayed().ravel()
        # (channel chunks, spatial chunks), same spatial order as mask_blocks
        image_blocks = np.empty((0, mask_blocks.size), dtype=object)
        batches = [[]]
        if request.reads_image:
            image_blocks = self._image.to_delayed().reshape(self._image.numblocks[0], -1)
            channel_nbytes = int(np.prod(self._image.chunksize[1:])) * self._image.dtype.itemsize
            batches = _channel_batches(self._image.chunks[0], channel_nbytes, self._max_task_bytes)
        starts = [np.cumsum((0, *sizes[:-1])) for sizes in self._mask.chunks]
        partials = []
        for i, block_index in enumerate(np.ndindex(*self._mask.numblocks)):
            offset = None
            if request.center_of_mass:
                offset = tuple(int(starts[axis][b]) for axis, b in enumerate(block_index))
            # One task per spatial chunk and batch of channel chunks groups the labels and handles
            # the channel chunks of its batch, so no label grouping is passed between tasks. The
            # image blocks go in as separate arguments: for a list argument holding Delayed objects,
            # dask culls the whole graph on every call. The batches of a spatial chunk are joined
            # right away, so dask runs them together and can release the mask block.
            parts = [
                dask.delayed(_chunk_partial)(
                    mask_blocks[i], offset if b == 0 else None, request, self._engine, *image_blocks[batch, i]
                )
                for b, batch in enumerate(batches)
            ]
            partials.append(parts[0] if len(parts) == 1 else dask.delayed(_join_channels)(*parts))
        # Every task is needed, so skip graph optimization: each delayed call is its own graph
        # layer, and culling thousands of layers takes seconds. `to_delayed` above has already
        # optimized the graphs of the mask and the image.
        merge = _merge_numba if self._engine == "numba" else _merge
        (result,) = dask.compute(_tree_reduce(partials, self._split_every, merge), optimize_graph=False)

        if index is None:
            index = result.labels
        index = np.asarray(index)
        # every pixel carries a label (background included), so `labels` is never empty
        position = np.minimum(np.searchsorted(result.labels, index), result.labels.size - 1)
        found = result.labels[position] == index
        n = np.where(found, result.counts[position], 0).astype(np.float64)[:, None]

        def take(values: NDArray, fill: float | int) -> NDArray:
            return np.where(found[:, None], values[position], np.asarray(fill, dtype=values.dtype))

        # The merged result holds the statistics of the values that are not NaN ("omit"), and their
        # number per label and channel, `valid`, unless it equals the pixel count everywhere.
        valid = n if result.valid is None else take(result.valid, 0).astype(np.float64)
        zero_variance = np.zeros((index.size, 0), dtype=bool)
        # Labels without valid values give `0 / 0` in the variance, skewness and kurtosis, which stay
        # NaN, and zero variance divides by 0 in the skewness and kurtosis, which are set to 0 below.
        # This silences only NumPy's warnings for these divisions.
        with np.errstate(divide="ignore", invalid="ignore"):
            out = {"count": n}
            if request.order >= 1:
                mean = take(result.mean, np.nan)
                if result.valid is not None:
                    mean[valid == 0] = np.nan
                out["mean"] = mean
                # 0 for a label absent from the mask, NaN for one whose values are all NaN
                out["sum"] = np.where(n > 0, mean * valid, 0.0)
            if request.order >= 2:
                var = take(result.m2, np.nan) / valid
                out["var"] = var
                zero_variance = (var == 0) & (valid > 0)
                # skewness and kurtosis are 0 for zero variance, and for a label absent from the mask
                zero = zero_variance | (n == 0)
            if request.order >= 3:
                out["skew"] = take(result.m3, np.nan) / valid / var**1.5
                out["skew"][zero] = 0.0
            if request.order >= 4:
                out["kurtosis"] = take(result.m4, np.nan) / valid / var**2 - 3
                out["kurtosis"][zero] = 0.0
            # the numba engine keeps the extremes of a float16 image in float32; the cast back is exact
            if request.minimum:
                out["min"] = take(result.minimum, _dtype_extremes(self._image.dtype)[1]).astype(
                    self._image.dtype, copy=False
                )
            if request.maximum:
                out["max"] = take(result.maximum, _dtype_extremes(self._image.dtype)[0]).astype(
                    self._image.dtype, copy=False
                )
            if request.center_of_mass:
                out["center_of_mass"] = take(result.coordinate_sum, np.nan) / n

        has_nan = np.zeros(zero_variance.shape, dtype=bool)
        if result.valid is not None:
            # only images that can hold NaN get here, so min and max are floats
            has_nan = valid < n
            no_valid = (valid == 0) & (n > 0)
            for stat in ("min", "max"):
                if stat in out:
                    out[stat][no_valid] = np.nan
            if nan_policy != "omit":
                for stat in _IMAGE_STATS:
                    if stat in out:
                        out[stat][has_nan] = np.nan
            report_nan_pixels(has_nan & (index != 0)[:, None], index, nan_policy, "moment statistics")
        if request.order >= 3:
            _warn_zero_variance(zero_variance & ~has_nan if nan_policy != "omit" else zero_variance, stats_funcs)

        dfs = []
        for stat in stats_funcs:
            values = out[stat]
            if stat not in ("min", "max", "center_of_mass"):
                values = values.astype(np.float32)
            df = pd.DataFrame(values)
            df[self._instance_key] = index
            dfs.append(df)
        return dfs


def _warn_zero_variance(zero_variance: NDArray[np.bool_], stats_funcs: Sequence[str]) -> None:
    """Warn for the labels whose skewness and kurtosis are 0 because their variance is 0 in a channel."""
    names = [name for name in ("skew", "kurtosis") if name in stats_funcs]
    if names and zero_variance.any():
        log.warning(
            f"{int(zero_variance.any(axis=1).sum())} labels have variance 0 in at least one channel; their "
            f"{' and '.join(names)} in those channels are set to 0."
        )


def _check_image(image: da.Array, mask: da.Array) -> None:
    if image.ndim != 4:
        raise ValueError(f"Expected an image of shape ('c', 'z', 'y', 'x'), got shape {image.shape}.")
    if image.shape[1:] != mask.shape:
        raise ValueError(
            f"The spatial shape of 'image_dask_array' {image.shape[1:]} differs from the shape of "
            f"'mask_dask_array' {mask.shape}. Pass arrays that cover the same pixels."
        )
    if image.chunks[1:] != mask.chunks:
        if image.chunksize[1:] != mask.chunksize:
            difference = f"chunk sizes, {image.chunksize[1:]} and {mask.chunksize}"
        else:
            difference = f"chunk boundaries, with chunk size {mask.chunksize} for both"
        raise ValueError(
            f"'image_dask_array' and 'mask_dask_array' have different spatial {difference}. Rechunk the mask "
            "to the spatial chunks of the image: 'mask_dask_array.rechunk(image_dask_array.chunks[1:])'."
        )


def _dtype_extremes(dtype: np.dtype) -> tuple[float | int, float | int]:
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        return info.min, info.max
    return -np.inf, np.inf


def _channel_batches(channel_chunks: Sequence[int], channel_nbytes: int, budget: int) -> list[list[int]]:
    """Split channel chunks into batches of consecutive chunks of at most `budget` bytes per spatial chunk.

    `channel_nbytes` is the size of one channel of a spatial chunk. A channel chunk larger
    than `budget` forms a batch on its own.
    """
    batches, batch, size = [], [], 0
    for j, n_channels in enumerate(channel_chunks):
        nbytes = n_channels * channel_nbytes
        if batch and size + nbytes > budget:
            batches.append(batch)
            batch, size = [], 0
        batch.append(j)
        size += nbytes
    batches.append(batch)
    return batches


_TABLE_BYTES_PER_ENTRY = 16  # a count and an instance index
_TABLE_BYTES_PER_PIXEL = 32
_MIN_TABLE_BYTES = 8 << 20  # 8 MiB


def _use_lookup_table(span: int, n_pixels: int, dtype: np.dtype) -> bool:
    """
    Whether `_group_labels` groups the pixels of a block with a lookup table rather than a hash table.

    `_group_labels` finds the labels present in a block of the mask, their pixel counts, and the instance
    index of the label of each pixel. There are two ways to do that::

        lookup table   one count and one instance index per id from the smallest to the largest label:
                       `span` entries of 16 bytes, read as table[label - smallest label]. With the numba
                       engine 3 to 4x faster than pd.factorize, still 1.7x near the limit below, and its
                       kernel releases the GIL; with the numpy engine about 1.5x, as fast near the limit.
        pd.factorize   a hash table of the labels present: its memory and time do not depend on `span`.

    The lookup table is used, unless::

        the mask is uint64                    the table computes with int64 ids, where ids of 2**63 and
                                              more wrap
        span * 16 bytes                       the table would be large: more bytes than 32 times the
          > max(32 * n_pixels, 8 MiB)         number of pixels, and more than 8 MiB

    `n_pixels` is the number of pixels in the block. A table costs memory and time once, in proportion to
    `span`, and saves time on every pixel, so it only pays off when there are enough pixels to use it. The
    limit of 32 bytes per pixel therefore grows with the block: the table may be as large as a few of the
    arrays the task holds already, which take 8 bytes per pixel each. With `instance_index`, the grouping then
    needs at most 40 bytes per pixel, about twice as much as with pd.factorize, which needed 16 to 20 bytes
    per pixel in measurements. The 8 MiB floor always allows a cheap table, so that a small block can use one
    too::

        pixels         smallest, largest label   span        table     max(32 B * pixels, 8 MiB)   method
        600            0, 12                     13          208 B     8 MiB                       lookup table
        600            0, 5e6                    5_000_001   76 MiB    8 MiB                       pd.factorize
        256 x 256      0, 3e5                    300_001     4.6 MiB   8 MiB                       lookup table
        2048 x 2048    0, 5e6                    5_000_001   76 MiB    128 MiB                     lookup table

    The second and the fourth row need the same table, but the second builds it to group 600 pixels, the
    fourth to group 4_194_304.

    Only the smallest and the largest label set `span`, not how many labels the block holds: a 256 x 256
    chunk with background 0 and 50 cells numbered 299_951 to 300_000 needs a table of 300_001 entries, of
    which 51 are used.
    """
    if dtype.kind == "u" and dtype.itemsize == 8:
        return False
    return span * _TABLE_BYTES_PER_ENTRY <= max(_TABLE_BYTES_PER_PIXEL * n_pixels, _MIN_TABLE_BYTES)


def _group_labels(block: NDArray, engine: str = "numba") -> tuple[NDArray, NDArray[np.intp], NDArray[np.intp]]:
    """
    Group the pixels of a block by label: the labels present, their pixel counts, and each pixel's instance index.

    The instance index of a pixel is the position of its label among the labels present; the pixels
    are listed in C order.
    """
    flat = block.reshape(-1)
    low, high = int(flat.min()), int(flat.max())
    span = high - low + 1
    # A lookup table from label to count and instance index over the label range of the block, or a hash
    # table (pd.factorize) when that range is too large for the block; see `_use_lookup_table`.
    if _use_lookup_table(span, flat.size, flat.dtype):
        if engine == "numba":
            return _lookup_group_kernel(flat, low, span)
        # np.bincount holds the GIL, so this path scales poorly over Dask threads
        relative = flat.astype(np.intp) - low
        counts = np.bincount(relative, minlength=span)
        present = np.flatnonzero(counts)
        lookup = np.empty(span, dtype=np.intp)
        lookup[present] = np.arange(present.size)
        return (present + low).astype(block.dtype), counts[present], lookup[relative]
    # sort=True orders the labels, and their instance indices, as the lookup table does
    instance_index, labels = pd.factorize(flat, sort=True)
    return labels, np.bincount(instance_index, minlength=labels.size), instance_index


@numba.njit(nogil=True, cache=True)
def _lookup_group_kernel(flat, low, span):  # pragma: no cover (compiled)
    # same result as the np.bincount lookup-table path of _group_labels, without holding the GIL
    counts = np.zeros(span, dtype=np.int64)
    for i in range(flat.size):
        counts[flat[i] - low] += 1
    lookup = np.empty(span, dtype=np.intp)
    k = 0
    for j in range(span):
        if counts[j] > 0:
            lookup[j] = k
            k += 1
    labels = np.empty(k, dtype=flat.dtype)
    label_counts = np.empty(k, dtype=np.int64)
    k = 0
    for j in range(span):
        if counts[j] > 0:
            labels[k] = j + low
            label_counts[k] = counts[j]
            k += 1
    instance_index = np.empty(flat.size, dtype=np.intp)
    for i in range(flat.size):
        instance_index[i] = lookup[flat[i] - low]
    return labels, label_counts, instance_index


def _chunk_partial(
    mask_block: NDArray,
    offset: tuple[int, ...] | None,
    request: _Request,
    engine: str,
    *image_blocks: NDArray,
) -> _Partial:
    """Statistics of one spatial chunk for the channel chunks in `image_blocks`, and its coordinate sums if `offset` is given."""
    group = _group_labels(mask_block, engine)
    labels, counts, instance_index = group
    channel_partials = [_chunk_image_stats(group, block, request, engine) for block in image_blocks]
    partial = _join_channels(*channel_partials) if channel_partials else _Partial(labels, counts)
    if offset is not None:
        partial.coordinate_sum = _coordinate_sums(instance_index, mask_block.shape, labels.size, engine)
        partial.coordinate_sum += counts[:, None] * np.asarray(offset, dtype=np.float64)
    return partial


@numba.njit(nogil=True, cache=True)
def _coordinate_kernel(instance_index, nz, ny, nx, k):  # pragma: no cover (compiled)
    out = np.zeros((k, 3))
    i = 0
    for z in range(nz):
        for y in range(ny):
            for x in range(nx):
                instance = instance_index[i]
                out[instance, 0] += z
                out[instance, 1] += y
                out[instance, 2] += x
                i += 1
    return out


def _coordinate_sums(instance_index: NDArray, shape: tuple[int, ...], k: int, engine: str) -> NDArray:
    """Sum of the block-local ``z, y, x`` coordinates per label, shape ``(k, 3)``."""
    if engine == "numba":
        return _coordinate_kernel(instance_index, *shape, k)
    out = np.empty((k, 3))
    for axis, coordinate in enumerate(np.indices(shape, sparse=True)):
        weights = np.broadcast_to(coordinate, shape).reshape(-1).astype(np.float64)
        out[:, axis] = np.bincount(instance_index, weights=weights, minlength=k)
    return out


@numba.njit(nogil=True, cache=True)
def _image_kernel(instance_index, values, k, order, minimum, maximum, bounds):  # pragma: no cover (compiled)
    # values: (c, n). Returns mean, M2, M3, M4 of shape (c, k), with moments above `order` zero, and
    # the number of values that are not NaN, shape (c, k). NaN values are left out: `v != v` is true
    # for NaN only, and always false for integers. A label without valid values keeps mean and
    # centered sums 0: dividing by its count of 0 would raise ZeroDivisionError under numba.
    # `minimum` and `maximum` have shape (c, k) and are updated in place; pass shape (0, k) to skip.
    # `bounds` holds the lowest and the highest value of the dtype, which start the extremes of a run.
    #
    # Neighbouring pixels mostly share a label, so sums, counts, minima and maxima are accumulated in
    # registers over each run of equal labels and written once per run. Updating `mean[c, s]` for
    # every pixel would make each pixel wait for the store of the previous one to the same address.
    n_channels, n = values.shape
    do_min = minimum.shape[0] > 0
    do_max = maximum.shape[0] > 0
    lowest = bounds[0]
    highest = bounds[1]
    mean = np.zeros((n_channels, k))
    m2 = np.zeros((n_channels, k))
    m3 = np.zeros((n_channels, k))
    m4 = np.zeros((n_channels, k))
    valid = np.zeros((n_channels, k), dtype=np.int64)
    if n == 0:
        return mean, m2, m3, m4, valid
    for c in range(n_channels):
        current = instance_index[0]
        total = 0.0
        count = 0
        low = highest
        high = lowest
        for i in range(n):
            instance = instance_index[i]
            if instance != current:
                mean[c, current] += total
                valid[c, current] += count
                if do_min and low < minimum[c, current]:
                    minimum[c, current] = low
                if do_max and high > maximum[c, current]:
                    maximum[c, current] = high
                current = instance
                total = 0.0
                count = 0
                low = highest
                high = lowest
            v = values[c, i]
            if v != v:
                continue
            total += v
            count += 1
            if do_min and v < low:
                low = v
            if do_max and v > high:
                high = v
        mean[c, current] += total
        valid[c, current] += count
        if do_min and low < minimum[c, current]:
            minimum[c, current] = low
        if do_max and high > maximum[c, current]:
            maximum[c, current] = high
        for j in range(k):
            if valid[c, j] > 0:
                mean[c, j] /= valid[c, j]
        if order >= 2:
            current = instance_index[0]
            center = mean[c, current]
            s2 = 0.0
            s3 = 0.0
            s4 = 0.0
            for i in range(n):
                instance = instance_index[i]
                if instance != current:
                    m2[c, current] += s2
                    m3[c, current] += s3
                    m4[c, current] += s4
                    s2 = 0.0
                    s3 = 0.0
                    s4 = 0.0
                    current = instance
                    center = mean[c, instance]
                v = values[c, i]
                if v != v:
                    continue
                d = v - center
                d2 = d * d
                s2 += d2
                if order >= 3:
                    s3 += d2 * d
                if order >= 4:
                    s4 += d2 * d2
            m2[c, current] += s2
            m3[c, current] += s3
            m4[c, current] += s4
    return mean, m2, m3, m4, valid


def _chunk_image_stats(
    group: tuple[NDArray, NDArray, NDArray],
    image_block: NDArray,
    request: _Request,
    engine: str = "numba",
) -> _Partial:
    """Mean, centered sums ``M2..M{order}``, minimum and maximum per label present in the chunk, for every channel.

    NaN values are left out (see module docstring); `valid` is set where it differs from `counts`.
    """
    labels, counts, instance_index = group
    image = image_block.reshape(image_block.shape[0], -1)
    if engine == "numba" and image.dtype == np.float16:
        # numba has no float16; float32 holds every float16 value exactly, so the partial results,
        # minimum and maximum included, are those of the float16 values, in float32
        image = image.astype(np.float32)
    k, n_channels = labels.size, image.shape[0]
    low, high = _dtype_extremes(image.dtype)
    minimum = np.full((n_channels if request.minimum else 0, k), high, dtype=image.dtype)
    maximum = np.full((n_channels if request.maximum else 0, k), low, dtype=image.dtype)
    partial = _Partial(labels, counts)
    can_hold_nan = image.dtype.kind == "f"
    if engine == "numba":
        bounds = np.array([low, high], dtype=image.dtype)
        mean, *moments, valid = _image_kernel(instance_index, image, k, request.order, minimum, maximum, bounds)
        if request.order >= 1:
            partial.mean = mean.T
        partial.m2, partial.m3, partial.m4 = (
            m.T if p <= request.order else None for p, m in zip((2, 3, 4), moments, strict=True)
        )
        if can_hold_nan and (valid != counts).any():
            partial.valid = valid.T
    else:
        moments = {name: np.empty((k, n_channels)) for name in ("mean", "m2", "m3", "m4")[: request.order]}
        # np.fmin and np.fmax leave NaN out; for other dtypes they equal np.minimum and np.maximum
        smallest, largest = (np.fmin, np.fmax) if can_hold_nan else (np.minimum, np.maximum)
        valid = np.broadcast_to(counts[:, None], (k, n_channels))
        for c in range(n_channels):
            if request.minimum:
                smallest.at(minimum[c], instance_index, image[c])
            if request.maximum:
                largest.at(maximum[c], instance_index, image[c])
            is_nan = np.isnan(image[c]) if can_hold_nan else None
            if is_nan is not None and is_nan.any():
                if partial.valid is None:
                    partial.valid = valid = valid.astype(np.int64)
                valid[:, c] -= np.bincount(instance_index[is_nan], minlength=k)
            else:
                is_nan = None
            if request.order == 0:
                continue
            values = image[c].astype(np.float64)
            if is_nan is not None:
                values[is_nan] = 0.0
            n = valid[:, c].astype(np.float64)
            total = np.bincount(instance_index, weights=values, minlength=k)
            moments["mean"][:, c] = np.divide(total, n, out=np.zeros(k), where=n > 0)
            if request.order >= 2:
                # An infinite value makes the mean infinite, so its centered value is `inf - inf` and the
                # centered sums are NaN: the NaN variance, skewness and kurtosis that the class docstring
                # gives for an infinite value. This silences only NumPy's warning for creating NaN; numba
                # does not warn. The same in `_merge`, and in `_lerp` of `_order_statistics.py`.
                with np.errstate(invalid="ignore"):
                    d = values - moments["mean"][instance_index, c]
                    if is_nan is not None:
                        d[is_nan] = 0.0
                    d2 = d * d
                    moments["m2"][:, c] = np.bincount(instance_index, weights=d2, minlength=k)
                    if request.order >= 3:
                        moments["m3"][:, c] = np.bincount(instance_index, weights=d2 * d, minlength=k)
                    if request.order >= 4:
                        moments["m4"][:, c] = np.bincount(instance_index, weights=d2 * d2, minlength=k)
        for name, values in moments.items():
            setattr(partial, name, values)
    if request.minimum:
        partial.minimum = minimum.T
    if request.maximum:
        partial.maximum = maximum.T
    return partial


def _join_channels(*partials: _Partial) -> _Partial:
    """Join partial results of the same labels that cover consecutive channels, in channel order."""
    first = partials[0]
    if len(partials) == 1:
        return first
    channels = {
        name: np.concatenate([getattr(p, name) for p in partials], axis=1)
        for name in _CHANNEL_FIELDS
        if getattr(first, name) is not None
    }
    if any(p.valid is not None for p in partials):
        channels["valid"] = np.concatenate([_valid_or_counts(p) for p in partials], axis=1)
    # labels, counts and coordinate sums do not depend on the channels: keep those of the first
    return replace(first, **channels)


def _valid_or_counts(partial: _Partial) -> NDArray:
    """The valid counts of `partial`, shape ``(k, c)``, also where they equal the pixel counts and are not stored."""
    if partial.valid is not None:
        return partial.valid
    return np.repeat(partial.counts.astype(np.int64)[:, None], _n_channels(partial), axis=1)


def _n_channels(partial: _Partial) -> int:
    """Number of channels of a partial result that holds image statistics."""
    return next(getattr(partial, name).shape[1] for name in _CHANNEL_FIELDS if getattr(partial, name) is not None)


def _merge(*partials: _Partial) -> _Partial:
    """Combine partial results of several chunks exactly (see module docstring), with numpy expressions."""
    if len(partials) == 1:
        return partials[0]
    labels = np.concatenate([p.labels for p in partials])
    sort = np.argsort(labels, kind="stable")
    labels = labels[sort]
    first = np.flatnonzero(np.r_[True, labels[1:] != labels[:-1]])
    sizes = np.diff(np.r_[first, labels.size])
    counts = np.concatenate([p.counts for p in partials])[sort]
    merged = _Partial(labels[first], np.add.reduceat(counts, first))

    def gather(name: str) -> NDArray | None:
        if getattr(partials[0], name) is None:
            return None
        return np.concatenate([getattr(p, name) for p in partials], axis=0)[sort]

    # the kernels leave NaN out of the extremes; np.fmin and np.fmax would leave it out here too
    if (minimum := gather("minimum")) is not None:
        merged.minimum = np.fmin.reduceat(minimum, first, axis=0)
    if (maximum := gather("maximum")) is not None:
        merged.maximum = np.fmax.reduceat(maximum, first, axis=0)
    if (coordinate_sum := gather("coordinate_sum")) is not None:
        merged.coordinate_sum = np.add.reduceat(coordinate_sum, first, axis=0)
    weights = counts[:, None]
    if any(p.valid is not None for p in partials):
        weights = np.concatenate([_valid_or_counts(p) for p in partials], axis=0)[sort]
        merged.valid = np.add.reduceat(weights, first, axis=0)
    if (mean := gather("mean")) is None:
        return merged

    # moments are weighted by the number of values that are not NaN; a label without any keeps mean 0
    n = weights.astype(np.float64)
    total_weight = np.add.reduceat(n, first, axis=0)
    total = np.add.reduceat(n * mean, first, axis=0)
    merged.mean = np.divide(total, total_weight, out=np.zeros_like(total), where=total_weight > 0)
    if (m2 := gather("m2")) is None:
        return merged
    # An infinite mean gives `inf - inf` and `inf * 0` here, so the centered sums are NaN: the NaN
    # variance, skewness and kurtosis that the class docstring gives for an infinite value. This
    # silences only NumPy's warning for creating NaN; numba does not warn. The same in
    # `_chunk_image_stats`, and in `_lerp` of `_order_statistics.py`.
    with np.errstate(invalid="ignore"):
        delta = mean - np.repeat(merged.mean, sizes, axis=0)
        delta2 = delta * delta
        merged.m2 = np.add.reduceat(m2 + n * delta2, first, axis=0)
        if (m3 := gather("m3")) is None:
            return merged
        merged.m3 = np.add.reduceat(m3 + 3 * delta * m2 + n * delta2 * delta, first, axis=0)
        if (m4 := gather("m4")) is None:
            return merged
        merged.m4 = np.add.reduceat(m4 + 4 * delta * m3 + 6 * delta2 * m2 + n * delta2 * delta2, first, axis=0)
    return merged


@numba.njit(nogil=True, cache=True)
def _merge_sums_kernel(
    rows,
    counts,
    weights,
    mean,
    minimum,
    maximum,
    coordinate_sum,
    out_counts,
    out_valid,
    out_total,
    out_min,
    out_max,
    out_coordinates,
):  # pragma: no cover (compiled)
    # pass 1 of _merge_numba for one partial: add its counts, valid counts, weighted means and
    # coordinate sums at its output rows `rows`, and update the minimum and maximum. `weights` holds
    # the valid counts per channel, or the pixel counts in one column where they are equal. Fields
    # that were not requested, and `out_valid` where no partial stores valid counts, have zero
    # columns. NaN in the extremes is left out, as in np.fmin; the kernels put none there.
    per_channel = weights.shape[1] > 1
    for r in range(rows.size):
        t = rows[r]
        out_counts[t] += counts[r]
        for j in range(out_valid.shape[1]):
            out_valid[t, j] += weights[r, j if per_channel else 0]
        for j in range(mean.shape[1]):
            out_total[t, j] += weights[r, j if per_channel else 0] * mean[r, j]
        for j in range(minimum.shape[1]):
            v = minimum[r, j]
            if v < out_min[t, j]:
                out_min[t, j] = v
        for j in range(maximum.shape[1]):
            v = maximum[r, j]
            if v > out_max[t, j]:
                out_max[t, j] = v
        for j in range(coordinate_sum.shape[1]):
            out_coordinates[t, j] += coordinate_sum[r, j]


@numba.njit(nogil=True, cache=True)
def _merge_centered_kernel(rows, weights, mean, m2, m3, m4, merged_mean, out_m2, out_m3, out_m4):  # pragma: no cover
    # pass 2 of _merge_numba for one partial: the binomial combination of the module docstring,
    # around the merged mean, with `weights` as in _merge_sums_kernel. Moments above the requested
    # order have zero columns.
    per_channel = weights.shape[1] > 1
    do_m3 = m3.shape[1] > 0
    do_m4 = m4.shape[1] > 0
    for r in range(rows.size):
        t = rows[r]
        for j in range(m2.shape[1]):
            n = weights[r, j if per_channel else 0]
            d = mean[r, j] - merged_mean[t, j]
            d2 = d * d
            out_m2[t, j] += m2[r, j] + n * d2
            if do_m3:
                out_m3[t, j] += m3[r, j] + 3 * d * m2[r, j] + n * d2 * d
            if do_m4:
                out_m4[t, j] += m4[r, j] + 4 * d * m3[r, j] + 6 * d2 * m2[r, j] + n * d2 * d2


def _merge_numba(*partials: _Partial) -> _Partial:
    """Same result as :func:`_merge` up to rounding, accumulated in place by compiled loops.

    Only the labels are sorted. The values of every partial are added straight into the output
    arrays, so no sorted copies of the inputs and no temporaries of the output size are made.
    """
    first = partials[0]
    if len(partials) == 1:
        return first
    labels = np.unique(np.concatenate([p.labels for p in partials]))
    rows = [np.searchsorted(labels, p.labels) for p in partials]  # output row of every input row

    def columns(p: _Partial, name: str) -> NDArray:
        value = getattr(p, name)
        return np.empty((p.labels.size, 0)) if value is None else value

    def output(name: str, fill: Callable[[np.dtype], float | int] = lambda dtype: 0) -> NDArray:
        value = getattr(first, name)
        if value is None:
            return np.empty((labels.size, 0))
        return np.full((labels.size, value.shape[1]), fill(value.dtype), dtype=value.dtype)

    def weights(p: _Partial) -> NDArray:
        return p.counts[:, None] if p.valid is None else p.valid

    counts = np.zeros(labels.size, dtype=first.counts.dtype)
    track_valid = any(p.valid is not None for p in partials)
    valid = np.zeros((labels.size, _n_channels(first) if track_valid else 0), dtype=np.int64)
    out = {
        "mean": output("mean"),  # weighted sums until divided by the total weights below
        "minimum": output("minimum", lambda dtype: _dtype_extremes(dtype)[1]),
        "maximum": output("maximum", lambda dtype: _dtype_extremes(dtype)[0]),
        "coordinate_sum": output("coordinate_sum"),
    }
    for p, r in zip(partials, rows, strict=True):
        _merge_sums_kernel(
            r,
            p.counts,
            weights(p),
            *(columns(p, name) for name in ("mean", "minimum", "maximum", "coordinate_sum")),
            counts,
            valid,
            *out.values(),
        )
    if first.mean is not None:
        # a label without values that are not NaN keeps mean 0
        total_weight = valid if track_valid else counts[:, None]
        np.divide(out["mean"], total_weight, out=out["mean"], where=total_weight > 0)
    if first.m2 is not None:
        out.update({name: output(name) for name in ("m2", "m3", "m4")})
        for p, r in zip(partials, rows, strict=True):
            _merge_centered_kernel(
                r,
                weights(p),
                p.mean,
                p.m2,
                columns(p, "m3"),
                columns(p, "m4"),
                out["mean"],
                out["m2"],
                out["m3"],
                out["m4"],
            )
    fields = {name: value for name, value in out.items() if getattr(first, name) is not None}
    return _Partial(labels, counts, valid=valid if track_valid else None, **fields)


def _tree_reduce(partials: list, split_every: int, merge: Callable[..., _Partial]):
    while len(partials) > 1:
        partials = [dask.delayed(merge)(*partials[i : i + split_every]) for i in range(0, len(partials), split_every)]
    return partials[0]

"""Shared by the aggregators of :mod:`harpy.aggregation`, to compute partial results per chunk and merge them.

`_group_labels` groups the pixels of a block of the mask by label, and `_tree_reduce` merges partial
results in a tree of Dask tasks.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import dask
import numba
import numpy as np
import pandas as pd
from numpy.typing import NDArray

_TABLE_BYTES_PER_ENTRY = 16  # four int32 counts, the second reused as the instance index
_TABLE_BYTES_PER_PIXEL = 8
_MIN_TABLE_BYTES = 8 << 20  # 8 MiB
_MAX_TABLE_PIXELS = (1 << 31) - 1  # the table counts in int32


def _use_lookup_table(span: int, n_pixels: int, dtype: np.dtype) -> bool:
    """
    Whether `_group_labels` groups the pixels of a block with a lookup table rather than a hash table.

    `_group_labels` finds the labels present in a block of the mask, their pixel counts, and the instance
    index of the label of each pixel. There are two ways to do that::

        lookup table   one count and one instance index per id from the smallest to the largest label:
                       `span` entries of 16 bytes, read as table[label - smallest label]. On blocks of
                       1024 x 1024 to 4096 x 4096 pixels with the numba engine, 2.3x as fast as
                       pd.factorize for a small label range, 1.6x on 8 threads; with the numpy engine
                       1.2 to 1.3x.
        pd.factorize   a hash table of the labels present: its memory and time do not depend on `span`.

    The lookup table is used, unless::

        the mask is uint64                    the table computes with int64 ids, where ids of 2**63 and
                                              more wrap
        n_pixels >= 2**31                     the table counts in int32, as `_lookup_group_kernel` says
        span * 16 bytes                       the table would be large: more bytes than 8 times the
          > max(8 * n_pixels, 8 MiB)          number of pixels, and more than 8 MiB

    `n_pixels` is the number of pixels in the block. A table costs memory and time in proportion to `span`,
    and saves time on every pixel, so it only pays off when there are enough pixels to use it. The limit of
    8 bytes per pixel therefore grows with the block. At the limit, the table is as large as
    `instance_index`, so the grouping needs at most 16 bytes per pixel, never more than with pd.factorize,
    which needed 16 to 20 bytes per pixel in measurements; and the table is still 1.8x as fast with the
    numba engine, 1.2 to 1.5x on 8 threads, and 1.1 to 1.2x with the numpy engine. At 32 bytes per pixel,
    it was as fast as pd.factorize on one thread and 1.5x slower on 8. The 8 MiB floor always allows a
    cheap table, so that a small block can use one too; there it costs at most 0.5 ms more than
    pd.factorize::

        pixels         smallest, largest label   span        table      max(8 B * pixels, 8 MiB)   method
        600            0, 12                     13          208 B      8 MiB                      lookup table
        600            0, 5e6                    5_000_001   76 MiB     8 MiB                      pd.factorize
        256 x 256      0, 3e5                    300_001     4.6 MiB    8 MiB                      lookup table
        2048 x 2048    0, 2e6                    2_000_001   30.5 MiB   32 MiB                     lookup table
        2048 x 2048    0, 5e6                    5_000_001   76 MiB     32 MiB                     pd.factorize

    The table of the third row takes 73 bytes per pixel, which the 8 MiB floor allows. The fourth row is
    near the limit, the fifth beyond it.

    Only the smallest and the largest label set `span`, not how many labels the block holds: a 256 x 256
    chunk with background 0 and 50 cells numbered 299_951 to 300_000 needs a table of 300_001 entries, of
    which 51 are used.
    """
    if dtype.kind == "u" and dtype.itemsize == 8:
        return False
    if n_pixels > _MAX_TABLE_PIXELS:
        return False
    return span * _TABLE_BYTES_PER_ENTRY <= max(_TABLE_BYTES_PER_PIXEL * n_pixels, _MIN_TABLE_BYTES)


def _group_labels(mask_block: NDArray, engine: str = "numba") -> tuple[NDArray, NDArray[np.intp], NDArray[np.intp]]:
    """
    Group the pixels of a block of the mask by label, without sorting the pixels.

    Returns three arrays: `labels`, the labels present in the block, ascending, background 0
    included; `counts`, their pixel counts; and `instance_index`, one entry per pixel of the block
    in C order, the position of the pixel's label in `labels`. The per-chunk kernels add each pixel
    into the row `instance_index` gives, so an image block flattened in the same order needs no
    gather::

        mask_block       4  4  0  0
                         4  4  7  7
                         0  0  7  7
                         0  0  0  0

        flat             4  4  0  0   4  4  7  7   0  0  7  7   0  0  0  0     row by row

        labels           0  4  7                                               ascending
        counts           8  4  4
        instance_index   1  1  0  0   1  1  2  2   0  0  2  2   0  0  0  0     labels[instance_index] == flat

    No pixel is dropped: the background and the pixels of instances that continue in other chunks
    get an instance index too. Two methods give these arrays, chosen by `_use_lookup_table`: a
    lookup table over the label range of the block, filled in two passes over the pixels (by
    `_lookup_group_kernel` with the numba engine, which releases the GIL), or `pd.factorize` when
    that range is too large for the block or the mask is uint64 (its instance indices counted by
    `_count_kernel` with the numba engine). Step 1 of the walkthrough in
    `docs/development/moments.md` draws the lookup table for this block.
    """
    flat = mask_block.reshape(-1)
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
        return (present + low).astype(mask_block.dtype), counts[present], lookup[relative]
    # sort=True orders the labels, and their instance indices, as the lookup table does
    instance_index, labels = pd.factorize(flat, sort=True)
    if engine == "numba":
        return labels, _count_kernel(instance_index, labels.size), instance_index
    return labels, np.bincount(instance_index, minlength=labels.size), instance_index


@numba.njit(nogil=True, cache=True)
def _lookup_group_kernel(flat, low, span):  # pragma: no cover (compiled)
    # Same result as the np.bincount path of _group_labels, without holding the GIL. Three loops:
    #
    #   1. over the pixels   count the pixels of every id, in four copies of the counts (below)
    #   2. over the ids      add the copies up, and number the ids with a count above 0 in `lookup`
    #   3. over the pixels   instance_index[i] = lookup[flat[i] - low]
    #
    # Why four copies. `counts[id] += 1` reads a counter, adds 1 and writes it back. When one of the
    # few pixels just before used the same counter, the read has to wait for that increment to
    # finish, so those pixels are counted one at a time; pixels with different counters are counted
    # in parallel. In a mask, most pixels have the label of the pixel before them, inside an instance
    # or in the background, so with one array of counts this loop is about 4 times slower than on the
    # same pixels in random order. Pixel i is counted in row i % 4 of `table` instead, each row a copy
    # of the counts, so that four consecutive pixels never use the same counter, even inside a run of
    # one label. Loop 2 adds the rows up into row 0:
    #
    #   pixel i    0  1  2  3  4  5  6  7  8
    #   flat       4  4  4  4  4  4  7  7  7
    #   row i % 4  0  1  2  3  0  1  2  3  0    (pixel 8 goes through the remainder loop, into row 0)
    #
    #                   id 4   id 7
    #   row 0              2      1     pixels 0, 4, 8
    #   row 1              2      0     pixels 1, 5
    #   row 2              1      1     pixels 2, 6
    #   row 3              1      1     pixels 3, 7
    #                   -----  -----
    #   sum, in row 0      6      3     six 4s and three 7s
    #
    # The gain depends on how often a pixel repeats a recent label: large for large instances and
    # background, small for pixel clusters, whose labels change at almost every pixel. Counting once
    # per run of equal labels was rejected: its branch per pixel is slow when runs are short.
    #
    # Memory: the counts are int32, so `_use_lookup_table` allows the table only for blocks of fewer
    # than 2**31 pixels. Loop 2 reuses row 1 as `lookup`, so the table takes 4 x 4 bytes per id.
    table = np.zeros((4, span), dtype=np.int32)
    n_full = flat.size - flat.size % 4
    for i in range(0, n_full, 4):
        table[0, flat[i] - low] += 1
        table[1, flat[i + 1] - low] += 1
        table[2, flat[i + 2] - low] += 1
        table[3, flat[i + 3] - low] += 1
    for i in range(n_full, flat.size):
        table[0, flat[i] - low] += 1
    counts = table[0]
    lookup = table[1]
    k = 0
    for j in range(span):
        counts[j] += table[1, j] + table[2, j] + table[3, j]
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


@numba.njit(nogil=True, cache=True)
def _count_kernel(instance_index, n):  # pragma: no cover (compiled)
    # np.bincount(instance_index, minlength=n) without holding the GIL, for the pd.factorize path of
    # _group_labels. Pixel i is counted in row i % 4 of `table`, as in loop 1 of _lookup_group_kernel,
    # whose comment says why. The counts are int64, as this path also takes blocks of 2**31 pixels or
    # more; `table` takes 4 x 8 bytes per label present.
    table = np.zeros((4, n), dtype=np.int64)
    n_full = instance_index.size - instance_index.size % 4
    for i in range(0, n_full, 4):
        table[0, instance_index[i]] += 1
        table[1, instance_index[i + 1]] += 1
        table[2, instance_index[i + 2]] += 1
        table[3, instance_index[i + 3]] += 1
    for i in range(n_full, instance_index.size):
        table[0, instance_index[i]] += 1
    counts = np.empty(n, dtype=np.int64)
    for j in range(n):
        counts[j] = table[0, j] + table[1, j] + table[2, j] + table[3, j]
    return counts


def _tree_reduce(partials: list, split_every: int, merge: Callable[..., Any]):
    while len(partials) > 1:
        partials = [dask.delayed(merge)(*partials[i : i + split_every]) for i in range(0, len(partials), split_every)]
    return partials[0]

"""An encoding of numbers as unsigned integers in the same order, for counting them by their bits."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def encode(values: NDArray) -> NDArray[np.unsignedinteger]:
    """
    Encode `values` as unsigned integers of the same width, in the order of the values; NaN gets the largest.

    A signed integer gets its sign bit flipped. A float has its sign bit set when it is positive, and
    all its bits flipped when it is negative, whose bits alone ascend away from 0. The same encoding as
    `_to_sortable_uint32` of `harpy.aggregation.distribution._order_statistics`, at the width of the
    dtype instead of at 32 bits. The codes have the byte order of the machine, whatever that of `values`::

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

"""What NaN pixels do to the per-instance statistics of :class:`MomentAggregator` and :class:`DistributionAggregator`."""

from __future__ import annotations

from typing import Literal

import numpy as np
from loguru import logger as log
from numpy.typing import NDArray

NanPolicy = Literal["propagate", "omit", "raise"]
NAN_POLICIES = ("propagate", "omit", "raise")
_MAX_LISTED = 5  # channels and instance ids named in a message


def check_nan_policy(nan_policy: str) -> None:
    """Raise if `nan_policy` is not one of :data:`NAN_POLICIES`."""
    if nan_policy not in NAN_POLICIES:
        raise ValueError(
            f"'nan_policy' is {nan_policy!r}; choose 'propagate' (NaN statistics for an instance with NaN pixels), "
            "'omit' (statistics over the pixels that are not NaN) or 'raise' (an error for NaN pixels)."
        )


def report_nan_pixels(
    has_nan: NDArray[np.bool_],
    ids: NDArray,
    nan_policy: str,
    statistics: str,
    channel_offset: int = 0,
) -> None:
    """
    Log which instances have NaN pixels, or raise for ``nan_policy="raise"``.

    `has_nan` has shape ``(instances, channels)`` and marks, per instance of `ids` and channel, whether the
    instance has NaN pixels in that channel. The caller leaves out the background. Channels are named by
    their position along the image's ``c`` axis, which is `channel_offset` for the first column. `statistics`
    names what the policy applies to, such as ``"moment statistics"``.
    """
    rows = has_nan.any(axis=1)
    if not rows.any():
        return
    per_channel = has_nan.sum(axis=0)
    channels = np.flatnonzero(per_channel)
    listed = ", ".join(f"{channel_offset + c}: {per_channel[c]}" for c in channels[:_MAX_LISTED])
    if channels.size > _MAX_LISTED:
        listed += f", ... ({channels.size} channels)"
    found = (
        f"{int(rows.sum())} instances have NaN pixels (instances per channel, by position along 'c': {listed}), "
        f"e.g. ids {np.asarray(ids)[rows][:_MAX_LISTED].tolist()}."
    )
    if nan_policy == "raise":
        raise ValueError(
            f"{found} nan_policy='raise' allows no NaN pixels in an instance. Pass nan_policy='propagate' to give "
            f"their {statistics} in those channels NaN, or nan_policy='omit' to compute them over the pixels that "
            "are not NaN."
        )
    if nan_policy == "propagate":
        log.warning(
            f"{found} Their {statistics} in those channels are NaN. Pass nan_policy='omit' to compute them over the "
            "pixels that are not NaN."
        )
    else:
        log.info(f"{found} Their {statistics} in those channels leave those pixels out (nan_policy='omit').")

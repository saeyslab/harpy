"""Names of the distribution statistics that the `hp.tb` functions accept, and their computation.

Users request them by name: ``"median"``, ``"iqr"``, ``"mad"``, and ``"q<value>"`` for a quantile,
for example ``"q0.1"``. :class:`harpy.aggregation.DistributionAggregator` takes the quantiles apart
from the other names, as ``"quantiles"`` with a parameter `q`; this module translates.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

import pandas as pd

from harpy.aggregation._nan_policy import NanPolicy
from harpy.aggregation.distribution._aggregator import DistributionAggregator
from harpy.aggregation.distribution._order_statistics import _quantile_name

DISTRIBUTION_FEATURES = ("median", "iqr", "mad")
QUANTILE_RULE = "'q<value>' for a quantile, with <value> a decimal number from 0 to 1, for example 'q0.1'"
# digits with at most one decimal point: no sign, exponent or underscore, which float() would take
_QUANTILE_PATTERN = re.compile(r"q(\d+\.?\d*|\.\d+)", re.ASCII)


def canonical_distribution_feature(name: object) -> str | None:
    """
    The name under which the distribution statistic `name` is computed and stored, or `None` if it is not one.

    A quantile is stored under the shortest decimal that gives its value back: ``"q0.10"`` and
    ``"q.1"`` both become ``"q0.1"``.
    """
    if name in DISTRIBUTION_FEATURES:
        return name
    match = _QUANTILE_PATTERN.fullmatch(name) if isinstance(name, str) else None
    if match is None or float(match[1]) > 1:
        return None
    return _quantile_name(float(match[1]))


def compute_distribution_features(
    aggregator: DistributionAggregator, features: Sequence[str], nan_policy: NanPolicy
) -> dict[str, pd.DataFrame]:
    """
    Compute `features`, canonical names without duplicates, in one call of `aggregator`.

    Returns a DataFrame per feature, as :meth:`DistributionAggregator.aggregate_stats` does: one row
    per instance, background excluded, sorted by instance id, and one column per channel.
    """
    stats_funcs = [feature for feature in features if feature in DISTRIBUTION_FEATURES]
    quantiles = [float(feature.removeprefix("q")) for feature in features if feature not in DISTRIBUTION_FEATURES]
    if quantiles:
        stats_funcs.append("quantiles")
    return aggregator.aggregate_stats(stats_funcs=stats_funcs, q=quantiles or None, nan_policy=nan_policy)

"""Summary of one number over all rounds."""

from dataclasses import dataclass

import numpy as np

from quanttouchstone.indicators._checks import Floats
from quanttouchstone.metrics import MAX_SKIPPED


@dataclass(frozen=True)
class Distribution:
    """Percentiles. `p2_5` and `p97_5` are the ends of the 95% interval."""

    p2_5: float
    p5: float
    p25: float
    p50: float
    p75: float
    p95: float
    p97_5: float


def distribution(values: Floats, scale: float = 1.0) -> Distribution:
    levels = [0.025, 0.05, 0.25, 0.5, 0.75, 0.95, 0.975]
    return Distribution(*(float(value) for value in np.quantile(values, levels) * scale))


def sharpe_distribution(ratios: Floats, scale: float) -> Distribution | None:
    """Leaves out the rounds without a Sharpe ratio (NaN). None if they are more than 5%."""
    present = ratios[~np.isnan(ratios)]
    if len(ratios) - len(present) > MAX_SKIPPED * len(ratios):
        return None
    return distribution(present, scale)

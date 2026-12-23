"""Simulated markets where timing cannot make money (spec 07, section 6.4).

Two models: a geometric Brownian motion (GBM), and one whose volatility switches between a calm and
a turbulent state. The expected return is the same on every day, whatever happened before.
"""

import math
from datetime import date
from typing import Literal

import numpy as np
import pandas as pd

from quanttouchstone.indicators._checks import Floats, whole_number
from quanttouchstone.montecarlo._random import stream
from quanttouchstone.synthetic._prices import CALM, TURBULENT

__all__ = ["simulate_market"]

START_PRICE = 100.0
OVERNIGHT = 0.25  # share of the variance of a day between the close and the next open
WICK = 0.5  # size of the high and the low beyond the open and close, in daily volatilities


def simulate_market(
    model: Literal["gbm", "regime"],
    *,
    days: int,
    volatility: float,
    mean_return: float,
    periods_per_year: int,
    seed: int,
    start: date = date(2000, 1, 3),
) -> pd.DataFrame:
    """Daily `open`, `high`, `low`, `close` and `adj_close`, ready for `run_backtest`.

    `volatility` is the yearly standard deviation of the log returns. `mean_return` is the mu of
    spec 06, section 7: the expected simple return per year. No dividends, so `adj_close` is
    `close`. The days are Monday to Friday, or every day if `periods_per_year` is 365.
    """
    days = whole_number("days", days, minimum=2)
    periods = whole_number("periods_per_year", periods_per_year, minimum=1)
    seed = whole_number("seed", seed, minimum=0)
    if not (math.isfinite(volatility) and volatility > 0):
        raise ValueError(f"volatility must be a finite number above 0, got {volatility}")
    if not math.isfinite(mean_return):
        raise ValueError(f"mean_return must be a finite number, got {mean_return}")
    if model not in ("gbm", "regime"):
        raise ValueError(f"model must be gbm or regime, got {model!r}")

    random = stream(seed, f"{model}_market")
    daily = np.full(days, volatility / math.sqrt(periods))
    if model == "regime":
        daily *= _relative_volatility(random.random(days))

    # Independent steps, so the open tells nothing about the rest of the day.
    mean = mean_return / periods - daily**2 / 2
    normal = random.standard_normal((2, days))
    overnight = OVERNIGHT * mean + math.sqrt(OVERNIGHT) * daily * normal[0]
    intraday = (1 - OVERNIGHT) * mean + math.sqrt(1 - OVERNIGHT) * daily * normal[1]
    overnight[0] = 0  # the first open is the start price
    closes = START_PRICE * np.exp(np.cumsum(overnight + intraday))
    opens = closes * np.exp(-intraday)
    above, below = np.exp(WICK * daily * np.abs(random.standard_normal((2, days))))
    return pd.DataFrame(
        {
            "open": opens,
            "high": np.maximum(opens, closes) * above,
            "low": np.minimum(opens, closes) / below,
            "close": closes,
            "adj_close": closes,
        },
        index=pd.date_range(start, periods=days, freq="D" if periods == 365 else "B"),
    )


def _relative_volatility(draws: Floats) -> Floats:
    """Volatility of each day in the proportions of the demo data, with a mean square of 1.

    The first day has the long-run chance of each state, so a short market is not calmer.
    """
    (calm_stay, calm, _), (turbulent_stay, turbulent, _) = CALM, TURBULENT
    share = (1 - calm_stay) / ((1 - calm_stay) + (1 - turbulent_stay))  # of turbulent days
    states = np.zeros(len(draws), dtype=np.bool_)
    states[0] = draws[0] < share
    for t in range(1, len(draws)):
        stays = draws[t] < (turbulent_stay if states[t - 1] else calm_stay)
        states[t] = states[t - 1] == stays
    typical = math.sqrt(share * turbulent**2 + (1 - share) * calm**2)
    return np.where(states, turbulent, calm) / typical

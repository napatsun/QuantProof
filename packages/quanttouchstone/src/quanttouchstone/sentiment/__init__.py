"""QuantTouchstone Sentiment Score (spec 06, section 8): 0 = extreme fear, 100 = extreme greed.

The volatility part measures what the equity proxy has already done, not what anyone expects.
Do not compare the score with an index from another publisher.
"""

import math

import numpy as np
import numpy.typing as npt
import pandas as pd

from quanttouchstone.indicators._checks import (
    Floats,
    price_values,
    universe_values,
    whole_number,
)
from quanttouchstone.indicators._core import divide, exponential_average, moving_average

__all__ = ["COMPONENTS", "percentile_rank", "sentiment_band", "sentiment_score"]

COMPONENTS = ("volatility", "momentum", "breadth", "safe_haven")

RANK_WINDOW = 252
MIN_COMPONENTS = 3
TRADING_DAYS = 252
VOLATILITY_START = 20  # log returns in the first variance
VOLATILITY_DECAY = 0.94
VOLATILITY_AVERAGE = 50
MOMENTUM_AVERAGE = 125
BREADTH_AVERAGE = 50
SAFE_HAVEN_DAYS = 20

# Numbers this close are equal: the difference is floating point noise, not a price move.
TOLERANCE = 1e-12

# The highest whole score in each band.
BANDS = (
    (24, "extreme_fear"),
    (44, "fear"),
    (55, "neutral"),
    (75, "greed"),
    (100, "extreme_greed"),
)


def sentiment_score(
    equity_close: pd.Series, bond_close: pd.Series, universe_close: pd.DataFrame
) -> pd.DataFrame:
    """Daily score from closes of an equity proxy, a bond proxy and a universe of stocks.

    `universe_close` has one column for each stock. A stock may be empty on any day: it
    does not count in the breadth of that day, and its EMA50 uses only the days with a price.
    A missing proxy price is an error, and all three inputs must have the same index.

    Columns of the result:
    - `score`: mean of the available components, NaN with fewer than 3 of the 4
    - `band`: see `sentiment_band`, missing when the score is
    - `volatility`, `momentum`, `breadth`, `safe_haven`: component scores from 0 to 100, where
      higher always means greed (volatility is already reversed)
    - `components_used`: how many of the 4 components have a value on that day
    - `breadth_stocks`: how many stocks the breadth of that day counts
    """
    equity = price_values("equity_close", equity_close)
    bond = price_values("bond_close", bond_close)
    universe = universe_values("universe_close", universe_close)
    index = equity_close.index
    for name, other in (("bond_close", bond_close), ("universe_close", universe_close)):
        if not index.equals(other.index):
            raise ValueError(f"{name} must have the same index as equity_close")

    breadth, breadth_stocks = _breadth(universe)
    components = pd.DataFrame(
        {
            "volatility": 100 - _rank(_relative_volatility(equity), RANK_WINDOW),
            "momentum": _rank(equity / moving_average(equity, MOMENTUM_AVERAGE) - 1, RANK_WINDOW),
            "breadth": _rank(breadth, RANK_WINDOW),
            "safe_haven": _rank(
                _return_over(equity, SAFE_HAVEN_DAYS) - _return_over(bond, SAFE_HAVEN_DAYS),
                RANK_WINDOW,
            ),
        },
        index=index,
    )
    used = components.notna().sum(axis=1)
    score = components.mean(axis=1).where(used >= MIN_COMPONENTS)
    bands = [None if math.isnan(value) else sentiment_band(value) for value in score]

    result = components.copy()
    result.insert(0, "score", score)
    result.insert(1, "band", pd.Series(bands, index=index, dtype="str"))
    result["components_used"] = used
    result["breadth_stocks"] = breadth_stocks
    return result


def sentiment_band(score: float) -> str:
    """Band of a score, after rounding to a whole number with halves going up (44.5 is 45)."""
    if not 0 <= score <= 100:
        raise ValueError(f"score must be from 0 to 100, got {score}")
    whole = math.floor(score)
    if score - whole >= 0.5:
        whole += 1
    return next(band for highest, band in BANDS if whole <= highest)


def percentile_rank(values: pd.Series, window: int = RANK_WINDOW) -> pd.Series:
    """Rank of each value among the last `window` values that exist, itself included.

    100 * (number below + 0.5 * number equal, itself included) / window. Empty rows are skipped:
    they have no rank themselves and do not use up a place in the window. NaN until `window`
    values exist. Values within 1e-12 count as equal, so this suits ratios and percentages, not
    numbers that are all tiny.
    """
    window = whole_number("window", window, minimum=1)
    ranks = _rank(values.to_numpy(dtype=np.float64, na_value=np.nan), window)
    return pd.Series(ranks, index=values.index, name=values.name)


def _rank(values: Floats, window: int) -> Floats:
    out = np.full(len(values), np.nan)
    rows = np.flatnonzero(~np.isnan(values))
    if len(rows) >= window:
        windows = np.lib.stride_tricks.sliding_window_view(values[rows], window)
        difference = windows - windows[:, -1:]
        below = (difference < -TOLERANCE).sum(axis=1)
        equal = (np.abs(difference) <= TOLERANCE).sum(axis=1)
        out[rows[window - 1 :]] = 100 * (below + 0.5 * equal) / window
    return out


def _relative_volatility(prices: Floats) -> Floats:
    """v / SMA50(v), where v is the annualised EWMA volatility of log returns, in percent."""
    variance = np.full(len(prices), np.nan)
    if len(prices) > VOLATILITY_START:
        returns = np.log(prices[1:] / prices[:-1])  # returns[i] belongs to row i + 1
        first = returns[:VOLATILITY_START]
        current = float((first - first[0]).var(ddof=1))
        variance[VOLATILITY_START] = current
        for t in range(VOLATILITY_START + 1, len(prices)):
            latest = float(returns[t - 1])
            current = VOLATILITY_DECAY * current + (1 - VOLATILITY_DECAY) * latest**2
            variance[t] = current
    volatility = 100 * math.sqrt(TRADING_DAYS) * np.sqrt(variance)
    return divide(volatility, moving_average(volatility, VOLATILITY_AVERAGE))


def _breadth(universe: Floats) -> tuple[Floats, npt.NDArray[np.int64]]:
    """Percent of stocks above their EMA50, and the number of stocks counted, for each day.

    A stock counts on the days when it has both a price and an EMA50.
    """
    above = np.zeros(len(universe))
    counted = np.zeros(len(universe), dtype=np.int64)
    for prices in universe.T:
        priced = ~np.isnan(prices)
        average = np.full(len(prices), np.nan)
        average[priced] = exponential_average(prices[priced], BREADTH_AVERAGE)
        counted += ~np.isnan(average)
        above += prices > average * (1 + TOLERANCE)  # NaN compares as False
    return 100 * divide(above, counted.astype(np.float64)), counted


def _return_over(prices: Floats, days: int) -> Floats:
    out = np.full(len(prices), np.nan)
    out[days:] = prices[days:] / prices[:-days] - 1
    return out

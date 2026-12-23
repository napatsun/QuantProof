"""Return and risk metrics (spec 06, section 3).

Every function takes the simple return of each period and leaves its input alone. The caller always
gives the periods per year (`periods_per_year`: 252 for stocks, 365 for BTC alone) and, where a
metric needs it, the yearly risk-free rate (`rf`: 0.02 is 2%). There is no default for `rf`.

None means that the metric is not defined: fewer than 60 returns (except `max_drawdown`) or a zero
denominator. A missing input raises an error with its position: it is never filled.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from quanttouchstone.indicators._checks import Floats, finite_values, whole_number
from quanttouchstone.montecarlo import mean_block_length, stationary_bootstrap

__all__ = [
    "SharpeInterval",
    "cagr",
    "calmar",
    "conditional_value_at_risk",
    "excess_returns",
    "max_drawdown",
    "sharpe",
    "sharpe_interval",
    "sortino",
    "value_at_risk",
    "volatility",
]

MIN_RETURNS = 60
TAIL = 0.05  # the worst 5% of the periods, for VaR and CVaR
ROUNDING = 1e-14  # a deviation up to this size is a rounding error of equal numbers
MAX_SKIPPED = 0.05  # share of bootstrap rounds that may have no Sharpe ratio


@dataclass(frozen=True)
class SharpeInterval:
    """95% confidence interval of the yearly Sharpe ratio. `low` and `high` may both be None."""

    low: float | None
    high: float | None
    rounds_used: int
    """Rounds that had a Sharpe ratio. The others are left out of the interval."""
    rounds: int


def cagr(returns: pd.Series, *, periods_per_year: int) -> float | None:
    """Growth per year. It is -1 after a loss of everything."""
    periods = whole_number("periods_per_year", periods_per_year, minimum=1)
    values = _return_values(returns)
    if len(values) < MIN_RETURNS:
        return None
    return float(_equity(values)[-1] ** (periods / len(values)) - 1)


def volatility(returns: pd.Series, *, periods_per_year: int) -> float | None:
    """Sample standard deviation of the returns, per year."""
    periods = whole_number("periods_per_year", periods_per_year, minimum=1)
    values = _return_values(returns)
    if len(values) < MIN_RETURNS:
        return None
    return float(_deviation(values) * np.sqrt(periods))


def excess_returns(
    returns: pd.Series,
    *,
    rf: float | pd.Series,
    periods_per_year: int,
    weights: pd.Series | None = None,
) -> pd.Series:
    """Return minus the risk-free rate of the part that is invested.

    `rf` is a yearly rate, or a series of yearly rates with the index of `returns`.

    `weights` is for a strategy: row t holds w_{t-1}, the weight held on the way into period t. The
    caller shifts it. Cash is taken to earn `rf`, so it adds nothing. Leave it out for an asset
    that is held all the time. A pair uses the net weight of its two legs, which may be negative.
    """
    periods = whole_number("periods_per_year", periods_per_year, minimum=1)
    values = _return_values(returns)
    free = (1 + _yearly_rates(rf, returns.index)) ** (1 / periods) - 1
    if weights is not None:
        held = finite_values("weights", weights)
        _same_index("weights", weights.index, returns.index)
        free = held * free
    return pd.Series(values - free, index=returns.index, name="excess_return")


def sharpe(
    returns: pd.Series,
    *,
    rf: float | pd.Series,
    periods_per_year: int,
    weights: pd.Series | None = None,
) -> float | None:
    """Mean excess return over its standard deviation, per year. See `excess_returns`."""
    excess = _excess_values(returns, rf, periods_per_year, weights)
    if len(excess) < MIN_RETURNS:
        return None
    ratio = float(_sharpe_ratios(excess))
    return None if np.isnan(ratio) else ratio * float(np.sqrt(periods_per_year))


def sharpe_interval(
    returns: pd.Series,
    *,
    rf: float | pd.Series,
    periods_per_year: int,
    seed: int,
    weights: pd.Series | None = None,
    rounds: int = 10_000,
) -> SharpeInterval:
    """Percentile interval from a stationary block bootstrap of the excess returns.

    A round whose returns are all equal has no Sharpe ratio and is skipped. If that happens to more
    than 5% of the rounds, there is no interval.
    """
    rounds = whole_number("rounds", rounds, minimum=1)
    seed = whole_number("seed", seed, minimum=0)
    excess = _excess_values(returns, rf, periods_per_year, weights)
    if len(excess) < MIN_RETURNS or _deviation(excess) == 0:
        return SharpeInterval(low=None, high=None, rounds_used=0, rounds=rounds)

    samples = stationary_bootstrap(len(excess), mean_block_length(excess), seed=seed, rounds=rounds)
    ratios = np.concatenate([_sharpe_ratios(excess[rows]) for rows in samples])
    ratios = ratios[~np.isnan(ratios)]
    if rounds - len(ratios) > MAX_SKIPPED * rounds:
        return SharpeInterval(low=None, high=None, rounds_used=len(ratios), rounds=rounds)
    low, high = np.quantile(ratios, [0.025, 0.975]) * np.sqrt(periods_per_year)
    return SharpeInterval(low=float(low), high=float(high), rounds_used=len(ratios), rounds=rounds)


def sortino(
    returns: pd.Series,
    *,
    rf: float | pd.Series,
    periods_per_year: int,
    weights: pd.Series | None = None,
) -> float | None:
    """Like `sharpe`, but only excess returns below 0 count as risk. None if there are none."""
    excess = _excess_values(returns, rf, periods_per_year, weights)
    if len(excess) < MIN_RETURNS:
        return None
    downside = float(np.sqrt(np.mean(np.minimum(excess, 0) ** 2)))
    if downside <= ROUNDING:
        return None
    return float(excess.mean() / downside * np.sqrt(periods_per_year))


def max_drawdown(returns: pd.Series) -> float:
    """Largest fall from an earlier high, from -1 to 0. The starting value counts as a high.

    The only metric that is also defined for fewer than 60 returns.
    """
    equity = _equity(_return_values(returns))
    return float((equity / np.maximum.accumulate(equity) - 1).min())


def calmar(returns: pd.Series, *, periods_per_year: int) -> float | None:
    """CAGR over the size of the maximum drawdown. None if there is no drawdown."""
    growth = cagr(returns, periods_per_year=periods_per_year)
    drawdown = max_drawdown(returns)
    if growth is None or drawdown == 0:
        return None
    return -growth / drawdown


def value_at_risk(returns: pd.Series) -> float | None:
    """Historical 95% VaR of one period, as a positive loss. 0 if the 5% quantile is a gain."""
    values = _return_values(returns)
    if len(values) < MIN_RETURNS:
        return None
    return max(0.0, -float(np.quantile(values, TAIL)))


def conditional_value_at_risk(returns: pd.Series) -> float | None:
    """Mean loss of the periods at or below the 5% quantile. Never less than the VaR."""
    values = _return_values(returns)
    if len(values) < MIN_RETURNS:
        return None
    limit = float(np.quantile(values, TAIL))
    loss = -float(values[values <= limit].mean())
    return max(0.0, -limit, loss)  # -limit: the mean of equal numbers can round to just below them


def _return_values(returns: pd.Series) -> Floats:
    values = finite_values("returns", returns)
    if (values < -1).any():
        row = int(np.argmax(values < -1))
        raise ValueError(f"returns must be -1 or more, got {values[row]} at row {row}")
    return values


def _yearly_rates(rf: float | pd.Series, index: pd.Index) -> Floats:
    if isinstance(rf, pd.Series):
        rates = finite_values("rf", rf)
        _same_index("rf", rf.index, index)
    elif rf is None:
        raise TypeError("rf is required: there is no default and 0 does not stand in for it")
    else:
        rates = np.full(len(index), float(rf))
    if not (np.isfinite(rates) & (rates > -1)).all():
        raise ValueError("rf must be a finite yearly rate above -1")
    return rates


def _same_index(name: str, index: pd.Index, expected: pd.Index) -> None:
    if not index.equals(expected):
        raise ValueError(f"{name} must have the same index as returns")


def _excess_values(
    returns: pd.Series, rf: float | pd.Series, periods_per_year: int, weights: pd.Series | None
) -> Floats:
    excess = excess_returns(returns, rf=rf, periods_per_year=periods_per_year, weights=weights)
    values: Floats = excess.to_numpy()
    return values


def _equity(returns: Floats) -> Floats:
    """Value over time, from V_0 = 1."""
    return np.concatenate(([1.0], np.cumprod(1 + returns)))


def _deviation(values: Floats) -> Floats:
    """Sample standard deviation along the last axis, where a rounding error counts as 0."""
    deviation = np.asarray(values.std(axis=-1, ddof=1))
    return np.where(deviation <= ROUNDING, 0.0, deviation)


def _sharpe_ratios(excess: Floats) -> Floats:
    """Sharpe ratio per period along the last axis. NaN where the standard deviation is 0."""
    deviation = _deviation(excess)
    ratios = np.full(deviation.shape, np.nan)
    np.divide(excess.mean(axis=-1), deviation, out=ratios, where=deviation != 0)
    return ratios

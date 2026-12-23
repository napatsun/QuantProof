"""Possible future prices of one asset under stated assumptions (spec 07, section 6.5).

Two models with the same expected return: a geometric Brownian motion (GBM, spec 06, section 7),
and a block bootstrap of the past returns, which keeps their large moves. Neither is a forecast.
"""

import math
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import date
from typing import Literal

import numpy as np
import pandas as pd

from quanttouchstone.backtest import BacktestError
from quanttouchstone.indicators._checks import Floats, price_values, whole_number
from quanttouchstone.metrics import _deviation
from quanttouchstone.montecarlo import mean_block_length, stationary_bootstrap
from quanttouchstone.montecarlo._bootstrap import CHUNK
from quanttouchstone.montecarlo._random import stream

__all__ = ["NORMAL_KURTOSIS", "PriceModel", "PriceSimulation", "simulate_prices"]

HORIZON = (5, 252)  # days
LOOKBACK = (252, 2_520)  # days with a return
LEVELS = {"p5": 0.05, "p25": 0.25, "p50": 0.5, "p75": 0.75, "p95": 0.95}
NORMAL_KURTOSIS = 3.0


@dataclass(frozen=True)
class PriceModel:
    fan: pd.DataFrame
    """Percentiles of the price: columns `p5` to `p95`, one row for each day. Day 0 is the start."""
    close_above_probability: float | None
    """Share of the rounds that end above the target. None without a target."""
    touch_probability: float | None
    """Share of the rounds with a close at or beyond the target after day 0. None without one."""


@dataclass(frozen=True)
class PriceSimulation:
    gbm: PriceModel
    bootstrap: PriceModel
    start_price: float
    """The last `close`, not adjusted for dividends."""
    target_price: float | None
    horizon_days: int
    mu_mode: Literal["rf", "historical", "custom"]
    mu: float
    """Expected simple return per year, the same in both models."""
    volatility: float
    """Standard deviation of the log returns per year."""
    first_day: date
    """Day of the first price used. The first return is that of the day after it."""
    last_day: date
    lookback_days: int
    """Days with a return that were used. Fewer than asked for if the history is shorter."""
    block_length: float
    kurtosis: float | None
    """Of the past log returns, to compare with `normal_kurtosis`. None if they do not vary."""
    normal_kurtosis: float
    """That of the GBM."""
    seed: int
    rounds: int
    note: Literal["SIMULATION_NOT_FORECAST"]
    """Code of the text that must always be next to the chart."""


def simulate_prices(
    prices: pd.DataFrame,
    *,
    periods_per_year: int,
    seed: int,
    mu: Literal["rf", "historical"] | float = "rf",
    rf: float | None = None,
    horizon_days: int = 63,
    lookback_days: int = 756,
    target_price: float | None = None,
    rounds: int = 10_000,
) -> PriceSimulation:
    """Simulate the closes of the next `horizon_days` days.

    `prices` needs `close` and `adj_close`. `mu` is the expected return per year: `rf` takes the
    yearly rate `rf`, which has no default, `historical` that of the past, and a number is used as
    it is. Bad input raises an error. Under 252 days with a return raise INSUFFICIENT_DATA.
    """
    periods = whole_number("periods_per_year", periods_per_year, minimum=1)
    seed = whole_number("seed", seed, minimum=0)
    rounds = whole_number("rounds", rounds, minimum=1)
    horizon = _in_range("horizon_days", horizon_days, HORIZON)
    lookback = _in_range("lookback_days", lookback_days, LOOKBACK)
    given = _given_mu(mu, rf)

    used = prices.iloc[-(lookback + 1) :]
    returns = np.diff(np.log(price_values("adj_close", used["adj_close"])))
    if len(returns) < LOOKBACK[0]:
        raise BacktestError(
            "INSUFFICIENT_DATA",
            f"needs at least {LOOKBACK[0]} days with a return, got {len(returns)}",
        )
    start = float(price_values("close", used["close"])[-1])
    _check_target(target_price, start)

    deviation = float(_deviation(returns))
    if not deviation:
        # Without the rounding errors, which would set the block length and differ by machine.
        returns = np.full(len(returns), returns.mean())
    variance = deviation**2 * periods
    yearly = float(returns.mean()) * periods + variance / 2 if given is None else given
    drift = (yearly - variance / 2) / periods
    block_length = mean_block_length(returns)
    samples = stationary_bootstrap(len(returns), block_length, seed=seed, rounds=rounds)
    shifted = _with_mean(returns, drift)
    target = None if target_price is None else target_price / start
    return PriceSimulation(
        gbm=_summary(_gbm(drift, deviation, horizon, seed, rounds), start, target),
        # A history is never shorter than the horizon, so the first days of each round are enough.
        bootstrap=_summary((shifted[rows[:, :horizon]] for rows in samples), start, target),
        start_price=start,
        target_price=target_price,
        horizon_days=horizon,
        mu_mode=mu if isinstance(mu, str) else "custom",
        mu=yearly,
        volatility=math.sqrt(variance),
        first_day=used.index[0].date(),
        last_day=used.index[-1].date(),
        lookback_days=len(returns),
        block_length=block_length,
        kurtosis=_kurtosis(returns) if deviation else None,
        normal_kurtosis=NORMAL_KURTOSIS,
        seed=seed,
        rounds=rounds,
        note="SIMULATION_NOT_FORECAST",
    )


def _in_range(name: str, value: int, limits: tuple[int, int]) -> int:
    number = whole_number(name, value, minimum=limits[0])
    if number > limits[1]:
        raise ValueError(f"{name} must be at most {limits[1]}, got {number}")
    return number


def _given_mu(mu: str | float, rf: float | None) -> float | None:
    """The yearly return that the caller chose. None for `historical`."""
    if mu == "rf":
        if rf is None:
            raise BacktestError("RF_REQUIRED", "a risk-free rate is required: there is no default")
        return _yearly_return("rf", rf)
    if rf is not None:
        raise ValueError("rf is only for mu='rf'")
    if mu == "historical":
        return None
    if isinstance(mu, str):
        raise ValueError(f"mu must be rf, historical or a yearly return, got {mu!r}")
    return _yearly_return("mu", mu)


def _yearly_return(name: str, value: float) -> float:
    if not -1 <= value <= 1:
        raise ValueError(f"{name} must be a yearly return from -1 to 1, got {value}")
    return float(value)


def _check_target(target: float | None, start: float) -> None:
    if target is None:
        return
    if not (math.isfinite(target) and target > 0):
        raise ValueError(f"target_price must be a finite number above 0, got {target}")
    if target == start:
        raise ValueError(f"target_price must differ from the start price, {start}")


def _with_mean(returns: Floats, mean: float) -> Floats:
    """Move all returns by one constant, which keeps their deviation and shape."""
    return returns + (mean - returns.mean())


def _kurtosis(returns: Floats) -> float:
    """Fourth moment over the squared variance: 3 for a normal distribution."""
    squares = (returns - returns.mean()) ** 2
    return float(np.mean(squares**2) / np.mean(squares) ** 2)


def _gbm(drift: float, deviation: float, horizon: int, seed: int, rounds: int) -> Iterator[Floats]:
    """Daily log returns, one line for each round."""
    random = stream(seed, "price_gbm")
    for done in range(0, rounds, CHUNK):
        shape = (min(CHUNK, rounds - done), horizon)
        yield drift + deviation * random.standard_normal(shape)


def _summary(returns: Iterable[Floats], start: float, target: float | None) -> PriceModel:
    """`target` is relative to the start price."""
    # Price relative to the start: one line for each round, one column for each day after day 0.
    growth = np.concatenate([np.exp(np.cumsum(chunk, axis=1)) for chunk in returns])
    above = touched = None
    if target is not None:
        beyond = growth >= target if target > 1 else growth <= target
        above = float(np.mean(growth[:, -1] > target))
        touched = float(np.mean(beyond.any(axis=1)))
    quantiles = np.quantile(growth, list(LEVELS.values()), axis=0).T
    fan = pd.DataFrame(
        start * np.vstack([np.ones(len(LEVELS)), quantiles]),
        columns=list(LEVELS),
        index=pd.RangeIndex(growth.shape[1] + 1, name="day"),
    )
    return PriceModel(fan=fan, close_above_probability=above, touch_probability=touched)

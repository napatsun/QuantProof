"""Block bootstrap of the Sharpe ratio, CAGR and maximum drawdown (spec 07, section 6.1)."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from quanttouchstone.indicators._checks import Floats, finite_values, whole_number
from quanttouchstone.metrics import MIN_RETURNS, _return_values, _sharpe_ratios
from quanttouchstone.montecarlo import mean_block_length, stationary_bootstrap
from quanttouchstone.montecarlo._distribution import (
    Distribution,
    distribution,
    sharpe_distribution,
)

__all__ = ["Bootstrap", "Distribution", "bootstrap"]


@dataclass(frozen=True)
class Bootstrap:
    sharpe: Distribution | None
    """Per year. Its 95% interval is that of `metrics.sharpe_interval` for the same seed."""
    cagr: Distribution | None
    """None for fewer than 60 returns, like the Sharpe ratio."""
    max_drawdown: Distribution
    drawdown_level: float
    drawdown_probability: float
    """Share of all rounds with a drawdown worse than `drawdown_level`."""
    block_length: float
    sharpe_rounds: int
    """Rounds that had a Sharpe ratio. The other numbers use all rounds."""
    rounds: int


def bootstrap(
    returns: pd.Series,
    excess_returns: pd.Series,
    *,
    periods_per_year: int,
    seed: int,
    rounds: int = 10_000,
    drawdown_level: float = -0.20,
) -> Bootstrap:
    """Resample the days of a backtest in blocks.

    `returns` and `excess_returns` are those of a `Backtest`. Each round takes the same days from
    both. The block length comes from the excess returns, as in `metrics.sharpe_interval`.
    """
    periods = whole_number("periods_per_year", periods_per_year, minimum=1)
    rounds = whole_number("rounds", rounds, minimum=1)
    seed = whole_number("seed", seed, minimum=0)
    if not -1 < drawdown_level < 0:
        raise ValueError(f"drawdown_level must be between -1 and 0, got {drawdown_level}")
    values = _return_values(returns)
    excess = finite_values("excess_returns", excess_returns)
    if not excess_returns.index.equals(returns.index):
        raise ValueError("excess_returns must have the same index as returns")
    if not len(values):
        raise ValueError("returns must have at least 1 row")

    block_length = mean_block_length(excess)
    enough = len(values) >= MIN_RETURNS
    ratios, growths, drawdowns = [], [], []
    for rows in stationary_bootstrap(len(values), block_length, seed=seed, rounds=rounds):
        if enough:
            ratios.append(_sharpe_ratios(excess[rows]))
        growth, drawdown = _growth_and_drawdown(values[rows])
        growths.append(growth)
        drawdowns.append(drawdown)

    sharpes = np.concatenate(ratios) if enough else np.full(rounds, np.nan)
    falls = np.concatenate(drawdowns)
    yearly = np.concatenate(growths) ** (periods / len(values)) - 1 if enough else None
    return Bootstrap(
        sharpe=sharpe_distribution(sharpes, periods**0.5),
        cagr=None if yearly is None else distribution(yearly),
        max_drawdown=distribution(falls),
        drawdown_level=drawdown_level,
        drawdown_probability=float(np.mean(falls < drawdown_level)),
        block_length=block_length,
        sharpe_rounds=int(np.sum(~np.isnan(sharpes))),
        rounds=rounds,
    )


def _growth_and_drawdown(returns: Floats) -> tuple[Floats, Floats]:
    """Final value and maximum drawdown of each line, from a starting value of 1."""
    equity = np.cumprod(1 + returns, axis=1)
    highs = np.maximum(np.maximum.accumulate(equity, axis=1), 1)
    return equity[:, -1], (equity / highs - 1).min(axis=1, initial=0)

"""Higher costs and late trades (spec 07, section 6.3)."""

from dataclasses import dataclass, replace
from typing import Literal

import numpy as np

from quanttouchstone.backtest import Backtest, Costs
from quanttouchstone.backtest.configs import Config
from quanttouchstone.backtest.validation import Market, _run, _window, evaluate
from quanttouchstone.indicators._checks import Floats, whole_number
from quanttouchstone.metrics import MIN_RETURNS, _sharpe_ratios
from quanttouchstone.montecarlo._bootstrap import CHUNK
from quanttouchstone.montecarlo._distribution import (
    Distribution,
    distribution,
    sharpe_distribution,
)
from quanttouchstone.montecarlo._random import stream

__all__ = ["CostStress", "cost_stress"]

MULTIPLES = (0.5, 3.0)
MAX_DELAY = 2  # days
NO_COSTS = Costs(commission_bps=0, slippage_bps=0)
ROUNDING = 1e-12  # a total return this close to 0 is a rounding error


@dataclass(frozen=True)
class CostStress:
    total_return: Distribution
    sharpe: Distribution | None
    """Per year. None for fewer than 60 returns or if over 5% of the rounds have none."""
    loss_probability: float
    """Share of the rounds with a total return below 0."""
    break_even_bps: float | None
    """Commission and slippage of one buy or sell that make the total return 0, without delay."""
    break_even_reason: Literal["NO_TRADES", "LOSS_WITHOUT_COSTS"] | None
    """Why there is no `break_even_bps`."""
    double_cost: Backtest
    """The backtest with twice the costs and no delay."""
    double_cost_return: float
    """Its total return, for the gate G7."""
    sharpe_rounds: int
    rounds: int


@dataclass(frozen=True)
class _Path:
    """One delay without costs. All arrays have one value for each day with a return."""

    growth: Floats
    trades: Floats
    """1 on a day that buys or sells at the open."""
    sold_at_end: bool
    free: Floats
    """The risk-free return of the invested part."""

    @property
    def sides(self) -> int:
        """Number of buys and sells."""
        return int(self.trades.sum()) + self.sold_at_end


def cost_stress(config: Config, market: Market, *, seed: int, rounds: int = 10_000) -> CostStress:
    """Each round draws one cost, from 0.5 to 3 times that of `config`, and one delay.

    The delay of 0, 1 or 2 days moves all signals, entries and exits. The days before the first
    late signal are in cash.
    """
    rounds = whole_number("rounds", rounds, minimum=1)
    seed = whole_number("seed", seed, minimum=0)
    if config.costs.per_side * MULTIPLES[1] >= 1:
        raise ValueError(f"{MULTIPLES[1]:g} times the costs must be below 10,000 bps (100%)")

    paths = [_path(config, market, delay) for delay in range(MAX_DELAY + 1)]
    random = stream(seed, "cost_stress")
    costs = config.costs.per_side * random.uniform(*MULTIPLES, rounds)
    delays = random.integers(MAX_DELAY + 1, size=rounds)
    totals, ratios = np.empty(rounds), np.empty(rounds)
    for delay, path in enumerate(paths):
        chosen = np.flatnonzero(delays == delay)
        for start in range(0, len(chosen), CHUNK):
            rows = chosen[start : start + CHUNK]
            growth = _with_costs(path, costs[rows])
            totals[rows] = growth.prod(axis=1) - 1
            ratios[rows] = _sharpe_ratios(growth - 1 - path.free)
    if len(paths[0].growth) < MIN_RETURNS:
        ratios[:] = np.nan

    break_even, reason = _break_even(paths[0])
    double = Costs(2 * config.costs.commission_bps, 2 * config.costs.slippage_bps)
    double_cost = evaluate(replace(config, costs=double), market).backtest
    return CostStress(
        total_return=distribution(totals),
        sharpe=sharpe_distribution(ratios, market.periods_per_year**0.5),
        loss_probability=float(np.mean(totals < -ROUNDING)),
        break_even_bps=break_even,
        break_even_reason=reason,
        double_cost=double_cost,
        double_cost_return=float(double_cost.equity.iloc[-1]) - 1,
        sharpe_rounds=int(np.sum(~np.isnan(ratios))),
        rounds=rounds,
    )


def _path(config: Config, market: Market, delay: int) -> _Path:
    free_of_costs = replace(config, costs=NO_COSTS)
    signals = evaluate(free_of_costs, market).signals.fillna(0).shift(delay, fill_value=0)
    prices, warm_up_days = _window(config, market)
    backtest = _run(prices.iloc[warm_up_days:], signals, free_of_costs, market)
    weights = backtest.weights.to_numpy()
    returns = backtest.returns.to_numpy()
    return _Path(
        growth=1 + returns,
        trades=np.abs(np.diff(weights)),
        sold_at_end=bool(weights[-1]),
        free=returns - backtest.excess_returns.to_numpy(),
    )


def _with_costs(path: _Path, costs: Floats) -> Floats:
    """Growth of each day, one line for each cost."""
    growth: Floats = path.growth * (1 - path.trades * costs[:, np.newaxis])
    if path.sold_at_end:
        growth[:, -1] *= 1 - costs
    return growth


def _break_even(
    path: _Path,
) -> tuple[float | None, Literal["NO_TRADES", "LOSS_WITHOUT_COSTS"] | None]:
    """Solves growth * (1 - cost) ** sides = 1."""
    if not path.sides:
        return None, "NO_TRADES"
    growth = float(path.growth.prod())
    if growth < 1 - ROUNDING:
        return None, "LOSS_WITHOUT_COSTS"
    return max(0.0, 1 - growth ** (-1 / path.sides)) * 10_000, None

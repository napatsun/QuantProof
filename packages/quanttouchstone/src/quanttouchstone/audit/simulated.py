"""How often does the audit let luck pass? (spec 07, section 6.4)

The whole process runs again on simulated markets where timing cannot make money: every config of
the comparison group is tried and the best one is audited. With a hidden trend in the markets the
same process shows how often the audit finds something real.
"""

import math
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from functools import partial
from typing import Any, Literal

import numpy as np

from quanttouchstone.audit._random import stream
from quanttouchstone.audit.gates import GATES, VERDICTS, GateId, Status, Verdict
from quanttouchstone.audit.look_ahead import Cuts
from quanttouchstone.audit.report import Report, audit_best
from quanttouchstone.backtest.configs import Config, comparison_group
from quanttouchstone.backtest.validation import Market, _window, evaluate
from quanttouchstone.indicators._checks import price_values, whole_number
from quanttouchstone.metrics import _deviation
from quanttouchstone.montecarlo.markets import simulate_market

__all__ = ["Mapper", "Model", "SimulatedAudits", "market_seeds", "simulated_audits"]

type Model = Literal["gbm", "regime"]
type Mapper = Callable[[Callable[..., Any], Iterable[Any]], Iterable[Any]]


@dataclass(frozen=True)
class SimulatedAudits:
    verdicts: dict[Verdict, float]
    """Share of the markets with each verdict."""
    gates: dict[GateId, dict[Status, float]]
    """Share of the markets with each status of each gate. A status that never occurs is absent."""
    pass_rates: dict[GateId, float]
    """Share of all markets where the gate passes. Always 0 for G4, which is for information."""
    model: Model
    trend_sharpe: float
    """0 for markets where timing cannot make money."""
    markets: int
    configs: int
    """Size of the comparison group, which is N."""
    days: int
    """Days of each market, warm-up included."""
    warm_up_days: int
    volatility: float
    """Per year, of the log returns of the asset on the measured days of the run."""
    rf: float
    """The yearly rate, which is also the expected return of the markets."""
    seed: int
    rounds: int
    pbo_blocks: int
    g2_cuts: Cuts


def simulated_audits(
    config: Config,
    family: Iterable[Config],
    market: Market,
    *,
    model: Model = "regime",
    markets: int = 50,
    seed: int = 42,
    rounds: int = 1_000,
    blocks: int = 16,
    cuts: Cuts = "all",
    trend_sharpe: float = 0.0,
    mapper: Mapper = map,
) -> SimulatedAudits:
    """Audit the best config of the comparison group of `config` on each of `markets` markets.

    The markets have the days, the volatility and the risk-free rate of the run of `config` in
    `market`. `family` is only read, so no trial is added to it. More markets with the same seed
    keep the first ones. `trend_sharpe` hides a trend in them: see `simulate_market`.

    `mapper` can be the `map` of a process pool. The result is the same for any number of processes.
    """
    markets = whole_number("markets", markets, minimum=1)
    seed = whole_number("seed", seed, minimum=0)
    group = comparison_group(config, family)
    if config.config_hash not in {member.config_hash for member in group}:
        raise ValueError("family must contain the config")

    prices, warm_up_days = _window(config, market)
    closes = price_values("adj_close", prices["adj_close"].iloc[warm_up_days:])
    volatility = float(_deviation(np.diff(np.log(closes)))) * market.periods_per_year**0.5
    rates = evaluate(config, market).backtest.rf
    group = tuple(replace(member, rf=float(rates.mean())) for member in group)
    rf = float(group[0].rf)

    one = partial(
        _audit_market,
        group=group,
        # The simulated prices replace these, so they are not sent to every process.
        market=replace(market, prices=prices.iloc[:0], rates=None),
        warm_up_days=warm_up_days,
        simulate={
            "model": model,
            "days": len(prices),
            "volatility": volatility,
            "mean_return": continuous_rate(rf),
            "periods_per_year": market.periods_per_year,
            "trend_sharpe": trend_sharpe,
        },
        audit={"rounds": rounds, "blocks": blocks, "cuts": cuts},
    )
    reports: list[Report] = list(mapper(one, market_seeds(seed, markets)))

    found = Counter(report.verdict for report in reports)
    statuses = {
        name: Counter(report.gates[position].status for report in reports)
        for position, name in enumerate(GATES)
    }
    return SimulatedAudits(
        verdicts={name: found[name] / markets for name in VERDICTS},
        gates={
            name: {status: count / markets for status, count in counts.items()}
            for name, counts in statuses.items()
        },
        pass_rates={name: counts["pass"] / markets for name, counts in statuses.items()},
        model=model,
        trend_sharpe=trend_sharpe,
        markets=markets,
        configs=len(group),
        days=len(prices),
        warm_up_days=warm_up_days,
        volatility=volatility,
        rf=rf,
        seed=seed,
        rounds=rounds,
        pbo_blocks=blocks,
        g2_cuts=cuts,
    )


def market_seeds(seed: int, markets: int) -> list[int]:
    """One seed for each market. More markets keep the first seeds."""
    return [int(n) for n in stream(seed, "simulated_markets").integers(2**63, size=markets)]


def _audit_market(
    number: int,
    *,
    group: tuple[Config, ...],
    market: Market,
    warm_up_days: int,
    simulate: dict[str, Any],
    audit: dict[str, Any],
) -> Report:
    """Simulate the market with the seed `number` and audit the best config on it."""
    simulated = simulate_market(**simulate, seed=number)
    start, end = simulated.index[warm_up_days].date(), simulated.index[-1].date()
    return audit_best(
        [replace(member, start=start, end=end) for member in group],
        replace(market, prices=simulated),
        seed=number,
        **audit,
    )


def continuous_rate(rf: float) -> float:
    """The `mean_return` that makes the expected excess return of each day exactly 0.

    `simulate_market` compounds continuously, and the risk-free rate is compounded once a year.
    """
    return math.log1p(rf)

"""How often does the audit let luck pass? (spec 07, section 6.4)

The whole process runs again on simulated markets where timing cannot make money: every config of
the comparison group is tried and the best one is audited.
"""

import math
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, replace
from typing import Literal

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

__all__ = ["Model", "SimulatedAudits", "simulated_audits"]

type Model = Literal["gbm", "regime"]


@dataclass(frozen=True)
class SimulatedAudits:
    verdicts: dict[Verdict, float]
    """Share of the markets with each verdict."""
    gates: dict[GateId, dict[Status, float]]
    """Share of the markets with each status of each gate. A status that never occurs is absent."""
    pass_rates: dict[GateId, float]
    """Share of all markets where the gate passes. Always 0 for G4, which is for information."""
    model: Model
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
) -> SimulatedAudits:
    """Audit the best config of the comparison group of `config` on each of `markets` markets.

    The markets have the days, the volatility and the risk-free rate of the run of `config` in
    `market`. `family` is only read, so no trial is added to it. More markets with the same seed
    keep the first ones.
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

    reports: list[Report] = []
    for number in stream(seed, "simulated_markets").integers(2**63, size=markets):
        simulated = simulate_market(
            model,
            days=len(prices),
            volatility=volatility,
            mean_return=_continuous(rf),
            periods_per_year=market.periods_per_year,
            seed=int(number),
        )
        start, end = simulated.index[warm_up_days].date(), simulated.index[-1].date()
        reports.append(
            audit_best(
                [replace(member, start=start, end=end) for member in group],
                replace(market, prices=simulated, rates=None),
                seed=int(number),
                rounds=rounds,
                blocks=blocks,
                cuts=cuts,
            )
        )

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


def _continuous(rf: float) -> float:
    """The `mean_return` that makes the expected excess return of each day exactly 0.

    `simulate_market` compounds continuously, and the risk-free rate is compounded once a year.
    """
    return math.log1p(rf)

"""The audit of simulated markets (spec 07, section 6.4)."""

import math
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from quanttouchstone import metrics
from quanttouchstone.audit import simulated as module
from quanttouchstone.audit.gates import GATES, VERDICTS
from quanttouchstone.audit.simulated import SimulatedAudits, simulated_audits
from quanttouchstone.backtest import US_COSTS
from quanttouchstone.backtest.configs import Config
from quanttouchstone.backtest.trials import MemoryLedger, record_trials
from quanttouchstone.backtest.validation import Market
from quanttouchstone.montecarlo.markets import simulate_market

DAYS = 800
OPTIONS: dict[str, Any] = {"markets": 3, "seed": 7, "rounds": 50, "blocks": 10, "cuts": "sample"}


@pytest.fixture(scope="module")
def market() -> Market:
    prices = simulate_market(
        "regime", days=1_300, volatility=0.3, mean_return=0.1, periods_per_year=252, seed=1
    )
    rates = pd.Series(np.linspace(0.01, 0.05, len(prices)), index=prices.index)
    return Market(1, "SIM", "USD", 252, prices, rates)


@pytest.fixture(scope="module")
def family(market: Market) -> list[Config]:
    days = market.prices.index
    base = Config("sma_cross", {"fast": 5, "slow": 20}, (1,), days[-DAYS], days[-1], US_COSTS, 0.02)
    group = [
        replace(base, params={"fast": fast, "slow": slow}) for fast in (5, 10) for slow in (20, 50)
    ]
    return [*group, replace(base, start=days[-700])]  # the last one is not in the group


def spied(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[list[dict[str, Any]], list[tuple[Any, ...]]]:
    """What the generator and the audit are called with."""
    made: list[dict[str, Any]] = []
    audited: list[tuple[Any, ...]] = []
    simulate, best = module.simulate_market, module.audit_best

    def simulate_spy(model: Any, **options: Any) -> pd.DataFrame:
        made.append({"model": model, **options})
        return simulate(model, **options)

    def best_spy(group: Any, market: Market, **options: Any) -> Any:
        report = best(group, market, **options)
        audited.append((group, market, report))
        return report

    monkeypatch.setattr(module, "simulate_market", simulate_spy)
    monkeypatch.setattr(module, "audit_best", best_spy)
    return made, audited


@pytest.mark.parametrize("model", ["gbm", "regime"])
def test_markets_are_like_the_run(
    market: Market, family: list[Config], monkeypatch: pytest.MonkeyPatch, model: Any
) -> None:
    made, audited = spied(monkeypatch)
    result = simulated_audits(family[1], family, market, model=model, **OPTIONS)
    measured = np.log(market.prices["adj_close"].iloc[-DAYS:]).diff()
    assert (result.model, result.markets, result.configs) == (model, 3, 4)
    assert (result.days, result.warm_up_days) == (DAYS + 252, 252)
    assert result.volatility == pytest.approx(measured.std() * 252**0.5)
    assert len(made) == 3
    assert len({options["seed"] for options in made}) == 3
    for options in made:
        assert options["model"] == model
        assert options["days"] == DAYS + 252
        assert options["volatility"] == result.volatility
    for group, simulated, report in audited:
        assert [member.params for member in group] == [member.params for member in family[:4]]
        days = simulated.prices.index
        assert {member.window for member in group} == {((1,), days[252].date(), days[-1].date())}
        assert report.n_trials == 4
        assert report.gates[0].value["days"] == DAYS - 1


@pytest.mark.parametrize("rf", [0.02, "UST13W"])
def test_the_market_earns_the_risk_free_rate(
    market: Market, family: list[Config], monkeypatch: pytest.MonkeyPatch, rf: float | str
) -> None:
    made, audited = spied(monkeypatch)
    configs = [replace(member, rf=rf) for member in family]
    result = simulated_audits(configs[0], configs, market, **OPTIONS)
    assert market.rates is not None
    expected = 0.02 if rf == 0.02 else market.rates.iloc[-(DAYS - 1) :].mean()
    assert result.rf == pytest.approx(expected, abs=1e-10)
    assert {member.rf for group, _, _ in audited for member in group} == {result.rf}

    nothing = pd.Series([0.0])
    free = -metrics.excess_returns(nothing, rf=result.rf, periods_per_year=252)[0]
    for options in made:
        assert math.exp(options["mean_return"] / 252) - 1 == pytest.approx(free, abs=1e-12)


def test_shares(market: Market, family: list[Config], monkeypatch: pytest.MonkeyPatch) -> None:
    _, audited = spied(monkeypatch)
    result = simulated_audits(family[0], family, market, **OPTIONS)
    reports = [report for _, _, report in audited]
    assert tuple(result.verdicts) == VERDICTS
    assert tuple(result.gates) == tuple(result.pass_rates) == GATES
    assert sum(result.verdicts.values()) == pytest.approx(1)
    for name, share in result.verdicts.items():
        assert share == sum(report.verdict == name for report in reports) / 3
    for number, name in enumerate(GATES):
        shares = result.gates[name]
        assert sum(shares.values()) == pytest.approx(1)
        assert result.pass_rates[name] == shares.get("pass", 0)
        for status, share in shares.items():
            assert share == sum(report.gates[number].status == status for report in reports) / 3
    assert result.pass_rates["G2_LOOK_AHEAD"] == 1
    assert result.pass_rates["G4_PBO"] == 0


def test_the_seed_repeats_the_result(
    market: Market, family: list[Config], monkeypatch: pytest.MonkeyPatch
) -> None:
    made, _ = spied(monkeypatch)

    def run(**changes: Any) -> SimulatedAudits:
        made.clear()
        return simulated_audits(family[0], family, market, **(OPTIONS | changes))

    first, seeds = run(), [options["seed"] for options in made]
    assert run() == first
    run(markets=5)
    assert [options["seed"] for options in made][:3] == seeds
    run(seed=8)
    assert not {options["seed"] for options in made} & set(seeds)


def test_no_trial_is_added_to_the_family(market: Market, family: list[Config]) -> None:
    ledger = MemoryLedger()
    record_trials(ledger, family, market)
    rows = ledger.rows
    simulated_audits(family[0], ledger.configs(), market, **OPTIONS)
    assert ledger.rows == rows


def test_wrong_input(market: Market, family: list[Config]) -> None:
    with pytest.raises(ValueError, match="family must contain the config"):
        simulated_audits(family[0], family[1:], market, **OPTIONS)
    with pytest.raises(ValueError, match="markets must be at least 1"):
        simulated_audits(family[0], family, market, **(OPTIONS | {"markets": 0}))

"""Cost stress (spec 07, section 6.3)."""

from dataclasses import astuple, replace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from quanttouchstone.backtest import Backtest, Costs, run_backtest
from quanttouchstone.backtest.configs import Config
from quanttouchstone.backtest.validation import Market, evaluate
from quanttouchstone.montecarlo._random import stream
from quanttouchstone.montecarlo.markets import simulate_market
from quanttouchstone.montecarlo.stress import cost_stress

LEVELS = [0.025, 0.05, 0.25, 0.5, 0.75, 0.95, 0.975]


def market(seed: int = 1, days: int = 700, mean_return: float = 0.3) -> Market:
    prices = simulate_market(
        "gbm", days=days, volatility=0.2, mean_return=mean_return, periods_per_year=252, seed=seed
    )
    return Market(1, "SIM", "USD", 252, prices)


def config(data: Market, days: int = 400, **changes: Any) -> Config:
    values: dict[str, Any] = {
        "strategy": "sma_cross",
        "params": {"fast": 10, "slow": 30},
        "instrument_ids": (1,),
        "start": data.prices.index[-days],
        "end": data.prices.index[-1],
        "costs": Costs(commission_bps=3, slippage_bps=7),
        "rf": 0.02,
    }
    return Config(**(values | changes))


def backtest(chosen: Config, data: Market, bps: float, delay: int = 0) -> Backtest:
    """With the engine: signals moved by hand."""
    signals = evaluate(chosen, data).signals
    late = pd.Series([0.0] * delay + list(signals)[: len(signals) - delay], index=signals.index)
    return run_backtest(
        data.prices.loc[signals.index],
        late,
        symbol="SIM",
        currency="USD",
        periods_per_year=252,
        costs=Costs(0, bps),
        rf=0.02,
    )


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_same_as_a_loop(seed: int) -> None:
    data = market(seed)
    chosen = config(data)
    result = cost_stress(chosen, data, seed=5, rounds=60)

    random = stream(5, "cost_stress")
    costs = 10 * random.uniform(0.5, 3, 60)
    delays = random.integers(3, size=60)
    assert set(delays) == {0, 1, 2}
    runs = [backtest(chosen, data, bps, delay) for bps, delay in zip(costs, delays, strict=True)]
    totals = [run.equity.iloc[-1] - 1 for run in runs]
    sharpes = [run.metrics.sharpe for run in runs]
    assert astuple(result.total_return) == pytest.approx(np.quantile(totals, LEVELS))
    assert result.sharpe is not None
    assert astuple(result.sharpe) == pytest.approx(np.quantile(sharpes, LEVELS))
    assert result.loss_probability == np.mean(np.array(totals) < 0)
    assert result.sharpe_rounds == result.rounds == 60


@pytest.mark.parametrize("held_at_end", [True, False])
def test_break_even_makes_the_total_return_zero(held_at_end: bool) -> None:
    for seed in range(100):
        data = market(seed)
        chosen = config(data)
        if bool(backtest(chosen, data, 0).weights.iloc[-1]) != held_at_end:
            continue
        result = cost_stress(chosen, data, seed=1, rounds=1)
        if result.break_even_bps is not None:
            break
    else:
        pytest.fail("no such market")
    assert result.break_even_reason is None
    assert backtest(chosen, data, result.break_even_bps).equity.iloc[-1] == pytest.approx(1)


def test_double_cost() -> None:
    data = market()
    chosen = config(data)
    result = cost_stress(chosen, data, seed=1, rounds=1)
    expected = backtest(chosen, data, 20)
    pd.testing.assert_series_equal(result.double_cost.equity, expected.equity)
    assert result.double_cost_return == expected.equity.iloc[-1] - 1


def test_loss_without_costs() -> None:
    data = market(mean_return=-0.8)
    result = cost_stress(config(data, strategy="buy_hold", params={}), data, seed=1, rounds=100)
    assert result.break_even_bps is None
    assert result.break_even_reason == "LOSS_WITHOUT_COSTS"
    assert result.loss_probability == 1


def test_no_trades() -> None:
    """The average of 250 days is never ready: there are only 100 days."""
    data = market(days=100)
    chosen = config(data, days=100, params={"fast": 10, "slow": 250})
    result = cost_stress(chosen, data, seed=1, rounds=100)
    assert (result.break_even_bps, result.break_even_reason) == (None, "NO_TRADES")
    assert (result.sharpe, result.sharpe_rounds) == (None, 0)
    assert set(astuple(result.total_return)) == {0.0}
    assert result.loss_probability == result.double_cost_return == 0


def test_hold_all_the_time_and_flat_prices() -> None:
    data = market()
    chosen = config(data, strategy="buy_hold", params={})
    result = cost_stress(chosen, data, seed=1, rounds=100)
    assert result.break_even_bps is not None  # one buy and one sell
    growth = backtest(chosen, data, 0).equity.iloc[-1]
    assert result.break_even_bps == pytest.approx((1 - growth**-0.5) * 10_000)

    flat = replace(data, prices=data.prices * 0 + 50.0)
    result = cost_stress(chosen, flat, seed=1, rounds=100)
    assert (result.break_even_bps, result.break_even_reason) == (0, None)


@pytest.mark.parametrize(("returns", "enough"), [(30, False), (59, False), (60, True)])
def test_short_series(returns: int, enough: bool) -> None:
    data = market()
    result = cost_stress(config(data, days=returns + 1), data, seed=1, rounds=100)
    assert (result.sharpe is not None) == enough
    assert len(result.double_cost.returns) == returns


def test_same_seed_same_result() -> None:
    data = market()
    first, again, other = (
        cost_stress(config(data), data, seed=seed, rounds=100) for seed in (1, 1, 2)
    )
    assert first.total_return == again.total_return
    assert first.total_return != other.total_return


def test_costs_must_leave_something() -> None:
    data = market()
    with pytest.raises(ValueError, match="3 times the costs"):
        cost_stress(config(data, costs=Costs(0, 3_400)), data, seed=1)

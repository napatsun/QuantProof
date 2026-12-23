"""Counting trials (spec 04, section 5; 07, section 4; 12, section 5)."""

from dataclasses import replace
from typing import Any

import pandas as pd
import pytest
from quanttouchstone import provenance
from quanttouchstone.backtest import BTC_COSTS, US_COSTS, BacktestError
from quanttouchstone.backtest.configs import Config, comparison_group, parameter_grid
from quanttouchstone.backtest.trials import (
    MemoryLedger,
    Plan,
    TrialLedger,
    current_trials,
    n_trials,
    plan_trials,
    record_trials,
)
from quanttouchstone.backtest.validation import (
    Market,
    evaluate,
    sensitivity,
    walk_forward,
    window_hash,
)
from quanttouchstone.synthetic import build_demo_data

GRID = {"fast": [18, 20, 22], "slow": [90, 100, 110]}


@pytest.fixture(scope="module")
def prices() -> pd.DataFrame:
    table = build_demo_data().prices_daily
    return table[table["symbol"] == "DM01"].set_index("date").iloc[-600:]


@pytest.fixture
def data(prices: pd.DataFrame) -> Market:
    return Market(1, "DM01", "USD", 252, prices)


def config(data: Market, fast: int = 20, slow: int = 100, **changes: Any) -> Config:
    values: dict[str, Any] = {
        "strategy": "sma_cross",
        "params": {"fast": fast, "slow": slow},
        "instrument_ids": (data.instrument_id,),
        "start": data.prices.index[-300],
        "end": data.prices.index[-1],
        "costs": US_COSTS,
        "rf": 0.02,
    }
    return Config(**(values | changes))


def grid(base: Config, values: Any = GRID) -> list[Config]:
    sets = parameter_grid(base.strategy, base.params, values).params
    return [replace(base, params=params) for params in sets]


def changed(data: Market) -> Market:
    """The same days after a new dividend: every earlier adjusted price is a little lower."""
    prices = data.prices.copy()
    prices.iloc[:-10, prices.columns.get_loc("adj_close")] *= 0.99
    return replace(data, prices=prices)


def test_9_then_9_then_25(data: Market) -> None:
    ledger = MemoryLedger()
    requested = grid(config(data))
    assert record_trials(ledger, requested, data).to_add == 9
    assert n_trials(ledger) == 9

    ledger.mark_examined(config(data))
    for market in (data, changed(data)):
        assert record_trials(ledger, requested, market).to_add == 0
        assert n_trials(ledger) == 9
    assert len(ledger.rows) == 18

    plan = plan_trials(ledger, [config(data, 24, 120)])
    assert (plan.n_now, plan.to_add, len(plan.from_sensitivity)) == (9, 16, 15)
    assert n_trials(ledger) == 9  # a plan changes nothing
    assert record_trials(ledger, [config(data, 24, 120)], data) == plan
    assert n_trials(ledger) == 25
    assert record_trials(ledger, [config(data, 24, 120)], data).to_add == 0
    assert n_trials(ledger) == 25


def test_neighbours_count_only_after_a_switch(data: Market) -> None:
    ledger = MemoryLedger()
    record_trials(ledger, [config(data)], data)
    assert plan_trials(ledger, [config(data, 24, 120)]).to_add == 1  # nobody saw the neighbours
    ledger.mark_examined(config(data))
    assert plan_trials(ledger, [config(data, 24, 120)]).to_add == 24
    assert plan_trials(ledger, [config(data, 25, 120)]).to_add == 1  # not a neighbour
    assert plan_trials(ledger, [config(data, 25, 120), config(data, 24, 120)]).to_add == 25

    # The same choice again: only the config itself counts.
    for other in (config(data, costs=BTC_COSTS), config(data, rf=0.03)):
        assert plan_trials(ledger, [other]) == Plan((other,), (), 1, 1)


def test_neighbours_use_the_window_of_their_run(data: Market) -> None:
    ledger = MemoryLedger()
    run = config(data)
    record_trials(ledger, [run], data)
    ledger.mark_examined(run)
    later = config(data, 24, 120, start=data.prices.index[-250], costs=BTC_COSTS, rf=0.05)
    plan = record_trials(ledger, [later], data)
    assert (plan.to_add, len(plan.from_sensitivity)) == (25, 24)  # 24/120 of the old window too
    assert {(item.window, item.costs, item.rf) for item in plan.from_sensitivity} == {
        (run.window, run.costs, run.rf)
    }
    assert n_trials(ledger) == 26


def test_neighbours_of_two_runs_count_once(data: Market) -> None:
    ledger = MemoryLedger()
    runs = [config(data, 20, 100), config(data, 22, 100)]
    record_trials(ledger, runs, data)
    for run in runs + runs:
        ledger.mark_examined(run)
    assert len(ledger.examined()) == 2
    record_trials(ledger, [config(data, 18, 110)], data)  # near both: 22 - 20% is 18
    fasts = {16, 18, 20, 22, 24}, {18, 20, 22, 24, 26}
    sets = {(fast, slow) for group in fasts for fast in group for slow in (80, 90, 100, 110, 120)}
    assert {tuple(item.params.values()) for item in ledger.configs()} == sets


def test_diagnostics_do_not_count(data: Market) -> None:
    ledger = MemoryLedger()
    item = config(data)
    record_trials(ledger, grid(item), data)
    rows = ledger.rows
    walk_forward(comparison_group(item, ledger.configs()), data)
    sensitivity(item, data)
    ledger.mark_examined(item)
    assert ledger.rows == rows
    assert n_trials(ledger) == 9


def test_a_config_without_a_sharpe_ratio_counts(data: Market) -> None:
    flat = replace(data, prices=data.prices.assign(open=5, high=5, low=5, close=5, adj_close=5))
    ledger = MemoryLedger()
    record_trials(ledger, [config(data), config(data, 30, 90)], flat)
    assert [row.sharpe_per_period for row in ledger.rows] == [None, None]
    assert [row.n_obs for row in ledger.rows] == [299, 299]
    assert n_trials(ledger) == 2


def test_external_trials(data: Market) -> None:
    ledger = MemoryLedger(external_trials=40)
    assert n_trials(ledger) == 40
    record_trials(ledger, [config(data)], data)
    assert n_trials(ledger) == 41
    with pytest.raises(ValueError, match="external_trials"):
        MemoryLedger(external_trials=-1)


def test_data_goes_back_to_an_earlier_state(data: Market) -> None:
    ledger = MemoryLedger()
    item = config(data)
    other = changed(data)
    record_trials(ledger, [item], data)
    (first,) = current_trials(ledger, {1: data})
    (second,) = current_trials(ledger, {1: other})
    (third,) = current_trials(ledger, {1: data})
    assert first.data_hash == window_hash(item, data)
    assert second.data_hash == window_hash(item, other)
    assert first.sharpe_per_period != second.sharpe_per_period
    assert third is first  # not the latest row, which is `second`
    assert ledger.rows == (first, second)
    assert n_trials(ledger) == 1


def test_code_goes_back_to_an_earlier_state(data: Market, monkeypatch: Any) -> None:
    ledger = MemoryLedger()
    found = []
    for version in ("aaaaaaaaaaaa", "bbbbbbbbbbbb", "aaaaaaaaaaaa"):
        monkeypatch.setattr(provenance, "CODE_VERSION", version)
        record_trials(ledger, [config(data)], data)
        found += current_trials(ledger, {1: data})
    assert [row.code_version for row in found] == ["aaaaaaaaaaaa", "bbbbbbbbbbbb", "aaaaaaaaaaaa"]
    assert found[2] is found[0]
    assert len(ledger.rows) == 2
    assert n_trials(ledger) == 1


def test_rows_can_be_made_again_from_their_configs(data: Market) -> None:
    ledger = MemoryLedger()
    record_trials(ledger, grid(config(data)), data)
    assert [row.code_version for row in ledger.rows] == [provenance.CODE_VERSION] * 9
    for row in current_trials(ledger, {1: data}):
        again = evaluate(row.config, data)
        assert (row.sharpe_per_period, row.n_obs) == (again.sharpe_per_period, again.n_obs)


def test_a_family_may_have_several_instruments(data: Market) -> None:
    second = replace(changed(data), instrument_id=2, symbol="DM02")
    ledger: TrialLedger = MemoryLedger()
    record_trials(ledger, [config(data)], data)
    record_trials(ledger, [config(second)], second)
    assert len(current_trials(ledger, {1: data, 2: second})) == 2
    assert n_trials(ledger) == 2


def test_an_error_adds_nothing(data: Market) -> None:
    ledger = MemoryLedger()
    early = config(data, start="2000-01-03", end="2000-02-01")
    with pytest.raises(BacktestError):
        record_trials(ledger, [config(data), early], data)
    assert ledger.rows == ()


def test_a_request_with_the_same_config_twice(data: Market) -> None:
    ledger = MemoryLedger()
    assert record_trials(ledger, [config(data), config(data)], data).to_add == 1
    assert n_trials(ledger) == 1

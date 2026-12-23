"""Configs, grids and neighbours (spec 04, section 5; 05, section 4.2; 07, section 5.2)."""

import itertools
import json
import math
from dataclasses import replace
from datetime import date, datetime
from hashlib import sha256
from typing import Any

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from quanttouchstone.backtest import US_COSTS, BacktestError, Costs
from quanttouchstone.backtest.configs import (
    Config,
    comparison_group,
    neighbours,
    parameter_grid,
)
from quanttouchstone.backtest.strategies import STRATEGIES, ParameterError


def config(strategy: str = "sma_cross", params: Any = None, **changes: Any) -> Config:
    values: dict[str, Any] = {
        "instrument_ids": (12,),
        "start": date(2022, 1, 3),
        "end": date(2026, 12, 18),
        "costs": US_COSTS,
        "rf": "UST13W",
    }
    if params is None:
        params = {"fast": 20, "slow": 100}
    return Config(strategy=strategy, params=params, **(values | changes))


def around(strategy: str, params: Any, **changes: Any) -> list[tuple[Any, ...]]:
    found = neighbours(config(strategy, params, **changes))
    return [tuple(item.params.values()) for item in found.configs]


# config_hash


def test_config_hash_matches_the_spec() -> None:
    text = (
        '{"costs":{"commission_bps":0.0,"slippage_bps":5.0},"end":"2026-12-18",'
        '"instrument_ids":[12],"params":{"k":2.0,"n":20},"rf":{"series":"UST13W"},'
        '"start":"2022-01-03","strategy":"bollinger"}'
    )
    expected = "8585c32baf28cc7b85345c2b524504655b76f24883fa4966f68b994eef7f7d77"
    assert sha256(text.encode()).hexdigest() == expected
    for params in ({"n": 20, "k": 2}, {"k": 2.0, "n": 20.0}, {"n": np.int64(20), "k": 2 + 1e-12}):
        item = config("bollinger", params)
        assert item.json == text
        assert item.config_hash == expected


def test_equal_choices_have_one_hash() -> None:
    item = config(rf=0.02, instrument_ids=(3, 12))
    same = [
        config(rf=0.02, instrument_ids=[np.int64(12), 3]),
        config(rf=0.02 + 1e-13, instrument_ids=(3, 12)),
        config(rf=0.02, instrument_ids=(3, 12), costs=Costs(0.0, 5 + 1e-12)),
        config(rf=0.02, instrument_ids=(3, 12), seed=7),  # sma_cross draws no numbers
        config(rf=0.02, instrument_ids=(3, 12), start=datetime(2022, 1, 3, 9)),
    ]
    assert {other.config_hash for other in same} == {item.config_hash}
    assert all(other == item for other in same)
    assert config(rf=-0.0).config_hash == config(rf=0).config_hash


def test_every_choice_changes_the_hash() -> None:
    items = [
        config(),
        config("macd", {"fast": 12, "slow": 26, "signal": 9}),
        config(params={"fast": 21, "slow": 100}),
        config(instrument_ids=(13,)),
        config(start=date(2022, 1, 4)),
        config(end=date(2026, 12, 17)),
        config(costs=Costs(5, 0)),
        config(rf=0.02),
        config("random", {"hold": 10}, seed=1),
        config("random", {"hold": 10}, seed=2),
    ]
    assert len({item.config_hash for item in items}) == len(items)
    assert json.loads(items[-1].json)["seed"] == 2
    assert "seed" not in json.loads(items[0].json)
    assert json.loads(items[7].json)["rf"] == {"annual": 0.02}


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"strategy": "magic"}, "unknown strategy 'magic'"),
        ({"params": {"fast": 100, "slow": 20}}, "fast must be"),
        ({"instrument_ids": ()}, "at least one"),
        ({"instrument_ids": (1, 1)}, "different ids"),
        ({"start": date(2026, 12, 18)}, "start must be before end"),
        ({"strategy": "random", "params": {"hold": 10}}, "random needs a seed"),
        ({"strategy": "random", "params": {"hold": 10}, "seed": -1}, "seed must be at least 0"),
        ({"rf": "IRX"}, "UST13W"),
        ({"rf": math.nan}, "finite yearly rate"),
        ({"rf": None}, "there is no default"),
    ],
)
def test_bad_configs(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        config(**changes)


# Grid


def test_grid_keeps_the_order_and_counts_each_set_once() -> None:
    grid = parameter_grid(
        "sma_cross", {"fast": 20, "slow": 100}, {"slow": [100, 50, 100.0], "fast": [20, 10, 50]}
    )
    sets = [tuple(item.values()) for item in grid.params]
    assert sets == [(20, 100), (20, 50), (10, 100), (10, 50), (50, 100)]
    assert grid.dropped == 1  # 50/50


def test_grid_fills_in_from_params() -> None:
    grid = parameter_grid("bollinger", {"n": 20, "k": 2}, {"n": [30]})
    assert grid.params == ({"n": 20, "k": 2.0}, {"n": 30, "k": 2.0})
    for nothing in (None, {}):
        assert parameter_grid("buy_hold", {}, nothing).params == ({},)


def test_grid_reports_every_problem() -> None:
    grid = {"fast": [3, 10, "x"], "slow": [100.5], "k": [1], "signal": []}
    with pytest.raises(ParameterError) as caught:
        parameter_grid("sma_cross", {"fast": 20, "slow": 100}, grid)
    for part in ("got 3", "got 'x'", "got 100.5", "'k' is not", "'signal' is not"):
        assert part in str(caught.value)
    for empty in ([], "10", 10):
        with pytest.raises(ParameterError, match="fast must be a list"):
            parameter_grid("sma_cross", {"fast": 20, "slow": 100}, {"fast": empty})  # type: ignore[dict-item]
    with pytest.raises(ParameterError, match="no grid"):
        parameter_grid("buy_hold", {}, {"n": [1]})


def test_grid_limit() -> None:
    values = {"fast": list(range(5, 15)), "slow": list(range(100, 110))}
    params = {"fast": 20, "slow": 200}
    assert len(parameter_grid("sma_cross", params, values, limit=100).params) == 101
    with pytest.raises(BacktestError, match="more than 99 sets") as caught:
        parameter_grid("sma_cross", params, values, limit=99)
    assert caught.value.code == "LIMIT_EXCEEDED"
    with pytest.raises(BacktestError, match="more than 2000 sets"):
        parameter_grid(
            "sma_cross", params, {"fast": list(range(5, 51)), "slow": list(range(51, 251))}
        )


# Neighbours


def test_neighbours_match_the_spec() -> None:
    assert around("ema_trend", {"n": 75}) == [(60,), (67,), (83,), (90,)]
    fast = [item[0] for item in around("sma_cross", {"fast": 15, "slow": 100})[:4]]
    assert fast == [12, 13, 17, 18]


def test_two_parameters_have_24_neighbours() -> None:
    fasts, slows = [16, 18, 20, 22, 24], [80, 90, 100, 110, 120]
    found = around("sma_cross", {"fast": 20, "slow": 100})
    assert len(found) == 24
    assert set(found) == set(itertools.product(fasts, slows)) - {(20, 100)}


def test_three_parameters_move_at_most_two_at_a_time() -> None:
    found = around("macd", {"fast": 12, "slow": 26, "signal": 9})
    assert len(found) == 3 * 4 + 3 * 16
    assert all(sum(np.array(item) != (12, 26, 9)) in (1, 2) for item in found)


def test_decimals_are_rounded() -> None:
    values = {k for n, k in around("bollinger", {"n": 20, "k": 1.7}) if n == 20}
    assert values == {1.36, 1.53, 1.87, 2.04}


def test_neighbours_at_the_edge() -> None:
    low = neighbours(config(params={"fast": 5, "slow": 20}))
    # 4 and 6 for fast: 10% and 20% both move it by 1. 16 and 18 are below the limit of slow.
    assert {tuple(item.params.values()) for item in low.configs} == {
        (6, 20),
        (5, 22),
        (5, 24),
        (6, 22),
        (6, 24),
    }
    assert low.dropped == 3 * 5 - 1 - 5

    crossed = neighbours(config(params={"fast": 45, "slow": 50}))
    assert all(item.params["fast"] < item.params["slow"] for item in crossed.configs)
    assert (50, 50) not in {tuple(item.params.values()) for item in crossed.configs}


def test_no_parameters_no_neighbours() -> None:
    found = neighbours(config("buy_hold", {}))
    assert (found.configs, found.dropped) == ((), 0)


def test_neighbours_keep_everything_else() -> None:
    item = config("random", {"hold": 10}, seed=5, rf=0.01)
    found = neighbours(item).configs
    assert [other.params["hold"] for other in found] == [8, 9, 11, 12]
    assert all(replace(other, params=item.params) == item for other in found)


@given(st.sampled_from([code for code in STRATEGIES if code != "buy_hold"]), st.data())
def test_neighbours_match_a_loop(code: str, data: st.DataObject) -> None:
    strategy = STRATEGIES[code]
    params = {
        item.name: data.draw(st.integers(item.minimum, item.maximum))
        for item in strategy.parameters
    }
    if code == "sma_cross":
        params["fast"] = min(params["fast"], params["slow"] - 1)
    names = list(params)
    good, bad = set(), set()
    for moves in itertools.product((-20, -10, 0, 10, 20), repeat=len(names)):
        if sum(move != 0 for move in moves) not in (1, 2):
            continue
        choice: dict[str, Any] = {}
        for item, move in zip(strategy.parameters, moves, strict=True):
            value = params[item.name]
            if item.kind == "decimal":
                choice[item.name] = round(value * (1 + move / 100), 10)
            else:
                size = max(1, math.floor(value * abs(move) / 100 + 0.5)) if move else 0
                choice[item.name] = value + int(math.copysign(size, move))
        fits = all(
            item.minimum <= choice[item.name] <= item.maximum for item in strategy.parameters
        )
        if code == "sma_cross":
            fits = fits and choice["fast"] < choice["slow"]
        (good if fits else bad).add(tuple(choice.values()))
    found = neighbours(config(code, params, seed=1))
    assert {tuple(item.params.values()) for item in found.configs} == good
    assert len(found.configs) == len(good)
    assert found.dropped == len(bad)


# Comparison group


def test_comparison_group_uses_the_costs_and_rate_of_the_run() -> None:
    run = config(rf=0.02)
    first, second = {"fast": 10, "slow": 50}, {"fast": 30, "slow": 90}
    family = [
        config(params=second, costs=Costs(1, 1), rf=0.02),
        config(params=first, rf=0.05),
        config(params=first, end=date(2026, 12, 17)),
        config(params=first, instrument_ids=(13,)),
        run,
        config(params=second, rf=0.02),
        config("random", {"hold": 5}, seed=1),
        config("random", {"hold": 5}, seed=2),
        config("random", {"hold": 5}, seed=1, rf=0.02),
    ]
    group = comparison_group(run, family)
    assert [(item.strategy, tuple(item.params.values()), item.seed) for item in group] == [
        ("sma_cross", (30, 90), None),
        ("sma_cross", (10, 50), None),
        ("sma_cross", (20, 100), None),
        ("random", (5,), 1),
        ("random", (5,), 2),
    ]
    assert all((item.window, item.costs, item.rf) == (run.window, US_COSTS, 0.02) for item in group)

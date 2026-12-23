"""Walk-forward and sensitivity (spec 07, section 5).

The loops here recalculate signals, values and Sharpe ratios day by day, without the engine, the
strategies, the indicators or the metrics of the package.
"""

import math
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from quanttouchstone.backtest import BTC_COSTS, US_COSTS, BacktestError, Costs, run_backtest
from quanttouchstone.backtest.configs import Config, comparison_group, neighbours, parameter_grid
from quanttouchstone.backtest.strategies import STRATEGIES
from quanttouchstone.backtest.validation import (
    Market,
    WalkForward,
    evaluate,
    sensitivity,
    walk_forward,
    window_hash,
)
from quanttouchstone.synthetic import DemoData, build_demo_data

USUAL: dict[str, dict[str, Any]] = {
    "buy_hold": {},
    "sma_cross": {"fast": 20, "slow": 100},
    "ema_trend": {"n": 50},
    "rsi_reversion": {"low": 30, "exit": 55},
    "macd": {"fast": 12, "slow": 26, "signal": 9},
    "bollinger": {"n": 20, "k": 2.0},
    "donchian": {"n": 55, "m": 20},
    "random": {"hold": 10},
}
GRID = {"fast": [10, 20, 30], "slow": [50, 100, 150]}


def random_prices(size: int, seed: int = 1, volatility: float = 0.012) -> pd.DataFrame:
    random = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(random.normal(0.0003, volatility, size)))
    opened = close * np.exp(random.normal(0, 0.004, size))
    return pd.DataFrame(
        {
            "open": opened,
            "high": np.maximum(opened, close) * 1.003,
            "low": np.minimum(opened, close) * 0.997,
            "close": close,
            "adj_close": close * np.linspace(0.9, 1, size),
        },
        index=pd.bdate_range("2018-01-01", periods=size),
    )


def market(prices: pd.DataFrame, **changes: Any) -> Market:
    values: dict[str, Any] = {
        "instrument_id": 1,
        "symbol": "DM01",
        "currency": "USD",
        "periods_per_year": 252,
    }
    return Market(prices=prices, **(values | changes))


def config(data: Market, days: int, code: str = "sma_cross", **changes: Any) -> Config:
    """A config for the last `days` days."""
    values: dict[str, Any] = {
        "params": USUAL[code],
        "instrument_ids": (data.instrument_id,),
        "start": data.prices.index[-days],
        "end": data.prices.index[-1],
        "costs": US_COSTS,
        "rf": 0.02,
        "seed": 42,
    }
    return Config(strategy=code, **(values | changes))


def grid(base: Config, values: Any) -> list[Config]:
    sets = parameter_grid(base.strategy, base.params, values).params
    return [replace(base, params=params) for params in sets]


@pytest.fixture(scope="module")
def demo() -> DemoData:
    return build_demo_data()


def demo_market(demo: DemoData, symbol: str, **changes: Any) -> Market:
    table = demo.prices_daily
    prices = table[table["symbol"] == symbol].set_index("date")
    return market(prices, symbol=symbol, **changes)


# The loop


def loop_signals(closes: list[float], fast: int, slow: int, first: int) -> list[int]:
    """SMA cross at each close from row `first` on. 0 while there are not enough prices."""
    result = []
    for t in range(first, len(closes)):
        if t + 1 < slow:
            result.append(0)
            continue
        quick = math.fsum(closes[t + 1 - fast : t + 1]) / fast
        steady = math.fsum(closes[t + 1 - slow : t + 1]) / slow
        result.append(int(quick > steady))
    return result


def loop_excess(
    bars: list[tuple[float, float]], signals: list[int], costs: Costs, rates: list[float], a: int
) -> list[float]:
    """The excess return of each day from the second one on. `bars` are (open, close)."""
    side = (costs.commission_bps + costs.slippage_bps) / 10_000
    excess = []
    held = 0
    for t in range(1, len(bars)):
        value = 1.0
        if held:
            value *= bars[t][0] / bars[t - 1][1]
        wanted = signals[t - 1]
        if wanted != held:
            value *= 1 - side
        if wanted:
            value *= bars[t][1] / bars[t][0]
        if wanted and t == len(bars) - 1:
            value *= 1 - side
        excess.append(value - 1 - held * ((1 + rates[t]) ** (1 / a) - 1))
        held = wanted
    return excess


def loop_sharpe(excess: list[float], a: int) -> float | None:
    mean = math.fsum(excess) / len(excess)
    variance = math.fsum((value - mean) ** 2 for value in excess) / (len(excess) - 1)
    return None if variance < 1e-28 else mean / math.sqrt(variance) * math.sqrt(a)


def loop_walk_forward(
    group: list[Config], data: Market, days: int, rates: list[float]
) -> tuple[list[tuple[Any, ...]], list[float]]:
    """(params, train Sharpe, test Sharpe) of each fold, and the joined excess returns."""
    table = data.prices.iloc[-(days + 252) :]
    first = len(table) - days
    closes = list(table["adj_close"])
    factors = table["adj_close"] / table["close"]
    bars = list(zip(table["open"] * factors, closes, strict=True))[first:]
    a, costs = data.periods_per_year, group[0].costs
    signals = [
        loop_signals(closes, item.params["fast"], item.params["slow"], first) for item in group
    ]
    chosen: list[tuple[Any, float | None]] = []
    joined: list[int] = []
    start = 504
    while start + 126 <= days:
        best, best_sharpe = None, None
        for number in range(len(group)):
            sharpe = loop_sharpe(
                loop_excess(
                    bars[start - 504 : start],
                    signals[number][start - 504 : start],
                    costs,
                    rates[start - 504 : start],
                    a,
                ),
                a,
            )
            if sharpe is not None and (best_sharpe is None or sharpe > best_sharpe):
                best, best_sharpe = number, sharpe
        for t in range(start, start + 126):
            joined.append(0 if best is None else signals[best][t - 1])
        chosen.append((None if best is None else group[best].params, best_sharpe))
        start += 126
    excess = loop_excess(bars[503:start], [*joined, 0], costs, rates[503:start], a)
    folds = [
        (params, sharpe, loop_sharpe(excess[126 * k : 126 * (k + 1)], a))
        for k, (params, sharpe) in enumerate(chosen)
    ]
    return folds, excess


def close_to(value: float | None) -> Any:
    return None if value is None else pytest.approx(value, rel=1e-8)


def assert_matches_the_loop(
    result: WalkForward, group: list[Config], data: Market, days: int, rates: list[float]
) -> None:
    folds, excess = loop_walk_forward(group, data, days, rates)
    assert len(result.folds) == len(folds) == (days - 504) // 126
    for fold, (params, train, test) in zip(result.folds, folds, strict=True):
        assert (None if fold.config is None else fold.config.params) == params
        assert fold.train_sharpe == close_to(train)
        assert fold.test_sharpe == close_to(test)
    assert result.backtest is not None
    np.testing.assert_allclose(result.backtest.excess_returns, excess, rtol=1e-9, atol=1e-13)
    sharpe = loop_sharpe(excess, data.periods_per_year)
    trains = [train for _, train, _ in folds if train is not None]
    assert result.sharpe == close_to(sharpe)
    assert result.mean_train_sharpe == pytest.approx(sum(trains) / len(trains), rel=1e-8)
    if sharpe is not None and sum(trains) > 0:
        assert result.efficiency == pytest.approx(sharpe * len(trains) / sum(trains), rel=1e-8)
    else:
        assert result.efficiency is None
    assert result.unused_days == (days - 504) % 126


# Walk-forward


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("days", [630, 1000, 1260])
def test_walk_forward_matches_the_loop(seed: int, days: int) -> None:
    data = market(random_prices(1512, seed))
    group = grid(config(data, days, costs=Costs(3, 7)), GRID)
    assert_matches_the_loop(walk_forward(group, data), group, data, days, [0.02] * days)


def test_demo_walk_forward_matches_the_loop(demo: DemoData) -> None:
    for symbol, periods, costs in (("DM01", 252, US_COSTS), ("DMCOIN", 365, BTC_COSTS)):
        data = demo_market(demo, symbol, periods_per_year=periods)
        group = grid(config(data, 1260, costs=costs), GRID)
        result = walk_forward(group, data)
        assert (len(result.folds), result.unused_days, result.warm_up_days) == (6, 0, 252)
        assert_matches_the_loop(result, group, data, 1260, [0.02] * 1260)


def test_walk_forward_with_a_series_of_rates_matches_the_loop() -> None:
    prices = random_prices(1200, 9)
    values = np.linspace(-0.01, 0.06, 1200)
    rates = pd.Series(values, index=prices.index)
    data = market(prices, rates=rates[::3])  # a day without a rate uses the one before it
    group = grid(config(data, 900, rf="UST13W"), GRID)
    used = [values[t - t % 3] for t in range(300, 1200)]
    assert_matches_the_loop(walk_forward(group, data), group, data, 900, used)


def test_the_joined_signal_pays_only_for_changes() -> None:
    """A position that stays on across two test periods is not sold and bought again."""
    data = market(random_prices(1512, 3))
    result = walk_forward([config(data, 1260, "buy_hold")], data)
    assert result.backtest is not None
    paid = result.backtest.costs
    assert list(np.flatnonzero(paid)) == [0, len(paid) - 1]
    assert len(result.backtest.trades) == 1
    assert result.backtest.trades[0].entry_date == result.folds[0].test_start
    assert result.backtest.trades[0].exit_date == result.folds[-1].test_end


def test_the_first_test_day_trades_the_signal_of_the_new_choice() -> None:
    data = market(random_prices(1512, 4))
    group = grid(config(data, 1260), GRID)
    result = walk_forward(group, data)
    assert result.backtest is not None
    signals = {item.config_hash: evaluate(item, data).signals for item in group}
    for fold in result.folds:
        assert fold.config is not None
        chosen = signals[fold.config.config_hash]
        assert result.backtest.weights[fold.test_start] == chosen[fold.train_end]
        weights = result.backtest.weights[fold.test_start : fold.test_end]
        expected = chosen.shift(1)[fold.test_start : fold.test_end]
        pd.testing.assert_series_equal(weights, expected, check_names=False)
    assert len({str(fold.config) for fold in result.folds}) > 1  # the choice did change


def test_each_training_is_its_own_backtest() -> None:
    data = market(random_prices(1512, 5))
    item = config(data, 1260)
    signals = evaluate(item, data).signals
    for fold in walk_forward([item], data).folds:
        days = slice(fold.train_start, fold.train_end)
        assert len(data.prices[days]) == 504
        alone = run_backtest(
            data.prices[days],
            signals[days],
            symbol="DM01",
            currency="USD",
            periods_per_year=252,
            costs=US_COSTS,
            rf=0.02,
        )
        assert fold.train_sharpe == alone.metrics.sharpe


def test_the_choice_does_not_see_the_test_period() -> None:
    data = market(random_prices(1512, 6))
    group = grid(config(data, 1260), GRID)
    before = walk_forward(group, data).folds
    random = np.random.default_rng(0)
    for number, fold in enumerate(before):
        prices = data.prices.copy()
        later = prices.index >= fold.test_start
        shocks = np.exp(random.normal(0, 0.2, later.sum()))
        for name in prices.columns:
            prices.loc[later, name] *= shocks
        after = walk_forward(group, replace(data, prices=prices)).folds
        for old, new in zip(before[: number + 1], after, strict=False):
            assert (new.config, new.train_sharpe) == (old.config, old.train_sharpe)
        assert after[number].test_sharpe != fold.test_sharpe


def test_equal_sharpe_ratios_go_to_the_first() -> None:
    """Both are held all the time in a market that only rises, so their returns are equal."""
    data = market(random_prices(1000, 7))
    up = [config(data, 700, "sma_cross", params={"fast": fast, "slow": 20}) for fast in (6, 5)]
    rising = data.prices.copy()
    growth = np.exp(np.cumsum(np.where(np.arange(1000) % 2, 0.01, 0.001)))
    for name in rising.columns:
        rising[name] = growth
    for group in (up, up[::-1]):
        folds = walk_forward(group, replace(data, prices=rising)).folds
        assert [fold.config for fold in folds] == [group[0]]


@pytest.mark.parametrize(("days", "folds", "unused"), [(629, 0, 629), (630, 1, 0), (755, 1, 125)])
def test_too_few_days(days: int, folds: int, unused: int) -> None:
    data = market(random_prices(900))
    result = walk_forward([config(data, days)], data)
    assert (len(result.folds), result.unused_days) == (folds, unused)
    if not folds:
        assert result.backtest is result.sharpe is result.efficiency is None
        assert result.mean_train_sharpe is None
        assert result.cash_folds == 0


def test_cash_when_no_config_has_a_sharpe_ratio() -> None:
    """The price does not move at first, so there is no signal and no Sharpe ratio."""
    prices = random_prices(1512, 8)
    prices.iloc[: 252 + 504] = 100.0
    data = market(prices)
    group = grid(config(data, 1260), GRID)
    result = walk_forward(group, data)
    first = result.folds[0]
    assert (first.config, first.train_sharpe, first.test_sharpe) == (None, None, None)
    assert result.cash_folds == 1
    assert result.backtest is not None
    assert (result.backtest.excess_returns[: first.test_end] == 0).all()
    rest = [fold.train_sharpe for fold in result.folds[1:]]
    assert result.mean_train_sharpe == pytest.approx(np.mean(rest))  # type: ignore[arg-type]
    assert_matches_the_loop(result, group, data, 1260, [0.02] * 1260)

    prices.iloc[:] = 100.0
    result = walk_forward(group, data)
    assert result.cash_folds == len(result.folds) == 6
    assert result.sharpe is result.mean_train_sharpe is result.efficiency is None


def test_no_efficiency_without_a_positive_training() -> None:
    prices = random_prices(1512, 2)
    fall = np.exp(-0.002 * np.arange(1512))
    for name in prices.columns:
        prices[name] *= fall
    data = market(prices)
    result = walk_forward([config(data, 1260, "buy_hold")], data)
    assert result.mean_train_sharpe is not None
    assert result.mean_train_sharpe < 0
    assert result.sharpe is not None
    assert result.efficiency is None


def test_group_must_share_its_basis() -> None:
    data = market(random_prices(900))
    item = config(data, 700)
    with pytest.raises(ValueError, match="at least one config"):
        walk_forward([], data)
    for other in (replace(item, rf=0.03), replace(item, costs=BTC_COSTS), config(data, 699)):
        with pytest.raises(ValueError, match="use comparison_group"):
            walk_forward([item, other], data)
        walk_forward(comparison_group(item, [item, other]), data)


# Sensitivity


@pytest.mark.parametrize("seed", range(3))
def test_sensitivity_matches_the_loop(seed: int, demo: DemoData) -> None:
    data = demo_market(demo, "DM01") if seed == 0 else market(random_prices(1512, seed))
    item = config(data, 1260)
    result = sensitivity(item, data)
    table = data.prices
    closes = list(table["adj_close"])
    bars = list(zip(table["open"] * table["adj_close"] / table["close"], closes, strict=True))

    def sharpe(fast: int, slow: int) -> float | None:
        signals = loop_signals(closes, fast, slow, 252)
        return loop_sharpe(loop_excess(bars[252:], signals, US_COSTS, [0.02] * 1260, 252), 252)

    expected = {
        (fast, slow): sharpe(fast, slow)
        for fast in (16, 18, 20, 22, 24)
        for slow in (80, 90, 100, 110, 120)
    }
    assert result.sharpe == pytest.approx(expected.pop((20, 100)), rel=1e-8)
    found = {tuple(near.config.params.values()): near.sharpe for near in result.neighbours}
    assert found == pytest.approx(expected, rel=1e-8)
    positive = sum(value is not None and value > 0 for value in expected.values())
    assert (result.positive, result.positive_share) == (positive, positive / 24)
    assert (result.dropped, result.has_parameters, result.warm_up_days) == (0, True, 252)


def test_a_neighbour_without_a_sharpe_ratio_is_not_positive() -> None:
    data = market(random_prices(900).assign(open=5.0, high=5.0, low=5.0, close=5.0, adj_close=5.0))
    result = sensitivity(config(data, 600), data)
    assert result.sharpe is None
    assert len(result.neighbours) == 24
    assert (result.positive, result.positive_share) == (0, 0.0)


def test_sensitivity_at_the_edge_and_without_parameters() -> None:
    data = market(random_prices(900))
    edge = sensitivity(config(data, 600, params={"fast": 5, "slow": 20}), data)
    assert (len(edge.neighbours), edge.dropped) == (5, 9)
    none = sensitivity(config(data, 600, "buy_hold"), data)
    assert (none.neighbours, none.positive_share, none.has_parameters) == ((), None, False)


# The data that a config uses


def test_warm_up_is_the_252_days_before_the_start() -> None:
    data = market(random_prices(1512))
    for code in STRATEGIES:
        item = config(data, 1000, code)
        full = evaluate(item, data)
        assert full.warm_up_days == 252
        assert (full.n_obs, len(full.signals)) == (999, 1000)
        assert not full.signals.isna().any()
        less = replace(data, prices=data.prices.iloc[260:])
        pd.testing.assert_series_equal(evaluate(item, less).signals, full.signals)
        assert window_hash(item, less) == window_hash(item, data)
        shorter = replace(data, prices=data.prices.iloc[261:])
        assert evaluate(item, shorter).warm_up_days == 251
        assert window_hash(item, shorter) != window_hash(item, data)


def test_cash_until_the_signal_is_ready() -> None:
    data = market(random_prices(700))
    result = evaluate(config(data, 700), data)
    assert result.warm_up_days == 0
    assert result.signals.isna().sum() == 99
    assert (result.backtest.weights.iloc[:100] == 0).all()


def test_prices_after_the_end_are_not_used() -> None:
    data = market(random_prices(900))
    item = config(data, 600, end=data.prices.index[-50])
    cut = replace(data, prices=data.prices.iloc[:-49])
    assert window_hash(item, data) == window_hash(item, cut)
    assert evaluate(item, data).backtest.metrics == evaluate(item, cut).backtest.metrics


def test_window_hash_uses_the_filled_rates() -> None:
    prices = random_prices(400)
    rates = pd.Series(0.03, index=prices.index)
    data = market(prices, rates=rates)
    item = config(data, 100, rf="UST13W")
    original = window_hash(item, data)
    assert window_hash(item, replace(data, rates=rates[::4])) == original  # the same after filling
    for day, same in ((-100, True), (-99, False), (-1, False)):  # the first day has no return
        changed = rates.copy()
        changed.iloc[day] = 0.031
        assert (window_hash(item, replace(data, rates=changed)) == original) == same
    with pytest.raises(BacktestError, match="is required"):
        window_hash(item, market(prices))


def test_sharpe_per_period() -> None:
    data = market(random_prices(900))
    result = evaluate(config(data, 600), data)
    assert result.sharpe_per_period is not None
    excess = result.backtest.excess_returns
    assert result.sharpe_per_period == pytest.approx(excess.mean() / excess.std(ddof=1), rel=1e-12)


def test_bad_markets() -> None:
    data = market(random_prices(300))
    item = config(data, 100)
    with pytest.raises(ValueError, match="prices are of 2"):
        evaluate(item, replace(data, instrument_id=2))
    with pytest.raises(BacktestError, match="has 1 day") as caught:
        evaluate(item, replace(data, prices=data.prices.iloc[:-99]))
    assert caught.value.code == "INSUFFICIENT_DATA"


@pytest.mark.parametrize("code", STRATEGIES)
def test_same_input_gives_the_same_result(code: str, demo: DemoData) -> None:
    data = demo_market(demo, "DM02")
    item = config(data, 1260, code)
    group = [item, *neighbours(item).configs]
    one, two = walk_forward(group, data), walk_forward(group, data)
    assert (one.folds, one.sharpe, one.efficiency) == (two.folds, two.sharpe, two.efficiency)
    assert sensitivity(item, data) == sensitivity(item, data)

"""Permutation by circular shift (spec 07, section 6.2)."""

import math
from dataclasses import astuple, replace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from quanttouchstone.backtest import US_COSTS, Costs
from quanttouchstone.backtest.configs import Config
from quanttouchstone.backtest.strategies import STRATEGIES
from quanttouchstone.backtest.validation import Market, evaluate
from quanttouchstone.montecarlo import permutation as module
from quanttouchstone.montecarlo.markets import simulate_market
from quanttouchstone.montecarlo.permutation import permutation

LEVELS = [0.025, 0.05, 0.25, 0.5, 0.75, 0.95, 0.975]


def market(seed: int = 1, days: int = 900, **changes: Any) -> Market:
    options = {"volatility": 0.16, "mean_return": 0.05, "periods_per_year": 252} | changes
    return Market(1, "SIM", "USD", 252, simulate_market("gbm", days=days, seed=seed, **options))


def config(data: Market, days: int = 600, **changes: Any) -> Config:
    values: dict[str, Any] = {
        "strategy": "sma_cross",
        "params": {"fast": 10, "slow": 50},
        "instrument_ids": (1,),
        "start": data.prices.index[-days],
        "end": data.prices.index[-1],
        "costs": US_COSTS,
        "rf": 0.02,
        "seed": 3,
    }
    return Config(**(values | changes))


def family(base: Config, *slow: int) -> list[Config]:
    return [replace(base, params={"fast": f, "slow": s}) for f in (5, 10, 20) for s in slow]


def loop_sharpe(signals: pd.Series, closes: pd.Series, shift: int, side: float) -> float:
    """Sharpe ratio per period, with the asset's excess returns moved by `shift` days."""
    free = 1.02 ** (1 / 252) - 1
    prices = closes.tolist()
    asset = [prices[t] / prices[t - 1] - 1 - free for t in range(1, len(prices))]
    size = len(asset)
    values = []
    wanted = signals.tolist()
    before = 0.0
    for t in range(size):
        held = wanted[t]  # the close before the return of this day
        held = 0.0 if math.isnan(held) else held
        cost = abs(held - before) * side
        if t == size - 1:
            cost += held * side
        values.append(held * asset[(t - shift) % size] - cost)
        before = held
    mean = math.fsum(values) / size
    deviation = math.sqrt(math.fsum((x - mean) ** 2 for x in values) / (size - 1))
    return -math.inf if deviation <= 1e-14 else mean / deviation


def test_same_as_a_loop() -> None:
    data = market(days=560)
    base = config(data, days=310, costs=Costs(10, 5))
    group = [*family(base, 30, 50), replace(base, strategy="buy_hold", params={})]
    result = permutation(base, group, data, seed=1)

    closes = data.prices["adj_close"].iloc[-310:]
    signals = [evaluate(member, data).signals for member in group]
    actual = loop_sharpe(evaluate(base, data).signals, closes, 0, 0.0015)
    best = [
        max(loop_sharpe(series, closes, shift, 0.0015) for series in signals)
        for shift in range(70, 290)
    ]
    assert (result.lookback, result.first_shift, result.last_shift) == (50, 70, 289)
    assert (result.rounds, result.every_shift, result.configs) == (220, True, 7)
    assert result.sharpe == pytest.approx(actual * math.sqrt(252))
    assert result.p_value == (1 + sum(x >= actual for x in best)) / 221
    assert result.best_sharpe is not None
    assert astuple(result.best_sharpe) == pytest.approx(np.quantile(best, LEVELS) * 252**0.5)


# ---------- Lookback and shifts ----------


@pytest.mark.parametrize(
    ("code", "params", "expected"),
    [
        ("buy_hold", {}, 0),
        ("sma_cross", {"fast": 20, "slow": 100}, 100),
        ("ema_trend", {"n": 50}, 100),
        ("rsi_reversion", {"low": 30, "exit": 55}, 28 + 7),
        ("macd", {"fast": 12, "slow": 26, "signal": 9}, 52),
        ("bollinger", {"n": 20, "k": 2.0}, 20 + 7),
        ("donchian", {"n": 55, "m": 20}, 55 + 7),
        ("donchian", {"n": 10, "m": 40}, 40 + 7),
        ("random", {"hold": 10}, 0),
    ],
)
def test_lookback(code: str, params: dict[str, Any], expected: int) -> None:
    """Held for 2 and 7 days. The 95th percentile is 6.75, rounded up to 7."""
    held = np.array([0, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1], dtype=float)
    chosen = config(market(), strategy=code, params=params)
    assert module._lookback(chosen, held) == expected


def test_lookback_without_a_holding_period() -> None:
    assert module._long_hold(np.zeros(50)) == 0


def test_every_strategy_has_a_lookback() -> None:
    assert set(module.LOOKBACKS) == set(STRATEGIES)


def test_shifts_are_never_below_the_longest_lookback_plus_20(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression: with smaller shifts a signal meets the returns that made it, and nothing passes.

    The longest lookback of the group counts, not that of the config itself.
    """
    data = market()
    base = config(data)
    used: list[np.ndarray] = []
    original = module._best_ratios

    def record(asset: Any, held: Any, costs: Any, shifts: np.ndarray) -> Any:
        used.append(shifts)
        return original(asset, held, costs, shifts)

    monkeypatch.setattr(module, "_best_ratios", record)
    for rounds in (250, 10_000):
        used.clear()
        result = permutation(base, family(base, 50, 120), data, seed=1, rounds=rounds)
        assert (result.lookback, result.first_shift, result.last_shift) == (120, 140, 579)
        actual, shifts = used
        assert actual.tolist() == [0]
        assert shifts.min() >= 140
        assert shifts.max() <= 579
        assert len(set(shifts)) == len(shifts) == result.rounds == min(rounds, 440)
        assert result.every_shift == (rounds > 440)


def test_shifts_below_the_lookback_would_make_chance_look_too_good() -> None:
    """Why the limit exists: on random markets those shifts give higher Sharpe ratios."""
    differences = []
    for seed in range(40):
        data = market(seed)
        group = tuple(family(config(data), 50))
        asset, held, costs = module._positions(group, data)
        wrong = module._best_ratios(asset, held, costs, np.arange(1, 50))
        right = module._best_ratios(asset, held, costs, np.arange(70, 580))
        differences.append(wrong.mean() - right.mean())
    assert np.mean(differences) > 4 * np.std(differences) / math.sqrt(40)


@pytest.mark.parametrize(("returns", "count"), [(289, 200), (288, 199), (30, 0)])
def test_at_least_200_shifts(returns: int, count: int) -> None:
    data = market()
    base = config(data, days=returns + 1)
    result = permutation(base, [base], data, seed=1)
    assert max(0, result.last_shift - result.first_shift + 1) == count
    if count == 200:
        assert (result.rounds, result.every_shift, result.reason) == (200, True, None)
    else:
        assert (result.p_value, result.best_sharpe, result.rounds) == (None, None, 0)
        assert (result.reason, result.every_shift) == ("TOO_FEW_SHIFTS", False)


# ---------- The comparison group ----------


def test_only_the_comparison_group_takes_part() -> None:
    data = market()
    base = config(data)
    group = family(base, 50, 80)
    same = [replace(item, costs=Costs(1, 1), rf=0.05) for item in group]  # recalculated and dropped
    other_days = replace(base, start=data.prices.index[-500], params={"fast": 5, "slow": 250})
    result = permutation(base, group, data, seed=1)
    assert permutation(base, [*group, *same, other_days], data, seed=1) == result
    assert result.configs == 6
    assert result.lookback == 80


def test_more_configs_never_lower_the_p_value() -> None:
    data = market()
    base = config(data)
    wide = family(base, 50)
    alone = permutation(base, [base], data, seed=1)
    among = permutation(base, wide, data, seed=1)
    assert alone.lookback == among.lookback
    assert alone.sharpe == among.sharpe
    assert alone.p_value is not None
    assert among.p_value is not None
    assert among.p_value >= alone.p_value


def test_the_config_must_be_in_the_family() -> None:
    data = market()
    base = config(data)
    with pytest.raises(ValueError, match="must contain"):
        permutation(base, family(base, 80), data, seed=1)


def test_series_of_rates() -> None:
    data = market()
    rates = pd.Series(0.02, index=data.prices.index)
    base = config(data)
    expected = permutation(base, [base], data, seed=1)
    base = replace(base, rf="UST13W")
    assert permutation(base, [base], replace(data, rates=rates), seed=1) == expected


# ---------- Edges ----------


def test_no_trades_and_no_deviation_in_the_whole_group() -> None:
    data = market(days=400)
    never = config(data, days=400, params={"fast": 5, "slow": 60})
    flat = replace(data, prices=data.prices * 0 + 50.0)  # never crosses
    result = permutation(never, [*family(never, 50, 60), never], flat, seed=1)
    assert (result.p_value, result.reason) == (None, "ZERO_DEVIATION")
    assert (result.sharpe, result.best_sharpe, result.rounds) == (None, None, 0)


def test_configs_without_deviation_do_not_compete() -> None:
    held = np.ones((300, 1))
    nothing = np.zeros((300, 1))
    asset = np.random.default_rng(1).normal(-0.01, 0.001, 300)  # any trade loses
    shifts = np.arange(20, 280)
    both = module._best_ratios(
        asset, np.hstack([held, nothing]), np.hstack([nothing, nothing]), shifts
    )
    np.testing.assert_array_equal(both, module._best_ratios(asset, held, nothing, shifts))
    assert (both < 0).all()
    # Held, but the returns are all equal.
    same = module._best_ratios(np.full(300, 0.001), held, nothing, shifts)
    assert (same == -np.inf).all()
    assert module._summary(same, 1.0) is None


def test_hold_all_the_time_has_no_timing() -> None:
    """Without costs every shift has the same returns in another order: all count as equal."""
    data = market()
    base = config(data, strategy="buy_hold", params={}, costs=Costs(0, 0))
    result = permutation(base, [base], data, seed=1)
    assert result.p_value == 1
    assert (result.lookback, result.first_shift) == (0, 20)


def test_smallest_p_value() -> None:
    """A config that is far better than chance: 1 / (B + 1), never 0."""
    data = market(days=600)
    up = np.sin(np.arange(600) / 40) > 0
    prices = data.prices.mul(np.exp(np.cumsum(np.where(up, 0.02, -0.02))), axis=0)
    data = replace(data, prices=prices)
    base = config(data, days=400, params={"fast": 5, "slow": 20})
    result = permutation(base, [base], data, seed=1)
    assert result.p_value is not None
    assert result.p_value >= 1 / (result.rounds + 1)
    assert module._p_value(np.zeros(499), 1.0) == 1 / 500
    assert module._p_value(np.zeros(499), 0.0) == 1
    assert module._p_value(np.full(499, 1 - 1e-15), 1.0) == 1  # a rounding error apart
    assert module._p_value(np.full(499, 1 - 1e-9), 1.0) == 1 / 500


def test_same_seed_same_result() -> None:
    data = market()
    base = config(data)
    first, again, other = (
        permutation(base, [base], data, seed=seed, rounds=200) for seed in (1, 1, 2)
    )
    assert first == again
    assert first != other
    assert not first.every_shift


# ---------- On many markets ----------


def best_p_value(data: Market) -> float:
    """The p-value of the best config, as a user would choose it."""
    base = config(data, days=600)
    group = family(base, 30, 50)
    sharpes = [evaluate(item, data).backtest.metrics.sharpe or -math.inf for item in group]
    result = permutation(group[int(np.argmax(sharpes))], group, data, seed=1)
    assert result.p_value is not None
    assert 1 / (result.rounds + 1) <= result.p_value <= 1
    return result.p_value


def with_trends(data: Market, seed: int) -> Market:
    """Adds a drift that turns after 125 days on average (Sharpe ratio 4 for who knows it)."""
    turns = np.random.default_rng(seed).random(len(data.prices)) < 1 / 125
    drift = np.where(np.cumsum(turns) % 2 == 1, 1, -1) * 4 * 0.16 / 252
    return replace(data, prices=data.prices.mul(np.exp(np.cumsum(drift)), axis=0))


def test_random_markets_and_markets_with_trends() -> None:
    """Smaller than the calibration of spec 12, section 4 (issue #19), so the limits are wider.

    About 6% of random markets have p <= 0.05. A wrong range of shifts gives close to 0%.
    """
    markets = [market(seed, days=660) for seed in range(300)]
    by_chance = np.array([best_p_value(data) for data in markets])
    share = np.mean(by_chance <= 0.05)
    assert 0.02 <= share <= 0.11

    trends = [best_p_value(with_trends(data, seed)) for seed, data in enumerate(markets[:60])]
    assert np.mean(np.array(trends) <= 0.05) > 0.4
    assert np.median(trends) < np.median(by_chance) / 4

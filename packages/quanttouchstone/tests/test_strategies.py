"""Built-in strategies (spec 07, section 3).

The checks recalculate every day with a plain loop on whole numbers and fractions. That loop has no
rounding errors, so it also decides which values are equal.
"""

import itertools
import math
from dataclasses import replace
from fractions import Fraction
from typing import Any

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from quanttouchstone.backtest import BTC_COSTS, US_COSTS, run_backtest
from quanttouchstone.backtest import _random as backtest_random
from quanttouchstone.backtest.strategies import STRATEGIES, ParameterError, Strategy
from quanttouchstone.montecarlo import _random as montecarlo_random
from quanttouchstone.synthetic import DemoData, build_demo_data
from quanttouchstone.synthetic import _random as synthetic_random

CODES = [
    "buy_hold",
    "sma_cross",
    "ema_trend",
    "rsi_reversion",
    "macd",
    "bollinger",
    "donchian",
    "random",
]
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
LOWEST: dict[str, dict[str, Any]] = {
    "sma_cross": {"fast": 5, "slow": 20},
    "ema_trend": {"n": 20},
    "rsi_reversion": {"low": 15, "exit": 45},
    "macd": {"fast": 6, "slow": 20, "signal": 5},
    "bollinger": {"n": 10, "k": 1},
    "donchian": {"n": 10, "m": 5},
    "random": {"hold": 5},
}
HIGHEST: dict[str, dict[str, Any]] = {
    "sma_cross": {"fast": 50, "slow": 250},
    "ema_trend": {"n": 250},
    "rsi_reversion": {"low": 40, "exit": 75},
    "macd": {"fast": 18, "slow": 40, "signal": 15},
    "bollinger": {"n": 50, "k": 3},
    "donchian": {"n": 100, "m": 50},
    "random": {"hold": 20},
}
COMPANIES = [f"DM{number:02d}" for number in range(1, 61)]


def bars(closes: Any, highs: Any = None, lows: Any = None, ratio: Any = 1.0) -> pd.DataFrame:
    """Adjusted prices in, and `ratio` times as much for the prices before the adjustment."""
    closes = np.asarray(closes, dtype=float)
    highs = closes if highs is None else np.asarray(highs, dtype=float)
    lows = closes if lows is None else np.asarray(lows, dtype=float)
    return pd.DataFrame(
        {
            "open": closes * ratio,
            "high": highs * ratio,
            "low": lows * ratio,
            "close": closes * ratio,
            "adj_close": closes,
        },
        index=pd.date_range("2020-01-01", periods=len(closes)),
    )


def market(size: int, seed: int) -> pd.DataFrame:
    """Whole numbers with small steps, so equal prices and equal averages are common."""
    random = np.random.default_rng(seed)
    closes = 60 + np.abs(np.cumsum(random.integers(-3, 4, size)))
    return bars(closes, closes + random.integers(0, 3, size), closes - random.integers(0, 3, size))


def in_cents(prices: pd.DataFrame, seed: int) -> pd.DataFrame:
    """The same market with rounding errors: in cents, and with dividends or splits."""
    ratio = np.cumprod(np.random.default_rng(seed).choice([1, 1, 1, 7 / 9], len(prices)))[::-1]
    columns = [prices[name].to_numpy() / 100 for name in ("adj_close", "high", "low")]
    return bars(*columns, ratio=ratio)


def signals(code: str, prices: pd.DataFrame, params: Any = None, seed: int = 42) -> pd.Series:
    return STRATEGIES[code].signals(prices, USUAL[code] if params is None else params, seed=seed)


@st.composite
def configs(draw: st.DrawFn, code: str) -> dict[str, Any]:
    params: dict[str, Any] = {}
    for item in STRATEGIES[code].parameters:
        if item.kind == "integer":
            # Mostly short ones, so that the warm-up ends within the prices.
            top = min(item.maximum, item.minimum + 25)
            params[item.name] = draw(st.integers(item.minimum, top))
        else:
            params[item.name] = draw(st.integers(item.minimum * 4, item.maximum * 4)) / 4
    if code == "sma_cross":
        params["fast"] = min(params["fast"], params["slow"] - 1)
    return params


@pytest.fixture(scope="module")
def demo() -> DemoData:
    return build_demo_data()


def demo_prices(demo: DemoData, symbol: str) -> pd.DataFrame:
    table = demo.prices_daily
    return table[table["symbol"] == symbol].set_index("date")


# Short examples, worked out by hand


def last(series: pd.Series, count: int) -> list[float]:
    return list(series.iloc[-count:])


def test_buy_hold_by_hand() -> None:
    assert list(signals("buy_hold", bars([3, 2, 1]))) == [1, 1, 1]


def test_sma_cross_by_hand() -> None:
    # Day 19: both averages are 100. Day 20: 102 and 100.5. Then the fast one falls below.
    result = signals("sma_cross", bars([100] * 20 + [110, 80]), {"fast": 5, "slow": 20})
    assert result.iloc[:19].isna().all()
    assert last(result, 3) == [0, 1, 0]  # day 21: 98 and 99.5


def test_ema_trend_by_hand() -> None:
    # alpha = 2/21, so 121 lifts the average from 100 to 102. A close of 102 is equal to it.
    result = signals("ema_trend", bars([100] * 20 + [121, 102, 103]), {"n": 20})
    assert result.iloc[:19].isna().all()
    assert last(result, 4) == [0, 1, 0, 1]


def test_rsi_reversion_by_hand() -> None:
    # 14 changes: one of +1 and four of -1 in total, so RSI = 100 * 1 / 5 = 20.
    closes = [100, 101, 100, 99, 98, 97, *[97] * 9]
    assert last(signals("rsi_reversion", bars(closes), {"low": 21, "exit": 50}), 1) == [1]
    assert last(signals("rsi_reversion", bars(closes), {"low": 20, "exit": 50}), 1) == [0]

    # The averages are 1/14 and 4/14. A rise of 3 on day 15 makes the sums (13 + 42) / 14 and
    # 52 / 14, so RSI = 5500 / 107 = 51.4: above 50 and 51, not above 52.
    closes.append(100)
    for leave, expected in ((50, 0), (51, 0), (52, 1)):
        result = signals("rsi_reversion", bars(closes), {"low": 21, "exit": leave})
        assert result.iloc[:14].isna().all()
        assert last(result, 2) == [1, expected]


def test_rsi_equal_to_the_exit_by_hand() -> None:
    # Day 14: gains 2 and losses 8, so RSI = 20. The sums of day 15 are 13 * 2 + 14 * rise and
    # 13 * 8 = 104. A rise of 78/14 makes them equal, so RSI is 50 and the asset is kept.
    start = [100, 102, 94, *[94] * 12]
    params = {"low": 21, "exit": 50}
    equal = signals("rsi_reversion", bars([*start, 94 + 78 / 14]), params)
    above = signals("rsi_reversion", bars([*start, 94 + 6]), params)
    assert last(equal, 2) == [1, 1]
    assert last(above, 2) == [1, 0]


def test_rsi_equal_to_the_entry_by_hand() -> None:
    # In cents: +1 and -3, so RSI = 25. The subtraction of prices leaves a rounding error.
    for price in range(5000, 15000, 100):
        closes = np.array([price, price + 1, price - 2, *[price - 2] * 12]) / 100
        assert last(signals("rsi_reversion", bars(closes), {"low": 25, "exit": 50}), 1) == [0]
        assert last(signals("rsi_reversion", bars(closes), {"low": 26, "exit": 50}), 1) == [1]


def test_macd_by_hand() -> None:
    # Flat: MACD = signal = 0. A rise lifts MACD at once and the signal by a third of that.
    # After a fall far below the start MACD is negative and the signal is above it.
    result = signals("macd", bars([100] * 24 + [110, 50]), {"fast": 6, "slow": 20, "signal": 5})
    assert result.iloc[:23].isna().all()
    assert last(result, 3) == [0, 1, 0]


def test_bollinger_by_hand() -> None:
    # Day 9: mean 99, deviation sqrt(10) = 3.16, so the lower line is 95.8 and 90 is below it.
    # Days 10 and 11: means 98.5 and 98, so 95 is below the middle line and it is held.
    result = signals("bollinger", bars([100] * 9 + [90, 95, 95]), {"n": 10, "k": 1})
    assert result.iloc[:9].isna().all()
    assert last(result, 3) == [1, 1, 1]
    # Mean of the last 10 with x: (8 * 100 + 90 + x) / 10 = x, so x = 890 / 9.
    for close, expected in ((890 / 9 - 0.01, 1), (890 / 9, 0), (890 / 9 + 0.01, 0)):
        result = signals("bollinger", bars([100] * 9 + [90, close]), {"n": 10, "k": 1})
        assert last(result, 2) == [1, expected]


def test_donchian_by_hand() -> None:
    closes = [100] * 10 + [105, 106, 95, 94]
    highs = [105] * 10 + [120, 121, 95, 94]
    lows = [95] * 10 + [100, 100, 80, 80]
    result = signals("donchian", bars(closes, highs, lows), {"n": 10, "m": 5})
    assert result.iloc[:10].isna().all()
    # 105 is equal to the highest high. The day before has a high of 120, so 106 is not above it.
    assert last(result, 4) == [0, 0, 0, 0]

    highs[10] = 105
    result = signals("donchian", bars(closes, highs, lows), {"n": 10, "m": 5})
    # 106 is above 105 (its own high of 121 does not count). 95 is equal to the lowest low of the
    # 5 days before. 94 is above the low of 80 of the day before, so it is held too.
    assert last(result, 4) == [0, 1, 1, 1]
    lows[12] = 95
    result = signals("donchian", bars(closes, highs, lows), {"n": 10, "m": 5})
    assert last(result, 4) == [0, 1, 1, 0]


def test_random_by_hand() -> None:
    draws = backtest_random.stream(42, "random").random(300)
    held = bool(draws[0] < 0.5)
    expected = [held]
    for draw in draws[1:]:
        held = held != (draw < 0.1)
        expected.append(held)
    assert list(signals("random", bars([1] * 300))) == expected


# Against the loop


def mean(values: list[Fraction]) -> Fraction:
    return sum(values, Fraction(0)) / len(values)


def loop_ema(values: list[Fraction], n: int) -> list[Fraction]:
    """The first item belongs to row n - 1 of `values`."""
    averages = [mean(values[:n])]
    for value in values[n:]:
        averages.append(Fraction(2, n + 1) * value + Fraction(n - 1, n + 1) * averages[-1])
    return averages


def loop(code: str, prices: pd.DataFrame, params: dict[str, Any]) -> list[float]:
    closes, highs, lows = (
        [Fraction(int(value)) for value in prices[name]] for name in ("adj_close", "high", "low")
    )
    size = len(closes)
    state: list[float] = [math.nan] * size
    enter: Any
    leave: Any

    if code in ("sma_cross", "ema_trend", "macd"):
        if code == "sma_cross":
            fast, slow = params["fast"], params["slow"]
            for t in range(slow - 1, size):
                window = closes[: t + 1]
                state[t] = float(mean(window[-fast:]) > mean(window[-slow:]))
        elif code == "ema_trend":
            n = params["n"]
            if size >= n:
                for t, average in enumerate(loop_ema(closes, n), start=n - 1):
                    state[t] = float(closes[t] > average)
        else:
            fast, slow, signal = params["fast"], params["slow"], params["signal"]
            if size >= slow + signal - 1:
                quick = loop_ema(closes, fast)[slow - fast :]
                line = [a - b for a, b in zip(quick, loop_ema(closes, slow), strict=True)]
                average = loop_ema(line, signal)
                for t, value in enumerate(average, start=slow + signal - 2):
                    state[t] = float(line[t - slow + 1] > value)
        return state

    if code == "rsi_reversion":
        start = 14
        gains = [max(b - a, Fraction(0)) for a, b in itertools.pairwise(closes)]
        losses = [max(a - b, Fraction(0)) for a, b in itertools.pairwise(closes)]
        strength = {}
        if size > 14:
            gain, loss = mean(gains[:14]), mean(losses[:14])
            for t in range(14, size):
                if t > 14:
                    gain = (gain * 13 + gains[t - 1]) / 14
                    loss = (loss * 13 + losses[t - 1]) / 14
                strength[t] = 100 * gain / (gain + loss) if gain + loss else Fraction(50)
        enter = lambda t: strength[t] < params["low"]  # noqa: E731
        leave = lambda t: strength[t] > params["exit"]  # noqa: E731
    elif code == "bollinger":
        n, k = params["n"], Fraction(params["k"])
        start = n - 1

        def enter(t: int) -> bool:
            window = closes[t - n + 1 : t + 1]
            middle = mean(window)
            variance = sum(((value - middle) ** 2 for value in window), Fraction(0)) / (n - 1)
            return closes[t] < middle and (middle - closes[t]) ** 2 > k**2 * variance

        leave = lambda t: closes[t] >= mean(closes[t - n + 1 : t + 1])  # noqa: E731
    else:
        n, m = params["n"], params["m"]
        start = max(n, m)
        enter = lambda t: closes[t] > max(highs[t - n : t])  # noqa: E731
        leave = lambda t: closes[t] < min(lows[t - m : t])  # noqa: E731

    held = False
    for t in range(start, size):
        held = not leave(t) if held else enter(t)
        state[t] = float(held)
    return state


@pytest.mark.parametrize("code", CODES[1:-1])
@settings(deadline=None)
@given(data=st.data(), size=st.integers(1, 110), seed=st.integers(0, 2**32 - 1))
def test_matches_the_loop(code: str, data: st.DataObject, size: int, seed: int) -> None:
    params = data.draw(configs(code))
    whole = market(size, seed)
    expected = loop(code, whole, params)
    for prices in (whole, in_cents(whole, seed)):
        np.testing.assert_array_equal(signals(code, prices, params), expected)


@pytest.mark.parametrize("code", CODES[1:-1])
def test_demo_company_matches_the_loop(code: str, demo: DemoData) -> None:
    """Fractions of long prices are slow, so this is one company and its first 300 days."""
    prices = demo_prices(demo, "DM01").iloc[:300]
    factor = prices["adj_close"] / prices["close"]
    # Whole numbers for the loop: adjusted prices in steps of 1e-8.
    steps = pd.DataFrame(
        {
            "adj_close": prices["adj_close"],
            "high": prices["high"] * factor,
            "low": prices["low"] * factor,
        }
    )
    steps = (steps * 1e8).round()
    actual = signals(code, prices)
    np.testing.assert_array_equal(actual, loop(code, steps, USUAL[code]))
    assert set(actual.dropna()) == {0, 1}


# Rules that always hold


def assert_blind_to_the_future(
    strategy: Strategy, prices: pd.DataFrame, params: Any, day: int, seed: int
) -> None:
    """The signals up to and including row `day` do not use a later row."""
    expected = strategy.signals(prices, params, seed=seed).iloc[: day + 1]
    cut = strategy.signals(prices.iloc[: day + 1], params, seed=seed)
    pd.testing.assert_series_equal(cut, expected, check_exact=True)

    changed = prices.copy()
    factors = np.random.default_rng(seed).uniform(0.5, 2, (len(prices) - day - 1, 5))
    changed.iloc[day + 1 :] *= factors
    after = strategy.signals(changed, params, seed=seed).iloc[: day + 1]
    pd.testing.assert_series_equal(after, expected, check_exact=True)


def check_blind_to_the_future(strategy: Strategy) -> None:
    # Without the option, two kinds of failure at once are not an AssertionError.
    @settings(deadline=None, database=None, report_multiple_bugs=False)
    @given(data=st.data(), size=st.integers(2, 130), seed=st.integers(0, 2**32 - 1))
    def check(data: st.DataObject, size: int, seed: int) -> None:
        params = data.draw(configs(strategy.code))
        day = data.draw(st.integers(0, size - 2))
        prices = in_cents(market(size, seed), seed)
        assert_blind_to_the_future(strategy, prices, params, day, seed)

    check()


@pytest.mark.parametrize("code", CODES)
def test_does_not_see_the_future(code: str) -> None:
    check_blind_to_the_future(STRATEGIES[code])


def buy_before_a_rise(prices: pd.DataFrame, params: Any, seed: int) -> Any:
    close = prices["adj_close"]
    return (close.shift(-1) > close).to_numpy()


def stay_before_a_rise(prices: pd.DataFrame, params: Any, seed: int) -> Any:
    """An honest strategy that skips the exit if the next close is higher."""
    honest = STRATEGIES["sma_cross"]._held(prices, params, seed)
    return honest | (np.roll(honest, 1) & buy_before_a_rise(prices, params, seed))


def assert_blind_on_every_day(strategy: Strategy) -> None:
    """Like G2 with `g2_cuts = all`: one random day misses a cheat that is rarely visible."""
    prices, params = in_cents(market(200, seed=6), seed=6), LOWEST.get(strategy.code, {})
    for day in range(len(prices) - 1):
        assert_blind_to_the_future(strategy, prices, params, day, seed=day)


@pytest.mark.parametrize("code", CODES)
def test_does_not_see_the_future_on_any_day(code: str) -> None:
    assert_blind_on_every_day(STRATEGIES[code])


def test_a_strategy_that_uses_the_close_of_tomorrow_is_caught() -> None:
    cheat = replace(STRATEGIES["sma_cross"], _held=buy_before_a_rise)
    with pytest.raises(AssertionError, match="Series are different"):
        check_blind_to_the_future(cheat)
    with pytest.raises(AssertionError, match="Series are different"):
        assert_blind_on_every_day(cheat)


def test_a_strategy_that_seldom_uses_tomorrow_is_caught() -> None:
    cheat = replace(STRATEGIES["sma_cross"], _held=stay_before_a_rise)
    with pytest.raises(AssertionError, match="Series are different"):
        assert_blind_on_every_day(cheat)


@pytest.mark.parametrize("code", CODES)
def test_demo_does_not_see_the_future(code: str, demo: DemoData) -> None:
    for symbol in ("DM01", "DMCOIN"):
        prices = demo_prices(demo, symbol)[["open", "high", "low", "close", "adj_close"]]
        for day in range(0, len(prices) - 1, 97):
            assert_blind_to_the_future(STRATEGIES[code], prices, USUAL[code], day, seed=day)


@pytest.mark.parametrize("code", CODES)
@settings(deadline=None)
@given(
    data=st.data(),
    size=st.integers(1, 130),
    seed=st.integers(0, 2**32 - 1),
    factor=st.floats(1e-3, 1e3),
)
def test_the_price_unit_does_not_matter(
    code: str, data: st.DataObject, size: int, seed: int, factor: float
) -> None:
    params = data.draw(configs(code))
    prices = market(size, seed)
    one, other = signals(code, prices, params), signals(code, prices * factor, params)
    pd.testing.assert_series_equal(one, other, check_exact=True)


@pytest.mark.parametrize("code", CODES)
def test_only_the_adjusted_prices_matter(code: str) -> None:
    whole = market(130, seed=3)
    for seed in range(5):
        prices = in_cents(whole, seed)
        assert (prices["close"] != prices["adj_close"]).any()
        pd.testing.assert_series_equal(
            signals(code, prices, LOWEST.get(code)), signals(code, whole, LOWEST.get(code))
        )


@pytest.mark.parametrize("code", CODES)
def test_input_is_not_changed(code: str) -> None:
    prices, params = market(130, seed=1), dict(USUAL[code])
    before = prices.copy()
    signals(code, prices, params)
    pd.testing.assert_frame_equal(prices, before)
    assert params == USUAL[code]


# Random


def test_random_does_not_depend_on_the_number_of_days() -> None:
    full = signals("random", bars([1] * 400))
    for size in range(1, 400):
        assert list(signals("random", bars([1] * size))) == list(full.iloc[:size])


def test_random_uses_the_seed_only() -> None:
    first, second = market(500, seed=1), market(500, seed=2)
    assert list(signals("random", first, seed=7)) == list(signals("random", second, seed=7))
    assert list(signals("random", first, seed=7)) != list(signals("random", first, seed=8))


def test_random_is_the_same_on_every_machine() -> None:
    # Never change these to make the test pass: old results could not be repeated any more.
    result = signals("random", bars([1] * 40), {"hold": 5})
    assert (
        "".join(str(int(value)) for value in result) == "0000111110000000000000000000011111000001"
    )


@pytest.mark.parametrize("hold", [5, 10, 20])
def test_random_holds_and_rests_for_the_same_time(hold: int) -> None:
    held = signals("random", bars([1] * 200_000), {"hold": hold}).to_numpy()
    edges = np.flatnonzero(np.diff(held)) + 1
    lengths = np.diff(edges)  # without the first and the last period, which are cut off
    after_change = held[edges[:-1]]
    assert lengths[after_change == 1].mean() == pytest.approx(hold, rel=0.05)
    assert lengths[after_change == 0].mean() == pytest.approx(hold, rel=0.05)
    assert held.mean() == pytest.approx(0.5, abs=0.02)


def test_random_starts_held_half_of_the_time() -> None:
    day = bars([1])
    starts = [signals("random", day, seed=seed).iloc[0] for seed in range(4000)]
    assert np.mean(starts) == pytest.approx(0.5, abs=0.03)


def test_random_needs_a_seed() -> None:
    strategy = STRATEGIES["random"]
    with pytest.raises(ValueError, match="random needs a seed"):
        strategy.signals(bars([1, 2]), {"hold": 5})
    with pytest.raises(ValueError, match="seed must be at least 0"):
        strategy.signals(bars([1, 2]), {"hold": 5}, seed=-1)
    assert [code for code in CODES if STRATEGIES[code].needs_seed] == ["random"]


def test_random_streams_of_the_modules_are_apart() -> None:
    keys = {backtest_random.MODULE_KEY, montecarlo_random.MODULE_KEY, synthetic_random.MODULE_KEY}
    assert len(keys) == 3
    first = backtest_random.stream(42, "random").random(5)
    assert list(first) != list(montecarlo_random.stream(42, "bootstrap").random(5))


# Edges


@pytest.mark.parametrize("params", [USUAL, LOWEST, HIGHEST])
@pytest.mark.parametrize("code", CODES[1:-1])
def test_flat_prices_are_never_bought(code: str, params: dict[str, dict[str, Any]]) -> None:
    """Every comparison is between equal values."""
    for price in (100, 0.1, 33.33):
        result = signals(code, bars([price] * 300), params[code])
        assert set(result.dropna()) == {0}


@pytest.mark.parametrize("params", [USUAL, LOWEST, HIGHEST])
@pytest.mark.parametrize("code", CODES)
def test_warm_up(code: str, params: dict[str, dict[str, Any]]) -> None:
    chosen = params.get(code, {})
    days = STRATEGIES[code].warm_up(chosen)
    prices = market(days + 2, seed=4)
    for size in range(max(days - 2, 1), days + 3):  # also prices shorter than the warm-up
        result = signals(code, prices.iloc[:size], chosen)
        assert list(result.isna()) == [row < days for row in range(size)]
        assert set(result.dropna()) <= {0, 1}


def test_length_of_the_warm_up() -> None:
    lengths = {code: STRATEGIES[code].warm_up(USUAL[code]) for code in CODES}
    assert lengths == {
        "buy_hold": 0,
        "sma_cross": 99,
        "ema_trend": 49,
        "rsi_reversion": 14,
        "macd": 33,
        "bollinger": 19,
        "donchian": 55,
        "random": 0,
    }
    # Both the entry and the exit need their full window.
    assert STRATEGIES["donchian"].warm_up({"n": 10, "m": 50}) == 50


@pytest.mark.parametrize("code", CODES)
def test_prices_shorter_than_the_warm_up_stay_in_cash(code: str) -> None:
    prices = market(10, seed=1)
    result = run_backtest(
        prices,
        signals(code, prices),
        symbol="TEST",
        currency="USD",
        periods_per_year=252,
        costs=US_COSTS,
        rf=0.02,
    )
    if STRATEGIES[code].warm_up(USUAL[code]):
        assert result.trades == ()


def test_bad_prices() -> None:
    prices = market(130, seed=1)
    with pytest.raises(TypeError, match="DataFrame"):
        signals("buy_hold", prices["close"])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="ascending"):
        signals("random", prices.iloc[::-1])
    for column in ("adj_close", "close", "high", "low"):
        bad = prices.copy()
        bad.loc[bad.index[3], column] = math.nan
        with pytest.raises(ValueError, match=rf"^{column} is missing .*row 3"):
            signals("donchian", bad)


# Registry and parameters


def test_registry_matches_the_spec() -> None:
    table = {
        code: {p.name: (p.kind, p.minimum, p.maximum) for p in strategy.parameters}
        for code, strategy in STRATEGIES.items()
    }
    assert list(table) == CODES
    assert table == {
        "buy_hold": {},
        "sma_cross": {"fast": ("integer", 5, 50), "slow": ("integer", 20, 250)},
        "ema_trend": {"n": ("integer", 20, 250)},
        "rsi_reversion": {"low": ("integer", 15, 40), "exit": ("integer", 45, 75)},
        "macd": {
            "fast": ("integer", 6, 18),
            "slow": ("integer", 20, 40),
            "signal": ("integer", 5, 15),
        },
        "bollinger": {"n": ("integer", 10, 50), "k": ("decimal", 1, 3)},
        "donchian": {"n": ("integer", 10, 100), "m": ("integer", 5, 50)},
        "random": {"hold": ("integer", 5, 20)},
    }
    assert all(strategy.code == code for code, strategy in STRATEGIES.items())
    assert {c: s.less_than for c, s in STRATEGIES.items() if s.less_than} == {
        "sma_cross": (("fast", "slow"),)
    }


EVERY_PARAMETER = [(code, item) for code in CODES for item in STRATEGIES[code].parameters]


@pytest.mark.parametrize(("code", "item"), EVERY_PARAMETER)
def test_limits(code: str, item: Any) -> None:
    strategy = STRATEGIES[code]
    assert strategy.check(LOWEST[code])[item.name] == item.minimum
    assert strategy.check(HIGHEST[code])[item.name] == item.maximum

    step = 1 if item.kind == "integer" else 0.001
    wrong = [item.minimum - step, item.maximum + step, math.nan, math.inf, -math.inf, 10**400]
    wrong += [str(item.minimum), None, True, np.True_, [item.minimum], 20 + 1j]
    if item.kind == "integer":
        wrong.append(item.minimum + 0.5)
    for value in wrong:
        with pytest.raises(ParameterError) as error:
            strategy.check(USUAL[code] | {item.name: value})
        message = str(error.value)
        assert message.startswith(f"{code}: {item.name} must be ")
        assert f"from {item.minimum} to {item.maximum}, got " in message


@pytest.mark.parametrize("code", CODES[1:])
def test_missing_and_unknown_parameters(code: str) -> None:
    strategy = STRATEGIES[code]
    for item in strategy.parameters:
        params = {name: value for name, value in USUAL[code].items() if name != item.name}
        with pytest.raises(
            ParameterError,
            match=rf"{item.name} is missing.* from {item.minimum} to {item.maximum}",
        ):
            strategy.check(params)
    with pytest.raises(ParameterError, match=r"'window' is not a parameter.* from \d+ to \d+"):
        strategy.check(USUAL[code] | {"window": 5})


def test_every_problem_is_in_one_message() -> None:
    with pytest.raises(ParameterError) as error:
        STRATEGIES["sma_cross"].check({"fast": 4, "extra": 1})
    assert str(error.value) == (
        "sma_cross: fast must be a whole number from 5 to 50, got 4; "
        "slow is missing: it must be a whole number from 20 to 250; "
        "'extra' is not a parameter: the parameters are "
        "fast (a whole number from 5 to 50), slow (a whole number from 20 to 250)"
    )
    with pytest.raises(ParameterError, match="the parameters are none"):
        STRATEGIES["buy_hold"].check({"n": 5})
    with pytest.raises(ParameterError, match="mapping"):
        STRATEGIES["buy_hold"].check([])  # type: ignore[arg-type]


def test_fast_must_be_less_than_slow() -> None:
    strategy = STRATEGIES["sma_cross"]
    assert strategy.check({"fast": 29, "slow": 30}) == {"fast": 29, "slow": 30}
    for fast in (30, 31):
        with pytest.raises(ParameterError, match=f"less than slow, got fast={fast} and slow=30"):
            strategy.signals(market(50, seed=1), {"fast": fast, "slow": 30})


def test_2_and_2_0_are_the_same() -> None:
    strategy = STRATEGIES["bollinger"]
    prices = market(100, seed=2)
    expected = strategy.signals(prices, {"n": 20, "k": 2.0})
    for n in (20, 20.0, np.int64(20), np.float64(20)):
        for k in (2, 2.0, np.int64(2), np.float64(2), 2 + 1e-12):
            checked = strategy.check({"k": k, "n": n})
            assert checked == {"n": 20, "k": 2.0}
            assert (type(checked["n"]), type(checked["k"])) == (int, float)
            pd.testing.assert_series_equal(strategy.signals(prices, {"n": n, "k": k}), expected)


# With the backtest


@pytest.mark.parametrize("code", CODES)
def test_demo_backtests(code: str, demo: DemoData) -> None:
    for symbol in [*COMPANIES, "DMCOIN"]:
        coin = symbol == "DMCOIN"
        prices = demo_prices(demo, symbol)
        wanted = signals(code, prices)
        result = run_backtest(
            prices,
            wanted,
            symbol=symbol,
            currency="USD",
            periods_per_year=365 if coin else 252,
            costs=BTC_COSTS if coin else US_COSTS,
            rf=0.02,
        )
        assert list(result.weights.iloc[1:]) == list(wanted.fillna(0).iloc[:-1])
        assert (result.equity > 0).all()
        assert result.metrics.sharpe is not None
        assert len(result.trades) == 1 if code == "buy_hold" else len(result.trades) >= 3

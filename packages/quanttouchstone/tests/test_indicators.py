"""Indicators against numbers worked out by hand and against plain loops (spec 06, section 2).

Every price and volume here is made up.
"""

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from quanttouchstone.indicators import (
    bollinger,
    ema,
    ema_distance,
    macd,
    rsi,
    sma,
    volume_ratio,
)

NAN = math.nan


def daily(values: list[Any]) -> pd.Series:
    index = pd.bdate_range("2001-01-01", periods=len(values))
    return pd.Series(values, index=index, dtype="float64")


def check(actual: pd.Series, expected: list[float]) -> None:
    np.testing.assert_allclose(actual.to_numpy(), expected, rtol=1e-9, atol=1e-9)


def random_walk(rows: int, seed: int = 1) -> pd.Series:
    steps = np.random.default_rng(seed).normal(0.0003, 0.02, rows)
    return daily(list(100 * np.exp(np.cumsum(steps))))


# ---------- The formulas again, as loops that follow the text of the spec ----------


def loop_sma(x: list[float], n: int) -> list[float]:
    return [NAN if t < n - 1 else sum(x[t - n + 1 : t + 1]) / n for t in range(len(x))]


def loop_ema(x: list[float], n: int) -> list[float]:
    alpha = 2 / (n + 1)
    out: list[float] = []
    for t in range(len(x)):
        if t < n - 1:
            out.append(NAN)
        elif t == n - 1:
            out.append(sum(x[:n]) / n)
        else:
            out.append(alpha * x[t] + (1 - alpha) * out[t - 1])
    return out


def loop_rsi(x: list[float], n: int) -> list[float]:
    out = [NAN] * len(x)
    gain = loss = 0.0
    for t in range(1, len(x)):
        up, down = max(x[t] - x[t - 1], 0), max(x[t - 1] - x[t], 0)
        if t <= n:
            gain, loss = gain + up / n, loss + down / n
        else:
            gain, loss = (gain * (n - 1) + up) / n, (loss * (n - 1) + down) / n
        if t >= n:
            if loss == 0:
                out[t] = 50 if gain == 0 else 100
            else:
                out[t] = 100 - 100 / (1 + gain / loss)
    return out


def loop_macd(x: list[float], fast: int, slow: int, signal: int) -> tuple[list[float], ...]:
    line = [a - b for a, b in zip(loop_ema(x, fast), loop_ema(x, slow), strict=True)]
    start = slow - 1
    signal_line = [NAN] * start + loop_ema(line[start:], signal)
    return line, signal_line, [a - b for a, b in zip(line, signal_line, strict=True)]


def loop_bollinger(x: list[float], n: int, k: float) -> tuple[list[float], ...]:
    middle, upper, lower = loop_sma(x, n), [NAN] * len(x), [NAN] * len(x)
    for t in range(n - 1, len(x)):
        squares = sum((value - middle[t]) ** 2 for value in x[t - n + 1 : t + 1])
        sigma = math.sqrt(squares / (n - 1))
        upper[t], lower[t] = middle[t] + k * sigma, middle[t] - k * sigma
    return middle, upper, lower


def loop_volume_ratio(x: list[float], n: int) -> list[float]:
    return [NAN if t < n else x[t] / (sum(x[t - n : t]) / n) for t in range(len(x))]


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_defaults_match_the_loops(seed: int) -> None:
    close = random_walk(300, seed)
    x = close.tolist()
    check(sma(close), loop_sma(x, 20))
    check(ema(close), loop_ema(x, 50))
    check(rsi(close), loop_rsi(x, 14))
    lines = macd(close)
    for name, expected in zip(lines, loop_macd(x, 12, 26, 9), strict=True):
        check(lines[name], expected)
    bands = bollinger(close)
    for name, expected in zip(bands, loop_bollinger(x, 20, 2), strict=True):
        check(bands[name], expected)
    distance = [100 * (c - e) / e for c, e in zip(x, loop_ema(x, 50), strict=True)]
    check(ema_distance(close), distance)
    check(volume_ratio(close * 1000), loop_volume_ratio([c * 1000 for c in x], 20))


# ---------- Worked out by hand ----------


def test_sma_by_hand() -> None:
    # (1+2+3)/3 = 2, (2+3+7)/3 = 4, (3+7+11)/3 = 7
    check(sma(daily([1, 2, 3, 7, 11]), 3), [NAN, NAN, 2, 4, 7])


def test_ema_by_hand() -> None:
    # n = 3, alpha = 2/4 = 0.5. Start (2+4+6)/3 = 4, then (10+4)/2 = 7, then (3+7)/2 = 5.
    # pandas ewm(span=3, adjust=False) starts with 2 instead and ends with 5.125.
    close = daily([2, 4, 6, 10, 3])
    check(ema(close, 3), [NAN, NAN, 4, 7, 5])
    assert close.ewm(span=3, adjust=False).mean().iloc[-1] == pytest.approx(5.125)


def test_ema_distance_by_hand() -> None:
    # EMA is 4, 7, 5 as above: 6/4 - 1 = 50%, 10/7 - 1 = 42.857142857%, 3/5 - 1 = -40%
    check(ema_distance(daily([2, 4, 6, 10, 3]), 3), [NAN, NAN, 50, 300 / 7, -40])


def test_rsi_by_hand() -> None:
    # n = 2, changes +2, -1, +3, -4.
    # Row 2: gain (2+0)/2 = 1, loss (0+1)/2 = 0.5, ratio 2, RSI 100 - 100/3 = 66.666...
    # Row 3: gain (1+3)/2 = 2, loss (0.5+0)/2 = 0.25, ratio 8, RSI 100 - 100/9 = 88.888...
    # Row 4: gain (2+0)/2 = 1, loss (0.25+4)/2 = 2.125, RSI 100*1/3.125 = 32
    check(rsi(daily([10, 12, 11, 14, 10]), 2), [NAN, NAN, 200 / 3, 800 / 9, 32])


def test_rsi_14_by_hand() -> None:
    # 14 changes: +1 seven times and -1 seven times, so gain = loss = 0.5 and RSI = 50.
    # Then +7.5: gain (0.5*13 + 7.5)/14 = 1, loss 6.5/14 = 13/28, RSI 100/(1 + 13/28) = 2800/41.
    close = [100.0, 101.0] * 7 + [100.0, 107.5]
    check(rsi(daily(close)), [NAN] * 14 + [50, 2800 / 41])


def test_macd_by_hand() -> None:
    # fast 1 is the close itself. slow 3 (alpha 0.5) is 4, 7, 5 as in test_ema_by_hand, then
    # (9+5)/2 = 7. MACD: 6-4 = 2, 10-7 = 3, 3-5 = -2, 9-7 = 2.
    # signal 2 (alpha 2/3) starts at the second MACD value: (2+3)/2 = 2.5,
    # then 2/3*-2 + 1/3*2.5 = -0.5, then 2/3*2 + 1/3*-0.5 = 7/6.
    lines = macd(daily([2, 4, 6, 10, 3, 9]), fast=1, slow=3, signal=2)
    assert list(lines) == ["macd", "signal", "histogram"]
    check(lines["macd"], [NAN, NAN, 2, 3, -2, 2])
    check(lines["signal"], [NAN, NAN, NAN, 2.5, -0.5, 7 / 6])
    check(lines["histogram"], [NAN, NAN, NAN, 0.5, -1.5, 5 / 6])


def test_macd_of_a_straight_line() -> None:
    # On C_t = 100 + t the EMA starts at t - (n-1)/2 and keeps that lag: alpha*(n+1)/2 = 1.
    # So MACD = 25/2 - 11/2 = 7 on every row, and the signal is 7 too.
    lines = macd(daily([100 + t for t in range(60)]))
    check(lines["macd"], [NAN] * 25 + [7] * 35)
    check(lines["signal"], [NAN] * 33 + [7] * 27)
    check(lines["histogram"], [NAN] * 33 + [0] * 27)


def test_bollinger_by_hand() -> None:
    # 2, 4, 9: mean 5, squares 9 + 1 + 16 = 26, /(3-1) = 13. ddof=0 would give 26/3.
    bands = bollinger(daily([2, 4, 9]), n=3, k=2)
    assert list(bands) == ["middle", "upper", "lower"]
    check(bands["middle"], [NAN, NAN, 5])
    check(bands["upper"], [NAN, NAN, 5 + 2 * math.sqrt(13)])
    check(bands["lower"], [NAN, NAN, 5 - 2 * math.sqrt(13)])


def test_volume_ratio_by_hand() -> None:
    # Today is not in the mean: 60/((10+30)/2) = 3, then 90/((30+60)/2) = 2
    check(volume_ratio(daily([10, 30, 60, 90]), 2), [NAN, NAN, 3, 2])


# ---------- Edges ----------

PRICE_INDICATORS: list[tuple[Callable[..., Any], int]] = [  # function, rows for the first value
    (sma, 20),
    (ema, 50),
    (ema_distance, 50),
    (rsi, 15),
    (macd, 26),
    (bollinger, 20),
]


@pytest.mark.parametrize(("function", "rows"), PRICE_INDICATORS)
def test_warm_up_is_empty(function: Callable[..., Any], rows: int) -> None:
    for length in (0, 1, rows - 1):
        result = function(random_walk(length))
        assert len(result) == length
        assert result.isna().all(axis=None)
    result = pd.DataFrame(function(random_walk(rows)))
    assert result.iloc[:-1].isna().all(axis=None)
    assert result.iloc[-1].notna().any()


def test_volume_ratio_warm_up_is_empty() -> None:
    assert volume_ratio(daily([])).empty
    assert volume_ratio(daily([5] * 20)).isna().all()
    check(volume_ratio(daily([5] * 21)), [NAN] * 20 + [1])


@pytest.mark.parametrize("price", [0.1, 1 / 3, 101.37])
def test_constant_price(price: float) -> None:
    close = daily([price] * 80)
    assert (rsi(close).iloc[14:] == 50).all()
    assert (ema(close).iloc[49:] == price).all()
    assert (ema_distance(close).iloc[49:] == 0).all()
    assert (macd(close).iloc[33:] == 0).all(axis=None)
    assert (bollinger(close).iloc[19:] == price).all(axis=None)


def test_rsi_when_the_price_only_rises_or_falls() -> None:
    rising = daily([100 + t for t in range(40)])
    assert (rsi(rising).iloc[14:] == 100).all()
    assert (rsi(rising[::-1].set_axis(rising.index)).iloc[14:] == 0).all()


def test_zero_volume() -> None:
    # Zero today is a real 0. A mean of 0 has no ratio, even when today is not 0.
    check(volume_ratio(daily([4, 4, 0, 0, 0, 8]), 2), [NAN, NAN, 0, 0, NAN, NAN])


def test_empty_volume_empties_only_the_rows_that_use_it() -> None:
    # Row 3 is empty, so rows 3 (today), 4 and 5 (in the mean) are empty. Row 6: 12/((4+8)/2) = 2
    check(
        volume_ratio(daily([4, 4, 4, NAN, 4, 8, 12]), 2),
        [NAN, NAN, 1, NAN, NAN, NAN, 2],
    )
    assert volume_ratio(daily([NAN] * 30)).isna().all()


def test_nullable_numbers_are_accepted() -> None:
    volume = pd.Series([4, 4, 8, None, 4], dtype="Int64")
    check(volume_ratio(volume, 2), [NAN, NAN, 2, NAN, NAN])


@pytest.mark.parametrize("function", [function for function, _ in PRICE_INDICATORS])
@pytest.mark.parametrize("row", [0, 30, 59])
def test_missing_price_is_an_error_with_its_position(
    function: Callable[..., Any], row: int
) -> None:
    close = random_walk(60)
    close.iloc[row] = NAN
    day = str(close.index[row])
    with pytest.raises(ValueError, match=rf"close is missing at {day} \(row {row},"):
        function(close)


@pytest.mark.parametrize("price", [0, -1, math.inf])
def test_impossible_price(price: float) -> None:
    with pytest.raises(ValueError, match=r"close must be a finite number above 0 .*\(row 1,"):
        sma(daily([1, price, 1]), 2)


@pytest.mark.parametrize("volume", [-1, math.inf])
def test_impossible_volume(volume: float) -> None:
    with pytest.raises(ValueError, match=r"volume must be 0 or more .*\(row 1,"):
        volume_ratio(daily([1, volume, 1]), 2)


@pytest.mark.parametrize("index", [[2, 1, 3], [1, 1, 2]])
def test_rows_must_be_in_time_order(index: list[int]) -> None:
    with pytest.raises(ValueError, match="ascending order without duplicates"):
        sma(pd.Series([1.0, 2.0, 3.0], index=index), 2)


def test_input_must_be_a_series() -> None:
    with pytest.raises(TypeError, match="close must be a pandas Series, got list"):
        sma([1.0, 2.0], 2)  # type: ignore[arg-type]


@pytest.mark.parametrize("function", [sma, ema, ema_distance, rsi, bollinger, volume_ratio])
@pytest.mark.parametrize("n", [0, -5])
def test_period_too_small(function: Callable[..., Any], n: int) -> None:
    with pytest.raises(ValueError, match="n must be at least"):
        function(random_walk(5), n)


@pytest.mark.parametrize("n", [2.5, 14.0, "14", None, True, NAN])
def test_period_must_be_a_whole_number(n: Any) -> None:
    with pytest.raises(TypeError, match="n must be a whole number"):
        rsi(random_walk(5), n)


def test_other_bad_parameters() -> None:
    close = random_walk(5)
    with pytest.raises(ValueError, match="n must be at least 2"):
        bollinger(close, 1)
    for k in (0, -1, NAN, math.inf):
        with pytest.raises(ValueError, match="k must be a finite number above 0"):
            bollinger(close, k=k)
    for fast in (26, 30):
        with pytest.raises(ValueError, match="fast must be less than slow"):
            macd(close, fast=fast)
    with pytest.raises(ValueError, match="signal must be at least 1"):
        macd(close, signal=0)


# ---------- Always true ----------

prices = st.lists(st.floats(0.01, 1e5), min_size=2, max_size=80)


def everything(close: pd.Series) -> pd.DataFrame:
    """Every indicator with short periods, one column each."""
    return pd.concat(
        [
            sma(close, 5),
            ema(close, 5),
            ema_distance(close, 5),
            rsi(close, 5),
            macd(close, 3, 6, 4),
            bollinger(close, 5),
            volume_ratio(close, 5),
        ],
        axis=1,
    )


@given(prices, st.integers(1, 20))
@settings(deadline=None)
def test_rsi_stays_between_0_and_100(values: list[float], n: int) -> None:
    result = rsi(daily(values), n)
    assert result.iloc[:n].isna().all()
    assert result.iloc[n:].between(0, 100).all()


@given(prices, st.data())
@settings(deadline=None)
def test_later_rows_do_not_change_earlier_values(values: list[float], data: st.DataObject) -> None:
    close = daily(values)
    t = data.draw(st.integers(0, len(values) - 1))
    later = data.draw(st.lists(st.floats(0.01, 1e5), min_size=len(values) - t - 1, max_size=80))
    until_t = everything(close).iloc[: t + 1]
    changed = daily(values[: t + 1] + later)
    pd.testing.assert_frame_equal(everything(close.iloc[: t + 1]), until_t, check_exact=True)
    pd.testing.assert_frame_equal(
        everything(changed).iloc[: t + 1], until_t, check_exact=True, check_freq=False
    )


@given(st.integers(0, 10_000), st.floats(1e-3, 1e3))
@settings(deadline=None)
def test_rsi_does_not_depend_on_the_price_level(seed: int, factor: float) -> None:
    close = random_walk(60, seed)
    np.testing.assert_allclose(rsi(close * factor), rsi(close), rtol=0, atol=1e-7)


@given(prices)
@settings(deadline=None)
def test_input_is_not_changed(values: list[float]) -> None:
    close = daily(values)
    before = close.copy(deep=True)
    result = everything(close)
    pd.testing.assert_series_equal(close, before)
    pd.testing.assert_index_equal(result.index, close.index)

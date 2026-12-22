"""Technical indicators (spec 06, section 2).

Every function takes pandas, returns new pandas with the same index, and leaves its input alone.
The value at row t uses rows up to t only. Rows before the first full window are NaN.
A missing price raises an error with its position: it is never filled.
"""

import math

import numpy as np
import pandas as pd

from quanttouchstone.indicators._checks import price_values, volume_values, whole_number
from quanttouchstone.indicators._core import (
    divide,
    exponential_average,
    moving_average,
    moving_std,
    wilder_average,
)

__all__ = ["bollinger", "ema", "ema_distance", "macd", "rsi", "sma", "volume_ratio"]


def sma(close: pd.Series, n: int = 20) -> pd.Series:
    """Mean of the last `n` closes. The first value is at row n - 1."""
    n = whole_number("n", n, minimum=1)
    values = moving_average(price_values("close", close), n)
    return pd.Series(values, index=close.index, name=f"sma{n}")


def ema(close: pd.Series, n: int = 50) -> pd.Series:
    """Exponential average with alpha = 2 / (n + 1).

    It starts at row n - 1 with the SMA of the first `n` closes, unlike `Series.ewm`, which starts
    with the first close. The start still shows for a while: spec 06 asks for at least 3 * n rows
    before a value is displayed. That is for the caller to check.
    """
    n = whole_number("n", n, minimum=1)
    values = exponential_average(price_values("close", close), n)
    return pd.Series(values, index=close.index, name=f"ema{n}")


def ema_distance(close: pd.Series, n: int = 50) -> pd.Series:
    """How far the close is from its EMA, in percent of the EMA. Above the EMA is positive."""
    n = whole_number("n", n, minimum=1)
    prices = price_values("close", close)
    values = 100 * (prices / exponential_average(prices, n) - 1)
    return pd.Series(values, index=close.index, name=f"ema{n}_distance_pct")


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    """Wilder's RSI, from 0 to 100. The first value is at row n, after `n` price changes."""
    n = whole_number("n", n, minimum=1)
    change = np.diff(price_values("close", close))
    gain = wilder_average(np.maximum(change, 0.0), n)
    loss = wilder_average(np.maximum(-change, 0.0), n)

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        result = 100 - 100 / (1 + gain / loss)  # no loss: gain / 0 is infinite, so 100
    result[(gain == 0) & (loss == 0)] = 50.0

    values = np.full(len(close), np.nan)
    values[1:] = result
    return pd.Series(values, index=close.index, name=f"rsi{n}")


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    """Columns `macd`, `signal` and `histogram` (macd - signal).

    The signal is an EMA that starts with the mean of the first `signal` values of the MACD line,
    so its first value is at row slow + signal - 2.
    """
    fast = whole_number("fast", fast, minimum=1)
    slow = whole_number("slow", slow, minimum=1)
    signal = whole_number("signal", signal, minimum=1)
    if fast >= slow:
        raise ValueError(f"fast must be less than slow, got fast={fast} and slow={slow}")
    prices = price_values("close", close)
    line = exponential_average(prices, fast) - exponential_average(prices, slow)
    signal_line = exponential_average(line, signal)
    return pd.DataFrame(
        {"macd": line, "signal": signal_line, "histogram": line - signal_line}, index=close.index
    )


def bollinger(close: pd.Series, n: int = 20, k: float = 2.0) -> pd.DataFrame:
    """Columns `middle` (SMA), `upper` and `lower` (k sample standard deviations away)."""
    n = whole_number("n", n, minimum=2)  # one value has no sample standard deviation
    if not (math.isfinite(k) and k > 0):
        raise ValueError(f"k must be a finite number above 0, got {k}")
    prices = price_values("close", close)
    middle = moving_average(prices, n)
    width = k * moving_std(prices, n)
    return pd.DataFrame(
        {"middle": middle, "upper": middle + width, "lower": middle - width}, index=close.index
    )


def volume_ratio(volume: pd.Series, n: int = 20) -> pd.Series:
    """Volume divided by the mean of the `n` rows before it. The first value is at row n.

    NaN if any volume it uses is empty, or if that mean is 0.
    """
    n = whole_number("n", n, minimum=1)
    today = volume_values(volume)
    before = np.full(len(today), np.nan)
    before[1:] = moving_average(today, n)[:-1]
    return pd.Series(divide(today, before), index=volume.index, name=f"volume_ratio{n}")

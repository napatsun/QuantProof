"""The formulas of spec 06, section 2, on plain arrays.

Leading NaN means "not started yet" and moves the start of the calculation.
"""

import numpy as np

from quanttouchstone.indicators._checks import Floats, first_value


def moving_average(values: Floats, n: int) -> Floats:
    """Mean of the last `n` values. A window that contains NaN gives NaN."""
    out = np.full(len(values), np.nan)
    if len(values) >= n:
        windows = np.lib.stride_tricks.sliding_window_view(values, n)
        # Averaging the distance from the first value is exact when all values are equal.
        first = windows[:, :1]
        out[n - 1 :] = first[:, 0] + (windows - first).mean(axis=1)
    return out


def moving_std(values: Floats, n: int) -> Floats:
    """Sample standard deviation (ddof=1) of the last `n` values."""
    out = np.full(len(values), np.nan)
    if len(values) >= n:
        windows = np.lib.stride_tricks.sliding_window_view(values, n)
        out[n - 1 :] = (windows - windows[:, :1]).std(axis=1, ddof=1)
    return out


def exponential_average(values: Floats, n: int) -> Floats:
    """EMA that starts with the mean of the first `n` values after any leading NaN."""
    out = np.full(len(values), np.nan)
    seed = first_value(values) + n - 1
    if seed >= len(values):
        return out
    alpha = 2 / (n + 1)
    average = float(moving_average(values[: seed + 1], n)[-1])
    out[seed] = average
    for t, value in enumerate(values[seed + 1 :].tolist(), start=seed + 1):
        average += alpha * (value - average)  # the same as alpha*C + (1 - alpha)*EMA
        out[t] = average
    return out


def wilder_average(values: Floats, n: int) -> Floats:
    """Mean of the first `n` values, then (previous * (n - 1) + new) / n."""
    out = np.full(len(values), np.nan)
    if len(values) < n:
        return out
    average = float(values[:n].mean())
    out[n - 1] = average
    for t, value in enumerate(values[n:].tolist(), start=n):
        average = (average * (n - 1) + value) / n
        out[t] = average
    return out


def divide(numerator: Floats, denominator: Floats) -> Floats:
    """Division where a zero denominator gives NaN, because the ratio is not defined."""
    out = np.full(len(numerator), np.nan)
    np.divide(numerator, denominator, out=out, where=denominator != 0)
    return out

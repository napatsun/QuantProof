"""The formulas behind `indicators_latest`, the heatmap and the chart (spec 06, sections 2 and 2.1).

The job, the demo and the API all use this file, so there is one definition of each value. The demo
is built again when this file changes (`LOADER_VERSION` in pipelines/demo).
"""

import calendar
import math
from bisect import bisect_right
from collections.abc import Sequence
from datetime import date, timedelta

import pandas as pd
from quanttouchstone.indicators import ema, rsi, volume_ratio

AVERAGES = {"ema50": 50, "ema100": 100, "ema200": 200}
SERIES = (*AVERAGES, "rsi14", "vol_ratio20")
RETURNS = ("ret_1d", "ret_1w", "ret_1m", "ret_ytd")
VALUES = (*SERIES, *RETURNS)
WARM_UP = 3  # an EMA of n days is shown after 3 * n days
NEAR = timedelta(days=7)  # an older price is not used in place of the wanted day


def series(name: str, close: pd.Series, volume: pd.Series) -> pd.Series:
    """One of SERIES for every day, empty until there are enough days before it."""
    if name == "rsi14":
        return rsi(close, 14)
    if name == "vol_ratio20":
        return volume_ratio(volume, 20)
    days = AVERAGES[name]
    average = ema(close, days).copy()
    average.iloc[: WARM_UP * days - 1] = math.nan
    return average


def base_days(day: date) -> dict[str, date]:
    """The day that each return is measured from. Its price, or the last one before it, is used."""
    year, month = (day.year, day.month - 1) if day.month > 1 else (day.year - 1, 12)
    last = calendar.monthrange(year, month)[1]
    return {
        "ret_1w": day - timedelta(days=7),
        "ret_1m": date(year, month, min(day.day, last)),
        "ret_ytd": date(day.year - 1, 12, 31),
    }


def returns(
    days: Sequence[date], closes: Sequence[float], before: date | None
) -> dict[str, float | None]:
    """The four price returns as fractions. `before` is the trading day before the last one.

    `days` go up. Dividends are not in it: `closes` are only adjusted for splits.
    """
    found: dict[str, float | None] = {"ret_1d": None}
    if len(days) > 1 and days[-2] == before:
        found["ret_1d"] = closes[-1] / closes[-2] - 1
    for name, wanted in base_days(days[-1]).items():
        place = bisect_right(days, wanted) - 1
        near = place >= 0 and wanted - days[place] <= NEAR
        found[name] = closes[-1] / closes[place] - 1 if near else None
    return found


def values(
    days: Sequence[date],
    closes: Sequence[float],
    volumes: Sequence[int | None],
    before: date | None,
) -> list[float | None]:
    """In the order of VALUES."""
    index = pd.Index(days)
    close = pd.Series(closes, index=index, dtype=float)
    volume = pd.Series(volumes, index=index, dtype=float)
    found = [_last(series(name, close, volume)) for name in SERIES]
    return found + list(returns(days, closes, before).values())


def _last(series: pd.Series) -> float | None:
    value = float(series.iloc[-1])
    return value if math.isfinite(value) else None

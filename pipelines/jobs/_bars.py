"""The checks of every bar before it is stored (spec 03, section 3.4)."""

import math
from collections.abc import Container, Mapping
from datetime import date
from typing import Any

from pipelines.jobs._report import Report
from pipelines.providers.alpaca import Bar, Json

OUTSIDE, JUMP = 1, 2  # bits of `quality_flag`
OUTSIDE_LIMIT = 0.005
JUMP_LIMIT = 0.5

COLUMNS = [
    *("instrument_id", "date", "open", "high", "low", "close", "adj_close"),
    *("volume", "source", "quality_flag"),
]
KEY = COLUMNS[:2]


def clean(
    symbol: str,
    bars: Mapping[date, Json],
    adjusted: Mapping[date, Json],
    days: Container[date],
    last: date,
    report: Report,
) -> list[Bar]:
    """The good bars in the order of their days. The others are left out and reported."""
    good = []
    for day in sorted(bars):
        if day > last:  # not over yet, the next run gets it
            report.add("UNFINISHED_DAY", f"{symbol} {day}")
        elif day not in days:
            report.add("NOT_A_SESSION", f"{symbol} {day}")
        else:
            bar = bars[day]
            prices = [_price(bar.get(name)) for name in ("o", "h", "l", "c")]
            adj_close = _price((adjusted.get(day) or {}).get("c"))
            opened, high, low, close = prices
            if opened is None or high is None or low is None or close is None:
                report.add("BAD_PRICE", f"{symbol} {day}")
            elif high < low:
                report.add("HIGH_BELOW_LOW", f"{symbol} {day}")
            elif adj_close is None:
                report.add("NO_ADJUSTED_PRICE", f"{symbol} {day}")
            else:
                volume = _volume(bar.get("v"))
                good.append(Bar(day, opened, high, low, close, adj_close, volume))
    return good


def flags(bars: list[Bar]) -> list[int]:
    """The `quality_flag` of each bar. The price is after splits, so a split is no excuse."""
    found = []
    before = None
    for bar in bars:
        limits = bar.low * (1 - OUTSIDE_LIMIT), bar.high * (1 + OUTSIDE_LIMIT)
        inside = all(limits[0] <= price <= limits[1] for price in (bar.open, bar.close))
        jump = before is not None and abs(bar.close / before - 1) > JUMP_LIMIT
        found.append(OUTSIDE * (not inside) + JUMP * jump)
        before = bar.close
    return found


def _price(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value) if math.isfinite(value) and value > 0 else None


def _volume(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return int(value) if math.isfinite(value) and value >= 0 else None

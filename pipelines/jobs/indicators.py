"""`indicators_latest` from the prices in the database (spec 06, sections 2 and 2.1)."""

import calendar
import math
from bisect import bisect_right
from collections.abc import Sequence
from datetime import date, timedelta
from itertools import batched
from typing import Any

import pandas as pd
from app.db.write import merge, stage
from quanttouchstone.indicators import ema, rsi, volume_ratio
from sqlalchemy import Connection, text

from pipelines.jobs._days import sessions_until
from pipelines.jobs._report import Report
from pipelines.jobs._runs import FAILED, PARTIAL, JobError, recorded
from pipelines.providers.alpaca import NAME

JOB, PROVIDER = "indicators", "calculated"
COLUMNS = [
    *("instrument_id", "as_of", "ema50", "ema100", "ema200", "rsi14", "vol_ratio20"),
    *("ret_1d", "ret_1w", "ret_1m", "ret_ytd", "sources"),
]
WARM_UP = 3  # an EMA of n days is shown after 3 * n days
NEAR = timedelta(days=7)  # an older price is not used in place of the wanted day
MANY = 100

# The members of the index, the funds and the coin. An instrument without a price is counted.
TARGETS = """
    SELECT i.id, i.symbol, i.calendar,
      (SELECT max(date) FROM prices_daily p WHERE p.instrument_id = i.id) AS last
    FROM instruments i
    WHERE NOT i.is_demo AND i.is_active AND i.market IN ('US', 'CRYPTO') AND (
      i.asset_class <> 'equity' OR EXISTS (
        SELECT 1 FROM universe_members m WHERE m.instrument_id = i.id
          AND m.universe_code = 'SP500' AND m.valid_from <= :today
          AND (m.valid_to IS NULL OR m.valid_to >= :today)))
    ORDER BY i.id
"""
PRICES = """
    SELECT instrument_id, array_agg(date ORDER BY date) AS days,
      array_agg(close ORDER BY date) AS closes, array_agg(volume ORDER BY date) AS volumes
    FROM prices_daily WHERE instrument_id = ANY(:ids) GROUP BY 1
"""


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
    """In the order of COLUMNS, without the first two and the last one."""
    index = pd.Index(days)
    close = pd.Series(closes, index=index, dtype=float)
    volume = pd.Series(volumes, index=index, dtype=float)
    found = [
        _last(ema(close, n)) if len(close) >= WARM_UP * n else None  # spec 06, section 2
        for n in (50, 100, 200)
    ]
    found += [_last(rsi(close, 14)), _last(volume_ratio(volume, 20))]
    return found + list(returns(days, closes, before).values())


def _last(series: pd.Series) -> float | None:
    value = float(series.iloc[-1])
    return value if math.isfinite(value) else None


def calculate_indicators(connection: Connection, today: date) -> Report:
    """All values from the whole history, so a second run gives the same. No network."""
    with recorded(connection, JOB, PROVIDER) as run:
        report = Report(run)
        targets = connection.execute(text(TARGETS), {"today": today}).all()
        if not targets:
            raise JobError("there are no instruments: run `qts ingest reference` first")
        sessions = sessions_until(today)
        calendars = {target.id: target.calendar for target in targets}
        rows: list[tuple[Any, ...]] = []
        for group in batched(calendars, MANY, strict=False):
            for row in connection.execute(text(PRICES), {"ids": list(group)}):
                last = row.days[-1]
                before = last - timedelta(days=1)
                if calendars[row.instrument_id] == "XNYS":
                    place = bisect_right(sessions, before)
                    before = sessions[place - 1] if place else before
                found = values(row.days, row.closes, row.volumes, before)
                rows.append((row.instrument_id, last, *found, [NAME]))
        run.expected, run.received = len(targets), len(rows)
        for target in targets:
            if target.last is None:
                report.add("NO_PRICE", target.symbol)
        # The coin has a newer day than the market, and must not hide that the market is behind.
        run.data_through = max(
            (target.last for target in targets if target.last and target.calendar == "XNYS"),
            default=None,
        )
        staged = stage(connection, "indicators_latest", COLUMNS, rows)
        changed = merge(connection, "indicators_latest", staged, COLUMNS, key=COLUMNS[:1])
        changed += connection.execute(
            text(
                "DELETE FROM indicators_latest t USING instruments i "  # noqa: S608 - a constant
                "WHERE i.id = t.instrument_id AND NOT i.is_demo AND NOT EXISTS "
                f"(SELECT 1 FROM {staged} n WHERE n.instrument_id = t.instrument_id)"
            )
        ).rowcount
        if run.received < run.expected:
            run.status = PARTIAL if run.received else FAILED
            run.error = report.counts()
        filled = (
            f"{name} {sum(row[place] is not None for row in rows):,}"
            for place, name in enumerate(COLUMNS[2:-1], start=2)
        )
        report.facts += [
            f"values: {', '.join(filled)}",
            f"rows added, changed or deleted: {changed:,}",
        ]
    return report

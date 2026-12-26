"""`indicators_latest` from the prices in the database (spec 06, sections 2 and 2.1)."""

from bisect import bisect_right
from datetime import date, timedelta
from itertools import batched
from typing import Any

from app.db.days import sessions_until
from app.db.indicators import VALUES, values
from app.db.write import merge, stage
from sqlalchemy import Connection, text

from pipelines.jobs._report import Report
from pipelines.jobs._runs import FAILED, PARTIAL, JobError, recorded
from pipelines.providers.alpaca import NAME

JOB, PROVIDER = "indicators", "calculated"
COLUMNS = ["instrument_id", "as_of", *VALUES, "sources"]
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

"""Days without a price between two that have one (spec 03, section 3.4).

The source may fill such a day later. It is asked again 1, 3, 7, 14 and 30 days after the day was
found missing, and then not any more: a stock that did not trade has no price for ever. The day
is still reported.
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from itertools import groupby

from sqlalchemy import Connection, text

from pipelines.providers.alpaca import NAME

AGAIN = (1, 3, 7, 14, 30)  # days after it was found
AROUND = timedelta(days=7)  # has days that we have, to see if the prices are on the same basis


@dataclass(frozen=True)
class Window:
    """Some missing days of an instrument that are asked for together."""

    start: date
    end: date
    days: tuple[date, ...]


def due(
    connection: Connection, ids: Sequence[int], today: date, *, every: bool
) -> dict[int, list[Window]]:
    """What to ask again today. With `every`, all missing days, also those that were given up."""
    rows = connection.execute(
        text(
            "SELECT instrument_id, gap_start, attempts, "
            "(detected_at AT TIME ZONE 'UTC')::date AS found FROM data_gaps "
            "WHERE kind = 'price' AND source = :source AND instrument_id = ANY(:ids) "
            "ORDER BY instrument_id, gap_start"
        ),
        {"source": NAME, "ids": list(ids)},
    ).all()
    chosen = [row for row in rows if every or _passed(row.found, today) > row.attempts]
    return {
        number: _windows([row.gap_start for row in group])
        for number, group in groupby(chosen, key=lambda row: row.instrument_id)
    }


def asked(connection: Connection, ids: Iterable[int], windows: list[Window], today: date) -> None:
    """The source has answered for these days. A run that comes late does not make up for the
    ones before it, and one that the owner asked for early does not use one up."""
    days = [day for window in windows for day in window.days]
    connection.execute(
        text(
            "UPDATE data_gaps SET attempts = greatest(attempts, (SELECT count(*) "
            "FROM unnest(CAST(:again AS int[])) n "
            "WHERE (detected_at AT TIME ZONE 'UTC')::date + n <= :today)) "
            "WHERE kind = 'price' AND source = :source AND instrument_id = ANY(:ids) "
            "AND gap_start = ANY(:days)"
        ),
        {"again": list(AGAIN), "today": today, "source": NAME, "ids": list(ids), "days": days},
    )


def save(connection: Connection, missing: Mapping[int, Sequence[date]], now: datetime) -> int:
    """Make the stored days equal to these. A day that is there keeps when it was found.

    Returns how many of them will not be asked again.
    """
    rows = [(number, day) for number, days in missing.items() for day in days]
    values = {
        "source": NAME,
        "ids": list(missing),
        "numbers": [number for number, _ in rows],
        "days": [day for _, day in rows],
        "now": now,
    }
    given = "unnest(CAST(:numbers AS int[]), CAST(:days AS date[])) AS n(id, day)"
    connection.execute(
        text(
            "DELETE FROM data_gaps t WHERE t.kind = 'price' AND t.source = :source "  # noqa: S608
            "AND t.instrument_id = ANY(:ids) AND NOT EXISTS "
            f"(SELECT 1 FROM {given} WHERE n.id = t.instrument_id AND n.day = t.gap_start)"
        ),
        values,
    )
    connection.execute(
        text(
            "INSERT INTO data_gaps (instrument_id, kind, gap_start, gap_end, missing_count, "  # noqa: S608
            "source, detected_at) SELECT n.id, 'price', n.day, n.day, 1, :source, :now "
            f"FROM {given} ON CONFLICT DO NOTHING"
        ),
        values,
    )
    given_up: int = connection.execute(
        text(
            "SELECT count(*) FROM data_gaps WHERE kind = 'price' AND source = :source "
            "AND instrument_id = ANY(:ids) AND attempts >= :all"
        ),
        {**values, "all": len(AGAIN)},
    ).scalar_one()
    return given_up


def utc_day(now: datetime) -> date:
    return now.astimezone(UTC).date()


def _passed(found: date, today: date) -> int:
    return sum(found + timedelta(days=days) <= today for days in AGAIN)


def _windows(days: Sequence[date]) -> list[Window]:
    """Days near each other are asked for together, so there is a day that we have around them."""
    groups: list[list[date]] = []
    for day in days:
        if groups and day - groups[-1][-1] <= AROUND:
            groups[-1].append(day)
        else:
            groups.append([day])
    return [Window(days[0] - AROUND, days[-1] + AROUND, tuple(days)) for days in groups]

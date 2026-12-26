"""Which days are over, so that no unfinished bar is stored (spec 03, section 3.2)."""

from datetime import UTC, date, datetime, timedelta
from functools import lru_cache
from typing import Any

import exchange_calendars

FIRST_SESSION = date(2016, 1, 4)
AFTER_CLOSE = timedelta(hours=1)  # spec 10, section 5
AFTER_MIDNIGHT = timedelta(minutes=20)  # the bar of the source must be old enough to ask for


@lru_cache(maxsize=2)
def _closes(until: date) -> Any:
    """The time at which each session closes. A half day closes earlier."""
    return exchange_calendars.get_calendar("XNYS", start=str(FIRST_SESSION), end=str(until)).closes


def finished_sessions(now: datetime) -> list[date]:
    """The sessions of New York since 2016 that closed an hour ago or earlier, the last one last."""
    closes = _closes(now.astimezone(UTC).date() + timedelta(days=7))
    return [day.date() for day in closes[closes + AFTER_CLOSE <= now].index]


def sessions_until(day: date) -> list[date]:
    """The sessions of New York since 2016 up to this day, the last one last."""
    return [one.date() for one in _closes(day).index]


def last_finished_day(now: datetime) -> date:
    """The last day in UTC that is over."""
    return (now.astimezone(UTC) - AFTER_MIDNIGHT).date() - timedelta(days=1)

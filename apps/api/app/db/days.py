"""Which days are over (spec 03, section 3.2) and which day should be there by now (spec 10, 5.1).

The jobs, the timer and the API all use these rules. Nothing here reads a database.
"""

from datetime import UTC, date, datetime, time, timedelta
from functools import lru_cache
from typing import Any
from zoneinfo import ZoneInfo

import exchange_calendars
import pandas as pd
from pandas.tseries.holiday import (
    AbstractHolidayCalendar,
    EasterMonday,
    GoodFriday,
    Holiday,
    USFederalHolidayCalendar,
)

FIRST_SESSION = date(2016, 1, 4)
AFTER_CLOSE = timedelta(hours=1)  # spec 10, section 5
AFTER_MIDNIGHT = timedelta(minutes=20)  # the bar of the source must be old enough to ask for
ONE_DAY = timedelta(days=1)
MORNING = time(8, 11)  # in the time zone of the computer: the first run of the timer
NEW_YORK, FRANKFURT = ZoneInfo("America/New_York"), ZoneInfo("Europe/Berlin")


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


class _Treasury(AbstractHolidayCalendar):  # type: ignore[misc]
    rules = [*USFederalHolidayCalendar.rules, GoodFriday]  # noqa: RUF012 - how pandas does it


class _Euro(AbstractHolidayCalendar):  # type: ignore[misc]
    """The days without a rate of the ECB."""

    rules = [  # noqa: RUF012
        Holiday("New Year", month=1, day=1),
        GoodFriday,
        EasterMonday,
        Holiday("Labour Day", month=5, day=1),
        Holiday("Christmas", month=12, day=25),
        Holiday("26 December", month=12, day=26),
    ]


def _business_day(calendar: type[AbstractHolidayCalendar], day: date) -> date:
    """This day, or the last business day before it."""
    closed = calendar().holidays(day - timedelta(days=15), day)
    while day.weekday() > 4 or pd.Timestamp(day) in closed:
        day -= timedelta(days=1)
    return day


def last_session(now: datetime) -> date:
    return finished_sessions(now)[-1]


def last_treasury_day(now: datetime) -> date:
    """The rate of a day comes in the evening of New York, so it is expected one day later."""
    return _business_day(_Treasury, now.astimezone(NEW_YORK).date() - timedelta(days=1))


def last_ecb_day(now: datetime) -> date:
    return _business_day(_Euro, now.astimezone(FRANKFURT).date() - timedelta(days=1))


def last_fed_day(now: datetime) -> date:
    """The Fed publishes a whole week on the next Monday, or on Tuesday after a holiday."""
    day = now.astimezone(NEW_YORK).date() - timedelta(days=5)
    friday = day - timedelta(days=(day.weekday() - 4) % 7)
    return _business_day(USFederalHolidayCalendar, friday)


def last_morning(now: datetime) -> datetime:
    """08:11 of today, or of yesterday before that. A day is late when its data is not there then.

    `now` has the time zone of the computer.
    """
    day = now.date() if now.timetz().replace(tzinfo=None) >= MORNING else now.date() - ONE_DAY
    return datetime.combine(day, MORNING, now.tzinfo)


@lru_cache(maxsize=8)
def _expected(calendar: str, morning: datetime) -> date:
    """Kept, because it is slow and the same for all instruments of a calendar until 08:11."""
    return last_finished_day(morning) if calendar == "24/7" else last_session(morning)


def is_stale(day: date | None, calendar: str, now: datetime) -> bool:
    """Prices up to `day` are older than what the timer should have brought by now."""
    return day is None or day < _expected(calendar, last_morning(now))

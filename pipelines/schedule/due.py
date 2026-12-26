"""Which day each source should have by now, and what is in the database (spec 10, section 5.1).

"Done" means that every source has the newest day that it can have, not that a run took place.
"""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
from pandas.tseries.holiday import (
    AbstractHolidayCalendar,
    EasterMonday,
    GoodFriday,
    Holiday,
    USFederalHolidayCalendar,
)
from sqlalchemy import Connection, text

from pipelines.jobs._days import finished_sessions, last_finished_day

NEW_YORK, FRANKFURT = ZoneInfo("America/New_York"), ZoneInfo("Europe/Berlin")
LATE = timedelta(days=3)  # calendar days after which missing data is a warning
WEEK = timedelta(days=7)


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


def _session(now: datetime) -> date:
    return finished_sessions(now)[-1]


def _treasury(now: datetime) -> date:
    """The rate of a day comes in the evening of New York, so it is expected one day later."""
    return _business_day(_Treasury, now.astimezone(NEW_YORK).date() - timedelta(days=1))


def _ecb(now: datetime) -> date:
    return _business_day(_Euro, now.astimezone(FRANKFURT).date() - timedelta(days=1))


def _fed(now: datetime) -> date:
    """The Fed publishes a whole week on the next Monday, or on Tuesday after a holiday."""
    day = now.astimezone(NEW_YORK).date() - timedelta(days=5)
    friday = day - timedelta(days=(day.weekday() - 4) % 7)
    return _business_day(USFederalHolidayCalendar, friday)


@dataclass(frozen=True)
class Source:
    job: str
    provider: str
    expected: Callable[[datetime], date] | None = None
    """The newest day that it should have at this time. None: only the time of the run counts."""
    weekly: bool = False

    @property
    def name(self) -> str:
        return f"{self.job} ({self.provider})"


DAILY = (
    Source("prices", "alpaca", _session),
    Source("btc", "alpaca", last_finished_day),
    Source("rates", "us_treasury", _treasury),
    Source("fx", "ecb", _ecb),
    Source("fx", "fed", _fed),
    Source("valuations", "calculated", _session),
    Source("indicators", "calculated", _session),
    Source("cleanup", "local"),
)
WEEKLY = (
    Source("reference", "wikipedia", weekly=True),
    Source("reference", "manual", weekly=True),
    Source("approvals", "manual", weekly=True),
    Source("sec", "sec_edgar", weekly=True),
)
SEC = WEEKLY[-1]


@dataclass(frozen=True)
class Fact:
    """What `ingest_runs` says about a source."""

    status: str
    received: int | None
    expected: int | None
    error: str | None
    succeeded_at: datetime | None
    through: date | None
    """Of the runs that succeeded."""


FACTS = """
    SELECT DISTINCT ON (job, provider) job, provider, status, received, expected, error,
      max(finished_at) FILTER (WHERE status = 'succeeded') OVER sources AS succeeded_at,
      max(data_through) FILTER (WHERE status = 'succeeded') OVER sources AS through
    FROM ingest_runs WHERE NOT is_demo
    WINDOW sources AS (PARTITION BY job, provider)
    ORDER BY job, provider, id DESC
"""

type Facts = dict[Source, Fact]


def read_facts(connection: Connection) -> Facts:
    known = {(source.job, source.provider): source for source in (*DAILY, *WEEKLY)}
    found: Facts = {}
    for row in connection.execute(text(FACTS)):
        values: dict[str, Any] = dict(row._mapping)
        source = known.get((values.pop("job"), values.pop("provider")))
        if source:
            found[source] = Fact(**values)
    connection.commit()
    return found


def expected_days(moment: datetime) -> dict[str, str]:
    """What must be there for the day to be done. `moment` is 08:11 of the day."""
    days = {source.name: source.expected(moment) for source in DAILY if source.expected}
    return {name: str(day) for name, day in days.items()} | {"cleanup": str(moment.date())}


def daily_done(facts: Facts, moment: datetime) -> bool:
    """`moment` is 08:11 of the day. The cleanup has no data, so it has to run after that."""
    for source in DAILY:
        fact = facts.get(source)
        if fact is None or fact.succeeded_at is None:
            return False
        if source.expected is None:
            if fact.succeeded_at < moment:
                return False
        elif fact.through is None or fact.through < source.expected(moment):
            return False
    return True


def weekly_done_on(facts: Facts, with_sec: bool, zone: Any) -> date | None:
    """The day of the last complete `qts weekly`. Without an email the reports are skipped."""
    days = []
    for source in WEEKLY:
        if source == SEC and not with_sec:
            continue
        fact = facts.get(source)
        if fact is None or fact.succeeded_at is None:
            return None
        days.append(fact.succeeded_at.astimezone(zone).date())
    return min(days)


def is_late(source: Source, fact: Fact, now: datetime) -> bool:
    """Something that should have been there three days ago is still missing.

    `expected` knows weekends and holidays, so a closed market is never late.
    """
    if source.expected is not None:
        return fact.through is None or fact.through < source.expected(now - LATE)
    limit = LATE + (WEEK if source.weekly else timedelta(0))
    return fact.succeeded_at is None or fact.succeeded_at < now - limit

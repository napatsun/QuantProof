"""The sources of the real data and what `ingest_runs` says about each (spec 10, section 5.1)."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any

from app.db.days import (
    last_ecb_day,
    last_fed_day,
    last_finished_day,
    last_session,
    last_treasury_day,
)

LATE = timedelta(days=3)  # calendar days after which missing data is a warning
WEEK = timedelta(days=7)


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
    Source("prices", "alpaca", last_session),
    Source("btc", "alpaca", last_finished_day),
    Source("rates", "us_treasury", last_treasury_day),
    Source("fx", "ecb", last_ecb_day),
    Source("fx", "fed", last_fed_day),
    Source("valuations", "calculated", last_session),
    Source("indicators", "calculated", last_session),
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


def to_facts(rows: Iterable[Any]) -> Facts:
    """From the rows of FACTS as mappings. A job that is not in the lists above is left out."""
    known = {(source.job, source.provider): source for source in (*DAILY, *WEEKLY)}
    found: Facts = {}
    for row in rows:
        values: dict[str, Any] = dict(row)
        source = known.get((values.pop("job"), values.pop("provider")))
        if source:
            found[source] = Fact(**values)
    return found


def is_late(source: Source, fact: Fact, now: datetime) -> bool:
    """Something that should have been there three days ago is still missing.

    `expected` knows weekends and holidays, so a closed market is never late.
    """
    if source.expected is not None:
        return fact.through is None or fact.through < source.expected(now - LATE)
    limit = LATE + (WEEK if source.weekly else timedelta(0))
    return fact.succeeded_at is None or fact.succeeded_at < now - limit

"""The state of each source (spec 01, F-19). The rules are those of `qts status`."""

from datetime import date, datetime

from app.db.days import last_morning
from app.db.read import Reader
from app.db.sources import DAILY, FACTS, WEEKLY, Source, is_late, to_facts
from app.schemas import Envelope, Model
from app.services.answers import freshness, meta

SYNTHETIC = "synthetic"
OWN = ("calculated", "local")  # these are jobs of this system, not sources


class SourceStatus(Model):
    job: str
    provider: str
    is_weekly: bool
    status: str
    """never, running, succeeded, partial or failed: the last run."""
    succeeded_at: datetime | None
    data_through: date | None
    expected_through: date | None
    """The day that should be there by now. None: only the time of the run counts."""
    received: int | None
    expected: int | None
    error: str | None
    is_late: bool
    """Something is missing for more than 3 days, without the days on which the source is closed."""


class Gap(Model):
    instrument_id: int
    symbol: str
    start: date
    end: date
    missing: int


class DataStatus(Model):
    sources: list[SourceStatus]
    dividend_gaps: list[Gap]
    database_bytes: int | None
    """Only for the owner."""


DEMO = """
    SELECT status, finished_at, data_through, received, expected FROM ingest_runs
    WHERE job = 'demo_build' ORDER BY id DESC LIMIT 1
"""
GAPS = """
    SELECT i.id AS instrument_id, i.symbol, g.gap_start AS start, g.gap_end AS end,
      g.missing_count AS missing
    FROM data_gaps g JOIN instruments i ON i.id = g.instrument_id
    WHERE g.kind = 'dividend' ORDER BY i.symbol, g.gap_start
"""


def data_status(reader: Reader, now: datetime) -> Envelope[DataStatus]:
    sources = [_demo(reader)] if reader.is_demo else _real(reader, now)
    prices = sources[0].data_through  # the first one in both lists
    names = {one.provider for one in sources if one.provider not in OWN}
    return Envelope(
        data=DataStatus(
            sources=sources,
            dividend_gaps=[Gap(**row) for row in reader.all(GAPS)],
            database_bytes=reader.database_bytes(),
        ),
        meta=meta(reader.is_demo, names, prices, freshness(reader, [prices], "XNYS", now)),
    )


def _demo(reader: Reader) -> SourceStatus:
    """Nothing about the runs of the owner. The text of an error is not shown to visitors."""
    row = reader.first(DEMO)
    done = row is not None and row["status"] == "succeeded"
    return SourceStatus(
        job="demo_build",
        provider=SYNTHETIC,
        is_weekly=False,
        status=row["status"] if row else "never",
        succeeded_at=row["finished_at"] if row and done else None,
        data_through=row["data_through"] if row else None,
        expected_through=None,
        received=row["received"] if row else None,
        expected=row["expected"] if row else None,
        error=None,
        is_late=False,
    )


def _real(reader: Reader, now: datetime) -> list[SourceStatus]:
    facts = to_facts(reader.all(FACTS))
    morning = last_morning(now)

    def status(source: Source) -> SourceStatus:
        fact = facts.get(source)
        return SourceStatus(
            job=source.job,
            provider=source.provider,
            is_weekly=source.weekly,
            status=fact.status if fact else "never",
            succeeded_at=fact.succeeded_at if fact else None,
            data_through=fact.through if fact and source.expected else None,
            expected_through=source.expected(morning) if source.expected else None,
            received=fact.received if fact else None,
            expected=fact.expected if fact else None,
            error=fact.error if fact else None,
            is_late=is_late(source, fact, now) if fact else False,
        )

    return [status(source) for source in (*DAILY, *WEEKLY)]

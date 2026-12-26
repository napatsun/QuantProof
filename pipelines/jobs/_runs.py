"""One row of `ingest_runs` for every run of a job (spec 10, section 6)."""

import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date

from app.db.write import InvalidValueError
from psycopg import Error as DatabaseError
from sqlalchemy import Connection, Engine, text
from sqlalchemy.exc import SQLAlchemyError

from pipelines.demo import describe
from pipelines.providers._http import SourceError

INGEST_LOCK = 21_000_003  # held by one ingest at a time

SUCCEEDED, PARTIAL, FAILED = "succeeded", "partial", "failed"
EXIT_CODES = {SUCCEEDED: 0, FAILED: 1, PARTIAL: 3}  # argparse uses 2


class JobError(RuntimeError):
    """The job cannot run or cannot finish. The text is safe to print and to store."""


# What can go wrong without a mistake in the code.
ERRORS = (JobError, SourceError, InvalidValueError, DatabaseError, SQLAlchemyError)


@dataclass
class Run:
    """What a job says about itself. Without `error` or `status` it succeeded."""

    status: str = SUCCEEDED
    expected: int | None = None
    received: int = 0
    data_through: date | None = None
    error: str | None = None


@contextmanager
def one_at_a_time(engine: Engine, wait: float = 0) -> Iterator[Connection]:
    """A connection that has the lock. Closing the session gives it back.

    `wait` is for how many seconds it tries again while another session has the lock.
    """
    with engine.connect() as connection:
        connection.detach()
        until = time.monotonic() + wait
        while not (free := _lock(connection)) and time.monotonic() < until:
            time.sleep(0.2)
        if not free:
            raise JobError("another ingest is running")
        yield connection


def _lock(connection: Connection) -> bool:
    free: bool = connection.execute(
        text("SELECT pg_try_advisory_lock(:key)"), {"key": INGEST_LOCK}
    ).scalar_one()
    connection.commit()
    return free


@contextmanager
def recorded(connection: Connection, job: str, provider: str) -> Iterator[Run]:
    """Record the block. Its rows and its result are saved together, or none of the rows.

    An error of the block is recorded as `failed` and raised again. The lock is held, so a run that
    still says `running` was killed.
    """
    connection.execute(
        text(
            "UPDATE ingest_runs SET status = 'failed', error = 'interrupted', "
            "finished_at = clock_timestamp() "
            "WHERE NOT is_demo AND job = :job AND provider = :provider AND status = 'running'"
        ),
        {"job": job, "provider": provider},
    )
    number = connection.execute(
        text(
            "INSERT INTO ingest_runs (job, provider, status) "
            "VALUES (:job, :provider, 'running') RETURNING id"
        ),
        {"job": job, "provider": provider},
    ).scalar_one()
    connection.commit()
    run = Run()
    try:
        yield run
        _finish(connection, number, run)
        connection.commit()
    except BaseException as error:  # Ctrl+C too
        connection.rollback()
        _finish(connection, number, Run(status=FAILED, error=explain(error)))
        connection.commit()
        raise


def explain(error: BaseException) -> str:
    """The cause without any value, address or email in it."""
    return str(error) if isinstance(error, JobError | SourceError) else describe(error)


def _finish(connection: Connection, number: int, run: Run) -> None:
    connection.execute(
        text(
            "UPDATE ingest_runs SET status = :status, expected = :expected, received = :received, "
            "data_through = :through, error = :error, finished_at = clock_timestamp() "
            "WHERE id = :number"
        ),
        {
            "number": number,
            "status": run.status,
            "expected": run.expected,
            "received": run.received,
            "through": run.data_through,
            "error": run.error,
        },
    )

"""The queue as the worker sees it: jobs of every caller, the oldest first (spec 02, section 7).

The worker holds WORKER_LOCK during each job, so there is one worker for a database, also if two
APIs were started. That is why a job that is `running` when the lock is taken was cut off. Between
two jobs it lets go, and Postgres gives the lock to who waits for it: `qts purge`, for example, or
`qts backtest run`, which does and stores a job by itself.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Literal
from uuid import UUID

from psycopg.errors import LockNotAvailable
from sqlalchemy import Engine, text
from sqlalchemy.exc import OperationalError

from app.db.write import update

WORKER_LOCK = 21_000_011
UNLOCK = text("SELECT pg_advisory_unlock(:key)")


@dataclass(frozen=True)
class Job:
    id: UUID
    kind: str
    scope: Literal["owner", "demo"]
    session_id: str | None
    request: dict[str, Any]


@contextmanager
def only_worker(engine: Engine) -> Iterator[bool]:
    """False if another worker is at work now, or somebody waits for it to end."""
    with engine.connect() as connection:
        connection.detach()  # closing it really ends the session, and that releases the lock
        taken = connection.execute(
            text("SELECT pg_try_advisory_lock(:key)"), {"key": WORKER_LOCK}
        ).scalar_one()
        connection.commit()
        try:
            yield bool(taken)
        finally:
            if taken:  # now, and not when the server sees that the session is over
                connection.execute(UNLOCK, {"key": WORKER_LOCK})


@contextmanager
def no_worker(engine: Engine, seconds: int) -> Iterator[bool]:
    """For `qts`: only the caller is at work. False if a job still ran after `seconds`.

    Jobs can be added, and they wait. One that was cut off, or whose worker lost its lock, ends
    here, so it cannot store anything later either.
    """
    with engine.connect() as connection:
        connection.detach()
        connection.execute(text(f"SET lock_timeout = '{int(seconds)}s'"))
        try:
            connection.execute(text("SELECT pg_advisory_lock(:key)"), {"key": WORKER_LOCK})
            free = True
        except OperationalError as error:
            if not isinstance(error.orig, LockNotAvailable):
                raise
            free = False
        connection.rollback()  # it ends the transaction, not the lock of the session
        if free:
            interrupt_running(engine)
        try:
            yield free
        finally:
            if free:
                connection.execute(UNLOCK, {"key": WORKER_LOCK})


def interrupt_running(engine: Engine) -> int:
    """Jobs that were cut off. The caller holds the lock."""
    with engine.begin() as connection:
        return connection.execute(
            text(
                "UPDATE jobs SET status = 'interrupted', finished_at = clock_timestamp() "
                "WHERE status = 'running'"
            )
        ).rowcount


def take_next(engine: Engine) -> Job | None:
    """The oldest job that waits becomes `running`. One that is over its time is never taken."""
    with engine.begin() as connection:
        row = connection.execute(
            text(
                "UPDATE jobs SET status = 'running' WHERE id = (SELECT id FROM jobs "
                "WHERE status = 'queued' "
                "AND (expires_at IS NULL OR expires_at > clock_timestamp()) "
                "ORDER BY created_at, id LIMIT 1 FOR UPDATE) "
                "RETURNING id, kind, scope, session_id, request"
            )
        ).one_or_none()
        return Job(**row._mapping) if row else None


def report(engine: Engine, job_id: UUID, progress: float) -> bool:
    """False if the job must not go on: it was cancelled or its time is over."""
    with engine.begin() as connection:
        return bool(
            update(
                connection,
                "jobs",
                {"progress": progress},
                "id = %(id)s AND status = 'running' "
                "AND (expires_at IS NULL OR expires_at > clock_timestamp())",
                id=job_id,
            )
        )


def running(engine: Engine) -> tuple[str, UUID] | None:
    """The kind and the id of the job that has the lock now, for somebody who waits for it."""
    with engine.connect() as connection:
        row = connection.execute(
            text("SELECT kind, id FROM jobs WHERE status = 'running' ORDER BY created_at LIMIT 1")
        ).one_or_none()
    return (row.kind, row.id) if row else None


def end(
    engine: Engine,
    job_id: UUID,
    status: Literal["failed", "interrupted"],
    error_code: str | None = None,
) -> bool:
    """Nothing happens to a job that is over already. False for one of those."""
    with engine.begin() as connection:
        done = connection.execute(
            text(
                "UPDATE jobs SET status = :status, error_code = :code, "
                "finished_at = clock_timestamp() WHERE id = :id AND status = 'running'"
            ),
            {"id": job_id, "status": status, "code": error_code},
        )
        return bool(done.rowcount)

"""Everything that the API writes (spec 04, section 5; 05, section 3).

`DemoWriter` has no command for any table but `jobs`, and only for the rows of its own session.
`OwnerWriter` writes the families, runs and trials of the owner. Reading is the work of `Reader`.
"""

from collections.abc import Iterable, Mapping
from datetime import datetime, timedelta
from typing import Any, Protocol
from uuid import UUID, uuid4

from quanttouchstone.backtest.trials import Trial
from sqlalchemy import Connection, Engine, text

from app.db.trials import DatabaseLedger, trial_row
from app.db.write import insert, update

BACKTEST, FAMILY = "backtest", "family"
MAX_QUEUED = 5
"""Jobs that wait, of all callers together. The one that runs is not counted."""
DEMO_HOURS = timedelta(hours=24)
QUEUE_LOCK = 21_000_010  # held while one job is added, so that two cannot take the last place


class QueueFullError(Exception):
    pass


class NoFamilyError(LookupError):
    """There is none with this id, or it is of somebody else, or its time is over."""


class HiddenFamilyError(Exception):
    pass


class BelowCurrentError(ValueError):
    """The number of trials made elsewhere never goes down."""


class Writer(Protocol):
    """What both callers can do. Each command is one transaction."""

    def create_family(self, name: str, hypothesis: str, external_trials: int) -> UUID: ...

    def set_external_trials(self, family_id: UUID, total: int) -> None: ...

    def add_backtest(
        self, family_id: UUID, request: Mapping[str, Any], sources: Iterable[str]
    ) -> tuple[UUID, int]:
        """The id of the job, and how many configs are before it."""

    def cancel(self, job_id: UUID) -> bool:
        """False if there is no such job of the caller that is waiting or running."""

    def save(self, job_id: UUID, run: Mapping[str, Any], trials: Iterable[Trial]) -> bool:
        """The result and the end of a job together. False if it was cancelled: nothing is kept."""


class DemoWriter:
    def __init__(self, engine: Engine, session: str) -> None:
        self._engine = engine
        self._session = session

    def create_family(self, name: str, hypothesis: str, external_trials: int) -> UUID:
        family_id = uuid4()
        request = {"name": name, "hypothesis": hypothesis, "external_trials": external_trials}
        with self._engine.begin() as connection:
            now = _now(connection)
            row = {
                **self._row(family_id, FAMILY, request, now + DEMO_HOURS),
                "status": "succeeded",
                "progress": 1,
                "finished_at": now,
            }
            insert(connection, "jobs", [row])
        return family_id

    def set_external_trials(self, family_id: UUID, total: int) -> None:
        with self._engine.begin() as connection:
            request, _ = self._family(connection, family_id)
            if total < request["external_trials"]:
                raise BelowCurrentError
            self._update(connection, family_id, {"request": {**request, "external_trials": total}})

    def add_backtest(
        self, family_id: UUID, request: Mapping[str, Any], sources: Iterable[str]
    ) -> tuple[UUID, int]:
        job_id = uuid4()
        with self._engine.begin() as connection:
            # Everything of a family ends together with it.
            _, expires_at = self._family(connection, family_id)
            row = self._row(job_id, BACKTEST, request, expires_at)
            return job_id, _enqueue(connection, {**row, "sources": sorted(sources)})

    def cancel(self, job_id: UUID) -> bool:
        with self._engine.begin() as connection:
            return _cancel(connection, job_id, "demo", self._session)

    def save(self, job_id: UUID, run: Mapping[str, Any], trials: Iterable[Trial]) -> bool:
        result = {
            "run": {**run, "family_id": str(run["family_id"])},
            "trials": [trial_row(trial) for trial in trials],
        }
        with self._engine.begin() as connection:
            return _succeed(connection, job_id, {"result": result})

    def _row(
        self, job_id: UUID, kind: str, request: Mapping[str, Any], expires_at: datetime
    ) -> dict[str, Any]:
        return {
            "id": job_id,
            "kind": kind,
            "scope": "demo",
            "session_id": self._session,
            "status": "queued",
            "request": dict(request),
            "expires_at": expires_at,
        }

    def _family(self, connection: Connection, family_id: UUID) -> tuple[dict[str, Any], datetime]:
        row = connection.execute(
            text(
                "SELECT request, expires_at FROM jobs WHERE id = :id AND kind = 'family' "
                "AND scope = 'demo' AND session_id = :session "
                "AND expires_at > clock_timestamp() FOR UPDATE"
            ),
            {"id": family_id, "session": self._session},
        ).one_or_none()
        if row is None:
            raise NoFamilyError
        return dict(row.request), row.expires_at

    def _update(self, connection: Connection, job_id: UUID, values: Mapping[str, Any]) -> None:
        update(
            connection,
            "jobs",
            values,
            "id = %(id)s AND scope = 'demo' AND session_id = %(session)s",
            id=job_id,
            session=self._session,
        )


class OwnerWriter:
    def __init__(self, engine: Engine) -> None:
        self._engine = engine

    def create_family(self, name: str, hypothesis: str, external_trials: int) -> UUID:
        family_id = uuid4()
        row = {
            "id": family_id,
            "name": name,
            "hypothesis": hypothesis,
            "external_trials": external_trials,
        }
        with self._engine.begin() as connection:
            insert(connection, "strategy_families", [row])
        return family_id

    def set_external_trials(self, family_id: UUID, total: int) -> None:
        with self._engine.begin() as connection:
            current, _ = self._family(connection, family_id)
            if total < current:
                raise BelowCurrentError
            values = {"external_trials": total}
            update(connection, "strategy_families", values, "id = %(id)s", id=family_id)

    def hide(self, family_id: UUID) -> None:
        with self._engine.begin() as connection:
            self._family(connection, family_id)
            values = {"is_hidden": True}
            update(connection, "strategy_families", values, "id = %(id)s", id=family_id)

    def add_backtest(
        self, family_id: UUID, request: Mapping[str, Any], sources: Iterable[str]
    ) -> tuple[UUID, int]:
        job_id = uuid4()
        row = {
            "id": job_id,
            "kind": BACKTEST,
            "scope": "owner",
            "status": "queued",
            "request": dict(request),
            "sources": sorted(sources),
        }
        with self._engine.begin() as connection:
            _, is_hidden = self._family(connection, family_id)
            if is_hidden:
                raise HiddenFamilyError
            return job_id, _enqueue(connection, row)

    def cancel(self, job_id: UUID) -> bool:
        with self._engine.begin() as connection:
            return _cancel(connection, job_id, "owner", None)

    def save(self, job_id: UUID, run: Mapping[str, Any], trials: Iterable[Trial]) -> bool:
        """The run has the id of the job, so it is found also after `qts purge`."""
        with self._engine.begin() as connection:
            if not _succeed(connection, job_id, {}):
                return False
            insert(connection, "backtest_runs", [{**run, "id": job_id}])
            DatabaseLedger(connection, run["family_id"], job_id).add(trials)
            return True

    def _family(self, connection: Connection, family_id: UUID) -> tuple[int, bool]:
        row = connection.execute(
            text(
                "SELECT external_trials, is_hidden FROM strategy_families WHERE id = :id FOR UPDATE"
            ),
            {"id": family_id},
        ).one_or_none()
        if row is None:
            raise NoFamilyError
        return row.external_trials, row.is_hidden


def _now(connection: Connection) -> datetime:
    now: datetime = connection.execute(text("SELECT now()")).scalar_one()
    return now


def _enqueue(connection: Connection, row: Mapping[str, Any]) -> int:
    """Add a job that waits, and return how many configs are before it."""
    connection.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": QUEUE_LOCK})
    before = connection.execute(
        text(
            "SELECT count(*) FILTER (WHERE status = 'queued') AS queued, "
            "coalesce(sum(CAST(request->>'configs' AS integer)), 0) AS configs FROM jobs "
            "WHERE status IN ('queued', 'running') "
            "AND (expires_at IS NULL OR expires_at > clock_timestamp())"
        )
    ).one()
    if before.queued >= MAX_QUEUED:
        raise QueueFullError
    # Not the start of the transaction: that can be before the one of the job ahead.
    now = connection.execute(text("SELECT clock_timestamp()")).scalar_one()
    insert(connection, "jobs", [{**row, "created_at": now}])
    return int(before.configs)


def _cancel(connection: Connection, job_id: UUID, scope: str, session: str | None) -> bool:
    return bool(
        update(
            connection,
            "jobs",
            {"status": "cancelled", "finished_at": _now(connection)},
            "id = %(id)s AND scope = %(scope)s AND session_id IS NOT DISTINCT FROM %(session)s "
            "AND status IN ('queued', 'running') "
            "AND (expires_at IS NULL OR expires_at > clock_timestamp())",
            id=job_id,
            scope=scope,
            session=session,
        )
    )


def _succeed(connection: Connection, job_id: UUID, values: Mapping[str, Any]) -> bool:
    return bool(
        update(
            connection,
            "jobs",
            {**values, "status": "succeeded", "progress": 1, "finished_at": _now(connection)},
            "id = %(id)s AND status = 'running' "
            "AND (expires_at IS NULL OR expires_at > clock_timestamp())",
            id=job_id,
        )
    )

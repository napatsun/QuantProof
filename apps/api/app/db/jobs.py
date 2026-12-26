"""Everything that the API writes (spec 04, section 5; 05, section 3).

`DemoWriter` has no command for any table but `jobs`, and only for the rows of its own session.
`OwnerWriter` writes the families, runs, trials and audits of the owner.
Reading is the work of `Reader`.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Final, Protocol
from uuid import UUID, uuid4

from quanttouchstone.backtest.trials import Trial
from sqlalchemy import Connection, Engine, text

from app.db.trials import DatabaseLedger, trial_row
from app.db.write import insert, update

BACKTEST, FAMILY = "backtest", "family"
AUDIT = "audit"
WALK_FORWARD: Final = "walk_forward"
SENSITIVITY: Final = "sensitivity"
BOOTSTRAP: Final = "bootstrap"
PERMUTATION: Final = "permutation"
COST_STRESS: Final = "cost_stress"
SYNTHETIC: Final = "synthetic"
PRICE: Final = "price"
MONTE_CARLO = (BOOTSTRAP, PERMUTATION, COST_STRESS, SYNTHETIC, PRICE)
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


@dataclass(frozen=True)
class RunResult:
    run: Mapping[str, Any]
    """The columns of `backtest_runs`."""
    trials: tuple[Trial, ...]


@dataclass(frozen=True)
class AuditResult:
    family_id: UUID
    report: Mapping[str, Any]
    """The columns of `audit_reports`."""
    trials: tuple[Trial, ...]
    """New rows for configs that the family has: the data or the code changed. N stays the same."""
    sources: tuple[str, ...]


@dataclass(frozen=True)
class CheckResult:
    """Of a walk-forward, a sensitivity or a Monte Carlo. It has no table, so it stays in its job
    for everybody."""

    content: Mapping[str, Any]
    sources: tuple[str, ...]
    """`qts purge` goes by them."""


type Result = RunResult | AuditResult | CheckResult


class Writer(Protocol):
    """What both callers can do. Each command is one transaction."""

    def create_family(self, name: str, hypothesis: str, external_trials: int) -> UUID: ...

    def set_external_trials(self, family_id: UUID, total: int) -> None: ...

    def add_job(
        self, family_id: UUID | None, kind: str, request: Mapping[str, Any], sources: Iterable[str]
    ) -> tuple[UUID, float]:
        """The id of the job, and about how many seconds of work are before it.

        `request` has its own `seconds`. A simulation of prices has no family.
        """

    def cancel(self, job_id: UUID) -> bool:
        """False if there is no such job of the caller that is waiting or running."""

    def save(self, job_id: UUID, result: Result) -> bool:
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

    def add_job(
        self, family_id: UUID | None, kind: str, request: Mapping[str, Any], sources: Iterable[str]
    ) -> tuple[UUID, float]:
        job_id = uuid4()
        with self._engine.begin() as connection:
            if family_id is None:
                expires_at = _now(connection) + DEMO_HOURS
            else:  # everything of a family ends together with it
                _, expires_at = self._family(connection, family_id)
            row = self._row(job_id, kind, request, expires_at)
            return job_id, _enqueue(connection, {**row, "sources": sorted(sources)})

    def cancel(self, job_id: UUID) -> bool:
        with self._engine.begin() as connection:
            return _cancel(connection, job_id, "demo", self._session)

    def save(self, job_id: UUID, result: Result) -> bool:
        values: dict[str, Any]
        if isinstance(result, CheckResult):
            values = {"result": result.content, "sources": list(result.sources)}
        else:
            trials = [trial_row(trial) for trial in result.trials]
            if isinstance(result, RunResult):
                run = {**result.run, "family_id": str(result.run["family_id"])}
                values = {"result": {"run": run, "trials": trials}}
            else:
                report = {**result.report, "run_id": str(result.report["run_id"])}
                values = {
                    "result": {"report": report, "trials": trials},
                    "sources": list(result.sources),
                }
        with self._engine.begin() as connection:
            return _succeed(connection, job_id, values)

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

    def add_job(
        self, family_id: UUID | None, kind: str, request: Mapping[str, Any], sources: Iterable[str]
    ) -> tuple[UUID, float]:
        job_id = uuid4()
        with self._engine.begin() as connection:
            self._need_open(connection, family_id)
            row = self._row(job_id, kind, request, sources)
            return job_id, _enqueue(connection, {**row, "status": "queued"})

    def start_job(
        self, family_id: UUID, kind: str, request: Mapping[str, Any], sources: Iterable[str]
    ) -> UUID:
        """For `qts`, which does the job itself and at once.

        The caller holds the lock of the worker, so no other job runs. If the computer loses its
        power, the next one who takes the lock finds this row and ends it, like every other.
        """
        job_id = uuid4()
        with self._engine.begin() as connection:
            self._need_open(connection, family_id)
            row = self._row(job_id, kind, request, sources)
            insert(connection, "jobs", [{**row, "status": "running"}])
        return job_id

    def _row(
        self, job_id: UUID, kind: str, request: Mapping[str, Any], sources: Iterable[str]
    ) -> dict[str, Any]:
        return {
            "id": job_id,
            "kind": kind,
            "scope": "owner",
            "request": dict(request),
            "sources": sorted(sources),
        }

    def _need_open(self, connection: Connection, family_id: UUID | None) -> None:
        if family_id is not None:
            _, is_hidden = self._family(connection, family_id)
            if is_hidden:
                raise HiddenFamilyError

    def cancel(self, job_id: UUID) -> bool:
        with self._engine.begin() as connection:
            return _cancel(connection, job_id, "owner", None)

    def save(self, job_id: UUID, result: Result) -> bool:
        """A run and a report have the id of the job, so `jobs.result` stays empty for them."""
        with self._engine.begin() as connection:
            if isinstance(result, CheckResult):
                values = {"result": result.content, "sources": list(result.sources)}
                return _succeed(connection, job_id, values)
            if isinstance(result, RunResult):
                if not _succeed(connection, job_id, {}):
                    return False
                insert(connection, "backtest_runs", [{**result.run, "id": job_id}])
                family_id, run_id = result.run["family_id"], job_id
            else:
                if not _succeed(connection, job_id, {"sources": list(result.sources)}):
                    return False
                insert(connection, "audit_reports", [{**result.report, "id": job_id}])
                family_id, run_id = result.family_id, result.report["run_id"]
            DatabaseLedger(connection, family_id, run_id).add(result.trials)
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


def _enqueue(connection: Connection, row: Mapping[str, Any]) -> float:
    """Add a job that waits, and return about how many seconds of work are before it."""
    connection.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": QUEUE_LOCK})
    before = connection.execute(
        text(
            "SELECT count(*) FILTER (WHERE status = 'queued') AS queued, "
            "coalesce(sum(CAST(request->>'seconds' AS double precision)), 0) AS seconds FROM jobs "
            "WHERE status IN ('queued', 'running') "
            "AND (expires_at IS NULL OR expires_at > clock_timestamp())"
        )
    ).one()
    if before.queued >= MAX_QUEUED:
        raise QueueFullError
    # Not the start of the transaction: that can be before the one of the job ahead.
    now = connection.execute(text("SELECT clock_timestamp()")).scalar_one()
    insert(connection, "jobs", [{**row, "created_at": now}])
    return float(before.seconds)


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

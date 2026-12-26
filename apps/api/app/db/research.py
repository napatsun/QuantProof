"""Families, runs and trials as one caller sees them (spec 04, section 5; 05, section 3).

The owner has tables for them. The demo has only its jobs, where the id of a family or of a run is
the id of the job. Everything here reads through `Reader`, so nobody sees the rows of another.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any
from uuid import UUID

from quanttouchstone.backtest.configs import Config
from quanttouchstone.backtest.trials import MemoryLedger, TrialLedger

from app.db.jobs import MONTE_CARLO
from app.db.read import Reader, Row
from app.db.trials import config_from_json, trial_from_row

type Page = tuple[datetime, UUID]
"""The last row that was shown. The next page has the older ones."""


@dataclass(frozen=True)
class Family:
    id: UUID
    name: str
    hypothesis: str
    external_trials: int
    is_hidden: bool
    created_at: datetime
    expires_at: datetime | None


@dataclass(frozen=True)
class Run:
    """The columns of `backtest_runs`."""

    id: UUID
    family_id: UUID
    strategy: str
    instrument_ids: list[int]
    params: dict[str, Any]
    config: dict[str, Any]
    seed: int
    code_version: str
    data_hash: str
    metrics: dict[str, Any]
    equity: dict[str, Any] | None
    sources: list[str]
    purged_at: datetime | None
    created_at: datetime

    @property
    def whole_config(self) -> Config:
        return config_from_json(
            {
                **self.config,
                "strategy": self.strategy,
                "params": self.params,
                "instrument_ids": self.instrument_ids,
                "seed": self.seed,
            }
        )


@dataclass(frozen=True)
class Audit:
    """The columns of `audit_reports`, with the sources of its job."""

    id: UUID
    run_id: UUID
    verdict: str
    gates: list[dict[str, Any]]
    warnings: list[dict[str, Any]]
    config: dict[str, Any]
    n_trials: int
    seed: int
    code_version: str
    data_hash: str
    sources: list[str]
    created_at: datetime


@dataclass(frozen=True)
class Check:
    """The last walk-forward or sensitivity of a run."""

    id: UUID
    result: dict[str, Any] | None
    """None after `qts purge`."""
    sources: list[str]
    created_at: datetime


@dataclass(frozen=True)
class Count:
    trials: int
    """Different configs, with the ones tried elsewhere."""
    runs: int


@dataclass(frozen=True)
class Elsewhere:
    trials: int
    families: int


FAMILIES = "SELECT * FROM strategy_families WHERE"
DEMO_FAMILIES = "SELECT id, request, created_at, expires_at FROM jobs WHERE kind = 'family' AND"
RUNS = "SELECT * FROM backtest_runs WHERE"
DEMO_RUNS = """
    SELECT id, created_at, result->'run' AS run FROM jobs
    WHERE kind = 'backtest' AND status = 'succeeded' AND
"""
DEMO_TRIALS = """
    SELECT kind, request->>'family_id' AS family_id, result->'trials' AS trials FROM jobs
    WHERE kind IN ('backtest', 'audit') AND status = 'succeeded' AND session_id IS NOT NULL
    ORDER BY created_at, id
"""
AUDITS = """
    SELECT a.*, j.sources FROM audit_reports a LEFT JOIN jobs j ON j.id = a.id WHERE
"""
DEMO_AUDITS = """
    SELECT a.id, a.created_at, a.sources, a.result->'report' AS report FROM jobs a
    WHERE a.kind = 'audit' AND a.status = 'succeeded' AND
"""
NEWEST = " ORDER BY created_at DESC, id DESC LIMIT :limit"


def _older(before: Page | None, table: str = "") -> tuple[str, dict[str, Any]]:
    if before is None:
        return "", {}
    query = f" AND ({table}created_at, {table}id) < (:at, :id)"
    return query, {"at": before[0], "id": before[1]}


def families(reader: Reader, limit: int, before: Page | None = None) -> list[Family]:
    """Newest first, without the hidden ones."""
    older, values = _older(before)
    if reader.is_demo:
        query = f"{DEMO_FAMILIES} session_id IS NOT NULL{older}{NEWEST}"
    else:
        query = f"{FAMILIES} NOT is_hidden{older}{NEWEST}"
    return [_family(reader, row) for row in reader.all(query, limit=limit, **values)]


def family(reader: Reader, family_id: UUID) -> Family | None:
    query = f"{DEMO_FAMILIES if reader.is_demo else FAMILIES} id = :id"
    row = reader.first(query, id=family_id)
    return _family(reader, row) if row else None


def _family(reader: Reader, row: Row) -> Family:
    if reader.is_demo:
        return Family(**row.pop("request"), **row, is_hidden=False)
    return Family(**row, expires_at=None)


def runs(reader: Reader, family_id: UUID, limit: int, before: Page | None = None) -> list[Run]:
    """Newest first."""
    older, values = _older(before)
    if reader.is_demo:
        query = f"{DEMO_RUNS} request->>'family_id' = :family{older}{NEWEST}"
        values["family"] = str(family_id)
    else:
        query = f"{RUNS} family_id = :family{older}{NEWEST}"
        values["family"] = family_id
    return [_run(reader, row) for row in reader.all(query, limit=limit, **values)]


def run(reader: Reader, run_id: UUID) -> Run | None:
    row = reader.first(f"{DEMO_RUNS if reader.is_demo else RUNS} id = :id", id=run_id)
    return _run(reader, row) if row else None


def last_run(reader: Reader, family_id: UUID, instrument_id: int) -> Run | None:
    """The latest run of this instrument in the family: its days are the default of the next."""
    if reader.is_demo:
        query = (
            f"{DEMO_RUNS} request->>'family_id' = :family "
            f"AND request->>'instrument_id' = :instrument{NEWEST}"
        )
        values: dict[str, Any] = {"family": str(family_id), "instrument": str(instrument_id)}
    else:
        query = f"{RUNS} family_id = :family AND :instrument = ANY (instrument_ids){NEWEST}"
        values = {"family": family_id, "instrument": instrument_id}
    row = reader.first(query, limit=1, **values)
    return _run(reader, row) if row else None


def _run(reader: Reader, row: Row) -> Run:
    if reader.is_demo:
        stored = row.pop("run")
        return Run(**{**stored, "family_id": UUID(stored["family_id"])}, **row, purged_at=None)
    return Run(**row)


def ledger(reader: Reader, found: Family) -> TrialLedger:
    """The trials of a family, to read. The rules of N are the same for both callers."""
    if not reader.is_demo:
        return reader.ledger(found.id)
    memory = MemoryLedger(found.external_trials)
    for row in reader.all(DEMO_TRIALS):
        if row["family_id"] == str(found.id):
            memory.add(trial_from_row(trial) for trial in row["trials"])
    for run in examined(reader, found.id):
        memory.mark_examined(run.whole_config)
    return memory


def examined(reader: Reader, family_id: UUID) -> list[Run]:
    """The runs whose sensitivity or audit has succeeded: somebody saw how the neighbours do."""
    of_jobs = "SELECT request->>'run_id' FROM jobs WHERE status = 'succeeded' AND kind"
    if reader.is_demo:
        query = (
            f"{DEMO_RUNS} request->>'family_id' = :family "
            f"AND id::text IN ({of_jobs} IN ('sensitivity', 'audit'))"
        )
        rows = reader.all(f"{query} ORDER BY created_at, id", family=str(family_id))
    else:
        query = (
            f"{RUNS} family_id = :family AND (id::text IN ({of_jobs} = 'sensitivity') "  # noqa: S608 - constants
            "OR id IN (SELECT run_id FROM audit_reports))"
        )
        rows = reader.all(f"{query} ORDER BY created_at, id", family=family_id)
    return [_run(reader, row) for row in rows]


def audits(reader: Reader, run_id: UUID, limit: int, before: Page | None = None) -> list[Audit]:
    """Of one run, newest first."""
    older, values = _older(before, "a.")
    newest = " ORDER BY a.created_at DESC, a.id DESC LIMIT :limit"
    if reader.is_demo:
        query = f"{DEMO_AUDITS} a.request->>'run_id' = :run{older}{newest}"
        values["run"] = str(run_id)
    else:
        query = f"{AUDITS} a.run_id = :run{older}{newest}"
        values["run"] = run_id
    return [_audit(reader, row) for row in reader.all(query, limit=limit, **values)]


def audit(reader: Reader, audit_id: UUID) -> Audit | None:
    row = reader.first(f"{DEMO_AUDITS if reader.is_demo else AUDITS} a.id = :id", id=audit_id)
    return _audit(reader, row) if row else None


def _audit(reader: Reader, row: Row) -> Audit:
    if reader.is_demo:
        stored = row.pop("report")
        return Audit(**{**stored, "run_id": UUID(stored["run_id"])}, **row)
    return Audit(**{**row, "sources": row["sources"] or []})


def last_check(reader: Reader, kind: str, run_id: UUID) -> Check | None:
    row = reader.first(
        "SELECT id, result, sources, created_at FROM jobs WHERE kind = :kind "  # noqa: S608 - constants
        f"AND status = 'succeeded' AND request->>'run_id' = :run{NEWEST}",
        kind=kind,
        run=str(run_id),
        limit=1,
    )
    return Check(**row) if row else None


@dataclass(frozen=True)
class Simulation:
    """A finished Monte Carlo of any kind."""

    id: UUID
    kind: str
    request: dict[str, Any]
    result: dict[str, Any] | None
    """None after `qts purge`."""
    sources: list[str]
    created_at: datetime


def simulation(reader: Reader, job_id: UUID) -> Simulation | None:
    row = reader.first(
        "SELECT id, kind, request, result, sources, created_at FROM jobs "
        "WHERE id = :id AND status = 'succeeded' AND kind = ANY (:kinds)",
        id=job_id,
        kinds=list(MONTE_CARLO),
    )
    return Simulation(**row) if row else None


def counts(reader: Reader, shown: Iterable[Family]) -> dict[UUID, Count]:
    """N for a list. The same number as `n_trials` of each ledger, without reading every config."""
    shown = list(shown)
    hashes: dict[UUID, int] = {}
    made: dict[UUID, int] = {}
    if reader.is_demo:
        different: dict[UUID, set[str]] = {}
        for row in reader.all(DEMO_TRIALS):
            key = UUID(row["family_id"])
            different.setdefault(key, set()).update(one["config_hash"] for one in row["trials"])
            made[key] = made.get(key, 0) + (row["kind"] == "backtest")
        hashes = {key: len(found) for key, found in different.items()}
    elif shown:
        ids = [one.id for one in shown]
        for name, table, what in (
            (hashes, "trials", "DISTINCT config_hash"),
            (made, "backtest_runs", "*"),
        ):
            rows = reader.all(
                f"SELECT family_id, count({what}) AS n FROM {table} "  # noqa: S608 - constants
                "WHERE family_id = ANY (:ids) GROUP BY family_id",
                ids=ids,
            )
            name.update({row["family_id"]: row["n"] for row in rows})
    return {
        one.id: Count(hashes.get(one.id, 0) + one.external_trials, made.get(one.id, 0))
        for one in shown
    }


def tried_elsewhere(
    reader: Reader, family_id: UUID, strategy: str, instrument_ids: Sequence[int]
) -> Elsewhere:
    """What other families have of this strategy and these instruments, hidden families too.

    A config that this family also has is in its N already, so it is left out.
    """
    ids = sorted(instrument_ids)
    if reader.is_demo:
        rows = [
            (row["family_id"], trial["config_hash"], trial["config"])
            for row in reader.all(DEMO_TRIALS)
            for trial in row["trials"]
        ]
        own = {config for family, config, _ in rows if family == str(family_id)}
        found = {
            (family, config)
            for family, config, content in rows
            if config not in own
            and (content["strategy"], content["instrument_ids"]) == (strategy, ids)
        }
        return Elsewhere(len({config for _, config in found}), len({family for family, _ in found}))
    row = reader.all(
        "SELECT count(DISTINCT config_hash) AS trials, count(DISTINCT family_id) AS families "
        "FROM trials WHERE family_id <> :family AND config->>'strategy' = :strategy "
        "AND config->>'instrument_ids' = :ids "
        "AND config_hash NOT IN (SELECT config_hash FROM trials WHERE family_id = :family)",
        family=family_id,
        strategy=strategy,
        ids=str(ids),  # how Postgres writes a list of numbers in JSONB
    )[0]
    return Elsewhere(**row)


def pending(reader: Reader, family_id: UUID, kinds: Sequence[str]) -> int:
    """Jobs of the family that are not finished."""
    row = reader.all(
        "SELECT count(*) AS n FROM jobs WHERE kind = ANY (:kinds) "
        "AND status IN ('queued', 'running') AND request->>'family_id' = :family",
        family=str(family_id),
        kinds=list(kinds),
    )[0]
    return int(row["n"])


def job(reader: Reader, job_id: UUID) -> Row | None:
    return reader.first(
        "SELECT id, kind, status, progress, request, error_code, sources, created_at, "
        "finished_at, expires_at FROM jobs WHERE id = :id",
        id=job_id,
    )

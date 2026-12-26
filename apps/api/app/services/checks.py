"""Walk-forward and sensitivity of a finished run (spec 07, sections 5.1 and 5.2).

They have no table. The result is in the job, for the demo and for the owner, and `qts purge`
empties it like every other `jobs.result` of the owner. It has only numbers for whole periods.
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import Field
from quanttouchstone import provenance
from quanttouchstone.backtest.configs import comparison_group, neighbours
from quanttouchstone.backtest.validation import (
    Sensitivity,
    WalkForward,
    sensitivity,
    walk_forward,
    window_hash,
)

from app.db import research
from app.db.jobs import BACKTEST, SENSITIVITY, WALK_FORWARD, CheckResult, Writer
from app.db.market import read_market
from app.db.read import Reader, Row
from app.db.research import Family, Run
from app.errors import CONFLICT, INSUFFICIENT_DATA, LIMIT_EXCEEDED, NOT_FOUND, ApiError
from app.schemas import Envelope, Meta, Model, Note, Notes, WarningItem
from app.services.answers import meta, sources_of
from app.services.commands import command
from app.services.inputs import WatchedMarket, by_time, family_sources, need_data, without_data
from app.services.requests import (
    SECONDS_PER_CONFIG,
    Limits,
    Prepared,
    Queued,
    dividend_gaps,
    enqueue,
    jobs_pending,
    limits_here,
)
from app.services.runs import INSTRUMENTS, NOT_DEFINED, PURGED, data_warnings, why_empty
from app.worker import Tick, Work

NO_FOLDS, NO_NEIGHBOURS = "NO_FOLDS", "NO_NEIGHBOURS"
SECONDS_PER_MEMBER = 0.016  # one config through 16 folds, measured on 2,520 days, with a reserve


# --- what every job about a run needs


@dataclass(frozen=True)
class Asked:
    run: Run
    family: Family
    instrument: Row

    @property
    def about(self) -> dict[str, str]:
        """The start of `jobs.request`."""
        return {"run_id": str(self.run.id), "family_id": str(self.family.id)}


def find(reader: Reader, run_id: UUID) -> tuple[Run, Row]:
    run = research.run(reader, run_id)
    if run is None:
        raise ApiError(NOT_FOUND)
    (instrument,) = reader.all(INSTRUMENTS, ids=run.instrument_ids)
    return run, instrument


def ask_about(reader: Reader, run_id: UUID, limits: Limits, offline: str) -> Asked:
    """`offline` is the command that has no limits."""
    run, instrument = find(reader, run_id)
    family = research.family(reader, run.family_id)
    if family is None:
        raise ApiError(NOT_FOUND)
    if family.is_hidden:
        raise ApiError(CONFLICT, {"reason": "family_is_hidden"})
    # A run of `qts` can be longer than what the API may compute.
    days = days_of(run)
    if days > limits.days:
        details = {"days": days, "max_days": limits.days, "command": offline}
        raise ApiError(LIMIT_EXCEEDED, details)
    return Asked(run, family, instrument)


def days_of(run: Run) -> int:
    return int(run.metrics["n_obs"]) + 1


def still_there(reader: Reader, job: Mapping[str, Any]) -> tuple[Run, Family]:
    run = research.run(reader, UUID(job["run_id"]))
    family = research.family(reader, UUID(job["family_id"]))
    if run is None or family is None:
        raise LookupError("the run is gone")
    return run, family


def about_the_data(reader: Reader, run: Run, instrument: Row, data_hash: str) -> list[WarningItem]:
    """The same as for the run itself: other prices than then, and dividends that may be missing."""
    first = date.fromisoformat(run.metrics["data_from"])
    return [
        *data_warnings(reader, run.whole_config, data_hash),
        *dividend_gaps(reader, instrument, first, run.whole_config.end),
    ]


def meta_of(
    reader: Reader,
    run: Run,
    instrument: Row,
    sources: Iterable[str],
    warnings: Iterable[WarningItem],
) -> Meta:
    """A result is about the days of its run. It does not become late, but its data can change."""
    return meta(
        reader.is_demo,
        sources_of(sources, instrument["sources"]),
        run.whole_config.end,
        "simulated" if reader.is_demo else "eod",
        warnings,
    )


# --- ask for one


def submit(
    reader: Reader, writer: Writer, run_id: UUID, kind: Literal["walk_forward", "sensitivity"]
) -> Envelope[Queued]:
    # An audit has both of them, as G6 and G8.
    offline = command("audit", "run", str(run_id), is_demo=reader.is_demo)
    asked = ask_about(reader, run_id, limits_here(), offline)
    config = asked.run.whole_config
    market = read_market(reader, asked.instrument["id"])
    if missing := without_data([config], {market.instrument_id: market}):
        raise ApiError(INSUFFICIENT_DATA, {"symbols": missing})
    warnings = about_the_data(reader, asked.run, asked.instrument, asked.run.data_hash)
    if kind == WALK_FORWARD:  # it chooses between the configs of the family
        family = research.ledger(reader, asked.family).configs()
        seconds = len(comparison_group(config, family)) * SECONDS_PER_MEMBER
        warnings += jobs_pending(reader, asked.family, (BACKTEST,))
    else:
        seconds = (1 + len(neighbours(config).configs)) * SECONDS_PER_CONFIG
    about = meta_of(reader, asked.run, asked.instrument, asked.run.sources, warnings)
    content = {**asked.about, "seconds": seconds}
    return enqueue(writer, Prepared(kind, asked.family.id, content, asked.run.sources, about))


# --- do it


def load_walk_forward(reader: Reader, request: Mapping[str, Any]) -> Work:
    run, family = still_there(reader, request)
    config = run.whole_config
    market = read_market(reader, config.instrument_ids[0])
    markets = {market.instrument_id: market}
    need_data([config], markets)
    group = comparison_group(config, research.ledger(reader, family).configs())
    sources = family_sources(reader, [config], markets)

    def work(tick: Tick) -> CheckResult:
        look = by_time(tick, request["seconds"])
        content = _walk_forward(len(group), walk_forward(group, WatchedMarket.of(market, look)))
        return CheckResult({**content, **made_from(window_hash(config, market))}, sources)

    return work


def _walk_forward(configs: int, found: WalkForward) -> dict[str, Any]:
    return {
        "configs": configs,
        "sharpe": found.sharpe,
        "mean_train_sharpe": found.mean_train_sharpe,
        "efficiency": found.efficiency,
        "cash_folds": found.cash_folds,
        "unused_days": found.unused_days,
        "warm_up_days": found.warm_up_days,
        "folds": [
            {
                "train_start": fold.train_start.date().isoformat(),
                "train_end": fold.train_end.date().isoformat(),
                "test_start": fold.test_start.date().isoformat(),
                "test_end": fold.test_end.date().isoformat(),
                "choice": None
                if fold.config is None
                else {"strategy": fold.config.strategy, "params": dict(fold.config.params)},
                "train_sharpe": fold.train_sharpe,
                "test_sharpe": fold.test_sharpe,
            }
            for fold in found.folds
        ],
    }


def load_sensitivity(reader: Reader, request: Mapping[str, Any]) -> Work:
    run, _ = still_there(reader, request)
    config = run.whole_config
    market = read_market(reader, config.instrument_ids[0])
    markets = {market.instrument_id: market}
    need_data([config], markets)
    sources = family_sources(reader, [config], markets)

    def work(tick: Tick) -> CheckResult:
        look = by_time(tick, request["seconds"])
        content = _sensitivity(sensitivity(config, WatchedMarket.of(market, look)))
        return CheckResult({**content, **made_from(window_hash(config, market))}, sources)

    return work


def _sensitivity(found: Sensitivity) -> dict[str, Any]:
    return {
        "sharpe": found.sharpe,
        "neighbours": [
            {"params": dict(one.config.params), "sharpe": one.sharpe} for one in found.neighbours
        ],
        "dropped": found.dropped,
        "positive": found.positive,
        "positive_share": found.positive_share,
        "warm_up_days": found.warm_up_days,
    }


def made_from(data_hash: str) -> dict[str, str]:
    return {"code_version": provenance.CODE_VERSION, "data_hash": data_hash}


# --- show the last one


class Choice(Model):
    strategy: str
    params: dict[str, int | float]


class FoldShown(Model):
    train_start: date
    train_end: date
    test_start: date
    test_end: date
    choice: Choice | None = Field(description="None: no config had a Sharpe ratio, so cash is held")
    train_sharpe: float | None
    test_sharpe: float | None


class WalkForwardResult(Model):
    configs: int = Field(description="How many configs of the family it chose from")
    sharpe: float | None = Field(description="Of all test periods as one")
    mean_train_sharpe: float | None
    efficiency: float | None = Field(description="WFE: `sharpe` / `mean_train_sharpe`")
    cash_folds: int
    unused_days: int = Field(description="Days at the end that do not fill a test period")
    warm_up_days: int
    folds: list[FoldShown]
    code_version: str
    data_hash: str


class NeighbourShown(Model):
    params: dict[str, int | float]
    sharpe: float | None


class SensitivityResult(Model):
    sharpe: float | None = Field(description="Of the run itself")
    neighbours: list[NeighbourShown]
    dropped: int = Field(description="Outside of the limits, or against a condition")
    positive: int
    positive_share: float | None
    warm_up_days: int
    code_version: str
    data_hash: str


class CheckShown[T: Model](Model):
    id: UUID = Field(description="Of the job")
    run_id: UUID
    created_at: datetime
    result: T | None
    notes: Notes = Field(description="Why something is empty, once for each name")


def _last(reader: Reader, kind: str, run_id: UUID) -> tuple[Run, Row, research.Check]:
    """A run that has none yet is another answer than one whose result was purged."""
    run, instrument = find(reader, run_id)
    found = research.last_check(reader, kind, run_id)
    if found is None:
        raise ApiError(NOT_FOUND, {"reason": "never_run"})
    return run, instrument, found


def _why(rows: Sequence[Mapping[str, Any]], names: Iterable[str], part: str, reason: str) -> Notes:
    """One note for a column, with the number of its empty places."""
    empty = {name: sum(row[name] is None for row in rows) for name in names}
    return {
        f"{part}.{name}": Note.model_validate({"empty": reason, part: count})
        for name, count in empty.items()
        if count
    }


def show_walk_forward(reader: Reader, run_id: UUID) -> Envelope[CheckShown[WalkForwardResult]]:
    run, instrument, found = _last(reader, WALK_FORWARD, run_id)
    warnings: list[WarningItem] = []
    result, notes = None, {"result": Note(empty=PURGED)}
    if found.result is not None:
        result = WalkForwardResult.model_validate(found.result, strict=False)
        reason = NOT_DEFINED if result.folds else NO_FOLDS
        notes = {
            name: Note(empty=reason)
            for name in ("sharpe", "mean_train_sharpe", "efficiency")
            if found.result[name] is None
        }
        columns = ("choice", "train_sharpe", "test_sharpe")
        notes |= _why(found.result["folds"], columns, "folds", NOT_DEFINED)
        warnings = about_the_data(reader, run, instrument, result.data_hash)
    return Envelope(
        data=CheckShown[WalkForwardResult](
            id=found.id, run_id=run.id, created_at=found.created_at, result=result, notes=notes
        ),
        meta=meta_of(reader, run, instrument, found.sources, warnings),
    )


def show_sensitivity(reader: Reader, run_id: UUID) -> Envelope[CheckShown[SensitivityResult]]:
    run, instrument, found = _last(reader, SENSITIVITY, run_id)
    warnings: list[WarningItem] = []
    result, notes = None, {"result": Note(empty=PURGED)}
    if found.result is not None:
        result = SensitivityResult.model_validate(found.result, strict=False)
        reason = why_empty(run)
        notes = _why(found.result["neighbours"], ("sharpe",), "neighbours", reason)
        if result.sharpe is None:
            notes["sharpe"] = Note(empty=reason)
        if result.positive_share is None:
            notes["positive_share"] = Note(empty=NO_NEIGHBOURS)
        warnings = about_the_data(reader, run, instrument, result.data_hash)
    return Envelope(
        data=CheckShown[SensitivityResult](
            id=found.id, run_id=run.id, created_at=found.created_at, result=result, notes=notes
        ),
        meta=meta_of(reader, run, instrument, found.sources, warnings),
    )

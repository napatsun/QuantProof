"""The audit of a finished run: all eight gates and the verdict (spec 05, section 6; 07, section 9).

A stored report is never changed. What has happened since then, for example more trials in the
family, is a warning next to it.
"""

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from datetime import date, datetime
from typing import Any
from uuid import UUID

from pydantic import Field
from quanttouchstone import provenance
from quanttouchstone.audit.gates import GateId, Status, Verdict
from quanttouchstone.audit.look_ahead import Cuts
from quanttouchstone.audit.report import audit
from quanttouchstone.backtest.trials import TrialLedger, n_trials
from quanttouchstone.backtest.validation import Market

from app.db import research
from app.db.jobs import AUDIT, BACKTEST, AuditResult, Writer
from app.db.read import Reader
from app.db.research import Audit, Run
from app.errors import INSUFFICIENT_DATA, LIMIT_EXCEEDED, NOT_FOUND, ApiError
from app.schemas import Envelope, Model, WarningItem
from app.services import checks
from app.services.answers import meta, sources_of
from app.services.commands import command
from app.services.inputs import (
    Snapshot,
    WatchedMarket,
    by_time,
    data_hashes,
    family_sources,
    need_data,
    read_markets,
    without_data,
)
from app.services.paging import PageQuery, split
from app.services.requests import (
    MAX_SEED,
    Limits,
    Prepared,
    Queued,
    dividend_gaps,
    enqueue,
    jobs_pending,
    limits_here,
    tried_elsewhere,
    warning,
)
from app.services.runs import INSTRUMENTS, data_warnings
from app.startup import is_hosted
from app.worker import Tick, Work

MIN_PATHS = 1000
# Measured on 2,520 days, with a reserve: the part of one config, and what the size does not change.
SECONDS_PER_MEMBER, SECONDS_FOR_ALL = 0.025, 3.0


@dataclass(frozen=True)
class Size:
    """Spec 02, section 6."""

    paths: int
    blocks: int
    cuts: Cuts


LOCAL, HOSTED = Size(10_000, 16, "all"), Size(2000, 10, "sample")


class AuditRequest(Model):
    paths: int | None = Field(
        None,
        ge=MIN_PATHS,
        strict=True,
        description="Random rounds, up to and by default 10,000. In `hosted` 2,000",
    )
    seed: int = Field(42, ge=0, le=MAX_SEED, strict=True)


# --- ask for one


def submit(
    reader: Reader, writer: Writer, run_id: UUID, sent: AuditRequest | None
) -> Envelope[Queued]:
    sent = sent or AuditRequest.model_validate({})
    return enqueue(writer, prepare(reader, run_id, sent, size_here(), limits_here()))


def size_here() -> Size:
    return HOSTED if is_hosted() else LOCAL


def prepare(
    reader: Reader, run_id: UUID, sent: AuditRequest, size: Size, limits: Limits
) -> Prepared:
    words = ["audit", "run", str(run_id), "--seed", str(sent.seed)]
    if sent.paths is not None:
        words += ["--paths", str(sent.paths)]
    offline = command(*words, is_demo=reader.is_demo)
    if sent.paths is not None and sent.paths > limits.paths:
        raise ApiError(LIMIT_EXCEEDED, {"max_paths": limits.paths, "command": offline})
    asked = checks.ask_about(reader, run_id, limits, offline)
    run, family = asked.run, asked.family
    configs = research.ledger(reader, family).configs()
    markets = read_markets(reader, configs)
    if missing := without_data(configs, markets):
        raise ApiError(INSUFFICIENT_DATA, {"symbols": missing})
    warnings = [
        *checks.about_the_data(reader, run, asked.instrument, run.data_hash),
        *tried_elsewhere(reader, family, run.strategy, run.instrument_ids),
        *jobs_pending(reader, family, (BACKTEST,)),  # those before it are in its N
    ]
    sources = family_sources(reader, configs, markets)
    request = {
        **asked.about,
        "paths": sent.paths or size.paths,
        "blocks": size.blocks,
        "cuts": size.cuts,
        "seed": sent.seed,
        "seconds": SECONDS_FOR_ALL * max(1.0, (sent.paths or size.paths) / LOCAL.paths)
        + len(configs) * SECONDS_PER_MEMBER,
    }
    about = checks.meta_of(reader, run, asked.instrument, sources, warnings)
    return Prepared(AUDIT, family.id, request, sources, about)


# --- do it


def load_audit(reader: Reader, request: Mapping[str, Any]) -> Work:
    """N is that of the start of this job, with every run that ended before it."""
    run, family = checks.still_there(reader, request)
    stored = research.ledger(reader, family)
    configs = stored.configs()
    markets = read_markets(reader, configs)
    need_data(configs, markets)
    sources = family_sources(reader, configs, markets)
    return lambda tick: _audit(run, stored, markets, sources, request, tick)


def _audit(
    run: Run,
    stored: TrialLedger,
    markets: Mapping[int, Market],
    sources: tuple[str, ...],
    request: Mapping[str, Any],
    tick: Tick,
) -> AuditResult:
    look = by_time(tick, request["seconds"])
    ledger = Snapshot(stored, look)
    report = audit(
        run.whole_config,
        ledger,
        {number: WatchedMarket.of(market, look) for number, market in markets.items()},
        seed=request["seed"],
        rounds=request["paths"],
        blocks=request["blocks"],
        cuts=request["cuts"],
        # No `dividend_gaps`: `qts purge` keeps the report, and these days are of the source.
        # They are looked for again when the report is shown.
    )
    return AuditResult(
        family_id=run.family_id,
        report={
            "run_id": run.id,
            "verdict": report.verdict,
            "gates": [asdict(gate) for gate in report.gates],
            "warnings": [asdict(one) for one in report.warnings],
            "config": {**report.config, "external_trials": ledger.external_trials},
            "n_trials": report.n_trials,
            "seed": report.seed,
            "code_version": report.code_version,
            "data_hash": report.data_hash,
        },
        trials=ledger.new,
        sources=sources,
    )


# --- show them

type Numbers = float | dict[str, float] | None


class GateShown(Model):
    id: GateId
    status: Status
    affects_verdict: bool
    value: Numbers
    threshold: Numbers
    reason_key: str | None = Field(description="Only if it is not `pass`")
    reason_args: dict[str, float | str | None]


class AuditItem(Model):
    id: UUID
    run_id: UUID
    verdict: Verdict
    n_trials: int = Field(description="N when the audit was made")
    created_at: datetime


class AuditList(Model):
    items: list[AuditItem]
    next_cursor: str | None


class AuditConfig(Model):
    thresholds: dict[GateId, Numbers]
    rounds: int
    permutation_rounds: int
    pbo_blocks: int
    g2_cuts: str
    g2_days_checked: int
    g2_days_total: int
    external_trials: int = Field(description="The part of `n_trials` that the user told")


class AuditDetail(AuditItem):
    family_id: UUID
    gates: list[GateShown]
    warnings: list[WarningItem] = Field(description="Of the report. They do not change the verdict")
    config: AuditConfig
    seed: int
    code_version: str
    data_hash: str = Field(description="Of the data of every config in the family")


class AuditsQuery(PageQuery):
    backtest_id: UUID


def list_audits(reader: Reader, asked: AuditsQuery) -> Envelope[AuditList]:
    if research.run(reader, asked.backtest_id) is None:
        raise ApiError(NOT_FOUND)
    found = research.audits(reader, asked.backtest_id, asked.limit + 1, asked.before)
    shown, cursor = split(found, asked.limit)
    items = [AuditItem(**_shared(one)) for one in shown]
    sources = sources_of(*(one.sources for one in shown))
    return Envelope(
        data=AuditList(items=items, next_cursor=cursor), meta=meta(reader.is_demo, sources)
    )


def _shared(found: Audit) -> dict[str, Any]:
    return {name: getattr(found, name) for name in AuditItem.model_fields}


def show_audit(reader: Reader, audit_id: UUID) -> Envelope[AuditDetail]:
    found = research.audit(reader, audit_id)
    run = research.run(reader, found.run_id) if found else None
    if found is None or run is None:
        raise ApiError(NOT_FOUND)
    return answer(reader, found, run)


def answer(reader: Reader, found: Audit, run: Run) -> Envelope[AuditDetail]:
    (instrument,) = reader.all(INSTRUMENTS, ids=run.instrument_ids)
    first = date.fromisoformat(run.metrics["data_from"])
    gaps = dividend_gaps(reader, instrument, first, run.whole_config.end)
    data = AuditDetail(
        **_shared(found),
        family_id=run.family_id,
        gates=[GateShown(**gate) for gate in found.gates],
        warnings=[*gaps, *(WarningItem(**one) for one in found.warnings)],
        config=AuditConfig(**found.config),
        seed=found.seed,
        code_version=found.code_version,
        data_hash=found.data_hash,
    )
    about = checks.meta_of(reader, run, instrument, found.sources, _since(reader, found, run))
    return Envelope(data=data, meta=about)


def _since(reader: Reader, found: Audit, run: Run) -> list[WarningItem]:
    """What is not the same any more as when the report was made."""
    family = research.family(reader, run.family_id)
    if family is None:
        return data_warnings(reader, run.whole_config, run.data_hash)
    ledger = research.ledger(reader, family)
    warnings = []
    if (now := n_trials(ledger)) > found.n_trials:
        args = {"n_trials": found.n_trials, "n_trials_now": now}
        warnings.append(warning("TRIALS_ADDED_SINCE", **args))
    # Configs are in the order in which they were first tried, so these are the ones of then.
    number = found.n_trials - found.config["external_trials"]
    then = ledger.configs()[:number]
    if len(then) < number:  # the trials of an example for everybody belong to nobody
        return data_warnings(reader, run.whole_config, run.data_hash)
    markets = read_markets(reader, then)
    if without_data(then, markets):
        warnings.append(warning("DATA_NOT_COMPARED"))
    elif provenance.family_hash(data_hashes(then, markets).items()) != found.data_hash:
        warnings.append(warning("DATA_CHANGED"))
    return warnings + tried_elsewhere(reader, family, run.strategy, run.instrument_ids)

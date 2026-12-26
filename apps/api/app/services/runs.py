"""Finished backtests: the list of a family and one with everything (spec 05, section 3)."""

from collections.abc import Mapping
from datetime import date, datetime
from typing import Any
from uuid import UUID

from pydantic import Field
from quanttouchstone.backtest import BacktestError
from quanttouchstone.backtest.configs import Config
from quanttouchstone.backtest.validation import window_hash

from app.db import research
from app.db.market import read_market
from app.db.read import Reader
from app.db.research import Run
from app.errors import NOT_FOUND, ApiError
from app.schemas import Envelope, Model, Note, Notes, WarningItem
from app.services import families
from app.services.answers import meta, sources_of
from app.services.paging import PageQuery, split
from app.services.requests import CostsShown, Rate, dividend_gaps, shown_rate

MIN_RETURNS = 60  # spec 06, section 3
TOO_FEW_DAYS, NOT_DEFINED, PURGED = "TOO_FEW_DAYS", "NOT_DEFINED", "PURGED"


class RunsQuery(PageQuery):
    family_id: UUID


class Summary(Model):
    total_return: float
    cagr: float | None
    sharpe: float | None
    max_drawdown: float


class RunItem(Model):
    id: UUID
    family_id: UUID
    strategy: str
    instrument_id: int
    symbol: str
    params: dict[str, int | float]
    start: date
    end: date
    costs: CostsShown
    rf: Rate
    configs: int = Field(description="How many sets of parameters were run")
    created_at: datetime
    metrics: Summary
    notes: Notes = Field(description="Why a metric is empty")


class RunList(Model):
    items: list[RunItem]
    next_cursor: str | None


class Metrics(Summary):
    volatility: float | None
    sortino: float | None
    calmar: float | None
    value_at_risk: float | None
    conditional_value_at_risk: float | None
    entries: int
    held_share: float
    n_obs: int = Field(description="Days with a return")
    warm_up_days: int


class ConfigResult(Model):
    params: dict[str, int | float]
    sharpe: float | None


class Equity(Model):
    """The value at the close, from 1. At most 600 of the days, with the first and the last."""

    dates: list[date]
    strategy: list[float]
    buy_hold: list[float]


class RunDetail(Model):
    id: UUID
    family_id: UUID
    strategy: str
    instrument_id: int
    symbol: str
    params: dict[str, int | float]
    start: date
    end: date
    costs: CostsShown
    rf: Rate
    seed: int
    code_version: str
    data_hash: str
    created_at: datetime
    purged_at: datetime | None
    metrics: Metrics
    configs: list[ConfigResult] = Field(description="The requested set first, then the grid")
    equity: Equity | None
    notes: Notes = Field(
        description="Why something is empty. `configs.sharpe` is once for all configs"
    )


INSTRUMENTS = "SELECT id, symbol, sources FROM instruments WHERE id = ANY (:ids)"


def _shared(run: Run, symbol: str) -> dict[str, Any]:
    return {
        "id": run.id,
        "family_id": run.family_id,
        "strategy": run.strategy,
        "instrument_id": run.instrument_ids[0],
        "symbol": symbol,
        "params": run.params,
        "start": run.config["start"],
        "end": run.config["end"],
        "costs": run.config["costs"],
        "rf": shown_rate(run.config["rf"]),
        "created_at": run.created_at,
    }


def why_empty(run: Run) -> str:
    """The two reasons for an empty metric: too short, or it would divide by zero."""
    return TOO_FEW_DAYS if run.metrics["n_obs"] < MIN_RETURNS else NOT_DEFINED


def _why(run: Run, values: Mapping[str, Any]) -> Notes:
    return {name: Note(empty=why_empty(run)) for name, value in values.items() if value is None}


def list_runs(reader: Reader, asked: RunsQuery) -> Envelope[RunList]:
    families.find(reader, asked.family_id)
    found = research.runs(reader, asked.family_id, asked.limit + 1, asked.before)
    shown, cursor = split(found, asked.limit)
    ids = sorted({run.instrument_ids[0] for run in shown})
    named = {row["id"]: row for row in reader.all(INSTRUMENTS, ids=ids)}
    items = []
    for run in shown:
        values = {name: run.metrics[name] for name in Summary.model_fields}
        items.append(
            RunItem(
                **_shared(run, named[run.instrument_ids[0]]["symbol"]),
                configs=len(run.metrics["configs"]),
                metrics=Summary(**values),
                notes=_why(run, values),
            )
        )
    sources = sources_of(
        *(run.sources for run in shown), *(row["sources"] for row in named.values())
    )
    data = RunList(items=items, next_cursor=cursor)
    return Envelope(data=data, meta=meta(reader.is_demo, sources))


def show_run(reader: Reader, run_id: UUID) -> Envelope[RunDetail]:
    run = research.run(reader, run_id)
    if run is None:
        raise ApiError(NOT_FOUND)
    return answer(reader, run)


def answer(reader: Reader, run: Run) -> Envelope[RunDetail]:
    (instrument,) = reader.all(INSTRUMENTS, ids=run.instrument_ids)
    values = {name: run.metrics[name] for name in Metrics.model_fields}
    configs = [ConfigResult(**one) for one in run.metrics["configs"]]
    notes = _why(run, values)
    if missing := sum(one.sharpe is None for one in configs):
        content = {"empty": why_empty(run), "configs": missing}
        notes["configs.sharpe"] = Note.model_validate(content)
    if run.equity is None:
        notes["equity"] = Note(empty=PURGED)
    data = RunDetail(
        **_shared(run, instrument["symbol"]),
        seed=run.seed,
        code_version=run.code_version,
        data_hash=run.data_hash,
        purged_at=run.purged_at,
        metrics=Metrics(**values),
        configs=configs,
        equity=Equity(**run.equity) if run.equity is not None else None,
        notes=notes,
    )
    first = date.fromisoformat(run.metrics["data_from"])
    warnings = [
        *data_warnings(reader, run.whole_config, run.data_hash),
        *dividend_gaps(reader, instrument, first, data.end),
    ]
    # A stored result is about its own days. It does not become late, but its data can change.
    return Envelope(
        data=data,
        meta=meta(
            reader.is_demo,
            sources_of(run.sources, instrument["sources"]),
            data.end,
            "simulated" if reader.is_demo else "eod",
            warnings,
        ),
    )


def data_warnings(reader: Reader, config: Config, data_hash: str) -> list[WarningItem]:
    """Whether a new run would use other data. Without prices or rates, nobody can tell."""
    market = read_market(reader, config.instrument_ids[0])
    if market.prices.empty:
        return [WarningItem(code="DATA_NOT_COMPARED")]
    try:
        same = window_hash(config, market) == data_hash
    except BacktestError:  # no price or no rate on these days
        return [WarningItem(code="DATA_NOT_COMPARED")]
    return [] if same else [WarningItem(code="DATA_CHANGED")]

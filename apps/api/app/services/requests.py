"""What a backtest will run: days, costs, rate and configs (spec 05, sections 4 and 5).

The preview and the real run use the same code up to the point where one of them writes.
"""

import json
import math
import os
from bisect import bisect_left, bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date, datetime
from typing import Annotated, Any, Literal, Self
from uuid import UUID

from pydantic import Field, StrictFloat, StrictInt, model_validator
from pydantic_core import PydanticCustomError
from quanttouchstone.backtest import (
    BTC_COSTS,
    CLOSE_ONLY,
    THAI_COSTS,
    US_COSTS,
    BacktestError,
    Costs,
)
from quanttouchstone.backtest.configs import (
    MAX_GRID,
    RATE_SERIES,
    Config,
    Grid,
    neighbours,
    parameter_grid,
)
from quanttouchstone.backtest.strategies import STRATEGIES, ParameterError
from quanttouchstone.backtest.trials import Plan, TrialLedger, plan_trials
from quanttouchstone.backtest.validation import WARM_UP_DAYS, Market, window_hash

from app.db import research
from app.db.jobs import (
    AUDIT,
    BACKTEST,
    SENSITIVITY,
    HiddenFamilyError,
    NoFamilyError,
    QueueFullError,
    Writer,
)
from app.db.market import read_market
from app.db.read import Reader, Row
from app.errors import (
    CONFLICT,
    INSUFFICIENT_DATA,
    LIMIT_EXCEEDED,
    NOT_FOUND,
    QUEUE_FULL,
    RF_REQUIRED,
    ApiError,
    invalid,
)
from app.schemas import Envelope, Meta, Model, WarningItem
from app.services import families
from app.services.answers import freshness, meta, sources_of
from app.services.inputs import used_sources, without_data
from app.startup import HIGHEST_RATE, LOWEST_RATE, is_hosted, thai_rate

DEFAULT_DAYS = 1260
DEMO_RATE = 0.02
MAX_SEED = 2**53 - 1  # the largest whole number that JavaScript keeps exactly
SECONDS_PER_CONFIG = 0.006  # measured on 1,260 days, with some reserve


@dataclass(frozen=True)
class Limits:
    """Spec 02, section 6."""

    configs: int
    days: int


LOCAL, HOSTED = Limits(MAX_GRID, 2520), Limits(100, 1260)


# --- the form of a request

Number = StrictInt | StrictFloat
Values = Annotated[list[Number], Field(min_length=1, max_length=MAX_GRID)]


class CostsInput(Model):
    """For one buy or one sell, in basis points."""

    commission_bps: float = Field(ge=0, le=500, strict=True)
    slippage_bps: float = Field(ge=0, le=500, strict=True)


class SeriesRate(Model):
    series: Literal["UST13W"]


class YearlyRate(Model):
    annual: float = Field(ge=LOWEST_RATE, le=HIGHEST_RATE, strict=True)


Rate = SeriesRate | YearlyRate


class BacktestRequest(Model):
    family_id: UUID
    strategy: str = Field(
        pattern=f"^({'|'.join(STRATEGIES)})$", description="A `code` of /strategies"
    )
    instrument_id: int = Field(ge=1, le=2**31 - 1, strict=True)
    params: dict[str, Number]
    grid: dict[str, Values] | None = Field(
        None, description="More values for each parameter. Every combination is run and counted"
    )
    start: date | None = Field(
        None,
        description="With `end`. Without both: the days of the last run of this instrument in the "
        "family, or the last 1,260 days",
    )
    end: date | None = Field(None, description="This day is included")
    costs: CostsInput | None = Field(None, description="Without it: the default of the market")
    rf: Rate | None = Field(
        None,
        description="Without it: UST13W for USD, RF_THB_ANNUAL for THB and 0.02 a year in the demo",
    )
    seed: int = Field(42, ge=0, le=MAX_SEED, strict=True)

    @model_validator(mode="after")
    def both_days(self) -> Self:
        if (self.start is None) != (self.end is None):
            raise PydanticCustomError("start_without_end", "send start and end, or none of them")
        if self.start and self.end and self.start > self.end:
            raise PydanticCustomError("start_after_end", "start is after end")
        return self


# --- what it means

type RateSource = Literal["request", "env", "series", "demo"]


@dataclass(frozen=True)
class Resolved:
    """A request with every default filled in and every value checked."""

    family: research.Family
    instrument: Row
    market: Market
    strategy: str
    params: dict[str, Any]
    grid: Grid
    start: date
    end: date
    costs: Costs
    rate: float | str | None
    """None: there is none for THB, and nobody may guess it."""
    rate_source: RateSource | None
    seed: int
    configs: tuple[Config, ...]
    """`params` first. None without a rate."""
    plan: Plan
    counted_runs: tuple[UUID, ...]
    """Their neighbours are `plan.from_sensitivity`."""
    warnings: tuple[WarningItem, ...]
    sources: tuple[str, ...]
    """Of the prices and the rates that are used."""


def with_grid(base: Config, grid: Grid) -> tuple[Config, ...]:
    return tuple(replace(base, params=params) for params in grid.params)


INSTRUMENT = """
    SELECT id, symbol, asset_class, market, currency, calendar, sources FROM instruments
    WHERE id = :id
"""


def resolve(reader: Reader, asked: BacktestRequest) -> Resolved:
    family = families.find(reader, asked.family_id)
    if family.is_hidden:
        raise ApiError(CONFLICT, {"reason": "family_is_hidden"})
    instrument = reader.first(INSTRUMENT, id=asked.instrument_id)
    if instrument is None:
        raise ApiError(NOT_FOUND)
    if instrument["symbol"] in CLOSE_ONLY or instrument["asset_class"] in ("index", "fx"):
        raise invalid(("body.instrument_id", "has_no_open_price"))  # spec 03, section 10

    limits = HOSTED if is_hosted() else LOCAL
    grid = _grid(asked, limits)
    rate, rate_source = _rate(reader.is_demo, instrument["currency"], asked.rf)
    market = read_market(reader, asked.instrument_id)
    days = [day.date() for day in market.prices.index]
    last = research.last_run(reader, family.id, asked.instrument_id)
    before = _window(last) if last else None
    (start, end), adjusted = _days(asked, before, days, limits)

    warnings = [*adjusted]
    if before and asked.start and before != (start, end):
        args = {"start": start, "end": end, "last_start": before[0], "last_end": before[1]}
        warnings.append(warning("WINDOW_MISMATCH", **args))
    if grid.dropped:
        warnings.append(warning("CONFIGS_DROPPED", configs=grid.dropped))
    warnings += about_the_family(reader, family, asked.strategy, [asked.instrument_id])

    costs = _costs(asked, instrument)
    configs: tuple[Config, ...] = ()
    if rate is not None:
        base = Config(
            strategy=asked.strategy,
            params=grid.params[0],
            instrument_ids=(market.instrument_id,),
            start=start,
            end=end,
            costs=costs,
            rf=rate,
            seed=asked.seed,
        )
        configs = with_grid(base, grid)
        try:
            window_hash(base, market)  # also looks if each day has a rate
        except BacktestError as error:
            raise ApiError(error.code, {"series": RATE_SERIES}) from None
    ledger = research.ledger(reader, family)
    plan = plan_trials(ledger, configs)
    if missing := without_data(plan.from_sensitivity, {market.instrument_id: market}):
        raise ApiError(INSUFFICIENT_DATA, {"symbols": missing})
    if plan.from_sensitivity:
        warnings.append(warning("SENSITIVITY_COUNTED", trials=len(plan.from_sensitivity)))
    first = days[max(0, bisect_left(days, start) - WARM_UP_DAYS)]
    warnings += dividend_gaps(reader, instrument, first, end)

    return Resolved(
        family=family,
        instrument=instrument,
        market=market,
        strategy=asked.strategy,
        params=grid.params[0],
        grid=grid,
        start=start,
        end=end,
        costs=costs,
        rate=rate,
        rate_source=rate_source,
        seed=asked.seed,
        configs=configs,
        plan=plan,
        counted_runs=_counted_runs(reader, family, ledger, plan),
        warnings=tuple(warnings),
        sources=used_sources(reader, instrument["id"], first, end, with_series=rate == RATE_SERIES),
    )


def _counted_runs(
    reader: Reader, family: research.Family, ledger: TrialLedger, plan: Plan
) -> tuple[UUID, ...]:
    """The runs whose neighbours are `plan.from_sensitivity`.

    The job keeps these, so it counts what the preview says, also if another audit ends or the same
    config is run while it waits.
    """
    left = {config.config_hash for config in plan.from_sensitivity}
    if not left:
        return ()
    counted = left | {config.config_hash for config in (*ledger.configs(), *plan.requested)}
    found = []
    for run in research.examined(reader, family.id):
        around = {config.config_hash for config in neighbours(run.whole_config).configs}
        if around & left and around <= counted:  # else the request switches to none of them
            found.append(run.id)
            left -= around
    return tuple(found)


def about_the_family(
    reader: Reader, family: research.Family, strategy: str, instrument_ids: Sequence[int]
) -> list[WarningItem]:
    """What N does not have: trials of other families, and jobs that can still change it."""
    found = tried_elsewhere(reader, family, strategy, instrument_ids)
    return found + jobs_pending(reader, family, (BACKTEST, SENSITIVITY, AUDIT))


def jobs_pending(
    reader: Reader, family: research.Family, kinds: Sequence[str]
) -> list[WarningItem]:
    waiting = research.pending(reader, family.id, kinds)
    return [warning("JOBS_PENDING", jobs=waiting)] if waiting else []


def tried_elsewhere(
    reader: Reader, family: research.Family, strategy: str, instrument_ids: Sequence[int]
) -> list[WarningItem]:
    """The user decides what to add to `external_trials`: it never goes down, and nobody knows
    whether it has some of these already. So there is no proposed total."""
    other = research.tried_elsewhere(reader, family.id, strategy, instrument_ids)
    if not other.trials:
        return []
    return [
        warning(
            "TRIED_IN_OTHER_FAMILY",
            trials=other.trials,
            families=other.families,
            external_trials=family.external_trials,
        )
    ]


def warning(code: str, **args: Any) -> WarningItem:
    ready = {
        name: value.isoformat() if isinstance(value, date) else value
        for name, value in args.items()
    }
    return WarningItem(code=code, args=ready)


def _window(run: research.Run) -> tuple[date, date]:
    return date.fromisoformat(run.config["start"]), date.fromisoformat(run.config["end"])


def _days(
    asked: BacktestRequest,
    before: tuple[date, date] | None,
    days: Sequence[date],
    limits: Limits,
) -> tuple[tuple[date, date], list[WarningItem]]:
    """The first and the last day with a price, so the same prices are always the same config.

    Everything after this uses these days: the limit, the hash and the comparison with other runs.
    """
    if asked.start and asked.end:
        wanted = asked.start, asked.end
    elif before:
        wanted = before
    else:
        recent = days[-DEFAULT_DAYS:]
        wanted = (recent[0], recent[-1]) if recent else (date.max, date.min)
    used = days[bisect_left(days, wanted[0]) : bisect_right(days, wanted[1])]
    if len(used) < 2:
        raise ApiError(INSUFFICIENT_DATA, {"days": len(used), "days_required": 2})
    if len(used) > limits.days:
        raise ApiError(LIMIT_EXCEEDED, {"days": len(used), "max_days": limits.days})
    window = used[0], used[-1]
    if window == wanted:
        return window, []
    args = {"asked_start": wanted[0], "asked_end": wanted[1], "start": window[0], "end": window[1]}
    return window, [warning("WINDOW_ADJUSTED", **args)]


def _grid(asked: BacktestRequest, limits: Limits) -> Grid:
    strategy = STRATEGIES[asked.strategy]
    known = {parameter.name: parameter for parameter in strategy.parameters}
    problems = [(f"body.params.{name}", "missing") for name in known if name not in asked.params]
    sent = [(("params", name), [value]) for name, value in asked.params.items()]
    sent += [(("grid", name), list(values)) for name, values in (asked.grid or {}).items()]
    unknown = {part for (part, name), _ in sent if name not in known}
    # The name was sent, so it is not repeated.
    problems += [(f"body.{part}", "unknown_parameter") for part in sorted(unknown)]
    for (part, name), values in sent:
        for place, value in enumerate(values):
            if name in known and not known[name].accepts(value):
                where = f"body.{part}.{name}" + (f".{place}" if part == "grid" else "")
                problems.append((where, "outside_of_limits"))
    if not problems:
        for small, large in strategy.less_than:
            if asked.params[small] >= asked.params[large]:
                problems.append((f"body.params.{small}", f"not_less_than_{large}"))
    if problems:
        raise invalid(*problems)
    try:
        return parameter_grid(asked.strategy, asked.params, asked.grid, limit=limits.configs)
    except ParameterError:
        raise invalid(("body.params", "not_accepted")) from None
    except BacktestError:
        raise ApiError(LIMIT_EXCEEDED, {"max_configs": limits.configs}) from None


def _costs(asked: BacktestRequest, instrument: Row) -> Costs:
    if asked.costs:
        return Costs(asked.costs.commission_bps, asked.costs.slippage_bps)
    if instrument["asset_class"] == "crypto":
        return BTC_COSTS
    return THAI_COSTS if instrument["market"] == "TH" else US_COSTS


def _rate(
    is_demo: bool, currency: str, asked: Rate | None
) -> tuple[float | str | None, RateSource | None]:
    if isinstance(asked, YearlyRate):
        return asked.annual, "request"
    if asked is not None and (is_demo or currency != "USD"):
        raise invalid(("body.rf.series", "only_for_real_usd"))
    if is_demo:
        return DEMO_RATE, "demo"
    if currency == "USD":
        return RATE_SERIES, "series"
    rate = thai_rate(os.environ)
    return rate, None if rate is None else "env"


def rate_content(rate: float | str) -> dict[str, Any]:
    return {"series": rate} if isinstance(rate, str) else {"annual": rate}


GAPS = """
    SELECT gap_start AS start, gap_end AS end, missing_count AS missing FROM data_gaps
    WHERE instrument_id = :id AND kind = 'dividend' AND gap_start <= :last AND gap_end >= :first
    ORDER BY gap_start
"""


def dividend_gaps(reader: Reader, instrument: Row, first: date, last: date) -> list[WarningItem]:
    rows = reader.all(GAPS, id=instrument["id"], first=first, last=last)
    return [warning("DIVIDEND_GAP", symbol=instrument["symbol"], **row) for row in rows]


def _meta(reader: Reader, resolved: Resolved, now: datetime) -> Meta:
    newest = resolved.market.prices.index[-1].date()
    return meta(
        reader.is_demo,
        sources_of(resolved.instrument["sources"], resolved.sources),
        newest,
        freshness(reader, [newest], resolved.instrument["calendar"], now),
        resolved.warnings,
    )


# --- the two answers


class CostsShown(Model):
    commission_bps: float
    slippage_bps: float


class Preview(Model):
    start: date
    end: date
    costs: CostsShown
    rf: Rate | None
    rf_source: Literal["request", "env", "series", "demo"] | None
    configs: int = Field(description="Different sets, without the dropped ones")
    configs_dropped: int
    n_trials_now: int
    trials_to_add: int | None = Field(
        description="How much N grows, with `trials_from_sensitivity`. None without a rate"
    )
    trials_from_sensitivity: int | None = Field(
        description="Neighbours that count because their results were seen. None without a rate"
    )
    blocking: list[str] = Field(description="Codes of errors that a run would get")


def preview(reader: Reader, asked: BacktestRequest, now: datetime) -> Envelope[Preview]:
    """Writes nothing."""
    found = resolve(reader, asked)
    plan, known = found.plan, found.rate is not None
    data = Preview(
        start=found.start,
        end=found.end,
        costs=CostsShown(
            commission_bps=found.costs.commission_bps, slippage_bps=found.costs.slippage_bps
        ),
        rf=shown_rate(rate_content(found.rate)) if found.rate is not None else None,
        rf_source=found.rate_source,
        configs=len(found.grid.params),
        configs_dropped=found.grid.dropped,
        n_trials_now=plan.n_now,
        trials_to_add=plan.to_add if known else None,
        trials_from_sensitivity=len(plan.from_sensitivity) if known else None,
        blocking=[] if known else [RF_REQUIRED],
    )
    return Envelope(data=data, meta=_meta(reader, found, now))


def shown_rate(content: Mapping[str, Any]) -> Rate:
    if "series" in content:
        return SeriesRate(series=content["series"])
    return YearlyRate(annual=content["annual"])


class Queued(Model):
    job_id: UUID
    status: Literal["queued"]
    estimated_seconds: int = Field(description="With the jobs before it")


def submit(
    reader: Reader, writer: Writer, asked: BacktestRequest, now: datetime
) -> Envelope[Queued]:
    found = resolve(reader, asked)
    if found.rate is None:
        raise ApiError(RF_REQUIRED, {"currency": found.market.currency})
    first = json.loads(found.configs[0].json)
    # Every default is written down, so the job does what the answer of now says.
    request = {
        "family_id": str(found.family.id),
        "strategy": found.strategy,
        "instrument_id": found.market.instrument_id,
        "params": found.params,
        "grid": asked.grid,
        **{name: first[name] for name in ("start", "end", "costs", "rf")},
        "seed": found.seed,
        "counted_runs": [str(run_id) for run_id in found.counted_runs],
        "seconds": (len(found.configs) + len(found.plan.from_sensitivity)) * SECONDS_PER_CONFIG,
    }
    return enqueue(
        writer,
        found.family.id,
        BACKTEST,
        request,
        found.sources,
        _meta(reader, found, now),
    )


def enqueue(
    writer: Writer,
    family_id: UUID,
    kind: str,
    request: dict[str, Any],
    sources: Sequence[str],
    about: Meta,
) -> Envelope[Queued]:
    # `qts purge` keeps the request, so the days of a gap, which are of the source, stay out. The
    # result looks for them again.
    kept = [one.model_dump(mode="json") for one in about.warnings if one.code != "DIVIDEND_GAP"]
    try:
        job_id, before = writer.add_job(family_id, kind, {**request, "warnings": kept}, sources)
    except NoFamilyError:
        raise ApiError(NOT_FOUND) from None
    except HiddenFamilyError:
        raise ApiError(CONFLICT, {"reason": "family_is_hidden"}) from None
    except QueueFullError:
        raise ApiError(QUEUE_FULL) from None
    seconds = math.ceil(round(before + request["seconds"], 6))
    return Envelope(
        data=Queued(job_id=job_id, status="queued", estimated_seconds=max(1, seconds)),
        meta=about,
    )

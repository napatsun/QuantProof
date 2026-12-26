"""The five simulations (spec 05, section 4.3; 07, section 6). None of them counts as a trial.

They have no table. The result is in the job, for the demo and for the owner, and `qts purge`
empties it. Only `price` has prices in it, and it is about an instrument and not about a run.
"""

import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict
from datetime import date, datetime
from typing import Annotated, Any, Final, Literal, Self
from uuid import UUID

from pydantic import Field, model_validator
from pydantic_core import PydanticCustomError
from quanttouchstone import provenance
from quanttouchstone.audit.gates import GateId, Status, Verdict
from quanttouchstone.audit.simulated import Mapper, simulated_audits
from quanttouchstone.backtest import BacktestError, Costs
from quanttouchstone.backtest.configs import RATE_SERIES, Config, comparison_group
from quanttouchstone.backtest.validation import Market, evaluate, window_hash
from quanttouchstone.montecarlo.analysis import bootstrap
from quanttouchstone.montecarlo.permutation import permutation
from quanttouchstone.montecarlo.prices import PriceModel, simulate_prices
from quanttouchstone.montecarlo.stress import cost_stress

from app.db import research
from app.db.jobs import (
    BACKTEST,
    BOOTSTRAP,
    COST_STRESS,
    PERMUTATION,
    PRICE,
    SYNTHETIC,
    CheckResult,
    Writer,
)
from app.db.market import read_market
from app.db.read import Reader
from app.errors import INSUFFICIENT_DATA, LIMIT_EXCEEDED, NOT_FOUND, RF_REQUIRED, ApiError, invalid
from app.schemas import Envelope, Meta, Model, Note, Notes
from app.services import checks
from app.services.answers import freshness, meta, sources_of
from app.services.audits import Size, size_here
from app.services.commands import command, json_words
from app.services.inputs import (
    WatchedMarket,
    by_time,
    family_sources,
    need_data,
    used_sources,
    without_data,
)
from app.services.requests import (
    INSTRUMENT,
    MAX_SEED,
    Limits,
    Prepared,
    Queued,
    Rate,
    dividend_gaps,
    enqueue,
    jobs_pending,
    limits_here,
    rate_content,
    rate_of,
    shown_rate,
)
from app.services.runs import INSTRUMENTS, NOT_DEFINED, PURGED, why_empty
from app.worker import Load, Tick, Work

type Kind = Literal["bootstrap", "permutation", "cost_stress", "synthetic", "price"]
type OfARun = Literal["bootstrap", "permutation", "cost_stress", "synthetic"]

KINDS: tuple[Kind, ...] = (BOOTSTRAP, PERMUTATION, COST_STRESS, SYNTHETIC, PRICE)
PATHS, SYNTHETIC_PATHS = 10_000, 1_000
MIN_MARKETS, MARKETS = 10, 50
MIN_LOOKBACK = 252  # days with a return
NO_TARGET = "NO_TARGET"
ONLY_IN_CLI = "only_in_cli"


# --- the form of a request


class Simulated(Model):
    paths: int | None = Field(
        None,
        ge=100,
        strict=True,
        description="Random rounds, up to and by default 10,000. In `hosted` 2,000",
    )
    seed: int = Field(42, ge=0, le=MAX_SEED, strict=True)


class RunRequest(Simulated):
    run_id: UUID


class BootstrapRequest(RunRequest):
    drawdown_level: float = Field(
        -0.20, ge=-0.95, le=-0.01, strict=True, description="How often is a drawdown worse?"
    )


class SyntheticRequest(RunRequest):
    paths: int | None = Field(
        None,
        ge=100,
        strict=True,
        description="Random rounds of each audit, by default 1,000 and up to 10,000. In `hosted` "
        "up to 2,000",
    )
    model: Literal["gbm", "regime"] = "regime"
    markets: int | None = Field(
        None,
        ge=MIN_MARKETS,
        strict=True,
        description="By default 50 and up to 200, in `hosted` 20, and never more than about 10 "
        "minutes of work",
    )


class MuOfPast(Model):
    mode: Literal["rf", "historical"]


class MuGiven(Model):
    mode: Literal["custom"]
    annual: float = Field(ge=-1, le=1, strict=True)


class PriceRequest(Simulated):
    instrument_id: int = Field(ge=1, le=2**31 - 1, strict=True)
    horizon_days: int = Field(63, ge=5, le=252, strict=True)
    target_price: float | None = Field(None, gt=0, strict=True)
    lookback_days: int = Field(756, ge=MIN_LOOKBACK, le=2520, strict=True)
    mu: Annotated[MuOfPast | MuGiven, Field(discriminator="mode")] = Field(
        MuOfPast(mode="rf"), description="The expected return of a year, the same in both models"
    )
    rf: Rate | None = Field(None, description="Only with the `mode` rf. Without it: the default")

    @model_validator(mode="after")
    def rate_is_used(self) -> Self:
        if self.rf is not None and self.mu.mode != "rf":
            raise PydanticCustomError("rf_without_mode_rf", "rf is only for the mode rf")
        return self


REQUESTS: Final[Mapping[OfARun, type[RunRequest]]] = {
    BOOTSTRAP: BootstrapRequest,
    PERMUTATION: RunRequest,
    COST_STRESS: RunRequest,
    SYNTHETIC: SyntheticRequest,
}


# --- ask for one


def submit_of_run(
    reader: Reader, writer: Writer, kind: OfARun, sent: RunRequest
) -> Envelope[Queued]:
    return enqueue(writer, prepare_of_run(reader, kind, sent, size_here(), limits_here()))


def submit_price(
    reader: Reader, writer: Writer, sent: PriceRequest, now: datetime
) -> Envelope[Queued]:
    return enqueue(writer, prepare_price(reader, sent, limits_here(), now))


def prepare_of_run(
    reader: Reader, kind: OfARun, sent: RunRequest, size: Size, limits: Limits
) -> Prepared:
    offline = _offline(kind, sent, is_demo=reader.is_demo)
    paths = _paths(sent, SYNTHETIC_PATHS if kind == SYNTHETIC else size.paths, limits, offline)
    asked = checks.ask_about(reader, sent.run_id, limits, offline)
    run, config = asked.run, asked.run.whole_config
    market = read_market(reader, asked.instrument["id"])
    if missing := without_data([config], {market.instrument_id: market}):
        raise ApiError(INSUFFICIENT_DATA, {"symbols": missing})
    warnings = checks.about_the_data(reader, run, asked.instrument, run.data_hash)
    configs = 1
    if kind in (PERMUTATION, SYNTHETIC):  # they are about choosing between the configs
        family = research.ledger(reader, asked.family).configs()
        configs = len(comparison_group(config, family))
        warnings += jobs_pending(reader, asked.family, (BACKTEST,))
    content = {**asked.about, "paths": paths, "seed": sent.seed}
    days = checks.days_of(run)
    if isinstance(sent, SyntheticRequest):
        one = seconds_for_a_market(configs, days, paths)
        markets = _markets(sent.markets, one, limits, offline)
        content |= {
            "model": sent.model,
            "markets": markets,
            "blocks": size.blocks,
            "cuts": size.cuts,
            "seconds": markets * one,
        }
    else:
        content["seconds"] = _seconds(kind, configs, days, paths)
    if isinstance(sent, BootstrapRequest):
        content["drawdown_level"] = sent.drawdown_level
    about = checks.meta_of(reader, run, asked.instrument, run.sources, warnings)
    return Prepared(kind, asked.family.id, content, run.sources, about)


def _offline(kind: Kind, sent: Simulated, symbol: str | None = None, *, is_demo: bool) -> str:
    """The demo is made again on every computer, with other ids, so there it goes by the symbol."""
    body = sent.model_dump(mode="json", exclude_none=True)
    if symbol is not None and is_demo:
        del body["instrument_id"]
        body["symbol"] = symbol
    return command("mc", "run", "--kind", kind, *json_words(body), is_demo=is_demo)


def _paths(sent: Simulated, default: int, limits: Limits, offline: str) -> int:
    paths = default if sent.paths is None else sent.paths
    if paths > limits.paths:
        raise ApiError(LIMIT_EXCEEDED, {"max_paths": limits.paths, "command": offline})
    return paths


def _markets(sent: int | None, one: float, limits: Limits, offline: str) -> int:
    """How many markets, or an error with how many are possible. Never fewer in silence."""
    markets = min(MARKETS, limits.markets) if sent is None else sent
    if markets <= limits.markets and markets * one <= limits.seconds:
        return markets
    possible = min(limits.markets, math.floor(limits.seconds / one))
    details: dict[str, Any] = {
        "max_seconds": round(limits.seconds),
        "estimated_seconds": math.ceil(markets * one),
        "command": offline,
    }
    if possible < MIN_MARKETS:
        details |= {"reason": ONLY_IN_CLI, "min_markets": MIN_MARKETS}
    else:
        details["max_markets"] = possible
    raise ApiError(LIMIT_EXCEEDED, details)


def seconds_for_a_market(configs: int, days: int, paths: int) -> float:
    """An audit of all configs, on simulated prices. Measured with 1 to 2,000 configs on 1,260 and
    2,520 days, with a reserve. The rounds hardly matter: there are not more shifts than days."""
    return days / 1000 * (0.9 + 0.024 * configs + 0.04 * paths / PATHS)


def _seconds(kind: OfARun, configs: int, days: int, paths: int) -> float:
    """Measured with 10,000 rounds on 2,520 days, with a reserve."""
    size = paths / PATHS * days / 2520
    if kind == BOOTSTRAP:  # the first one after the start of the API loads a library
        return 3 + 2 * size
    return 0.5 + (0.002 * configs if kind == PERMUTATION else 0.5) * size


def prepare_price(reader: Reader, sent: PriceRequest, limits: Limits, now: datetime) -> Prepared:
    instrument = reader.first(INSTRUMENT, id=sent.instrument_id)
    if instrument is None:
        raise ApiError(NOT_FOUND)
    offline = _offline(PRICE, sent, instrument["symbol"], is_demo=reader.is_demo)
    paths = _paths(sent, min(PATHS, limits.paths), limits, offline)
    rate = None
    if sent.mu.mode == "rf":
        rate, _ = rate_of(reader.is_demo, instrument["currency"], sent.rf)
        if rate is None:
            raise ApiError(RF_REQUIRED, {"currency": instrument["currency"]})
    market = read_market(reader, sent.instrument_id)
    days = len(market.prices) - 1
    if days < MIN_LOOKBACK:
        details = {"days": max(0, days), "days_required": MIN_LOOKBACK}
        raise ApiError(INSUFFICIENT_DATA, details)
    _check_target(sent.target_price, market)
    try:
        _yearly_rate(rate, market)
    except BacktestError as error:
        raise ApiError(error.code, {"series": RATE_SERIES}) from None
    first, last = _span(market, sent.lookback_days)
    sources = used_sources(
        reader, market.instrument_id, first, last, with_series=rate == RATE_SERIES
    )
    content: dict[str, Any] = {
        "instrument_id": market.instrument_id,
        "horizon_days": sent.horizon_days,
        "lookback_days": sent.lookback_days,
        # `qts purge` takes the target away. The job must know then that there was one.
        "with_target": sent.target_price is not None,
        "mu": sent.mu.model_dump(),
        "rf": None if rate is None else rate_content(rate),
        "paths": paths,
        "seed": sent.seed,
        "seconds": 3 + 2 * (paths / PATHS) * (sent.lookback_days / 2520),
    }
    if sent.target_price is not None:
        content["target_price"] = sent.target_price
    about = meta(
        reader.is_demo,
        sources_of(instrument["sources"], sources),
        last,
        freshness(reader, [last], instrument["calendar"], now),
        dividend_gaps(reader, instrument, first, last),
    )
    return Prepared(PRICE, None, content, sources, about)


def _check_target(target: float | None, market: Market) -> None:
    """A target that is the price of now is reached already, so nothing can be said about it."""
    if target is not None and target == float(market.prices["close"].iloc[-1]):
        raise invalid(("body.target_price", "same_as_the_price_now"))


def _yearly_rate(rate: float | str | None, market: Market) -> float | None:
    """The newest one, if it is not too old for the last day. The backtest has the same rule."""
    if not isinstance(rate, str):
        return rate
    days = [day.date() for day in market.prices.index[-2:]]
    config = Config("buy_hold", {}, (market.instrument_id,), days[0], days[-1], Costs(0, 0), rate)
    window_hash(config, market)
    assert market.rates is not None  # noqa: S101 - it would have raised
    return float(market.rates.loc[: market.prices.index[-1]].iloc[-1])


def _span(market: Market, lookback_days: int) -> tuple[date, date]:
    used = market.prices.index[-(lookback_days + 1) :]
    return used[0].date(), used[-1].date()


# --- do it


def load(kind: Kind, mapper: Mapper = map) -> Load:
    """The work of a job. `mapper` can use more processes, for `synthetic`."""
    if kind == PRICE:
        return _load_price
    return lambda reader, request: _load_of_run(kind, mapper, reader, request)


def _load_of_run(kind: OfARun, mapper: Mapper, reader: Reader, request: Mapping[str, Any]) -> Work:
    run, family = checks.still_there(reader, request)
    config = run.whole_config
    market = read_market(reader, config.instrument_ids[0])
    markets = {market.instrument_id: market}
    need_data([config], markets)
    configs = research.ledger(reader, family).configs()
    sources = family_sources(reader, [config], markets)

    def work(tick: Tick) -> CheckResult:
        if kind == SYNTHETIC:
            content = _synthetic(config, configs, market, request, mapper, tick)
        else:
            watched = WatchedMarket.of(market, by_time(tick, request["seconds"]))
            content = SHORT[kind](config, configs, watched, request)
        made = checks.made_from(window_hash(config, market))
        return CheckResult({**content, "seed": request["seed"], **made}, sources)

    return work


def _bootstrap(
    config: Config, _: tuple[Config, ...], market: Market, request: Mapping[str, Any]
) -> dict[str, Any]:
    backtest = evaluate(config, market).backtest
    return asdict(
        bootstrap(
            backtest.returns,
            backtest.excess_returns,
            periods_per_year=market.periods_per_year,
            seed=request["seed"],
            rounds=request["paths"],
            drawdown_level=request["drawdown_level"],
        )
    )


def _permutation(
    config: Config, family: tuple[Config, ...], market: Market, request: Mapping[str, Any]
) -> dict[str, Any]:
    return asdict(
        permutation(config, family, market, seed=request["seed"], rounds=request["paths"])
    )


def _cost_stress(
    config: Config, _: tuple[Config, ...], market: Market, request: Mapping[str, Any]
) -> dict[str, Any]:
    found = cost_stress(config, market, seed=request["seed"], rounds=request["paths"])
    # `double_cost` is a whole backtest with its daily values. Its return is all that is needed.
    return {name: value for name, value in asdict(found).items() if name != "double_cost"}


SHORT: Final[Mapping[OfARun, Callable[..., dict[str, Any]]]] = {
    BOOTSTRAP: _bootstrap,
    PERMUTATION: _permutation,
    COST_STRESS: _cost_stress,
}


def _synthetic(
    config: Config,
    family: tuple[Config, ...],
    market: Market,
    request: Mapping[str, Any],
    mapper: Mapper,
    tick: Tick,
) -> dict[str, Any]:
    """The progress is the share of the markets, and a cancel also works inside of one."""
    done = 0

    def look() -> None:
        tick(done / request["markets"])

    def counted(work: Callable[..., Any], seeds: Iterable[Any]) -> Iterable[Any]:
        nonlocal done
        for report in mapper(work, seeds):
            done += 1
            look()
            yield report

    look()
    found = simulated_audits(
        config,
        family,
        # Other processes cannot look, and cannot be sent something that does.
        WatchedMarket.of(market, look) if mapper is map else market,
        model=request["model"],
        markets=request["markets"],
        seed=request["seed"],
        rounds=request["paths"],
        blocks=request["blocks"],
        cuts=request["cuts"],
        mapper=counted,
    )
    # `trend_sharpe` is only for the calibration, and is 0 here.
    return {name: value for name, value in asdict(found).items() if name != "trend_sharpe"}


def _load_price(reader: Reader, request: Mapping[str, Any]) -> Work:
    market = read_market(reader, request["instrument_id"])
    target = request.get("target_price")
    if market.prices.empty or (request["with_target"] and target is None):
        raise BacktestError("INSUFFICIENT_DATA", "the prices or the target were deleted")
    _check_target(target, market)  # there can be a new price since it was asked for
    rate = request["rf"]
    yearly = _yearly_rate(rate and rate.get("series", rate.get("annual")), market)
    mu = request["mu"]
    first, last = _span(market, request["lookback_days"])
    sources = used_sources(
        reader,
        market.instrument_id,
        first,
        last,
        with_series=rate is not None and "series" in rate,
    )

    def work(tick: Tick) -> CheckResult:
        tick(0)
        found = simulate_prices(
            market.prices,
            periods_per_year=market.periods_per_year,
            seed=request["seed"],
            mu=mu["annual"] if mu["mode"] == "custom" else mu["mode"],
            rf=yearly,
            horizon_days=request["horizon_days"],
            lookback_days=request["lookback_days"],
            target_price=target,
            rounds=request["paths"],
        )
        plain = {
            name: getattr(found, name)
            for name in found.__dataclass_fields__
            if name not in ("gbm", "bootstrap", "first_day", "last_day")
        }
        content = {
            **plain,
            "gbm": _model(found.gbm),
            "bootstrap": _model(found.bootstrap),
            "first_day": found.first_day.isoformat(),
            "last_day": found.last_day.isoformat(),
            "rf": rate,
            "code_version": provenance.CODE_VERSION,
        }
        return CheckResult(content, sources)

    return work


def _model(found: PriceModel) -> dict[str, Any]:
    return {
        "fan": {name: [float(price) for price in found.fan[name]] for name in found.fan},
        "close_above_probability": found.close_above_probability,
        "touch_probability": found.touch_probability,
    }


# --- show one


class DistributionShown(Model):
    """Percentiles. `p2_5` and `p97_5` are the ends of the 95% interval."""

    p2_5: float
    p5: float
    p25: float
    p50: float
    p75: float
    p95: float
    p97_5: float


class Made(Model):
    seed: int
    rounds: int = Field(description="How many random rounds were used")
    code_version: str


class MadeFromRun(Made):
    data_hash: str


class BootstrapResult(MadeFromRun):
    kind: Literal["bootstrap"]
    sharpe: DistributionShown | None
    cagr: DistributionShown | None
    max_drawdown: DistributionShown
    drawdown_level: float
    drawdown_probability: float = Field(description="Of a drawdown worse than the level")
    block_length: float
    sharpe_rounds: int = Field(description="Rounds that had a Sharpe ratio")


class PermutationResult(MadeFromRun):
    kind: Literal["permutation"]
    p_value: float | None
    sharpe: float | None = Field(description="Of the run, from close to close")
    best_sharpe: DistributionShown | None = Field(description="The best of the group in each round")
    configs: int = Field(description="How many configs of the family were compared")
    lookback: int
    first_shift: int
    last_shift: int
    every_shift: bool


class CostStressResult(MadeFromRun):
    kind: Literal["cost_stress"]
    total_return: DistributionShown
    sharpe: DistributionShown | None
    loss_probability: float
    break_even_bps: float | None = Field(description="For one buy or one sell, without a delay")
    double_cost_return: float
    sharpe_rounds: int


class SyntheticResult(MadeFromRun):
    kind: Literal["synthetic"]
    verdicts: dict[Verdict, float] = Field(description="Share of the markets")
    gates: dict[GateId, dict[Status, float]] = Field(
        description="Share of the markets. A status that never occurs is absent"
    )
    pass_rates: dict[GateId, float]
    model: Literal["gbm", "regime"]
    markets: int
    configs: int = Field(description="How many configs of the family were tried in each market")
    days: int = Field(description="Of each market, with the warm-up")
    warm_up_days: int
    volatility: float
    rf: float
    pbo_blocks: int
    g2_cuts: str


class Fan(Model):
    """The price at the close. The first value of each list is that of the last known day."""

    p5: list[float]
    p25: list[float]
    p50: list[float]
    p75: list[float]
    p95: list[float]


class PriceModelShown(Model):
    fan: Fan
    close_above_probability: float | None = Field(description="Above the target on the last day")
    touch_probability: float | None = Field(description="At or beyond the target on any close")


class PriceResult(Made):
    kind: Literal["price"]
    gbm: PriceModelShown
    bootstrap: PriceModelShown
    start_price: float
    target_price: float | None
    horizon_days: int
    mu_mode: Literal["rf", "historical", "custom"]
    mu: float
    rf: Rate | None = Field(description="None: `mu` does not come from it")
    volatility: float
    first_day: date
    last_day: date
    lookback_days: int = Field(description="Days that were used. Fewer if the history is shorter")
    block_length: float
    kurtosis: float | None
    normal_kurtosis: float
    note: Literal["SIMULATION_NOT_FORECAST"]


type Result = Annotated[
    BootstrapResult | PermutationResult | CostStressResult | SyntheticResult | PriceResult,
    Field(discriminator="kind"),
]
RESULTS: Final[Mapping[str, type[Made]]] = {
    BOOTSTRAP: BootstrapResult,
    PERMUTATION: PermutationResult,
    COST_STRESS: CostStressResult,
    SYNTHETIC: SyntheticResult,
    PRICE: PriceResult,
}


class SimulationShown(Model):
    id: UUID = Field(description="Of the job")
    kind: Kind
    run_id: UUID | None = Field(description="None: `price` is about an instrument")
    instrument_id: int
    symbol: str
    created_at: datetime
    result: Result | None
    notes: Notes = Field(description="Why something is empty")


def show(reader: Reader, job_id: UUID) -> Envelope[SimulationShown]:
    found = research.simulation(reader, job_id)
    if found is None:
        raise ApiError(NOT_FOUND)
    return answer(reader, found)


def answer(reader: Reader, found: research.Simulation) -> Envelope[SimulationShown]:
    if found.kind == PRICE:
        return _show_price(reader, found)
    run, instrument = checks.find(reader, UUID(found.request["run_id"]))
    warnings = []
    if found.result is not None:
        warnings = checks.about_the_data(reader, run, instrument, found.result["data_hash"])
    about = checks.meta_of(reader, run, instrument, found.sources, warnings)
    return _envelope(found, instrument, run.id, why_empty(run), about)


def _show_price(reader: Reader, found: research.Simulation) -> Envelope[SimulationShown]:
    rows = reader.all(INSTRUMENTS, ids=[found.request["instrument_id"]])
    if not rows:
        raise ApiError(NOT_FOUND)
    (instrument,) = rows
    last, gaps = None, []
    if found.result is not None:
        days = [date.fromisoformat(found.result[name]) for name in ("first_day", "last_day")]
        last, gaps = days[1], dividend_gaps(reader, instrument, *days)
    sources = sources_of(found.sources, instrument["sources"])
    # It starts at its own last day and does not become late, like every stored result.
    about = meta(reader.is_demo, sources, last, "simulated" if reader.is_demo else "eod", gaps)
    return _envelope(found, instrument, None, NOT_DEFINED, about)


def _envelope(
    found: research.Simulation,
    instrument: Mapping[str, Any],
    run_id: UUID | None,
    reason: str,
    about: Meta,
) -> Envelope[SimulationShown]:
    result, notes = None, {"result": Note(empty=PURGED)}
    if found.result is not None:
        content = {**found.result, "kind": found.kind}
        notes = _notes(content, reason)
        known = RESULTS[found.kind].model_fields
        result = {name: value for name, value in content.items() if name in known}
        if found.kind == PRICE and result["rf"] is not None:
            result["rf"] = shown_rate(result["rf"])
    data = SimulationShown.model_validate(
        {
            "id": found.id,
            "kind": found.kind,
            "run_id": run_id,
            "instrument_id": instrument["id"],
            "symbol": instrument["symbol"],
            "created_at": found.created_at,
            "result": result,
            "notes": notes,
        }
    )
    return Envelope(data=data, meta=about)


def _notes(content: Mapping[str, Any], reason: str) -> Notes:
    """`reason` is for the values of a run that is too short, or that never bought."""
    reasons: dict[str, str] = {}
    match content["kind"]:
        case "bootstrap":
            reasons = {"sharpe": reason, "cagr": reason}
        case "permutation":
            why = content["reason"] if content["reason"] == "TOO_FEW_SHIFTS" else NOT_DEFINED
            reasons = {"p_value": why, "best_sharpe": why, "sharpe": NOT_DEFINED}
        case "cost_stress":
            reasons = {"sharpe": reason, "break_even_bps": content["break_even_reason"]}
        case "price":
            reasons = {"target_price": NO_TARGET, "kurtosis": NOT_DEFINED}
    empty = {name: why for name, why in reasons.items() if content[name] is None}
    if content["kind"] == PRICE:
        empty |= {
            f"{model}.{name}": NO_TARGET
            for model in ("gbm", "bootstrap")
            for name in ("close_above_probability", "touch_probability")
            if content[model][name] is None
        }
    return {name: Note(empty=why) for name, why in empty.items()}

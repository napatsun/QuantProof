"""The four questions and the verdict (spec 07, sections 10.2 to 10.4).

Luck, concentration, costs and drawdown. Only the first one decides the verdict. Returns are those
of the user: no risk-free rate is deducted (spec 06, section 3).

Trades that close on the same day often move together, so each one is not a new piece of evidence.
Luck and drawdown therefore use one result per day. Concentration and costs use single trades.
"""

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import date
from typing import Any, Literal

import numpy as np

from quanttouchstone.audit.deflated_sharpe import (
    REQUIRED_DSR,
    _shape,
    expected_best_sharpe,
    probabilistic_sharpe,
)
from quanttouchstone.backtest import BPS
from quanttouchstone.indicators._checks import Floats, whole_number
from quanttouchstone.metrics import _sharpe_ratios
from quanttouchstone.montecarlo import mean_block_length, stationary_bootstrap
from quanttouchstone.montecarlo._distribution import distribution
from quanttouchstone.montecarlo.analysis import _growth_and_drawdown
from quanttouchstone.tradecheck._random import stream_seed
from quanttouchstone.tradecheck.messages import LIMITATIONS, Message
from quanttouchstone.tradecheck.reader import (
    CsvInvalid,
    Day,
    Problem,
    Trade,
    read_equity,
    read_trades,
)

MIN_CLOSING_DAYS = 30  # days on which a trade closed
MIN_DAYS = 120  # days with a return
MIN_WINNING_DAYS = 5
MIN_LOSING_DAYS = 5
ROUNDS = 2_000
COST_STEPS = (5, 10, 20)  # bps per side
MAX_EXTRA_COST = 500
LARGEST_RETURN = 1e100  # its square still fits in a float
ROUNDING = 1e-12  # relative: up to this size an amount is a rounding error of 0
ONLY_FOR_TRADES = "tradecheck.limitations.overlapping_trades"

type Format = Literal["trades", "equity"]
type DayUnit = Literal["closing_days", "days"]
type Verdict = Literal["INCONCLUSIVE", "NO_EVIDENCE", "EVIDENCE_FOUND"]


@dataclass(frozen=True)
class Luck:
    """Per day. Only `mean` is always there: the rest needs enough data."""

    mean: float
    low: float | None = None
    """`low` and `high`: the 95% interval of the mean."""
    high: float | None = None
    sharpe: float | None = None
    expected_best: float | None = None
    """The best Sharpe ratio to expect from `n_tried` tries without any skill."""
    dsr: float | None = None


@dataclass(frozen=True)
class Concentration:
    """Without the best 5%. Amounts of money for trades, compounded returns for days."""

    removed: int
    total: float
    remaining: float
    message: Message


@dataclass(frozen=True)
class AddedCost:
    bps: int
    """Per side."""
    profit: float
    """What is left of it."""


@dataclass(frozen=True)
class Costs:
    """The part that comes on top of `extra_cost_bps`. Empty for days, which have no costs."""

    extra_cost_bps: float | None
    """Per side: already deducted in every number of the result."""
    added: tuple[AddedCost, ...]
    break_even_bps: float | None
    message: Message


@dataclass(frozen=True)
class Drawdown:
    actual: float
    simulated_95: float | None
    """Only 5% of the rounds are worse."""
    level: float
    probability: float | None
    """Share of the rounds with a drawdown worse than `level`."""
    message: Message


@dataclass(frozen=True)
class TradeCheck:
    verdict: Verdict
    reasons: tuple[Message, ...]
    format: Format
    n_trades: int | None
    n_days: int
    """For trades: days on which at least one closed. For an account: days with a return."""
    winning_days: int
    losing_days: int
    """A day of exactly 0 is neither a winning nor a losing day."""
    luck: Luck
    concentration: Concentration
    costs: Costs
    drawdown: Drawdown
    limitations: tuple[Message, ...]
    notes: tuple[Message, ...]
    """How the numbers were made. Only for trades."""
    n_tried: int
    seed: int
    rounds: int
    ignored_columns: int
    """Columns of the file that were not used."""

    def as_dict(self) -> dict[str, Any]:
        """For JSON. It has summary numbers only: no symbols and no single trades or days."""
        return asdict(self)


def check_trades(
    data: bytes,
    *,
    initial_capital: float,
    n_tried: int,
    columns: Mapping[str, str] | None = None,
    extra_cost_bps: float = 0,
    drawdown_level: float = -0.20,
    seed: int = 42,
) -> TradeCheck:
    """Check a CSV file with one trade per row.

    `n_tried` counts the strategies or accounts that were tried, this one included. `columns` has
    the name in the file for each standard name that differs. `extra_cost_bps` is a cost per side
    that `fees` does not have.
    """
    if not (math.isfinite(initial_capital) and initial_capital > 0):
        raise ValueError("initial_capital must be a finite number above 0")
    if not 0 <= extra_cost_bps <= MAX_EXTRA_COST:
        raise ValueError(f"extra_cost_bps must be between 0 and {MAX_EXTRA_COST}")
    options = _Options(n_tried, drawdown_level, seed)
    table = read_trades(data, columns)
    with np.errstate(over="ignore", invalid="ignore"):
        profits, traded = _profits(table.rows, extra_cost_bps)
    _check_range(profits, traded, profits / initial_capital)
    volume = math.fsum(traded)

    def add_up(some: Floats) -> float:
        return _settled(math.fsum(some), volume)

    total = add_up(profits)
    returns = _closing_days(table.rows, profits, traded) / initial_capital
    return _check(
        returns,
        n_trades=len(profits),
        drawdowns=_fixed_size_drawdown,
        concentration=_concentration(profits, total, "trades", add_up),
        costs=_costs(total, volume, extra_cost_bps),
        ignored_columns=table.ignored_columns,
        options=options,
    )


def check_equity(
    data: bytes,
    *,
    n_tried: int,
    columns: Mapping[str, str] | None = None,
    drawdown_level: float = -0.20,
    seed: int = 42,
) -> TradeCheck:
    """Check a CSV file with the value of an account on each day. See `check_trades`."""
    options = _Options(n_tried, drawdown_level, seed)
    table = read_equity(data, columns)
    if len(table.rows) < 2:  # not one return
        raise CsvInvalid((Problem("TOO_FEW_ROWS"),))
    with np.errstate(over="ignore", invalid="ignore"):
        returns = _daily_returns(table.rows)
    _check_range(returns)

    def growth(some: Floats) -> float:
        return _settled(np.prod(1 + some) - 1, 1.0)

    with np.errstate(over="ignore"):
        concentration = _concentration(returns, growth(returns), "days", growth)
    _check_range(np.array([concentration.total, concentration.remaining]))
    return _check(
        returns,
        n_trades=None,
        drawdowns=lambda lines: _growth_and_drawdown(lines)[1],
        concentration=concentration,
        costs=Costs(None, (), None, Message("tradecheck.answers.costs.not_enough_data")),
        ignored_columns=table.ignored_columns,
        options=options,
    )


@dataclass(frozen=True)
class _Options:
    n_tried: int
    drawdown_level: float
    seed: int

    def __post_init__(self) -> None:
        whole_number("n_tried", self.n_tried, minimum=1)
        whole_number("seed", self.seed, minimum=0)
        if not -1 < self.drawdown_level < 0:
            raise ValueError("drawdown_level must be between -1 and 0")


def _profits(trades: Sequence[Trade], extra_cost_bps: float) -> tuple[Floats, Floats]:
    """The profit of each trade after all costs, and the value that its two sides traded."""
    direction, quantity, entry, exit_, fees = np.array(
        [
            (trade.direction, trade.quantity, trade.entry_price, trade.exit_price, trade.fees)
            for trade in trades
        ],
        dtype=np.float64,
    ).T
    traded = quantity * (entry + exit_)
    profits = direction * (exit_ - entry) * quantity - fees - extra_cost_bps / BPS * traded
    return np.where(np.abs(profits) <= ROUNDING * traded, 0.0, profits), traded


def _closing_days(trades: Sequence[Trade], profits: Floats, traded: Floats) -> Floats:
    """The profit of all trades that closed on the same day, for each such day in order.

    `fsum` rounds only once, so the order of the trades within a day changes nothing.
    """
    days: dict[date, tuple[list[float], list[float]]] = {}
    for trade, profit, value in zip(trades, profits, traded, strict=True):
        day_profits, day_values = days.setdefault(trade.exit_time.date(), ([], []))
        day_profits.append(profit)
        day_values.append(value)
    return np.array([_settled(math.fsum(some), math.fsum(size)) for some, size in days.values()])


def _daily_returns(days: Sequence[Day]) -> Floats:
    """Money in or out counts at the end of its day."""
    equity = np.array([day.equity for day in days])
    flow = np.array([day.net_flow for day in days])
    returns = (equity[1:] - flow[1:]) / equity[:-1] - 1
    return np.where(np.abs(returns) <= ROUNDING, 0.0, returns)


def _fixed_size_drawdown(returns: Floats) -> Floats:
    """Maximum drawdown of each line if profits are not reinvested. -1 once nothing is left."""
    equity = 1 + np.cumsum(returns, axis=1)
    highs = np.maximum(np.maximum.accumulate(equity, axis=1), 1)
    drawdown: Floats = np.maximum((equity / highs - 1).min(axis=1, initial=0), -1)
    return drawdown


def _settled(amount: float, scale: float) -> float:
    """`amount`, or 0 if it is only the rounding error of numbers of the size of `scale`."""
    return 0.0 if abs(amount) <= ROUNDING * scale else float(amount)


def _check_range(*numbers: Floats) -> None:
    """Numbers can each be fine and still give results that no float can hold."""
    for values in numbers:
        if not (np.abs(values) < LARGEST_RETURN).all():  # also catches NaN
            raise CsvInvalid((Problem("NOT_COMPUTABLE"),))


def _concentration(
    values: Floats, total: float, unit: Literal["trades", "days"], add_up: Callable[[Floats], float]
) -> Concentration:
    removed = max(1, len(values) // 20)
    # Leave out the best ones and keep the rest in order.
    rest = np.delete(values, np.argsort(-values, kind="stable")[:removed])
    remaining = add_up(rest)
    if total <= 0:
        message = Message("tradecheck.answers.concentration.no_profit", {"unit": unit})
    else:
        case = "spread" if remaining > 0 else "concentrated"
        message = Message(
            f"tradecheck.answers.concentration.{case}", {"unit": unit, "removed": removed}
        )
    return Concentration(removed, total, remaining, message)


def _costs(total: float, traded: float, extra_cost_bps: float) -> Costs:
    added = tuple(AddedCost(bps, total - bps / BPS * traded) for bps in COST_STEPS)
    args: dict[str, float | str] = {"extra_cost_bps": extra_cost_bps}
    if total <= 0:
        message = Message("tradecheck.answers.costs.no_profit", args)
        return Costs(extra_cost_bps, added, None, message)
    break_even = total / traded * BPS
    message = Message("tradecheck.answers.costs.break_even", {**args, "break_even_bps": break_even})
    return Costs(extra_cost_bps, added, break_even, message)


def _check(
    returns: Floats,
    *,
    n_trades: int | None,
    drawdowns: Callable[[Floats], Floats],
    concentration: Concentration,
    costs: Costs,
    ignored_columns: int,
    options: _Options,
) -> TradeCheck:
    """`returns` has one row per day, also for trades. `n_trades` is None for an account.

    `drawdowns` gives the maximum drawdown of each line of returns.
    """
    unit: DayUnit = "days" if n_trades is None else "closing_days"
    wins, losses = int(np.sum(returns > 0)), int(np.sum(returns < 0))
    with np.errstate(over="ignore", invalid="ignore"):
        actual = drawdowns(returns[np.newaxis])
    _check_range(actual)
    luck = Luck(mean=float(returns.mean()))
    simulated: tuple[float, float] | None = None
    verdict: Verdict = "INCONCLUSIVE"
    reasons = _missing_data(unit, len(returns), wins, losses)
    if not reasons:
        dsr = _dsr(returns, options.n_tried)
        if dsr is None:
            reasons = [Message("tradecheck.reasons.no_dsr", {"unit": unit})]
        else:
            means, falls = _bootstrap(returns, drawdowns, options.seed)
            interval, worst = distribution(means), distribution(falls)
            luck = Luck(luck.mean, interval.p2_5, interval.p97_5, *dsr)
            simulated = worst.p5, float(np.mean(falls < options.drawdown_level))
            verdict, reasons = _judge(
                (interval.p2_5, interval.p97_5), dsr, unit=unit, n_tried=options.n_tried
            )
    return TradeCheck(
        verdict=verdict,
        reasons=tuple(reasons),
        format="equity" if n_trades is None else "trades",
        n_trades=n_trades,
        n_days=len(returns),
        winning_days=wins,
        losing_days=losses,
        luck=luck,
        concentration=concentration,
        costs=costs,
        drawdown=_drawdown(float(actual[0]), simulated, options.drawdown_level),
        limitations=tuple(
            Message(key, {"n_tried": options.n_tried} if names else {})
            for key, names in LIMITATIONS.items()
            if n_trades is not None or key != ONLY_FOR_TRADES
        ),
        notes=()
        if n_trades is None
        else (
            Message("tradecheck.notes.daily_results", {"trades": n_trades, "days": len(returns)}),
        ),
        n_tried=options.n_tried,
        seed=options.seed,
        rounds=ROUNDS,
        ignored_columns=ignored_columns,
    )


def _missing_data(unit: DayUnit, count: int, wins: int, losses: int) -> list[Message]:
    """Every reason why there is too little data for a verdict."""
    needs = {
        "too_few": (count, MIN_CLOSING_DAYS if unit == "closing_days" else MIN_DAYS),
        "too_few_wins": (wins, MIN_WINNING_DAYS),
        "too_few_losses": (losses, MIN_LOSING_DAYS),
    }
    return [
        Message(f"tradecheck.reasons.{key}", {"unit": unit, "count": number, "required": required})
        for key, (number, required) in needs.items()
        if number < required
    ]


def _dsr(returns: Floats, n_tried: int) -> tuple[float, float, float] | None:
    """Sharpe ratio, the best one to expect from luck, and DSR. None if there is no DSR.

    Without the Sharpe ratios of the other tries, 1/T stands in for their variance.
    """
    sharpe = float(_sharpe_ratios(returns))
    if math.isnan(sharpe):  # the returns do not vary
        return None
    count = len(returns)
    best = expected_best_sharpe(1 / count, n_tried)
    skewness, kurtosis = _shape(returns)
    dsr = probabilistic_sharpe(sharpe, best, n_obs=count, skewness=skewness, kurtosis=kurtosis)
    return None if dsr is None else (sharpe, best, dsr)


def _bootstrap(
    returns: Floats, drawdowns: Callable[[Floats], Floats], seed: int
) -> tuple[Floats, Floats]:
    """Mean and maximum drawdown of every round."""
    means, falls = [], []
    for rows in stationary_bootstrap(
        len(returns),
        mean_block_length(returns),
        seed=stream_seed(seed, "bootstrap"),
        rounds=ROUNDS,
    ):
        lines = returns[rows]
        means.append(lines.mean(axis=1))
        with np.errstate(over="ignore", invalid="ignore"):
            falls.append(drawdowns(lines))
    _check_range(*falls)
    return np.concatenate(means), np.concatenate(falls)


def _judge(
    interval: tuple[float, float],
    ratios: tuple[float, float, float],
    *,
    unit: DayUnit,
    n_tried: int,
) -> tuple[Verdict, list[Message]]:
    """`ratios` is the result of `_dsr`."""
    low, high = interval
    sharpe, best, dsr = ratios
    ends: dict[str, float | str] = {"unit": unit, "low": low, "high": high}
    deflated: dict[str, float | str] = {
        "unit": unit,
        "dsr": dsr,
        "dsr_required": REQUIRED_DSR,
        "n_tried": n_tried,
    }
    against = []
    if low <= 0:
        against.append(Message("tradecheck.reasons.interval", ends))
    if dsr < REQUIRED_DSR:
        args = {**deflated, "sharpe": sharpe, "expected_best": best}
        against.append(Message("tradecheck.reasons.dsr", args))
    if against:
        return "NO_EVIDENCE", against
    return "EVIDENCE_FOUND", [Message("tradecheck.reasons.evidence", {**ends, **deflated})]


def _drawdown(actual: float, simulated: tuple[float, float] | None, level: float) -> Drawdown:
    if simulated is None:
        message = Message("tradecheck.answers.drawdown.measured", {"drawdown": actual})
        return Drawdown(actual, None, level, None, message)
    worst, probability = simulated
    args: dict[str, float | str] = {
        "drawdown": actual,
        "drawdown_95": worst,
        "level": level,
        "probability": probability,
    }
    message = Message("tradecheck.answers.drawdown.simulated", args)
    return Drawdown(actual, worst, level, probability, message)

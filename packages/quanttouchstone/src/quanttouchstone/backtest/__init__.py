"""Backtest of one asset, long or cash (spec 07, sections 1 and 2).

The signal at the close of day t-1 is traded at the open of day t. There is no mode that trades at
the close that made the signal. Opens and closes are both adjusted for splits and dividends.

The caller brings the signals, so a warm-up period is cut off before the prices get here. Bad input
raises an error: nothing is repaired or filled, except a yearly rate that is a few days old.
"""

from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt
import pandas as pd

from quanttouchstone import metrics
from quanttouchstone.indicators._checks import (
    Floats,
    check_index,
    finite_values,
    first_value,
    price_values,
)
from quanttouchstone.synthetic._universe import BOND, INDEX

__all__ = [
    "BTC_COSTS",
    "THAI_COSTS",
    "US_COSTS",
    "Backtest",
    "BacktestError",
    "Costs",
    "Metrics",
    "Trade",
    "run_backtest",
]

CLOSE_ONLY = (INDEX, BOND)  # demo series without a real open, for the sentiment score only
MAX_RATE_AGE = 5  # business days that a yearly rate may stand in for a missing one
BPS = 10_000


class BacktestError(ValueError):
    """An error that has its own code in the API (spec 05, section 2)."""

    def __init__(
        self,
        code: Literal["INSUFFICIENT_DATA", "LIMIT_EXCEEDED", "RF_REQUIRED"],
        message: str,
    ) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class Costs:
    """Cost of one buy or one sell, in basis points of the traded value."""

    commission_bps: float
    slippage_bps: float

    def __post_init__(self) -> None:
        for name in ("commission_bps", "slippage_bps"):
            value = getattr(self, name)
            if not (np.isfinite(value) and value >= 0):
                raise ValueError(f"{name} must be a finite number of at least 0, got {value!r}")
        if self.per_side >= 1:
            raise ValueError("commission_bps + slippage_bps must be below 10,000 (100%)")

    @property
    def per_side(self) -> float:
        """Both parts together, as a fraction."""
        return (self.commission_bps + self.slippage_bps) / BPS


# Assumptions of the project, not the rates of a broker (spec 07, section 2).
US_COSTS = Costs(commission_bps=0, slippage_bps=5)
THAI_COSTS = Costs(commission_bps=17, slippage_bps=10)
BTC_COSTS = Costs(commission_bps=10, slippage_bps=5)


@dataclass(frozen=True)
class Trade:
    """One holding period. Prices are adjusted, so they may differ from the prices of that day."""

    entry_date: pd.Timestamp
    entry_price: float
    exit_date: pd.Timestamp
    exit_price: float
    net_return: float
    """After the cost of both sides."""
    closed_at_end: bool
    """Sold at the close of the last day because the backtest ends, not because of a signal."""


@dataclass(frozen=True)
class Metrics:
    """The metrics of `quanttouchstone.metrics`. None means that a metric is not defined."""

    cagr: float | None
    volatility: float | None
    sharpe: float | None
    sortino: float | None
    max_drawdown: float
    calmar: float | None
    value_at_risk: float | None
    conditional_value_at_risk: float | None


@dataclass(frozen=True)
class Backtest:
    """Daily series and trades. The first day has no trade, so it has no return.

    `returns`, `previous_weights`, `rf`, `excess_returns` and `costs` start at the second day.
    """

    equity: pd.Series
    """Value at each close, from 1. It leaves out the interest on cash."""
    weights: pd.Series
    """w_t: 1 if the asset is held after the open of day t, else 0. Not 0 after the final sale."""
    returns: pd.Series
    previous_weights: pd.Series
    """w_{t-1} on the row of day t: the `weights` that `quanttouchstone.metrics` expects."""
    rf: pd.Series
    """The yearly risk-free rate used on each day."""
    excess_returns: pd.Series
    costs: pd.Series
    """Fraction of the value paid on each day. The last day adds the cost of the final sale."""
    trades: tuple[Trade, ...]
    metrics: Metrics


def run_backtest(
    prices: pd.DataFrame,
    signals: pd.Series,
    *,
    symbol: str,
    currency: Literal["USD", "THB"],
    periods_per_year: int,
    costs: Costs,
    rf: float | pd.Series | None,
) -> Backtest:
    """Trade `signals` at the next open and sell what is left at the last close.

    `prices` has the columns `open`, `close` and `adj_close` and one row for each day.

    `signals` has the same days: 1 is long and 0 is cash. The rows before the first signal may be
    empty (warm-up) and count as cash. The last row may be empty too: no day is left to trade it.

    `rf` is a yearly rate, or for USD the series UST13W. The series may start before the prices. A
    day without a rate uses the latest one before it, up to 5 business days (Monday to Friday) old.
    There is no default: None raises RF_REQUIRED.
    """
    if symbol in CLOSE_ONLY:
        raise ValueError(f"{symbol} has no real open price and cannot be used in a backtest")
    opens, closes = _adjusted_prices(prices)
    days = prices.index
    wanted = _signal_values(signals, days)
    rates = _yearly_rates(rf, currency, days[1:])

    weights = np.concatenate(([0.0], wanted[:-1]))  # the signal of day t-1 is traded on day t
    before, after = weights[:-1], weights[1:]
    entry_costs = np.abs(after - before) * costs.per_side
    exit_costs = np.zeros(len(after))
    exit_costs[-1] = after[-1] * costs.per_side

    overnight = opens[1:] / closes[:-1] - 1
    intraday = closes[1:] / opens[1:] - 1
    growth = (1 + before * overnight) * (1 - entry_costs) * (1 + after * intraday)
    growth *= 1 - exit_costs

    returns = pd.Series(growth - 1, index=days[1:], name="return")
    previous_weights = pd.Series(before, index=days[1:], name="previous_weight")
    return Backtest(
        equity=pd.Series(np.concatenate(([1.0], np.cumprod(growth))), index=days, name="equity"),
        weights=pd.Series(weights, index=days, name="weight"),
        returns=returns,
        previous_weights=previous_weights,
        rf=rates,
        excess_returns=metrics.excess_returns(
            returns, rf=rates, periods_per_year=periods_per_year, weights=previous_weights
        ),
        costs=pd.Series(entry_costs + exit_costs, index=days[1:], name="cost"),
        trades=_trades(weights, opens, closes, days, costs.per_side),
        metrics=_metrics(returns, rates, previous_weights, periods_per_year),
    )


def _adjusted_prices(prices: pd.DataFrame) -> tuple[Floats, Floats]:
    """Adjusted opens and closes (spec 03, section 3.1)."""
    if not isinstance(prices, pd.DataFrame):
        raise TypeError(f"prices must be a pandas DataFrame, got {type(prices).__name__}")
    _check_days("prices", prices.index)
    if len(prices) < 2:
        raise ValueError(f"prices must have at least 2 days, got {len(prices)}")
    adjusted = price_values("adj_close", prices["adj_close"])
    factors = adjusted / price_values("close", prices["close"])
    return price_values("open", prices["open"]) * factors, adjusted


def _signal_values(signals: pd.Series, days: pd.Index) -> Floats:
    """Signals as 0 or 1. The warm-up is 0, and so is an empty last row, which is never traded."""
    if not isinstance(signals, pd.Series):
        raise TypeError(f"signals must be a pandas Series, got {type(signals).__name__}")
    if not signals.index.equals(days):
        raise ValueError("signals must have the same days as prices")
    values: Floats = signals.to_numpy(dtype=np.float64, na_value=np.nan, copy=True)
    values[: first_value(values)] = 0
    if np.isnan(values[-1]):
        values[-1] = 0
    wrong = np.flatnonzero((values != 0) & (values != 1))
    if wrong.size:
        row = int(wrong[0])
        raise ValueError(
            f"signals must be 0 or 1, got {values[row]} at {days[row]} "
            f"(row {row}, counted from 0); {wrong.size} such row(s) in total"
        )
    return values


def _yearly_rates(rf: float | pd.Series | None, currency: str, days: pd.Index) -> pd.Series:
    """The yearly rate of each day."""
    if currency not in ("USD", "THB"):
        raise ValueError(f"currency must be USD or THB, got {currency!r}")
    if rf is None:
        raise BacktestError(
            "RF_REQUIRED", f"a risk-free rate for {currency} is required: there is no default"
        )
    if not isinstance(rf, pd.Series):
        return pd.Series(float(rf), index=days, name="rf")
    if currency != "USD":
        raise ValueError(f"a series of rates is for USD only: give a yearly rate for {currency}")

    rates = finite_values("rf", rf)
    _check_days("rf", rf.index)
    latest = rf.index.searchsorted(days, side="right") - 1  # -1: no rate on or before that day
    known = latest >= 0
    age = np.full(len(days), MAX_RATE_AGE + 1)
    age[known] = _business_days(rf.index[latest[known]], days[known])
    late = np.flatnonzero(age > MAX_RATE_AGE)
    if late.size:
        raise BacktestError(
            "INSUFFICIENT_DATA",
            f"rf has no rate for {days[late[0]].date()} or the {MAX_RATE_AGE} business days "
            f"before it; {late.size} such day(s) in total",
        )
    return pd.Series(rates[latest], index=days, name="rf")


def _business_days(start: pd.Index, end: pd.Index) -> npt.NDArray[np.int64]:
    """Days from Monday to Friday after `start`, up to and including `end`."""
    one_day = np.timedelta64(1, "D")
    first = start.to_numpy().astype("datetime64[D]") + one_day
    last = end.to_numpy().astype("datetime64[D]") + one_day
    count: npt.NDArray[np.int64] = np.busday_count(first, last)
    return count


def _check_days(name: str, index: pd.Index) -> None:
    check_index(name, index)
    if not isinstance(index, pd.DatetimeIndex) or index.tz is not None:
        raise TypeError(f"{name}: the index must be dates without a time zone")
    if not index.equals(index.normalize()):
        raise ValueError(f"{name}: the index must be dates without a time of day")


def _trades(
    weights: Floats, opens: Floats, closes: Floats, days: pd.Index, cost: float
) -> tuple[Trade, ...]:
    changes = np.diff(weights)
    entries = np.flatnonzero(changes == 1) + 1
    exits = np.flatnonzero(changes == -1) + 1
    trades = []
    for number, entry in enumerate(entries):
        at_end = number == len(exits)  # only the last trade can be without a sale
        leave = len(days) - 1 if at_end else exits[number]
        bought = float(opens[entry])
        sold = float(closes[leave] if at_end else opens[leave])
        trades.append(
            Trade(
                entry_date=days[entry],
                entry_price=bought,
                exit_date=days[leave],
                exit_price=sold,
                net_return=(1 - cost) * sold / bought * (1 - cost) - 1,
                closed_at_end=at_end,
            )
        )
    return tuple(trades)


def _metrics(returns: pd.Series, rf: pd.Series, weights: pd.Series, periods: int) -> Metrics:
    return Metrics(
        cagr=metrics.cagr(returns, periods_per_year=periods),
        volatility=metrics.volatility(returns, periods_per_year=periods),
        sharpe=metrics.sharpe(returns, rf=rf, periods_per_year=periods, weights=weights),
        sortino=metrics.sortino(returns, rf=rf, periods_per_year=periods, weights=weights),
        max_drawdown=metrics.max_drawdown(returns),
        calmar=metrics.calmar(returns, periods_per_year=periods),
        value_at_risk=metrics.value_at_risk(returns),
        conditional_value_at_risk=metrics.conditional_value_at_risk(returns),
    )

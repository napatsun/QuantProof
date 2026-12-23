"""Accounts, valuations and company events that agree with the simulated prices."""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd

from quanttouchstone.indicators._checks import Floats
from quanttouchstone.synthetic._random import stream
from quanttouchstone.synthetic._universe import (
    COMPANIES,
    COMPANY_COUNT,
    CURRENCY,
    FIRST_DATE,
    LAST_DATE,
    SOURCE,
    WEEKDAYS,
)

LOSS_COUNT = 9  # 15% of the companies
PAYER_COUNT = 36  # 60% of the companies

BETA_DAYS = 252
BETA_DECIMALS = 4
YIELD_DAYS = 365  # calendar days

LAST_QUARTER = pd.Timestamp("2026-09-30")  # the last one that every company has reported
FUTURE_QUARTERS = 2


@dataclass(frozen=True)
class Plan:
    """What each company aims at. The published ratios are calculated from the result."""

    shares: Floats
    price_to_earnings: Floats  # negative for a loss
    return_on_equity: Floats  # used for companies with a profit
    price_to_book: Floats  # used for companies with a loss
    debt_to_equity: Floats
    pays_dividend: npt.NDArray[np.bool_]
    dividend_rates: Floats  # by day: dividend as a part of the previous close, or 0
    pay_delay: npt.NDArray[np.int64]  # calendar days from ex-dividend to payment


def plan_companies(seed: int) -> Plan:
    shares = 4e8 * np.exp(stream(seed, "shares").standard_normal(COMPANY_COUNT))

    ratios = stream(seed, "ratios")
    earnings_multiple = np.clip(_lognormal(ratios, 16, 0.45), 7, 60)
    loss_yield = ratios.uniform(0.01, 0.08, COMPANY_COUNT)
    losses = np.zeros(COMPANY_COUNT, dtype=np.bool_)
    losses[ratios.permutation(COMPANY_COUNT)[:LOSS_COUNT]] = True
    price_to_earnings = np.where(losses, -1 / loss_yield, earnings_multiple)
    return_on_equity = _lognormal(ratios, 0.14, 0.4)
    price_to_book = _lognormal(ratios, 1.5, 0.4)
    debt_to_equity = _lognormal(ratios, 0.6, 0.6)

    # Only profitable companies pay, and they pay out 25-65% of the profit.
    dividends = stream(seed, "dividends")
    order = dividends.permutation(COMPANY_COUNT)
    pays = np.zeros(COMPANY_COUNT, dtype=np.bool_)
    pays[order[~losses[order]][:PAYER_COUNT]] = True
    payout = dividends.uniform(0.25, 0.65, COMPANY_COUNT)
    month = dividends.integers(1, 7, COMPANY_COUNT)  # and again six months later
    day = dividends.integers(5, 21, COMPANY_COUNT)
    pay_delay = dividends.integers(14, 29, COMPANY_COUNT)

    rates = np.zeros((len(WEEKDAYS), COMPANY_COUNT))
    for company in np.flatnonzero(pays):
        for year in range(FIRST_DATE.year, LAST_DATE.year + 1):
            for half in (0, 6):
                ex_date = _weekday(
                    pd.Timestamp(year, int(month[company]) + half, int(day[company]))
                )
                if FIRST_DATE < ex_date <= LAST_DATE:
                    rate = payout[company] / price_to_earnings[company] / 2
                    rates[WEEKDAYS.get_loc(ex_date), company] = rate
    return Plan(
        shares=np.round(shares, -5),
        price_to_earnings=price_to_earnings,
        return_on_equity=return_on_equity,
        price_to_book=price_to_book,
        debt_to_equity=debt_to_equity,
        pays_dividend=pays,
        dividend_rates=rates,
        pay_delay=pay_delay,
    )


def _lognormal(random: np.random.Generator, median: float, sigma: float) -> Floats:
    values: Floats = median * np.exp(sigma * random.standard_normal(COMPANY_COUNT))
    return values


def _weekday(date: pd.Timestamp) -> pd.Timestamp:
    """The date itself, or the Monday after a weekend."""
    weekend = date.weekday() >= 5
    return date + pd.Timedelta(days=7 - date.weekday()) if weekend else date


def fundamentals(plan: Plan, last_close: Floats) -> pd.DataFrame:
    """Accounts only: no column uses a price."""
    eps = np.round(last_close / plan.price_to_earnings, 2)
    eps = np.where(plan.price_to_earnings > 0, np.maximum(eps, 0.01), np.minimum(eps, -0.01))
    equity = np.where(
        eps > 0,
        eps * plan.shares / plan.return_on_equity,
        last_close * plan.shares / plan.price_to_book,
    )
    equity = np.round(equity, -5)
    debt = np.round(equity * plan.debt_to_equity, -5)
    return pd.DataFrame(
        {
            "symbol": COMPANIES,
            "as_of": LAST_QUARTER,
            "shares_outstanding": plan.shares,
            "eps_ttm": eps,
            "equity": equity,
            "debt": debt,
            "roe": eps * plan.shares / equity,
            "debt_to_equity": debt / equity,
            "source": SOURCE,
        }
    )


def valuations_latest(
    accounts: pd.DataFrame, close: Floats, adjusted: Floats, dividends: Floats, index: Floats
) -> pd.DataFrame:
    """Everything that mixes a price with the accounts, on the last day."""
    price = close[-1]
    eps = accounts["eps_ttm"].to_numpy()
    market_cap = price * accounts["shares_outstanding"].to_numpy()
    last_year = LAST_DATE - pd.Timedelta(days=YIELD_DAYS) < WEEKDAYS
    paid = dividends[last_year].sum(axis=0)
    return pd.DataFrame(
        {
            "symbol": COMPANIES,
            "as_of": LAST_DATE,
            "market_cap": market_cap,
            "pe_ttm": np.where(eps > 0, price / eps, np.nan),
            "pb": market_cap / accounts["equity"].to_numpy(),
            "beta": _beta(adjusted, index),
            "dividend_yield": paid / price,
            "pays_dividend": paid > 0,
            "sources": [[SOURCE] for _ in COMPANIES],
        }
    )


def _beta(adjusted: Floats, index: Floats) -> Floats:
    """Covariance with DMIDX over its variance, from the last 252 simple daily returns."""
    stocks = adjusted[-BETA_DAYS:] / adjusted[-BETA_DAYS - 1 : -1] - 1
    market = index[-BETA_DAYS:] / index[-BETA_DAYS - 1 : -1] - 1
    market = market - market.mean()
    covariance = ((stocks - stocks.mean(axis=0)) * market[:, np.newaxis]).sum(axis=0)
    beta: Floats = np.round(covariance / (market**2).sum(), BETA_DECIMALS)
    return beta


def corporate_events(seed: int, plan: Plan, dividends: Floats) -> pd.DataFrame:
    rows = _earnings_dates(stream(seed, "earnings"))
    for day, company in np.argwhere(dividends > 0):
        ex_date = WEEKDAYS[day]
        paid_on = _weekday(ex_date + pd.Timedelta(days=int(plan.pay_delay[company])))
        amount = float(dividends[day, company])
        symbol = COMPANIES[company]
        rows.append((symbol, "ex_dividend", ex_date, amount, CURRENCY, False))
        rows.append((symbol, "dividend_pay", paid_on, amount, CURRENCY, False))
    columns = ["symbol", "type", "event_date", "amount", "currency", "is_estimated"]
    events = pd.DataFrame(rows, columns=columns)
    events["source"] = SOURCE
    return events.sort_values(["symbol", "event_date", "type"], ignore_index=True)


type EventRow = tuple[str, str, pd.Timestamp, float | None, str | None, bool]


def _earnings_dates(random: np.random.Generator) -> list[EventRow]:
    """20 to 45 days after each quarter. Dates after the last day of the data are estimates."""
    quarters = pd.date_range(FIRST_DATE, LAST_QUARTER, freq="QE")
    quarters = quarters.append(
        pd.date_range(LAST_QUARTER, periods=FUTURE_QUARTERS + 1, freq="QE")[1:]
    )
    usual_delay = random.integers(22, 44, COMPANY_COUNT)
    shift = random.integers(-2, 3, (COMPANY_COUNT, len(quarters)))
    rows: list[EventRow] = []
    for company, symbol in enumerate(COMPANIES):
        for number, quarter in enumerate(quarters):
            delay = int(usual_delay[company] + shift[company, number])
            date = _weekday(quarter + pd.Timedelta(days=delay))
            rows.append((symbol, "earnings", date, None, None, bool(date > LAST_DATE)))
    return rows

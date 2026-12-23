"""Simulated prices. The numbers below are choices of the project, listed in spec 03, section 10.

Prices are rounded before anything else is calculated from them. `exp` and the normal
generator may differ in the last digit between machines, and the rounding removes that.
"""

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd

from quanttouchstone.indicators._checks import Floats
from quanttouchstone.synthetic._random import stream
from quanttouchstone.synthetic._universe import (
    BOND,
    COIN,
    COMPANIES,
    COMPANY_COUNT,
    EVERY_DAY,
    GOLD,
    INDEX,
    SECTOR_OF_COMPANY,
    SECTORS,
    SILVER,
    SOURCE,
    WEEKDAYS,
)

PRICE_DECIMALS = 2
ADJUSTED_DECIMALS = 6
SMALLEST_PRICE = 0.01

# Two market states. Each row: chance of staying one more day, market volatility per day,
# and the factor for the sector and company volatility.
CALM = (0.992, 0.007, 1.0)
TURBULENT = (0.980, 0.018, 1.7)
MARKET_DRIFT = 0.0003  # log return per day, the same in both states
SECTOR_VOLATILITY = 0.005

INDEX_START = 1000.0


@dataclass(frozen=True)
class Pair:
    """ln(total return of y) = constant + beta * ln(total return of x) + spread."""

    y: str
    x: str
    beta: float
    half_life: float  # of the spread, in days
    spread_noise: float  # standard deviation of the daily shock to the spread


PAIRS = (
    Pair("DM04", "DM03", beta=0.9, half_life=6.0, spread_noise=0.008),
    Pair("DM20", "DM18", beta=1.1, half_life=9.0, spread_noise=0.007),
)


@dataclass(frozen=True)
class Bars:
    """Unadjusted daily bars, one row for each day and one column for each symbol."""

    open: Floats
    high: Floats
    low: Floats
    close: Floats
    volume: npt.NDArray[np.int64]


def turbulent_days(seed: int) -> npt.NDArray[np.bool_]:
    """True on the days of the high volatility state."""
    draws = stream(seed, "regime").random(len(WEEKDAYS))
    turbulent = np.zeros(len(WEEKDAYS), dtype=np.bool_)  # the first day is calm
    for t in range(1, len(WEEKDAYS)):
        stay = TURBULENT[0] if turbulent[t - 1] else CALM[0]
        turbulent[t] = turbulent[t - 1] if draws[t] < stay else not turbulent[t - 1]
    return turbulent


def simulate_companies(
    seed: int, turbulent: npt.NDArray[np.bool_], dividend_rates: Floats, shares: Floats
) -> tuple[Bars, Floats]:
    """Bars and dividends per share of the 60 companies.

    `dividend_rates` holds the dividend as a part of the previous close, 0 on the days
    without one. The returned dividends are what the prices really drop by.
    """
    days = len(WEEKDAYS)
    scale = np.where(turbulent, TURBULENT[2], CALM[2])[:, np.newaxis]

    traits = stream(seed, "company_traits")
    start = np.clip(60 * np.exp(0.5 * traits.standard_normal(COMPANY_COUNT)), 20, 300)
    market_beta = traits.uniform(0.6, 1.5, COMPANY_COUNT)
    volatility = traits.uniform(0.008, 0.016, COMPANY_COUNT) * scale

    market = MARKET_DRIFT + np.where(turbulent, TURBULENT[1], CALM[1]) * stream(
        seed, "market"
    ).standard_normal(days)
    sector = (
        SECTOR_VOLATILITY * scale * stream(seed, "sector").standard_normal((days, len(SECTORS)))
    )
    noise = volatility * stream(seed, "company_noise").standard_normal((days, COMPANY_COUNT))
    returns = market[:, np.newaxis] * market_beta + sector[:, list(SECTOR_OF_COMPANY)] + noise
    _link_pairs(returns, stream(seed, "pairs"))

    path, close, dividends = _apply_dividends(start, returns, dividend_rates)
    bars = stream(seed, "company_bars")
    volume = _volume(
        stream(seed, "company_volume"), shares * 0.004, returns / volatility, sigma=0.3, lot=100
    )
    return _bars(bars, path, close, dividends, returns, volatility, volume), dividends


def _link_pairs(returns: Floats, random: np.random.Generator) -> None:
    """Replace the returns of each y so that its spread to x returns to the mean."""
    for pair in PAIRS:
        keep = 0.5 ** (1 / pair.half_life)
        shocks = pair.spread_noise * random.standard_normal(len(returns))
        spread = np.zeros(len(returns))
        for t in range(1, len(returns)):
            spread[t] = keep * spread[t - 1] + shocks[t]
        x, y = COMPANIES.index(pair.x), COMPANIES.index(pair.y)
        returns[1:, y] = pair.beta * returns[1:, x] + np.diff(spread)


def _apply_dividends(
    start: Floats, returns: Floats, dividend_rates: Floats
) -> tuple[Floats, Floats, Floats]:
    """Prices before and after rounding, and dividends. `returns` include the dividends."""
    path = np.empty_like(returns)
    close = np.empty_like(returns)
    dividends = np.zeros_like(returns)
    growth = np.exp(returns)
    path[0] = start
    close[0] = _round(start)
    for t in range(1, len(returns)):
        paid = np.maximum(np.round(dividend_rates[t] * close[t - 1], 2), 0.01)
        dividends[t] = np.where(dividend_rates[t] > 0, paid, 0.0)
        path[t] = (path[t - 1] - dividends[t]) * growth[t]
        close[t] = _round(path[t])
    return path, close, dividends


def _bars(
    random: np.random.Generator,
    path: Floats,
    close: Floats,
    dividends: Floats,
    returns: Floats,
    volatility: Floats,
    volume: npt.NDArray[np.int64],
) -> Bars:
    """Opens between the two closes, and highs and lows around both."""
    days, count = path.shape
    before = np.vstack([path[:1], path[:-1] - dividends[1:]])  # previous close without dividend
    overnight = 0.3 * returns + 0.2 * volatility * random.standard_normal((days, count))
    overnight[0] = 0
    opened = _round(before * np.exp(overnight))
    above, below = np.abs(random.standard_normal((2, days, count))) * 0.5 * volatility
    high = _round(np.maximum(opened, close) * np.exp(above))
    low = _round(np.minimum(opened, close) * np.exp(-below))
    # The bounds hold before rounding, and rounding keeps the order.
    return Bars(opened, high, low, close, volume)


def _volume(
    random: np.random.Generator, usual: Floats, moves: Floats, *, sigma: float, lot: int
) -> npt.NDArray[np.int64]:
    """Busier on days with a large move, in whole lots."""
    busy = np.exp(sigma * random.standard_normal(moves.shape) + 0.25 * np.abs(moves))
    lots = np.maximum(np.round(usual * busy / lot), 1)
    volume: npt.NDArray[np.int64] = lots.astype(np.int64) * lot
    return volume


def adjusted_close(close: Floats, dividends: Floats) -> Floats:
    """Multiply every close before an ex-dividend day by 1 - dividend / close of the day before."""
    factors = np.ones_like(close)
    factors[:-1] = 1 - dividends[1:] / close[:-1]
    later = np.cumprod(factors[::-1], axis=0)[::-1]
    adjusted: Floats = np.round(close * later, ADJUSTED_DECIMALS)
    return adjusted


def index_close(close: Floats, shares: Floats) -> Floats:
    """DMIDX: total market cap with constant shares, starting at 1,000."""
    value = (close * shares).sum(axis=1)
    return _round(INDEX_START * value / value[0])


def bond_close(seed: int) -> Floats:
    """DMBOND: GBM with a return of 2% and a volatility of 8% a year."""
    returns = _gbm(stream(seed, "bond").standard_normal((len(WEEKDAYS), 1)), 0.02, 0.08, 252)
    returns[0] = 0
    return _round(100 * np.exp(np.cumsum(returns)))


def simulate_metals(seed: int) -> Bars:
    """DMGOLD and DMSILVER: two GBMs with a correlation of 0.75. No dividends."""
    normal = stream(seed, "metals").standard_normal((len(WEEKDAYS), 2))
    normal[:, 1] = 0.75 * normal[:, 0] + math.sqrt(1 - 0.75**2) * normal[:, 1]
    yearly = np.array([0.15, 0.28])
    return _simulate_funds(
        stream(seed, "metal_bars"),
        start=np.array([180.0, 25.0]),
        returns=_gbm(normal, 0.04, yearly, 252),
        volatility=yearly / math.sqrt(252),
        usual_volume=np.array([8e6, 2e7]),
        lot=100,
    )


def simulate_coin(seed: int) -> Bars:
    """DMCOIN: a GBM on every day of the week."""
    normal = stream(seed, "coin").standard_normal((len(EVERY_DAY), 1))
    return _simulate_funds(
        stream(seed, "coin_bars"),
        start=np.array([30_000.0]),
        returns=_gbm(normal, 0.15, 0.60, 365),
        volatility=np.array([0.60 / math.sqrt(365)]),
        usual_volume=np.array([25_000.0]),
        lot=1,
    )


def _gbm(normal: Floats, mu: float, sigma: float | Floats, periods: int) -> Floats:
    """Log returns (spec 06, section 7)."""
    returns: Floats = (mu - np.square(sigma) / 2) / periods + sigma / math.sqrt(periods) * normal
    return returns


def _simulate_funds(
    random: np.random.Generator,
    *,
    start: Floats,
    returns: Floats,
    volatility: Floats,
    usual_volume: Floats,
    lot: int,
) -> Bars:
    path, close, dividends = _apply_dividends(start, returns, np.zeros_like(returns))
    volume = _volume(random, usual_volume, returns / volatility, sigma=0.3, lot=lot)
    return _bars(random, path, close, dividends, returns, volatility, volume)


def _round(prices: Floats) -> Floats:
    rounded: Floats = np.maximum(np.round(prices, PRICE_DECIMALS), SMALLEST_PRICE)
    return rounded


def prices_daily(
    companies: Bars, adjusted: Floats, index: Floats, bond: Floats, metals: Bars, coin: Bars
) -> pd.DataFrame:
    """All prices in the columns of the table, sorted by symbol in the order of `instruments`."""
    frames = [
        _table(symbol, WEEKDAYS, companies, number, adjusted[:, number])
        for number, symbol in enumerate(COMPANIES)
    ]
    frames += [_closes_only(INDEX, index), _closes_only(BOND, bond)]
    frames += [
        _table(symbol, WEEKDAYS, metals, number, metals.close[:, number])
        for number, symbol in enumerate((GOLD, SILVER))
    ]
    frames.append(_table(COIN, EVERY_DAY, coin, 0, coin.close[:, 0]))
    return pd.concat(frames, ignore_index=True)


def _table(
    symbol: str, dates: pd.DatetimeIndex, bars: Bars, column: int, adjusted: Floats
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "symbol": symbol,
            "date": dates,
            "open": bars.open[:, column],
            "high": bars.high[:, column],
            "low": bars.low[:, column],
            "close": bars.close[:, column],
            "adj_close": adjusted,
            "volume": pd.array(bars.volume[:, column], dtype="Int64"),
            "source": SOURCE,
            "quality_flag": 0,
        }
    )


def _closes_only(symbol: str, close: Floats) -> pd.DataFrame:
    empty = np.zeros((len(close), 1), dtype=np.int64)
    column = close[:, np.newaxis]
    frame = _table(symbol, WEEKDAYS, Bars(column, column, column, column, empty), 0, close)
    frame["volume"] = pd.array([None] * len(close), dtype="Int64")
    return frame

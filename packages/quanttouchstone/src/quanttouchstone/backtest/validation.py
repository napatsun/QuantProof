"""Backtest of one config, walk-forward and sensitivity (spec 07, sections 4 and 5).

All of them use the same data: the days of the config and up to 252 days before them as a warm-up.
Nothing here is counted as a trial. That is the work of `quanttouchstone.backtest.trials`.

The results hold what the gates G6 and G8 need. Whether a gate passes is decided elsewhere.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from quanttouchstone import metrics
from quanttouchstone.backtest import (
    Backtest,
    BacktestError,
    _check_days,
    _yearly_rates,
    run_backtest,
)
from quanttouchstone.backtest.configs import RATE_SERIES, Config, neighbours
from quanttouchstone.backtest.strategies import STRATEGIES
from quanttouchstone.provenance import data_hash

__all__ = [
    "TEST_DAYS",
    "TRAIN_DAYS",
    "WARM_UP_DAYS",
    "Evaluation",
    "Fold",
    "Market",
    "Neighbour",
    "Sensitivity",
    "WalkForward",
    "evaluate",
    "sensitivity",
    "walk_forward",
    "window_hash",
]

WARM_UP_DAYS = 252
TRAIN_DAYS = 504
TEST_DAYS = 126


@dataclass(frozen=True)
class Market:
    """All that is known about one asset. Each config uses its own part of the days."""

    instrument_id: int
    symbol: str
    currency: Literal["USD", "THB"]
    periods_per_year: int
    prices: pd.DataFrame
    """One row for each day: `open`, `high`, `low`, `close` and `adj_close`."""
    rates: pd.Series | None = None
    """The yearly rates of UST13W. Only a config with that `rf` needs them."""


@dataclass(frozen=True)
class Evaluation:
    config: Config
    signals: pd.Series
    """The signal at the close of each day from `start` to `end`."""
    backtest: Backtest
    sharpe_per_period: float | None
    n_obs: int
    """Number of returns: one less than the number of days."""
    warm_up_days: int
    """Days before `start` that were used: 252, or all there are."""


@dataclass(frozen=True)
class Fold:
    """One training period and the test period after it."""

    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    config: Config | None
    """The best config of the training period. None if none had a Sharpe ratio: cash is held."""
    train_sharpe: float | None
    test_sharpe: float | None


@dataclass(frozen=True)
class WalkForward:
    folds: tuple[Fold, ...]
    """Empty if the window is shorter than one training and one test period (630 days)."""
    backtest: Backtest | None
    """The test periods as one backtest. Its first row is the last day of the first training."""
    sharpe: float | None
    mean_train_sharpe: float | None
    """Over the folds that have a config."""
    efficiency: float | None
    """WFE: `sharpe` / `mean_train_sharpe`, only if the latter is above 0."""
    cash_folds: int
    """Folds without a config."""
    unused_days: int
    """Days at the end that do not fill a test period. All days if there is no fold."""
    warm_up_days: int


@dataclass(frozen=True)
class Neighbour:
    config: Config
    sharpe: float | None


@dataclass(frozen=True)
class Sensitivity:
    config: Config
    sharpe: float | None
    neighbours: tuple[Neighbour, ...]
    """Every neighbour that was used. One without a Sharpe ratio counts as not positive."""
    dropped: int
    """Neighbours outside the limits or against a condition of the strategy."""
    positive: int
    positive_share: float | None
    """Share of the used neighbours with a Sharpe ratio above 0. None if none was used."""
    has_parameters: bool
    warm_up_days: int


def evaluate(config: Config, market: Market) -> Evaluation:
    """Run the backtest of one config."""
    prices, warm_up_days = _window(config, market)
    signals = _signals(config, prices).iloc[warm_up_days:]
    backtest = _run(prices.iloc[warm_up_days:], signals, config, market)
    sharpe = backtest.metrics.sharpe
    return Evaluation(
        config=config,
        signals=signals,
        backtest=backtest,
        sharpe_per_period=None if sharpe is None else sharpe / market.periods_per_year**0.5,
        n_obs=len(backtest.returns),
        warm_up_days=warm_up_days,
    )


def window_hash(config: Config, market: Market) -> str:
    """The `data_hash` of the data that `config` uses."""
    prices, warm_up_days = _window(config, market)
    rf: float | pd.Series
    if isinstance(config.rf, str):
        measured = prices.index[warm_up_days + 1 :]
        rf = _yearly_rates(market.rates, market.currency, measured)
    else:
        rf = config.rf
    return data_hash({market.symbol: prices}, rf, series=RATE_SERIES)


def walk_forward(group: Sequence[Config], market: Market) -> WalkForward:
    """Choose on 504 days, use the choice on the next 126, move on by 126 and repeat.

    `group` comes from `comparison_group`. Equal Sharpe ratios go to the config that comes first.
    """
    if not group:
        raise ValueError("group must have at least one config")
    base = group[0]
    basis = (base.window, base.costs, base.rf)
    if any((config.window, config.costs, config.rf) != basis for config in group):
        raise ValueError("group must share its window, costs and rf: use comparison_group")

    prices, warm_up_days = _window(base, market)
    signals = [_signals(config, prices).iloc[warm_up_days:] for config in group]
    prices = prices.iloc[warm_up_days:]
    days = prices.index
    starts = range(TRAIN_DAYS, len(days) - TEST_DAYS + 1, TEST_DAYS)
    if not starts:
        return WalkForward((), None, None, None, None, 0, len(days), warm_up_days)

    joined = pd.Series(0.0, index=days, name="signal")
    choices = []
    for start in starts:
        train = slice(start - TRAIN_DAYS, start)
        sharpes = [
            _run(prices.iloc[train], series.iloc[train], base, market).metrics.sharpe
            for series in signals
        ]
        best = _first_best(sharpes)
        choices.append((best, None if best is None else sharpes[best]))
        if best is not None:
            # The close of the last training day is traded on the first test day.
            traded = slice(start - 1, start - 1 + TEST_DAYS)
            joined.iloc[traded] = signals[best].iloc[traded]

    end = starts[-1] + TEST_DAYS
    tested = slice(TRAIN_DAYS - 1, end)
    backtest = _run(prices.iloc[tested], joined.iloc[tested], base, market)
    folds = tuple(
        Fold(
            train_start=days[start - TRAIN_DAYS],
            train_end=days[start - 1],
            test_start=days[start],
            test_end=days[start + TEST_DAYS - 1],
            config=None if best is None else group[best],
            train_sharpe=sharpe,
            test_sharpe=_part_sharpe(backtest, number * TEST_DAYS, market),
        )
        for number, (start, (best, sharpe)) in enumerate(zip(starts, choices, strict=True))
    )
    train_sharpes = [sharpe for _, sharpe in choices if sharpe is not None]
    mean = float(np.mean(train_sharpes)) if train_sharpes else None
    sharpe = backtest.metrics.sharpe
    return WalkForward(
        folds=folds,
        backtest=backtest,
        sharpe=sharpe,
        mean_train_sharpe=mean,
        efficiency=sharpe / mean if sharpe is not None and mean is not None and mean > 0 else None,
        cash_folds=len(choices) - len(train_sharpes),
        unused_days=len(days) - end,
        warm_up_days=warm_up_days,
    )


def sensitivity(config: Config, market: Market) -> Sensitivity:
    """The Sharpe ratio of a config and of every neighbour."""
    center = evaluate(config, market)
    around = neighbours(config)
    results = tuple(
        Neighbour(item, evaluate(item, market).backtest.metrics.sharpe) for item in around.configs
    )
    positive = sum(result.sharpe is not None and result.sharpe > 0 for result in results)
    return Sensitivity(
        config=config,
        sharpe=center.backtest.metrics.sharpe,
        neighbours=results,
        dropped=around.dropped,
        positive=positive,
        positive_share=positive / len(results) if results else None,
        has_parameters=bool(config.params),
        warm_up_days=center.warm_up_days,
    )


def _window(config: Config, market: Market) -> tuple[pd.DataFrame, int]:
    """The prices from the warm-up to `end`, and how many of those days are warm-up."""
    if config.instrument_ids != (market.instrument_id,):
        raise ValueError(
            f"the config is for the instruments {config.instrument_ids}, "
            f"but the prices are of {market.instrument_id}"
        )
    days = market.prices.index
    _check_days("prices", days)
    start = int(days.searchsorted(pd.Timestamp(config.start)))
    end = int(days.searchsorted(pd.Timestamp(config.end), side="right"))
    if end - start < 2:
        raise BacktestError(
            "INSUFFICIENT_DATA",
            f"{market.symbol} has {end - start} day(s) from {config.start} to {config.end}: "
            "a backtest needs at least 2",
        )
    warm_up_days = min(start, WARM_UP_DAYS)
    return market.prices.iloc[start - warm_up_days : end], warm_up_days


def _signals(config: Config, prices: pd.DataFrame) -> pd.Series:
    return STRATEGIES[config.strategy].signals(prices, config.params, seed=config.seed)


def _run(prices: pd.DataFrame, signals: pd.Series, config: Config, market: Market) -> Backtest:
    return run_backtest(
        prices,
        signals,
        symbol=market.symbol,
        currency=market.currency,
        periods_per_year=market.periods_per_year,
        costs=config.costs,
        rf=market.rates if isinstance(config.rf, str) else config.rf,
    )


def _first_best(sharpes: Sequence[float | None]) -> int | None:
    """Position of the highest value. The first one wins a tie, and None does not take part."""
    present = [(sharpe, -number) for number, sharpe in enumerate(sharpes) if sharpe is not None]
    return -max(present)[1] if present else None


def _part_sharpe(backtest: Backtest, first: int, market: Market) -> float | None:
    """The Sharpe ratio of one test period within the joined backtest."""
    part = slice(first, first + TEST_DAYS)
    return metrics.sharpe(
        backtest.returns.iloc[part],
        rf=backtest.rf.iloc[part],
        periods_per_year=market.periods_per_year,
        weights=backtest.previous_weights.iloc[part],
    )

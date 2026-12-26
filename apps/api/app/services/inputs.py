"""What the core reads: the trials and the prices, with a look at whether to stop."""

import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import fields
from datetime import date
from typing import Any, ClassVar

import pandas as pd
from quanttouchstone.backtest import BacktestError
from quanttouchstone.backtest.configs import RATE_SERIES, Config
from quanttouchstone.backtest.trials import Trial, TrialLedger
from quanttouchstone.backtest.validation import WARM_UP_DAYS, Market, window_hash

from app.db.market import read_market
from app.db.read import Reader


class Snapshot:
    """The trials of a family as they are now. What is added stays here, for the worker to write.

    Nothing is `examined`: which neighbours count is decided when a run is asked for, so a job must
    not decide it again (spec 04, section 5).
    """

    def __init__(self, ledger: TrialLedger, look: Callable[[], None] = lambda: None) -> None:
        """`look` is called before each config."""
        self._ledger = ledger
        self._look = look
        self._configs = ledger.configs()
        self._stored: set[tuple[str, str, str]] = set()
        self.rows: dict[tuple[str, str, str], Trial] = {}
        """Every row that was added, also those that the family had."""

    @property
    def external_trials(self) -> int:
        return self._ledger.external_trials

    @property
    def new(self) -> tuple[Trial, ...]:
        return tuple(trial for key, trial in self.rows.items() if key not in self._stored)

    def configs(self) -> tuple[Config, ...]:
        return self._configs

    def examined(self) -> tuple[Config, ...]:
        return ()

    def find(self, config_hash: str, data_hash: str, code_version: str) -> Trial | None:
        self._look()
        key = config_hash, data_hash, code_version
        if key in self.rows:
            return self.rows[key]
        found = self._ledger.find(*key)
        if found is not None:
            self._stored.add(key)
        return found

    def add(self, trials: Iterable[Trial]) -> None:
        for trial in tuple(trials):
            self.rows.setdefault(trial.key, trial)


class WatchedMarket(Market):
    """A market that calls `look` each time that somebody reads from it.

    The core has no place to stop an audit, which can take a minute. But it reads the market again
    in every step, and in most of them for each config, so a `look` that raises ends it there. The
    look-ahead check and the random rounds of the permutation read nothing: they need 1 to 3
    seconds. A test counts the reads in every step, and fails if the core reads less often.
    """

    _look: ClassVar[Callable[[], None]]

    @classmethod
    def of(cls, market: Market, look: Callable[[], None]) -> WatchedMarket:
        """In a class of its own, so that `replace` keeps `look`: a simulated market is made with
        it from this one, and is audited for seconds."""
        own = type(cls.__name__, (cls,), {"_look": staticmethod(look)})
        watched: WatchedMarket = own(
            **{item.name: getattr(market, item.name) for item in fields(Market)}
        )
        return watched

    def __getattribute__(self, name: str) -> Any:
        if name in ("prices", "symbol"):  # `symbol`: each backtest asks for it, `rates` only some
            type(self)._look()
        return super().__getattribute__(name)


def by_time(tick: Callable[[float], None], seconds: float) -> Callable[[], None]:
    """Progress for work whose steps are not known: the share of the expected time."""
    started = time.monotonic()
    return lambda: tick(min(0.95, (time.monotonic() - started) / seconds))


def read_markets(reader: Reader, configs: Iterable[Config]) -> dict[int, Market]:
    ids = sorted({number for config in configs for number in config.instrument_ids})
    return {number: read_market(reader, number) for number in ids}


def data_hashes(configs: Iterable[Config], markets: Mapping[int, Market]) -> dict[str, str]:
    """The `data_hash` for each `config_hash`. Configs with the same days and rate share one."""
    known: dict[Any, str] = {}
    found = {}
    for config in configs:
        key = config.window, config.rf
        if key not in known:
            known[key] = window_hash(config, markets[config.instrument_ids[0]])
        found[config.config_hash] = known[key]
    return found


def without_data(configs: Iterable[Config], markets: Mapping[int, Market]) -> list[str]:
    """Symbols that lack a price on the first or the last day of a config, or a rate.

    These were days with a price when the config was made. Without them, the same config would be
    about fewer days, and nobody would be told.
    """
    missing = set()
    for config in {(one.window, one.rf): one for one in configs}.values():
        market = markets[config.instrument_ids[0]]
        days = market.prices.index
        if not all(pd.Timestamp(day) in days for day in (config.start, config.end)):
            missing.add(market.symbol)
            continue
        try:
            window_hash(config, market)
        except BacktestError:
            missing.add(market.symbol)
    return sorted(missing)


def need_data(configs: Iterable[Config], markets: Mapping[int, Market]) -> None:
    """The same check when a job starts. The data can be gone since it was asked for."""
    if missing := without_data(configs, markets):
        raise BacktestError("INSUFFICIENT_DATA", f"no data any more: {', '.join(missing)}")


def used_sources(
    reader: Reader, instrument_id: int, first: date, last: date, *, with_series: bool
) -> tuple[str, ...]:
    prices = reader.all(
        "SELECT DISTINCT source FROM prices_daily "
        "WHERE instrument_id = :id AND date >= :first AND date <= :last",
        id=instrument_id,
        first=first,
        last=last,
    )
    rates = (
        reader.all("SELECT DISTINCT source FROM rates_daily WHERE series = :id", id=RATE_SERIES)
        if with_series
        else []
    )
    return tuple(sorted({row["source"] for row in (*prices, *rates)}))


def family_sources(
    reader: Reader, configs: Iterable[Config], markets: Mapping[int, Market]
) -> tuple[str, ...]:
    """Every source of what these configs read, with the days before their start."""
    spans: dict[int, tuple[date, date]] = {}
    with_series = set()
    for config in configs:
        (number,) = config.instrument_ids
        span = first_day(config, markets[number]), config.end
        known = spans.get(number, span)
        spans[number] = min(span[0], known[0]), max(span[1], known[1])
        if config.rf == RATE_SERIES:
            with_series.add(number)
    found: set[str] = set()
    for number, (first, last) in spans.items():
        found |= set(used_sources(reader, number, first, last, with_series=number in with_series))
    return tuple(sorted(found))


def first_day(config: Config, market: Market) -> date:
    """The first day that the config reads: the warm-up is before its start."""
    days = market.prices.index
    place = int(days.searchsorted(pd.Timestamp(config.start))) - WARM_UP_DAYS
    first: date = days[max(0, place)].date()
    return first

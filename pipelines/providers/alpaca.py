"""Daily bars and corporate actions from Alpaca (spec 03, section 3).

Only GET requests to the host of the market data, never to one for trading. The keys are only sent
as headers. No text of an error has anything of an answer in it.
"""

import math
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import httpx2 as httpx

from pipelines.providers._http import AGENT, WAITS, SourceError

NAME = "alpaca"
HOST = "https://data.alpaca.markets"
STOCK_BARS = "/v2/stocks/bars"
CRYPTO_BARS = "/v1beta3/crypto/us/bars"
ACTIONS = "/v1/corporate-actions"

FIRST_DAY = date(2016, 1, 1)
FIRST_CRYPTO_DAY = date(2021, 1, 1)
NOT_BEFORE = timedelta(minutes=20)  # the free plan refuses the last 15
AHEAD = timedelta(days=90)  # dividends that are announced already
SECONDS_BETWEEN = 0.65  # at most 93 requests in a minute, the plan allows 200
NEW_YORK = ZoneInfo("America/New_York")

SPLIT, ALL = "split", "all"
TYPES = ("cash_dividend", "forward_split", "reverse_split", "spin_off", "stock_dividend")

type Json = dict[str, Any]


class StoppedError(SourceError):
    """The source refused us. Nothing more should be asked in this run."""


@dataclass(frozen=True)
class Bar:
    day: date
    open: float
    high: float
    low: float
    close: float
    adj_close: float
    volume: int | None


@dataclass(frozen=True)
class Event:
    """As `corporate_events` stores it."""

    type: str
    day: date
    amount: float
    currency: str | None
    regular: bool = True
    """False for a dividend that the source calls special."""


class Alpaca:
    name = NAME

    def __init__(
        self,
        keys: tuple[str, str],
        transport: httpx.BaseTransport | None = None,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.clock, self.sleep = clock, sleep
        self.requests = 0
        self.from_old_symbols = 0
        """Items that the source only has with the symbol that a company had before."""
        self.http = httpx.Client(
            base_url=HOST,
            headers={
                "APCA-API-KEY-ID": keys[0],
                "APCA-API-SECRET-KEY": keys[1],
                "User-Agent": AGENT,
            },
            timeout=60,
            transport=transport,
            follow_redirects=False,  # a redirect could send the keys to another host
            trust_env=False,
        )

    # --- Bars

    def stock_bars(
        self, symbols: Sequence[str], start: date, last: date, adjustment: str
    ) -> dict[str, dict[date, Json]]:
        """The bars of each symbol by their day in New York, from `start` to `last`."""
        if adjustment not in (SPLIT, ALL):
            raise ValueError("the adjustment must be split or all")
        end = datetime(last.year, last.month, last.day, 23, 59, 59, tzinfo=NEW_YORK)
        options = {"feed": "sip", "adjustment": adjustment}
        return self._bars(STOCK_BARS, symbols, start, end, NEW_YORK, options)

    def crypto_bars(self, symbol: str, start: date, last: date) -> dict[date, Json]:
        """The bars of one coin by their day in UTC."""
        end = datetime(last.year, last.month, last.day, 23, 59, 59, tzinfo=UTC)
        return self._bars(CRYPTO_BARS, [symbol], start, end, UTC, {})[symbol]

    def _bars(
        self,
        path: str,
        symbols: Sequence[str],
        start: date,
        end: datetime,
        zone: ZoneInfo | Any,
        options: Mapping[str, str],
    ) -> dict[str, dict[date, Json]]:
        end = min(end, self.clock() - NOT_BEFORE).astimezone(UTC)
        params = {
            "symbols": ",".join(symbols),
            "timeframe": "1Day",
            "start": str(start),
            "end": end.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "limit": 10_000,
            **options,
        }
        found: dict[str, dict[date, Json]] = {symbol: {} for symbol in symbols}
        for page in self._pages(path, params):
            with _expected():
                for symbol, bars in (page.get("bars") or {}).items():
                    days = found[symbol]
                    for bar in bars:
                        moment = datetime.fromisoformat(bar["t"])
                        days[moment.astimezone(zone).date()] = bar
        return found

    # --- Corporate actions

    def events(self, symbols: Sequence[str]) -> dict[str, list[Event] | None]:
        """All events of each symbol since 2016. None if one of them cannot be read.

        The source keeps what happened before a change of the symbol with the old one. Such an
        item is used if it is of before the change and has the CUSIP of before it: the old symbol
        can be that of another company at another time.
        """
        found: dict[str, list[Event]] = {symbol: [] for symbol in symbols}
        unreadable = set()
        renames: set[tuple[str, str, str, date]] = set()
        known = set()  # some items have no CUSIP, so the same day is enough to be the same item
        with _expected():
            for kind, row in self.actions((*TYPES, "name_change"), symbols=symbols):
                names = ("new_symbol",) if kind == "name_changes" else SYMBOL_OF[kind]
                symbol = next((row[n] for n in names if row.get(n) in found), None)
                if symbol is None:  # the new company of a spin-off, for example
                    continue
                try:
                    if kind == "name_changes":
                        day = date.fromisoformat(row["process_date"])
                        old, cusip = row["old_symbol"], row["old_cusip"]
                        if old and cusip and old != symbol:
                            renames.add((symbol, old, cusip, day))
                        continue
                    found[symbol] += _events(kind, row)
                    known.add((symbol, kind, row["ex_date"]))
                except KeyError, TypeError, ValueError, ZeroDivisionError:
                    unreadable.add(symbol)
            olds = sorted({old for _, old, _, _ in renames})
            for kind, row in self.actions(TYPES, symbols=olds) if olds else ():
                changes = [
                    (symbol, changed)
                    for symbol, old, cusip, changed in renames
                    if cusip in cusips_of(row) and old in map(row.get, SYMBOL_OF[kind])
                ]
                for symbol in {symbol for symbol, _ in changes}:
                    try:
                        day = date.fromisoformat(row["ex_date"])
                        before = any(one == symbol and day < changed for one, changed in changes)
                        if before and (symbol, kind, row["ex_date"]) not in known:
                            found[symbol] += _events(kind, row)
                            self.from_old_symbols += 1
                    except KeyError, TypeError, ValueError, ZeroDivisionError:
                        unreadable.add(symbol)
        result: dict[str, list[Event] | None] = {}
        for symbol, events in found.items():
            try:
                result[symbol] = None if symbol in unreadable else _one_a_day(events)
            except ValueError:
                result[symbol] = None
        return result

    def actions(
        self, types: Sequence[str], *, symbols: Sequence[str] = (), cusips: Sequence[str] = ()
    ) -> list[tuple[str, Json]]:
        """The items since 2016 as the source writes them, each with the name of its part."""
        if bool(symbols) == bool(cusips):
            raise ValueError("ask for symbols or for CUSIPs")
        params = {
            "symbols" if symbols else "cusips": ",".join(symbols or cusips),
            "types": ",".join(types),
            "start": str(FIRST_DAY),
            "end": str(self.clock().date() + AHEAD),
            "limit": 1000,
        }
        found = []
        for page in self._pages(ACTIONS, params):
            with _expected():
                for kind, rows in (page.get("corporate_actions") or {}).items():
                    found += [(kind, dict(row)) for row in rows]
        return found

    # --- Requests

    def _pages(self, path: str, params: Json) -> Iterator[Json]:
        """All pages. If one of them fails, the whole set does."""
        seen = set()
        token = None
        while True:
            page = self._get(path, params | ({"page_token": token} if token else {}))
            yield page
            token = page.get("next_page_token")
            if not token:
                return
            if not isinstance(token, str) or token in seen:
                raise SourceError("the pages do not end")
            seen.add(token)

    def _get(self, path: str, params: Json) -> Json:
        for wait in (*WAITS, None):
            if self.requests:
                self.sleep(SECONDS_BETWEEN)
            self.requests += 1
            try:
                response = self.http.get(path, params=params)
            except httpx.TimeoutException:
                raise SourceError("timeout") from None
            except httpx.HTTPError as error:
                raise SourceError(f"no connection ({type(error).__name__})") from None
            if response.status_code == 200:
                try:
                    page = response.json()
                except ValueError:
                    raise SourceError("not the expected content") from None
                if not isinstance(page, dict):
                    raise SourceError("not the expected content")
                return page
            if response.status_code != 429 or wait is None:
                break
            self.sleep(wait)
        text = f"status {response.status_code}"
        raise StoppedError(text) if response.status_code in (401, 403, 429) else SourceError(text)


class _expected:
    """Turns an answer of another shape into an error without its content."""

    def __enter__(self) -> None:
        return None

    def __exit__(self, kind: type[BaseException] | None, *_: object) -> None:
        if kind and issubclass(kind, AttributeError | KeyError | TypeError | ValueError):
            raise SourceError("not the expected content") from None


# The names of the symbol for each part of the answer.
SYMBOL_OF = {
    "cash_dividends": ("symbol",),
    "forward_splits": ("symbol",),
    "reverse_splits": ("new_symbol", "symbol"),
    "spin_offs": ("source_symbol",),
    "stock_dividends": ("symbol",),
}


def cusips_of(row: Json) -> set[str]:
    """The CUSIPs of the company that an item is about, as they were on its day."""
    return {str(row[name]) for name in ("cusip", "old_cusip", "source_cusip") if row.get(name)}


def _events(kind: str, row: Json) -> list[Event]:
    day = date.fromisoformat(row["ex_date"])
    if kind == "cash_dividends":
        amount, currency = _positive(row["rate"]), row.get("currency") or "USD"
        regular = row.get("special") is not True
        events = [Event("ex_dividend", day, amount, currency, regular)]
        if row.get("payable_date"):
            paid = date.fromisoformat(row["payable_date"])
            events.append(Event("dividend_pay", paid, amount, currency))
        return events
    if kind == "stock_dividends":  # 1.05 is one new share for 20 old ones
        return [Event("stock_dividend", day, _positive(row["rate"]), None)]
    if kind == "spin_offs":
        ratio = _positive(row["new_rate"]) / _positive(row["source_rate"])
        return [Event("spin_off", day, ratio, None)]
    return [Event("split", day, _positive(row["new_rate"]) / _positive(row["old_rate"]), None)]


def _positive(value: Any) -> float:
    number = float(value)
    if not (math.isfinite(number) and number > 0):
        raise ValueError
    return number


def _one_a_day(events: Sequence[Event]) -> list[Event]:
    """One event of a type for each day: dividends are added, the ratios of splits multiplied."""
    found: dict[tuple[str, date], list[Event]] = {}
    for event in events:
        found.setdefault((event.type, event.day), []).append(event)
    result = []
    for (kind, day), same in sorted(found.items()):
        amounts = sorted(event.amount for event in same)
        money = kind in ("ex_dividend", "dividend_pay")
        currencies = {event.currency for event in same}
        if len(currencies) > 1:
            raise ValueError("dividends in two currencies")
        result.append(
            Event(
                kind,
                day,
                math.fsum(amounts) if money else math.prod(amounts),
                currencies.pop(),
                any(event.regular for event in same),
            )
        )
    return result

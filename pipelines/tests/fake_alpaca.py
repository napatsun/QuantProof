"""A made-up Alpaca for the tests. No price, dividend or company in it is real."""

import json
import math
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import httpx2 as httpx

from pipelines.jobs._days import _closes
from pipelines.providers.alpaca import ACTIONS, CRYPTO_BARS, STOCK_BARS, Alpaca

NEW_YORK = ZoneInfo("America/New_York")
KEYS = "test-key-id", "test-key-secret"
OPENED = timedelta(hours=6, minutes=30)  # before the close of a normal day


@dataclass
class Stock:
    first: date
    level: float = 100.0
    dividends: dict[date, float] = field(default_factory=dict)  # as paid
    special: set[date] = field(default_factory=set)
    splits: dict[date, float] = field(default_factory=dict)
    spin_offs: dict[date, float] = field(default_factory=dict)  # part of the price that leaves
    unlisted: set[date] = field(default_factory=set)
    """Events that change the prices but are not in the list of events."""
    missing: set[date] = field(default_factory=set)
    changes: dict[date, dict[str, Any]] = field(default_factory=dict)
    """Other values in the bar of a day."""
    last: date | None = None
    cents: bool = False
    """Rounds all prices to cents."""


@dataclass
class Fake:
    now: datetime
    stocks: dict[str, Stock] = field(default_factory=dict)
    page_size: int = 5000
    pays_adjusted: bool = False
    """Writes dividends after later splits, instead of as they were paid."""
    broken: dict[str, int] = field(default_factory=dict)
    """A status for each request with this text in its address, for example a symbol."""
    broken_after: int | None = None
    """The number of good requests before every other one fails."""
    asked: list[httpx.Request] = field(default_factory=list)
    slept: list[float] = field(default_factory=list)

    def source(self) -> Alpaca:
        return Alpaca(
            KEYS,
            transport=httpx.MockTransport(self.answer),
            clock=lambda: self.now,
            sleep=self.slept.append,
        )

    def answer(self, request: httpx.Request) -> httpx.Response:
        self.asked.append(request)
        address = str(request.url.copy_with(query=None)) + " " + str(dict(request.url.params))
        for part, status in self.broken.items():
            if part in address:
                return httpx.Response(status, text="secret 123.45")
        if self.broken_after is not None and len(self.asked) > self.broken_after:
            return httpx.Response(500, text="secret 123.45")
        params = request.url.params
        path = request.url.path
        symbols = params["symbols"].split(",")
        if path == ACTIONS:
            content = self.actions(symbols)
            return httpx.Response(200, json={"corporate_actions": content, "next_page_token": None})
        assert path in (STOCK_BARS, CRYPTO_BARS)
        rows = [
            (symbol, bar)
            for symbol in sorted(symbols)
            for bar in self.bars(symbol, params["start"], params.get("adjustment"))
        ]
        begin = int(params.get("page_token", 0))
        page: dict[str, list[Any]] = {}
        for symbol, bar in rows[begin : begin + self.page_size]:
            page.setdefault(symbol, []).append(bar)
        after = begin + self.page_size
        token = str(after) if after < len(rows) else None
        return httpx.Response(200, text=json.dumps({"bars": page, "next_page_token": token}))

    def days(self, symbol: str, stock: Stock) -> list[tuple[date, bool]]:
        """The days with a bar, also today while it is not over (False)."""
        if "/" in symbol:
            count = (self.now.date() - stock.first).days + 1
            days = [stock.first + timedelta(days=n) for n in range(count)]
            return [(day, day < self.now.date()) for day in days]
        closes = _closes(self.now.date() + timedelta(days=7))
        opened = closes[closes - OPENED <= self.now]
        return [
            (day.date(), close <= self.now)
            for day, close in opened.items()
            if day.date() >= stock.first
        ]

    def close(self, symbol: str, stock: Stock, day: date) -> float:
        """After all splits up to now. It moves a little every day."""
        number = day.toordinal()
        wave = math.sin(number * (1 + len(symbol) / 7)) + math.sin(number / 9)
        price = stock.level * (1 + 0.01 * wave)
        for when, part in stock.spin_offs.items():
            price *= 1 - part if when <= day else 1
        return price

    def bars(self, symbol: str, start: str, adjustment: str | None) -> list[dict[str, Any]]:
        stock = self.stocks.get(symbol)
        if stock is None:
            return []
        days = [
            (day, over)
            for day, over in self.days(symbol, stock)
            if day not in stock.missing and (stock.last is None or day <= stock.last)
        ]
        today = self.now.date()
        factor = 1.0
        found = []
        for place in range(len(days) - 1, -1, -1):
            day, over = days[place]
            close = self.close(symbol, stock, day) * (1 if over else 1.07)
            pending = math.prod(ratio for when, ratio in stock.splits.items() if when > today)
            shown = close * pending * (factor if adjustment == "all" else 1)
            shown = round(shown, 2) if stock.cents else shown
            bar: dict[str, Any] = {
                "o": shown,
                "h": shown * 1.01,
                "l": shown * 0.99,
                "c": shown,
                "v": 1000,
            }
            zone = UTC if "/" in symbol else NEW_YORK
            moment = datetime(day.year, day.month, day.day, tzinfo=zone).astimezone(UTC)
            bar["t"] = moment.strftime("%Y-%m-%dT%H:%M:%SZ")
            if day >= date.fromisoformat(start):
                found.append(bar | stock.changes.get(day, {}))
            if place and day in stock.dividends:
                before = self.close(symbol, stock, days[place - 1][0]) * pending
                factor *= 1 - self.today(stock, day) / before
            if place and day in stock.spin_offs:
                factor *= 1 - stock.spin_offs[day]
        return found[::-1]

    def today(self, stock: Stock, day: date) -> float:
        """A dividend for one share of today."""
        today = self.now.date()
        later = [ratio for when, ratio in stock.splits.items() if day < when <= today]
        return stock.dividends[day] / math.prod(later)

    def actions(self, symbols: list[str]) -> dict[str, Any]:
        found: dict[str, Any] = {}
        for symbol in symbols:
            stock = self.stocks.get(symbol, Stock(self.now.date()))
            for day, amount in stock.dividends.items():
                if day not in stock.unlisted:
                    row = {
                        "symbol": symbol,
                        "ex_date": str(day),
                        "payable_date": str(day + timedelta(days=14)),
                        "rate": self.today(stock, day) if self.pays_adjusted else amount,
                        "special": day in stock.special,
                    }
                    found.setdefault("cash_dividends", []).append(row)
            for day, ratio in stock.splits.items():
                if day not in stock.unlisted:
                    kind = "forward_splits" if ratio > 1 else "reverse_splits"
                    rates = {"new_rate": ratio, "old_rate": 1}
                    if ratio < 1:
                        rates = {"new_rate": 1, "old_rate": round(1 / ratio)}
                    row = {"symbol": symbol, "ex_date": str(day), **rates}
                    found.setdefault(kind, []).append(row)
            for day in stock.spin_offs:
                row = {
                    "source_symbol": symbol,
                    "new_symbol": "NEWCO",
                    "ex_date": str(day),
                    "source_rate": 4,
                    "new_rate": 1,
                }
                found.setdefault("spin_offs", []).append(row)
        return found

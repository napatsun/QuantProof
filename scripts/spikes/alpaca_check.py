"""Throwaway check for issue #8: can the free Alpaca plan replace Yahoo for US prices?

    sp500    daily bars of the last completed session for the whole S&P 500
    history  first day, missing sessions, and renamed or delisted symbols
    adjust   raw, split and dividend adjusted prices around known splits
    actions  cash dividends and their ex-dates
    btc      first day of the daily BTC bars and the hour at which a day starts
    feed     compare the IEX volume of 5 symbols with the whole market (SIP)

Only GET requests to the market data host, never to a trading host. The keys are read from
.env and only ever sent as headers. Raw answers go to data/raw/, which git ignores. The
output contains counts, dates, symbols and ratios, never prices.
"""

import argparse
import csv
import json
import sys
import time
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from datetime import UTC, date, datetime, timedelta
from itertools import pairwise
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import exchange_calendars
import httpx2 as httpx
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "data/reference/sp500.csv"
RESULTS = ROOT / "data/raw/alpaca_spike"  # ignored by git

BASE_URL = "https://data.alpaca.markets"
STOCK_BARS = "/v2/stocks/bars"
CRYPTO_BARS = "/v1beta3/crypto/us/bars"
CORPORATE_ACTIONS = "/v1/corporate-actions"
ALLOWED_PATHS = {STOCK_BARS, CRYPTO_BARS, CORPORATE_ACTIONS}
KEY_NAMES = ("ALPACA_API_KEY_ID", "ALPACA_API_SECRET_KEY")

SECONDS_BETWEEN = 0.65  # at most 93 requests in any minute, the plan allows 200
MAX_LIMITED, MAX_WAIT = 3, 120.0
BATCH_SIZE = 100
SETTLE = timedelta(minutes=30)  # also longer than the 15 minutes that the free plan holds back

NEW_YORK = ZoneInfo("America/New_York")
EARLIEST = date(2010, 1, 1)  # before the documented start in 2016
HISTORY = ("AAPL", "MSFT", "JPM", "XOM", "KO", "GE", "NVDA", "TSLA", "BRK.B", "BF.B")
ETFS = ("SPY", "TLT", "GLD", "SLV")
RENAMED = {"META": date(2022, 6, 9)}  # the first day of the new symbol
DELISTED = ("TWTR", "ATVI", "SIVB")
SPLITS = {  # the first day after the split, and the new shares for each old one
    "AAPL": (date(2020, 8, 31), 4),
    "TSLA": (date(2022, 8, 25), 3),
    "NVDA": (date(2024, 6, 10), 10),
}
COMPARED = HISTORY[:5]  # IEX volume against SIP volume
PAYERS = ("AAPL", "KO", "JPM", "SPY", "TLT")
SMALLEST_DIVIDEND = 0.0005  # of the price: smaller steps are rounding
CRYPTO = "BTC/USD"

Json = dict[str, Any]
Bars = dict[str, list[Json]]


class StopRunError(Exception):
    """No more requests: the key was refused or the provider told us to stop."""


# --- Requests ---


class Client:
    def __init__(
        self,
        keys: tuple[str, str],
        transport: httpx.BaseTransport | None = None,
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.clock, self.sleep = clock, sleep
        self.requests = self.limited = 0
        self.last = 0.0
        self.http = httpx.Client(
            base_url=BASE_URL,
            headers={"APCA-API-KEY-ID": keys[0], "APCA-API-SECRET-KEY": keys[1]},
            timeout=60,
            follow_redirects=False,  # a redirect could send the keys to another host
            transport=transport,
        )

    def get(self, path: str, params: Json) -> Json:
        if path not in ALLOWED_PATHS:
            raise ValueError(f"{path} is not a market data path")
        while True:
            self.sleep(max(0.0, min(SECONDS_BETWEEN, self.last + SECONDS_BETWEEN - self.clock())))
            self.last = self.clock()
            self.requests += 1
            try:
                response = self.http.get(path, params=params)
            except httpx.HTTPError as error:
                raise StopRunError(f"no answer: {type(error).__name__}") from None
            if response.status_code == 429:
                self._wait(response.headers)
                continue
            if response.status_code != 200:  # the body could repeat the request, so do not show it
                raise StopRunError(f"status {response.status_code} from {path}")
            data: Json = response.json()
            return data

    def _wait(self, headers: httpx.Headers) -> None:
        self.limited += 1
        seconds = wait_seconds(headers, self.clock())
        if self.limited > MAX_LIMITED or seconds > MAX_WAIT:
            raise StopRunError("rate limited")
        print(f"rate limited: waiting {seconds:.0f} seconds", flush=True)
        self.sleep(seconds)

    def pages(self, path: str, params: Json) -> Iterable[Json]:
        token = None
        while True:
            page = self.get(path, params | ({"page_token": token} if token else {}))
            yield page
            token = page.get("next_page_token")
            if not token:
                return


def wait_seconds(headers: httpx.Headers, now: float) -> float:
    """How long the provider asks us to wait. One minute when it does not say."""
    try:
        if "retry-after" in headers:
            return max(1.0, float(headers["retry-after"]))
        return max(1.0, float(headers["x-ratelimit-reset"]) - now + 1)
    except KeyError, ValueError:
        return 60.0


def fetch_bars(
    client: Client,
    symbols: Sequence[str],
    start: date,
    end: datetime,
    path: str = STOCK_BARS,
    **options: str,
) -> Bars:
    bars: Bars = {symbol: [] for symbol in symbols}
    for first in range(0, len(symbols), BATCH_SIZE):
        params = {
            "symbols": ",".join(symbols[first : first + BATCH_SIZE]),
            "timeframe": "1Day",
            "start": str(start),
            "end": end.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "limit": 10_000,
        }
        for page in client.pages(path, params | options):
            for symbol, found in (page.get("bars") or {}).items():
                bars.setdefault(symbol, []).extend(found)
    return bars


def save(name: str, data: object) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(data))


# --- Checks ---


def last_completed_session(now: datetime) -> date:
    closes = exchange_calendars.get_calendar("XNYS").closes
    done: date = closes[closes + SETTLE <= now].index[-1].date()
    return done


def sessions_between(first: date, last: date) -> list[date]:
    calendar = exchange_calendars.get_calendar("XNYS", start=str(EARLIEST))
    return [day.date() for day in calendar.sessions_in_range(str(first), str(last))]


def end_of(day: date) -> datetime:
    return datetime(day.year, day.month, day.day, 23, 59, 59, tzinfo=NEW_YORK)


def newest_allowed(session: date, now: datetime) -> datetime:
    """The end of the session, but outside the last 15 minutes that the free plan refuses."""
    return min(end_of(session), now - timedelta(minutes=20))


def read_symbols(path: Path, day: date) -> list[str]:
    with path.open(encoding="utf-8", newline="") as file:
        return [
            row["symbol"]
            for row in csv.DictReader(file)
            if row["valid_from"] <= str(day)
            and (not row["valid_to"] or str(day) <= row["valid_to"])
        ]


def stamp(bar: Json) -> datetime:
    return datetime.fromisoformat(bar["t"])


def new_york_day(bar: Json) -> date:
    return stamp(bar).astimezone(NEW_YORK).date()


def bar_problem(bars: Iterable[Json], session: date) -> str | None:
    found = [bar for bar in bars if new_york_day(bar) == session]
    if not found:
        return "no bar for the session"
    bar = found[-1]
    prices = [bar.get(name) for name in ("o", "h", "l", "c")]
    if not all(isinstance(price, int | float) and price > 0 for price in prices):
        return "a price is missing, zero or negative"
    return "high is below low" if bar["h"] < bar["l"] else None


def coverage(bars: Sequence[Json], last: date) -> Json:
    """First and last day, and the sessions between the first day and `last` without a bar."""
    if not bars:
        return {"bars": 0}
    days = {new_york_day(bar) for bar in bars}
    expected = sessions_between(min(days), last)
    missing = [str(day) for day in expected if day not in days]
    return {
        "bars": len(bars),
        "first": str(min(days)),
        "last": str(max(days)),
        "missing": len(missing),
        "missing_days": missing[:10],
        "not_a_session": len(days - set(expected)),
    }


def factor_change(adjusted: Sequence[Json], raw: Sequence[Json], day: date) -> float | None:
    """How much raw / adjusted falls on the given day: 4 for a 4-for-1 split, 1 for no change."""
    ratios = {}
    other = {new_york_day(bar): bar["c"] for bar in adjusted}
    for bar in raw:
        if new_york_day(bar) in other:
            ratios[new_york_day(bar)] = bar["c"] / other[new_york_day(bar)]
    before = [ratios[key] for key in sorted(ratios) if key < day]
    after = [ratios[key] for key in sorted(ratios) if key >= day]
    return before[-1] / after[0] if before and after else None


def adjustment_days(adjusted: Sequence[Json], raw: Sequence[Json]) -> set[str]:
    """The days on which raw / adjusted falls, which should be the ex-dates."""
    other = {new_york_day(bar): bar["c"] for bar in adjusted}
    ratios = [
        (new_york_day(bar), bar["c"] / other[new_york_day(bar)])
        for bar in raw
        if new_york_day(bar) in other
    ]
    return {
        str(day)
        for (_, before), (day, after) in pairwise(ratios)
        if before / after - 1 > SMALLEST_DIVIDEND
    }


def day_starts(bars: Iterable[Json]) -> dict[str, int]:
    """The UTC times at which daily bars start. Two of them mean a zone with summer time."""
    return dict(Counter(stamp(bar).astimezone(UTC).strftime("%H:%M") for bar in bars))


def calendar_gaps(bars: Sequence[Json]) -> int:
    days = {stamp(bar).astimezone(UTC).date() for bar in bars}
    return (max(days) - min(days)).days + 1 - len(days) if days else 0


# --- Commands ---


def sp500(client: Client, feed: str, now: datetime) -> Json:
    session = last_completed_session(now)
    symbols = read_symbols(REFERENCE, session)
    began, before = time.monotonic(), client.requests
    bars = fetch_bars(client, symbols, session, newest_allowed(session, now), feed=feed)
    seconds = round(time.monotonic() - began, 1)
    save(f"sp500_{feed}", bars)
    problems = {symbol: bar_problem(bars[symbol], session) for symbol in symbols}
    missing = {symbol: why for symbol, why in problems.items() if why}
    return {
        "session": str(session),
        "total": len(symbols),
        "complete": len(symbols) - len(missing),
        "missing": missing,
        "requests": client.requests - before,
        "seconds": seconds,
    }


def history(client: Client, feed: str, now: datetime) -> Json:
    session = last_completed_session(now)
    end = newest_allowed(session, now)
    result: Json = {}
    for symbol in (*HISTORY, *ETFS, *RENAMED, *DELISTED):
        bars = fetch_bars(client, [symbol], EARLIEST, end, feed=feed)[symbol]
        save(f"history_{feed}_{symbol}", bars)
        last = max(map(new_york_day, bars)) if symbol in DELISTED and bars else session
        result[symbol] = coverage(bars, last)
    for symbol, renamed in RENAMED.items():
        unmapped = fetch_bars(client, [symbol], EARLIEST, end, feed=feed, asof="-")[symbol]
        bars = json.loads((RESULTS / f"history_{feed}_{symbol}.json").read_text())
        result[symbol]["bars_before_rename"] = sum(new_york_day(bar) < renamed for bar in bars)
        result[symbol]["without_mapping"] = coverage(unmapped, session)
    return result


def adjust(client: Client, feed: str, now: datetime) -> Json:
    result: Json = {}
    for symbol, (day, factor) in SPLITS.items():
        start, end = day - timedelta(days=10), end_of(day + timedelta(days=10))
        kinds = {
            kind: fetch_bars(client, [symbol], start, end, feed=feed, adjustment=kind)[symbol]
            for kind in ("raw", "split", "dividend", "all")
        }
        save(f"adjust_{feed}_{symbol}", kinds)
        changes = {
            kind: factor_change(kinds[kind], kinds["raw"], day)
            for kind in ("split", "dividend", "all")
        }
        result[symbol] = {
            "split_day": str(day),
            "expected": factor,
            "measured": {kind: change and round(change, 3) for kind, change in changes.items()},
            "dividend_adjusted_differs": any(
                a["c"] != b["c"] for a, b in zip(kinds["dividend"], kinds["raw"], strict=False)
            ),
        }
    return result


def actions(client: Client, feed: str, now: datetime) -> Json:
    today = now.date()
    params = {
        "symbols": ",".join(PAYERS),
        "types": "cash_dividend",
        "start": str(EARLIEST),
        "end": str(today + timedelta(days=90)),
        "limit": 1000,
    }
    found: list[Json] = []
    for page in client.pages(CORPORATE_ACTIONS, params):
        found += (page.get("corporate_actions") or {}).get("cash_dividends") or []
    save("actions", found)
    session = last_completed_session(now)
    end = newest_allowed(session, now)
    prices = {
        kind: fetch_bars(client, PAYERS, EARLIEST, end, feed=feed, adjustment=kind)
        for kind in ("raw", "dividend")
    }
    save(f"actions_prices_{feed}", prices)
    result: Json = {}
    for symbol in PAYERS:
        rows = [row for row in found if row["symbol"] == symbol]
        days = sorted(row["ex_date"] for row in rows if row.get("ex_date"))
        steps = adjustment_days(prices["dividend"][symbol], prices["raw"][symbol])
        result[symbol] = {
            "dividends": len(rows),
            "with_ex_date": len(days),
            "with_rate": sum(row.get("rate") is not None for row in rows),
            "first": days[0] if days else None,
            "last": days[-1] if days else None,
            "upcoming": sum(day > str(today) for day in days),
            "adjusted_without_a_dividend": sorted(steps - set(days)),
            "dividend_without_adjustment": sorted(
                {day for day in days if day <= str(session)} - steps
            ),
        }
    return result


def btc(client: Client, feed: str, now: datetime) -> Json:
    end = now - timedelta(minutes=20)
    bars = fetch_bars(client, [CRYPTO], EARLIEST, end, path=CRYPTO_BARS)[CRYPTO]
    save("btc", bars)
    if not bars:
        return {"bars": 0}
    return {
        "bars": len(bars),
        "first": bars[0]["t"],
        "last": bars[-1]["t"],
        "missing_days": calendar_gaps(bars),
        "day_starts_utc": day_starts(bars),
        "days_without_volume": sum(bar["v"] == 0 for bar in bars),
    }


def feed_share(client: Client, feed: str, now: datetime) -> Json:
    """IEX volume as a share of the whole market, over the last month."""
    session = last_completed_session(now)
    start, end = session - timedelta(days=30), newest_allowed(session, now)
    result: Json = {}
    totals = {}
    for name in ("sip", "iex"):
        bars = fetch_bars(client, COMPARED, start, end, feed=name)
        save(f"feed_{name}", bars)
        totals[name] = {symbol: sum(bar["v"] for bar in found) for symbol, found in bars.items()}
    for symbol in COMPARED:
        whole = totals["sip"][symbol]
        result[symbol] = f"{100 * totals['iex'][symbol] / whole:.1f}%" if whole else "no volume"
    return result


COMMANDS: dict[str, Callable[[Client, str, datetime], Json]] = {
    "sp500": sp500,
    "history": history,
    "adjust": adjust,
    "actions": actions,
    "btc": btc,
    "feed": feed_share,
}


def load_keys(path: Path) -> tuple[str, str] | None:
    values = dotenv_values(path)
    first, second = ((values.get(name) or "").strip() for name in KEY_NAMES)
    for name, value in zip(KEY_NAMES, (first, second), strict=True):
        print(f"{name}: {'set' if value else 'empty'}")
    return (first, second) if first and second else None


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("commands", nargs="+", choices=COMMANDS)
    # SIP is free when it is older than 15 minutes, see docs/decisions/0004.
    parser.add_argument("--feed", choices=("iex", "sip"), default="sip")
    args = parser.parse_args()
    keys = load_keys(ROOT / ".env")
    if not keys:
        return 1
    client, now = Client(keys), datetime.now(UTC)
    try:
        for name in args.commands:
            result = COMMANDS[name](client, args.feed, now)
            save(f"summary_{name}_{args.feed}", result)
            print(f"{name} ({args.feed}):", json.dumps(result, indent=2))
    except StopRunError as error:
        print(f"stopped: {error}")
        return 1
    finally:
        print(f"requests: {client.requests}, rate limited: {client.limited}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

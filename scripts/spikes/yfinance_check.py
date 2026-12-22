"""Throwaway check for issue #4: is yfinance complete enough for the S&P 500 and SET50?

    run     fetch prices and record one result for the last completed US session
    status  show the progress towards 5 trading days in a row
    set50   count which SET50 symbols have a price, P/E, dividend and ex-dividend date

Prices are only held in memory. Files and output contain counts and symbols, never values.
"""

import argparse
import csv
import json
import logging
import math
import sys
import threading
import time
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import exchange_calendars
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "data/reference"
RESULTS = ROOT / "data/raw/yfinance_spike"  # ignored by git

US, TH = "XNYS", "XBKK"
NEW_YORK, BANGKOK = ZoneInfo("America/New_York"), ZoneInfo("Asia/Bangkok")
SETTLE = timedelta(minutes=30)  # closing auctions are published a few minutes after the close

# Spec 03, sections 3.2 to 3.4
BATCH_SIZE, BATCH_PAUSE = 50, 2.0
BACKOFF = (30.0, 120.0, 600.0)
HISTORY_YEARS, DAILY_DAYS = 10, 7
PRICE_COLUMNS = ["Open", "High", "Low", "Close", "Adj Close"]

# Spec 13, phase 0
TARGET_PERCENT, TARGET_DAYS = 98, 5

RATE = "^IRX"  # an interest rate: zero and negative values are valid
CRYPTO = "BTC-USD"  # trades every day, cut at 00:00 UTC
AROUND_THE_CLOCK = ("THB=X", "GC=F", "SI=F")  # the trading day ends at 17:00 in New York
EXTRAS = (RATE, *AROUND_THE_CLOCK, "^VIX", "^GSPC", "SPY", "TLT", CRYPTO)

DIVIDEND_WINDOW = timedelta(days=400)  # one year, plus room for a payment that moves

Record = dict[str, Any]


# ---------- Sessions ----------


def last_completed_session(exchange: str, now: datetime) -> date:
    closes = exchange_calendars.get_calendar(exchange).closes
    done: date = closes[closes + SETTLE <= now].index[-1].date()
    return done


def expected_extra_date(symbol: str, now: datetime) -> date:
    """The newest date for which the bar of this symbol is certainly finished."""
    if symbol == CRYPTO:
        return now.astimezone(UTC).date() - timedelta(days=1)
    session = last_completed_session(US, now)
    if symbol in AROUND_THE_CLOCK:
        end = datetime(session.year, session.month, session.day, 17, tzinfo=NEW_YORK)
        if now < end + SETTLE:
            return sessions_between(US, session - timedelta(days=10), session)[-2]
    return session


def sessions_between(exchange: str, first: date, last: date) -> list[date]:
    calendar = exchange_calendars.get_calendar(exchange)
    return [day.date() for day in calendar.sessions_in_range(str(first), str(last))]


def next_session(exchange: str, after: date) -> tuple[date, datetime]:
    """The session after the given one, and when its result can be checked."""
    calendar = exchange_calendars.get_calendar(exchange)
    session = calendar.next_session(str(after))
    return session.date(), (calendar.session_close(session) + SETTLE).to_pydatetime()


# ---------- Completeness ----------


def bar_problem(bars: pd.DataFrame | None, session: date, *, is_rate: bool = False) -> str | None:
    """Why the symbol has no valid bar for the session, or None if it has one."""
    if bars is None or bars.empty:
        return "no data returned"
    dates = [stamp.date() for stamp in bars.index]
    if session not in dates:
        older = [day for day in dates if day < session]
        return f"no bar for the session (last bar {max(older)})" if older else "no bar"
    bar = bars[[day == session for day in dates]].iloc[-1]
    if bar[PRICE_COLUMNS].isna().any():
        return "a price is missing"
    if not is_rate and (bar[PRICE_COLUMNS] <= 0).any():
        return "price is zero or negative"
    if bar["High"] < bar["Low"]:
        return "high is below low"
    return None


def is_suspicious(bars: pd.DataFrame, session: date) -> bool:
    """The rules in spec 03, section 3.4, that keep the bar but flag it."""
    bars = bars[[stamp.date() <= session for stamp in bars.index]].dropna(subset=PRICE_COLUMNS)
    bar = bars.iloc[-1]
    low, high = bar["Low"] * 0.995, bar["High"] * 1.005
    if not (low <= bar["Open"] <= high and low <= bar["Close"] <= high):
        return True
    if len(bars) < 2 or bar.get("Stock Splits", 0) != 0:
        return False
    return bool(abs(bar["Close"] / bars["Close"].iloc[-2] - 1) > 0.5)


def percent(part: int, total: int) -> float:
    """Rounded down, so that 97.999 is never shown as 98."""
    return math.floor(10_000 * part / total) / 100 if total else 0.0


def reaches_target(part: int, total: int) -> bool:
    return total > 0 and 100 * part >= TARGET_PERCENT * total


# ---------- Fetching ----------


class RateLimitedError(Exception):
    """The source refused a request because there were too many."""


class Fetcher:
    """Fetches in batches and backs off when limited. After the last wait it stops for good."""

    def __init__(self, sleep: Callable[[float], None] = time.sleep, workers: int = 8) -> None:
        self.sleep = sleep
        self.workers = workers
        self.waits = list(BACKOFF)
        self.rate_limits = 0
        self.gave_up = False
        self.started = False

    def fetch[T](
        self, symbols: Sequence[str], fetch_one: Callable[[str], T]
    ) -> tuple[dict[str, T], dict[str, str]]:
        """Return what was found and, for the other symbols, the reason."""
        found: dict[str, T] = {}
        failed: dict[str, str] = {}
        for start in range(0, len(symbols), BATCH_SIZE):
            pending = list(symbols[start : start + BATCH_SIZE])
            if self.started and not self.gave_up:
                self.sleep(BATCH_PAUSE)
            self.started = True
            while pending and not self.gave_up:
                pending = self._batch(pending, fetch_one, found, failed)
                if pending:
                    self._back_off()
            failed.update(dict.fromkeys(pending, "rate limited"))
        return found, failed

    def _back_off(self) -> None:
        self.rate_limits += 1
        if not self.waits:
            self.gave_up = True
            return
        wait = self.waits.pop(0)
        print(f"rate limited: waiting {wait:.0f} seconds", flush=True)
        self.sleep(wait)

    def _batch[T](
        self,
        symbols: list[str],
        fetch_one: Callable[[str], T],
        found: dict[str, T],
        failed: dict[str, str],
    ) -> list[str]:
        """Fetch one batch and return the symbols that were rate limited."""
        limited = threading.Event()

        def attempt(symbol: str) -> tuple[T | None, str | None]:
            if limited.is_set():  # more requests would only make the limit last longer
                return None, "limited"
            try:
                return fetch_one(symbol), None
            except RateLimitedError:
                limited.set()
                return None, "limited"
            except Exception as error:
                # Only the type: the message could contain anything.
                return None, f"error: {type(error).__name__}"

        with ThreadPoolExecutor(self.workers) as pool:
            results = list(pool.map(attempt, symbols))
        again = []
        for symbol, (value, problem) in zip(symbols, results, strict=True):
            if problem == "limited":
                again.append(symbol)
            elif problem:
                failed[symbol] = problem
            else:
                found[symbol] = value  # type: ignore[assignment]
        return again


def load_yfinance() -> Any:
    try:
        import yfinance
    except ModuleNotFoundError:
        sys.exit("yfinance is not installed. Run this script with: uv run --group yfinance ...")
    yfinance.config.debug.hide_exceptions = False  # we need the reason for every symbol
    logging.getLogger("yfinance").setLevel(logging.CRITICAL)
    return yfinance


def history(yfinance: Any, symbol: str, start: date, last: date) -> pd.DataFrame:
    try:
        return yfinance.Ticker(symbol).history(
            start=str(start), end=str(last + timedelta(days=1)), auto_adjust=False, actions=True
        )
    except yfinance.exceptions.YFRateLimitError as error:
        raise RateLimitedError from error


# ---------- Symbol lists ----------


def read_list(path: Path, day: date) -> list[str]:
    """The symbols in a reference list that are valid on the given day."""
    with path.open(encoding="utf-8", newline="") as file:
        return [
            row["symbol"]
            for row in csv.DictReader(file)
            if row["valid_from"] <= str(day)
            and (not row["valid_to"] or str(day) <= row["valid_to"])
        ]


def yahoo_us(symbol: str) -> str:
    return symbol.replace(".", "-")


def yahoo_th(symbol: str) -> str:
    return f"{symbol}.BK"


# ---------- Recorded results ----------


def load_runs(path: Path) -> list[Record]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines()]


def counted_runs(runs: Iterable[Record]) -> dict[str, Record]:
    """The first finished run of each US session. Later runs never replace it."""
    counted: dict[str, Record] = {}
    for run in runs:
        if run["status"] != "interrupted":
            counted.setdefault(run["session"], run)
    return counted


def is_pass(run: Record) -> bool:
    return reaches_target(run["us"]["complete"], run["us"]["total"])


def day_results(runs: Iterable[Record], latest: date) -> list[tuple[date, str]]:
    """Every US session from the first result to the latest completed session."""
    counted = counted_runs(runs)
    if not counted:
        return []
    first = date.fromisoformat(min(counted))
    results = []
    for session in sessions_between(US, first, latest):
        run = counted.get(str(session))
        if run:
            results.append((session, "pass" if is_pass(run) else "fail"))
        else:  # the latest session can still be checked, an older one cannot
            results.append((session, "to do" if session == latest else "missed"))
    return results


def streaks(results: Iterable[tuple[date, str]]) -> tuple[int, int]:
    """The current and the longest number of passed sessions in a row."""
    current = longest = 0
    for _, result in results:
        if result != "to do":
            current = current + 1 if result == "pass" else 0
        longest = max(longest, current)
    return current, longest


# ---------- SET50 fundamentals ----------


def number(value: object) -> float | None:
    if isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value):
        return float(value)
    return None


def pe_state(info: Record) -> str:
    ratio, earnings = number(info.get("trailingPE")), number(info.get("trailingEps"))
    if earnings is not None and earnings <= 0:
        return "not applicable"
    return "data" if ratio is not None and ratio > 0 else "no data"


def dividend_state(info: Record, paid_on: list[date], today: date) -> str:
    """Only an explicit zero from the source means "pays none". A missing value stays unknown."""
    if any(today - DIVIDEND_WINDOW <= day <= today for day in paid_on):
        return "data"
    rates = [number(info.get(key)) for key in ("dividendRate", "trailingAnnualDividendRate")]
    known = [rate for rate in rates if rate is not None]
    return "not applicable" if known and not any(known) else "no data"


def ex_date_state(info: Record, dividend: str, today: date) -> str:
    if dividend == "not applicable":
        return "not applicable"
    stamp = number(info.get("exDividendDate"))
    if stamp is None:
        return "no data"
    recent = datetime.fromtimestamp(stamp, UTC).date() >= today - DIVIDEND_WINDOW
    return "data" if recent else "no data"


# ---------- Commands ----------


def measure(
    bars: dict[str, pd.DataFrame], failed: dict[str, str], sessions: dict[str, date]
) -> Record:
    missing = {}
    flagged = []
    for symbol, session in sessions.items():
        found = bars.get(symbol)
        problem = failed.get(symbol) or bar_problem(found, session, is_rate=symbol == RATE)
        if problem:
            missing[symbol] = problem
        elif found is not None and symbol != RATE and is_suspicious(found, session):
            flagged.append(symbol)
    complete = len(sessions) - len(missing)
    return {
        "total": len(sessions),
        "complete": complete,
        "percent": percent(complete, len(sessions)),
        "missing": missing,
        "flagged": flagged,
    }


def print_group(title: str, group: Record) -> None:
    print(f"{title}: {group['complete']}/{group['total']} = {group['percent']:.2f}%")
    for symbol, reason in group["missing"].items():
        print(f"  missing {symbol}: {reason}")
    if group["flagged"]:
        print(f"  kept but flagged (spec 03, 3.4): {', '.join(group['flagged'])}")


def run(only: list[str] | None, again: bool) -> int:
    now = datetime.now(UTC)
    path = RESULTS / "runs.jsonl"
    session, th_session = last_completed_session(US, now), last_completed_session(TH, now)
    recorded = counted_runs(load_runs(path))
    if str(session) in recorded and not only and not again:
        print(f"US session {session} already has its result. Nothing was fetched.")
        return status()

    yfinance = load_yfinance()
    years = HISTORY_YEARS if not recorded else 0
    if only:
        groups = {"us": {symbol: session for symbol in only}}
    else:
        us = {yahoo_us(symbol): session for symbol in read_list(REFERENCE / "sp500.csv", session)}
        set50 = {
            yahoo_th(symbol): th_session
            for symbol in read_list(REFERENCE / "set50.csv", th_session)
        }
        if not set50:
            print(f"set50.csv has no list for {th_session}: add the new one. SET50 is skipped.")
        extras = {symbol: expected_extra_date(symbol, now) for symbol in EXTRAS}
        groups = {"us": us, "set50": set50, "extras": extras}

    def first_day(last: date) -> date:
        return last - (timedelta(days=round(years * 365.25)) if years else timedelta(DAILY_DAYS))

    record: Record = {
        "run_at": now.isoformat(timespec="seconds"),
        "session": str(session),
        "th_session": str(th_session),
        "history": f"{years} years" if years else f"{DAILY_DAYS} days",
        "status": "interrupted",
    }
    print(f"US session {session}, Thai session {th_session}, history: {record['history']}")
    fetcher = Fetcher()
    began = time.monotonic()
    try:
        for name, sessions in groups.items():

            def fetch_one(symbol: str, sessions: dict[str, date] = sessions) -> pd.DataFrame:
                last = sessions[symbol]
                return history(yfinance, symbol, first_day(last), last)

            bars, failed = fetcher.fetch(list(sessions), fetch_one)
            record[name] = measure(bars, failed, sessions)
            if years:  # younger companies cannot have the whole period
                record[name]["whole_history"] = sum(
                    not frame.empty
                    and frame.index[0].date() <= first_day(sessions[symbol]) + timedelta(days=10)
                    for symbol, frame in bars.items()
                )
        record["status"] = "partial" if fetcher.gave_up else "complete"
    finally:
        record["rate_limits"] = fetcher.rate_limits
        record["duration_seconds"] = round(time.monotonic() - began)
        if not only:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a") as file:
                file.write(json.dumps(record) + "\n")

    titles = {"us": "S&P 500", "set50": "SET50", "extras": "Others (for information)"}
    for name in groups:
        print_group(titles[name], record[name])
        if years:
            print(f"  with the whole {years} years: {record[name]['whole_history']}")
    print(f"status: {record['status']}, times rate limited: {record['rate_limits']}")
    print(f"duration: {record['duration_seconds']} seconds")
    if only:
        print("This was a trial with chosen symbols. Nothing was recorded.")
        return 0
    print()
    return status()


def status() -> int:
    runs = load_runs(RESULTS / "runs.jsonl")
    latest = last_completed_session(US, datetime.now(UTC))
    results = day_results(runs, latest)
    counted = counted_runs(runs)
    for session, result in results:
        line = f"{session}  {result:6}"
        if entry := counted.get(str(session)):
            us = entry["us"]
            line += f"  {us['complete']}/{us['total']} = {us['percent']:.2f}%  {entry['status']}"
        repeats = sum(entry["session"] == str(session) for entry in runs) - (entry is not None)
        print(line + (f"  (+{repeats} runs that do not count)" if repeats else ""))
    current, longest = streaks(results)
    print(f"In a row at >= {TARGET_PERCENT}%: {min(current, TARGET_DAYS)} of {TARGET_DAYS}")
    if longest >= TARGET_DAYS:
        print("Done: the target has been reached.")
        return 0
    if str(latest) in counted:
        session, ready = next_session(US, latest)
        print(
            f"Next: US session {session}, from {ready.astimezone(BANGKOK):%a %d %b %H:%M} Bangkok"
        )
    else:
        _, ready = next_session(US, latest)
        print(f"Next: US session {latest}, now, before {ready.astimezone(BANGKOK):%a %d %b %H:%M}")
    return 0


def set50_table(only: list[str] | None) -> int:
    yfinance = load_yfinance()
    session = last_completed_session(TH, datetime.now(UTC))
    symbols = only or [yahoo_th(symbol) for symbol in read_list(REFERENCE / "set50.csv", session)]
    reasons: dict[str, str] = {}

    def fetch_one(symbol: str) -> dict[str, str]:
        time.sleep(0.5)
        bars = history(yfinance, symbol, session - 2 * DIVIDEND_WINDOW, session)
        try:
            info = yfinance.Ticker(symbol).info
        except yfinance.exceptions.YFRateLimitError as error:
            raise RateLimitedError from error
        problem = bar_problem(bars, session)
        if problem:
            reasons[symbol] = problem
        paid = bars["Dividends"] if "Dividends" in bars else pd.Series(dtype=float)
        dividend = dividend_state(info, [stamp.date() for stamp in paid[paid > 0].index], session)
        return {
            "price": "no data" if problem else "data",
            "P/E": pe_state(info),
            "dividend": dividend,
            "ex-dividend date": ex_date_state(info, dividend, session),
        }

    fetcher = Fetcher(workers=1)
    found, failed = fetcher.fetch(symbols, fetch_one)
    table: Record = {}
    for field in ("price", "P/E", "dividend", "ex-dividend date"):
        states: dict[str, list[str]] = {"data": [], "not applicable": [], "no data": list(failed)}
        for symbol, result in found.items():
            states[result[field]].append(symbol)
        table[field] = states

    print(f"SET50, Thai session {session}, {len(symbols)} symbols")
    for field, states in table.items():
        have, none, unknown = (len(names) for names in states.values())
        print(
            f"{field:16}  data {have} ({percent(have, len(symbols)):.2f}%)"
            f"  not applicable {none}  no data {unknown}"
            f"  | of the applicable ones {percent(have, have + unknown):.2f}%"
        )
        for state in ("not applicable", "no data"):
            if states[state]:
                print(f"  {state}: {', '.join(sorted(states[state]))}")
    for symbol, reason in (reasons | failed).items():
        print(f"  {symbol}: {reason}")
    print(f"times rate limited: {fetcher.rate_limits}")
    if not only:
        RESULTS.mkdir(parents=True, exist_ok=True)
        summary: Record = {"th_session": str(session), "problems": reasons | failed, "table": table}
        (RESULTS / f"set50-{session}.json").write_text(json.dumps(summary, indent=2) + "\n")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="yfinance completeness check (issue #4)")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "set50"):
        command = commands.add_parser(name)
        command.add_argument(
            "--symbols", nargs="+", help="a trial with Yahoo symbols, not recorded"
        )
    commands.choices["run"].add_argument(
        "--again", action="store_true", help="repeat a session; the first result still counts"
    )
    commands.add_parser("status")
    arguments = parser.parse_args()
    if arguments.command == "run":
        return run(arguments.symbols, arguments.again)
    return status() if arguments.command == "status" else set50_table(arguments.symbols)


if __name__ == "__main__":
    sys.exit(main())

"""Prices, dividends and splits of US stocks and funds, and the coin (spec 03, section 3).

A symbol is saved completely or not at all: both kinds of prices and all events. So the prices in
the database never know of a split that the events do not have.
"""

import math
from collections.abc import Callable, Container, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from itertools import batched, groupby
from typing import Any

from app.db.write import merge, stage, upsert
from sqlalchemy import Connection, text

from pipelines.jobs import _price_gaps as gaps
from pipelines.jobs._bars import COLUMNS, KEY, clean, flags
from pipelines.jobs._days import finished_sessions, last_finished_day
from pipelines.jobs._dividend_gaps import find_gaps
from pipelines.jobs._report import Report
from pipelines.jobs._runs import FAILED, PARTIAL, JobError, Run, recorded
from pipelines.providers._http import SourceError
from pipelines.providers.alpaca import (
    ALL,
    FIRST_CRYPTO_DAY,
    FIRST_DAY,
    NAME,
    SPLIT,
    Alpaca,
    Bar,
    Event,
    Json,
    StoppedError,
)

JOB, COIN_JOB = "prices", "btc"
COIN = "BTC/USD"

OVERLAP = timedelta(days=7)
SAME = 0.0001  # a larger change of `adj_close` is a new split, dividend or spin-off
REBASED = 0.01  # a larger change of `close` is a split
ENOUGH = 0.9
MANY, FEW = 100, 25  # symbols in one request: for a few days, and for the whole history

HELD = ("NOT_READ", "NOT_ASKED", "EVENTS_NOT_READ", "HISTORY_SHORTER", "SPLIT_NOT_LISTED")
"""The symbol keeps everything it had."""

CHANGES_PRICES = ("ex_dividend", "split", "spin_off", "stock_dividend")
CHANGES_SHARES = ("split", "stock_dividend")
EVENT_COLUMNS = ["instrument_id", "type", "event_date", "amount", "currency", "source"]
GAP_COLUMNS = ["instrument_id", "kind", "gap_start", "gap_end", "missing_count", "source"]

TARGETS = """
    SELECT i.id, i.symbol, p.last,
      i.asset_class <> 'equity' OR EXISTS (
        SELECT 1 FROM universe_members m WHERE m.instrument_id = i.id
          AND m.universe_code = 'SP500' AND m.valid_from <= :last
          AND (m.valid_to IS NULL OR m.valid_to >= :last)) AS expected
    FROM instruments i LEFT JOIN (
      SELECT instrument_id, max(date) AS last FROM prices_daily GROUP BY 1
    ) p ON p.instrument_id = i.id
    WHERE i.market = 'US' AND i.calendar = 'XNYS' AND NOT i.is_demo
    ORDER BY p.last, i.symbol
"""

type Read = tuple[dict[str, dict[date, Json]], dict[str, dict[date, Json]]]
type Key = tuple[str, date]


@dataclass
class Target:
    id: int
    symbol: str
    last: date | None
    expected: bool
    """An instrument that left the index is still read, but nothing is wrong without a new bar."""
    events: list[Event] = field(default_factory=list)
    stored: dict[Key, float] = field(default_factory=dict)


class _Prices:
    def __init__(
        self,
        connection: Connection,
        source: Alpaca,
        now: datetime,
        run: Run,
        retry_missing: bool,
    ) -> None:
        self.connection, self.source, self.run = connection, source, run
        self.now, self.retry_missing = now, retry_missing
        self.today = now.date()
        sessions = finished_sessions(now)
        self.sessions, self.last = sessions, sessions[-1]
        self.days = frozenset(sessions)
        self.report = Report(run)
        self.stopped: str | None = None
        self.changed = self.histories = self.asked_again = self.filled = 0
        self.current: list[Target] = []
        """Their newest days are saved, and the old prices are still right."""

    def work(self) -> None:
        targets = [
            Target(row.id, row.symbol, row.last, row.expected)
            for row in self.connection.execute(text(TARGETS), {"last": self.last})
        ]
        if not targets:
            raise JobError("there are no instruments: run `qts ingest reference` first")
        ready = [
            target
            for group in batched(targets, MANY, strict=False)
            for target in self._events(group)
        ]
        again = [target for target in ready if target.last is None]
        known = [target for target in ready if target.last is not None]
        for _, same_day in groupby(known, key=lambda target: target.last):
            for group in batched(same_day, MANY, strict=False):
                again += self._newest(group)
        again += self._missing_days()
        for group in batched(again, FEW, strict=False):
            self._history(group)
        self._finish(targets)

    # --- Reading

    def _ask[T](
        self,
        group: Sequence[Target],
        code: str,
        request: Callable[[], T],
        not_asked: str = "NOT_ASKED",
    ) -> T | None:
        """The answer, or None if there is none now. Then every symbol of the group is reported."""
        if self.stopped is None:
            try:
                return request()
            except StoppedError as error:
                self.stopped = str(error)
            except SourceError as error:
                for target in group:
                    self.report.add(code, f"{target.symbol} {error}")
                return None
        for target in group:
            self.report.add(not_asked, target.symbol)
        return None

    def _events(self, group: Sequence[Target]) -> list[Target]:
        """The targets whose events could be read."""
        names = [target.symbol for target in group]
        found = self._ask(group, "EVENTS_NOT_READ", lambda: self.source.events(names))
        if found is None:
            return []
        stored = self.connection.execute(
            text(
                "SELECT instrument_id, type, event_date, amount FROM corporate_events "
                "WHERE source = :source AND instrument_id = ANY(:ids)"
            ),
            {"source": NAME, "ids": [target.id for target in group]},
        ).all()
        ready = []
        for target in group:
            events = found[target.symbol]
            if events is None:
                self.report.add("EVENTS_NOT_READ", f"{target.symbol} not the expected content")
                continue
            target.events = events
            target.stored = {
                (row.type, row.event_date): row.amount
                for row in stored
                if row.instrument_id == target.id
            }
            ready.append(target)
        return ready

    def _bars(self, group: Sequence[Target], start: date) -> Read | None:
        names = [target.symbol for target in group]
        return self._ask(
            group,
            "NOT_READ",
            lambda: (
                self.source.stock_bars(names, start, self.last, SPLIT),
                self.source.stock_bars(names, start, self.last, ALL),
            ),
        )

    def _stored(self, group: Sequence[Target], start: date) -> dict[int, dict[date, Any]]:
        found: dict[int, dict[date, Any]] = {target.id: {} for target in group}
        rows = self.connection.execute(
            text(
                "SELECT instrument_id, date, close, adj_close FROM prices_daily "
                "WHERE instrument_id = ANY(:ids) AND date >= :start"
            ),
            {"ids": list(found), "start": start},
        )
        for row in rows:
            found[row.instrument_id][row.date] = row
        return found

    def _newest(self, group: Sequence[Target]) -> list[Target]:
        """Add the days since a week before the last one. Returns who needs the whole history."""
        last = group[0].last
        assert last is not None  # noqa: S101 - the caller chose them
        start = last - OVERLAP
        read = self._bars(group, start)
        if read is None:
            return []
        stored = self._stored(group, start)
        again, good = [], []
        for target in group:
            old = stored[target.id]
            draft = Report(self.run)  # counted once, also when the whole history is read after it
            bars = clean(
                target.symbol,
                read[0][target.symbol],
                read[1][target.symbol],
                self.days,
                self.last,
                draft,
            )
            common = [bar for bar in bars if bar.day in old]
            moved = any(_moved(bar, old[bar.day]) for bar in common)
            if moved or (bars and not common) or self._late_events(target):
                again.append(target)
                continue
            self._merge(draft)
            good.append((target, _after_first(bars, old)))
        self._save(good)
        self.current += [target for target, _ in good]
        return again

    def _missing_days(self) -> list[Target]:
        """Ask again for days without a price. Returns who needs the whole history, because the
        adjusted prices around such a day are not those that we have."""
        targets = {target.id: target for target in self.current}
        found = gaps.due(
            self.connection, list(targets), gaps.utc_day(self.now), every=self.retry_missing
        )
        groups: dict[gaps.Window, list[Target]] = {}
        for number, windows in found.items():
            for window in windows:
                groups.setdefault(window, []).append(targets[number])
        again: dict[int, Target] = {}
        for window, same_window in groups.items():
            for group in batched(same_window, MANY, strict=False):
                for target in self._fill(window, group):
                    again[target.id] = target
        return list(again.values())

    def _fill(self, window: gaps.Window, group: Sequence[Target]) -> list[Target]:
        end = min(window.end, self.last)
        names = [target.symbol for target in group]
        read = self._ask(
            group,
            "MISSING_DAY_NOT_READ",
            lambda: (
                self.source.stock_bars(names, window.start, end, SPLIT),
                self.source.stock_bars(names, window.start, end, ALL),
            ),
            "MISSING_DAY_NOT_READ",
        )
        if read is None:
            return []
        self.asked_again += len(window.days) * len(group)
        stored = self._stored(group, window.start)
        again, rows = [], []
        for target in group:
            old = stored[target.id]
            # What is wrong with a bar is not reported here: its day stays missing, and that is.
            draft = Report(self.run)
            one, two = read[0][target.symbol], read[1][target.symbol]
            bars = clean(target.symbol, one, two, self.days, end, draft)
            new = {bar.day for bar in bars if bar.day in window.days and bar.day not in old}
            if not new:
                continue
            common = [bar for bar in bars if bar.day in old]
            if not common or any(_moved(bar, old[bar.day]) for bar in common):
                again.append(target)
                continue
            self.filled += len(new)
            rows += [_row(target.id, bar, flag) for bar, flag in _with_the_next(bars, new)]
        if rows:
            self.changed += upsert(self.connection, "prices_daily", COLUMNS, rows, key=KEY)
        gaps.asked(
            self.connection, [target.id for target in group], [window], gaps.utc_day(self.now)
        )
        return again

    def _history(self, group: Sequence[Target]) -> None:
        """Replace everything of these symbols, if the new history has every day of the old one."""
        read = self._bars(group, FIRST_DAY)
        if read is None:
            return
        stored = self._stored(group, FIRST_DAY)
        good = []
        for target in group:
            old = stored[target.id]
            bars = clean(
                target.symbol,
                read[0][target.symbol],
                read[1][target.symbol],
                self.days,
                self.last,
                self.report,
            )
            lost = sorted(old.keys() - {bar.day for bar in bars})
            if lost:
                self.report.add("HISTORY_SHORTER", f"{target.symbol} from {lost[0]}: {len(lost)}")
                continue
            if self._split_not_listed(target, bars, old):
                self.report.add("SPLIT_NOT_LISTED", target.symbol)
                continue
            if not bars:
                self.report.add("NO_BARS", target.symbol)
            self.histories += 1
            good.append((target, list(zip(bars, flags(bars), strict=True))))
        self._save(good)

    def _late_events(self, target: Target) -> bool:
        """An event of a day that we have already, and that is new or has another amount."""
        return any(
            event.type in CHANGES_PRICES
            and target.last is not None
            and event.day <= target.last
            and self._is_new(target, event)
            for event in target.events
        )

    def _is_new(self, target: Target, event: Event) -> bool:
        amount = target.stored.get((event.type, event.day))
        return amount is None or not math.isclose(amount, event.amount, rel_tol=1e-9)

    def _split_not_listed(self, target: Target, bars: list[Bar], old: dict[date, Any]) -> bool:
        """Old closes changed like after a split, but no split of the source explains it."""
        common = [bar for bar in bars if bar.day in old]
        if not common or abs(common[-1].close / old[common[-1].day].close - 1) <= REBASED:
            return False
        return not any(
            event.type in CHANGES_SHARES
            and event.day <= self.last
            # It can be in our events since it was announced.
            and (target.last is None or event.day > target.last or self._is_new(target, event))
            for event in target.events
        )

    def _merge(self, other: Report) -> None:
        for code, found in other.codes.items():
            for about in found:
                self.report.add(code, about)

    # --- Writing

    def _save(self, group: list[tuple[Target, list[tuple[Bar, int]]]]) -> None:
        """One staged table for the group: one for each symbol could use up the locks."""
        rows = [_row(target.id, bar, flag) for target, bars in group for bar, flag in bars]
        if rows:
            self.changed += upsert(self.connection, "prices_daily", COLUMNS, rows, key=KEY)
        targets = [target for target, _ in group]
        if targets:
            self._save_events(targets)

    def _save_events(self, targets: list[Target]) -> None:
        """Make the events equal to those of the source. If it has fewer past ones, keep all."""
        rows = [
            (target.id, event.type, event.day, event.amount, event.currency, NAME)
            for target in targets
            for event in target.events
        ]
        whole = []
        for target in targets:
            past = sum(event.day <= self.today for event in target.events)
            before = sum(day <= self.today for _, day in target.stored)
            if past < before:
                self.report.add("EVENTS_FEWER", f"{target.symbol} {before} before, {past} now")
            else:
                whole.append(target)
        self._replace("corporate_events", EVENT_COLUMNS, rows, whole, "TRUE")
        self._save_gaps(whole)

    def _save_gaps(self, targets: list[Target]) -> None:
        found = self.connection.execute(
            text(
                "SELECT instrument_id, min(date) AS first, max(date) AS last FROM prices_daily "
                "WHERE instrument_id = ANY(:ids) GROUP BY 1"
            ),
            {"ids": [target.id for target in targets]},
        )
        prices = {row.instrument_id: row for row in found}
        rows = []
        for target in targets:
            if target.id not in prices:
                continue
            first, last = prices[target.id].first, prices[target.id].last
            days = [e.day for e in target.events if e.type == "ex_dividend" and e.regular]
            for gap in find_gaps(days, first, last):
                rows.append((target.id, "dividend", gap.start, gap.end, gap.missing, NAME))
                about = f"{target.symbol} {gap.start} to {gap.end}: {gap.missing}"
                self.report.add("DIVIDEND_GAP", about)
        self._replace("data_gaps", GAP_COLUMNS, rows, targets, "t.kind = 'dividend'")

    def _replace(
        self,
        table: str,
        columns: list[str],
        rows: list[Any],
        targets: list[Target],
        only: str,
    ) -> None:
        """Upsert the rows, and delete the other ones of the source for these targets."""
        staged = stage(self.connection, table, columns, rows)
        self.changed += merge(self.connection, table, staged, columns, key=columns[:3])
        same = " AND ".join(f"n.{name} = t.{name}" for name in columns[:3])
        self.changed += self.connection.execute(
            text(
                f"DELETE FROM {table} t WHERE t.instrument_id = ANY(:ids) AND t.source = :source "  # noqa: S608
                f"AND {only} AND NOT EXISTS (SELECT 1 FROM {staged} n WHERE {same})"
            ),
            {"ids": [target.id for target in targets], "source": NAME},
        ).rowcount

    # --- The result

    def _finish(self, targets: list[Target]) -> None:
        run, report = self.run, self.report
        stored = {
            row.instrument_id: row
            for row in self.connection.execute(
                text(
                    "SELECT instrument_id, min(date) AS first, max(date) AS last, "
                    "count(*) AS days, count(*) FILTER (WHERE quality_flag > 0) AS flagged "
                    "FROM prices_daily WHERE instrument_id = ANY(:ids) GROUP BY 1"
                ),
                {"ids": [target.id for target in targets]},
            )
        }
        run.expected = sum(target.expected for target in targets)
        missing: dict[int, list[date]] = {target.id: [] for target in targets}
        for target in targets:
            row = stored.get(target.id)
            if target.expected:
                if row and row.last == self.last:
                    run.received += 1
                else:
                    report.add("NO_LATEST_BAR", target.symbol)
            if row:
                between = [day for day in self.sessions if row.first <= day <= row.last]
                if row.days != len(between):
                    have = self._stored([target], row.first)[target.id]
                    for day in between:
                        if day not in have:
                            missing[target.id].append(day)
                            report.add("MISSING_DAY", f"{target.symbol} {day}")
                if row.flagged:
                    self._report_flags(target)
        given_up = gaps.save(self.connection, missing, self.now)
        run.data_through = self.last if run.received else None
        if run.received < run.expected * ENOUGH or self.stopped or any(map(report.count, HELD)):
            run.status = PARTIAL
        if sum(map(report.count, HELD)) >= len(targets):  # nothing was read
            run.status = FAILED
        if run.status in (PARTIAL, FAILED):
            stopped = f"; stopped: {self.stopped}" if self.stopped else ""
            run.error = report.counts() + stopped
        report.facts += [
            f"last session: {self.last}",
            f"requests: {self.source.requests:,}, whole histories: {self.histories:,}, "
            f"rows added, changed or deleted: {self.changed:,}",
            _asked_again(self.asked_again, self.filled, given_up),
            f"events that the source has with an old symbol: {self.source.from_old_symbols:,}",
        ]
        report.facts.append(
            _rows(self.connection, ("prices_daily", "corporate_events", "data_gaps"))
        )

    def _report_flags(self, target: Target) -> None:
        for row in self.connection.execute(
            text(
                "SELECT date, quality_flag FROM prices_daily "
                "WHERE instrument_id = :id AND quality_flag > 0 ORDER BY date"
            ),
            {"id": target.id},
        ):
            self.report.add(f"QUALITY_FLAG_{row.quality_flag}", f"{target.symbol} {row.date}")


def _rows(connection: Connection, tables: Sequence[str]) -> str:
    """How many rows of the source there are, to compare two runs."""
    counts = [
        connection.execute(
            text(f"SELECT count(*) FROM {table} WHERE source = :source"),  # noqa: S608 - constants
            {"source": NAME},
        ).scalar_one()
        for table in tables
    ]
    parts = (f"{table} {count:,}" for table, count in zip(tables, counts, strict=True))
    return "rows of alpaca: " + ", ".join(parts)


def _asked_again(asked: int, filled: int, given_up: int) -> str:
    return (
        f"missing days asked again: {asked:,}, filled: {filled:,}, "
        f"not asked again any more: {given_up:,}"
    )


def _moved(bar: Bar, old: Any) -> bool:
    """The source has other prices for a day that we have: something changed them all."""
    adj_close, close = float(old.adj_close), float(old.close)
    return abs(bar.adj_close / adj_close - 1) > SAME or abs(bar.close / close - 1) > REBASED


def _with_the_next(bars: list[Bar], new: Container[date]) -> list[tuple[Bar, int]]:
    """The new bars, and each bar after one: its jump is from another day now."""
    rows = list(zip(bars, flags(bars), strict=True))
    return [
        row
        for place, row in enumerate(rows)
        if row[0].day in new or (place and rows[place - 1][0].day in new)
    ]


def _after_first(bars: list[Bar], stored: Container[date]) -> list[tuple[Bar, int]]:
    """The bars with their flags. The first one has none before it, so its jump cannot be seen:
    if it is stored already, that row stays."""
    rows = list(zip(bars, flags(bars), strict=True))
    return rows[1:] if bars and bars[0].day in stored else rows


def _row(number: int, bar: Bar, flag: int) -> tuple[Any, ...]:
    return (
        *(number, bar.day, bar.open, bar.high, bar.low, bar.close, bar.adj_close),
        *(bar.volume, NAME, flag),
    )


def ingest_prices(
    connection: Connection, source: Alpaca, now: datetime, *, retry_missing: bool = False
) -> Report:
    """Everything since 2016 for a new symbol, and the days since a week before for the others.

    With `retry_missing`, all days without a price are asked for again, and not only those that
    are due.
    """
    with recorded(connection, JOB, NAME) as run:
        job = _Prices(connection, source, now, run, retry_missing)
        job.work()
    return job.report


def ingest_btc(
    connection: Connection, source: Alpaca, now: datetime, *, retry_missing: bool = False
) -> Report:
    """The days of the coin that are over in UTC. It trades every day and pays nothing."""
    with recorded(connection, COIN_JOB, NAME) as run:
        report = Report(run)
        row = connection.execute(
            text(
                "SELECT i.id, (SELECT max(date) FROM prices_daily WHERE instrument_id = i.id) "
                "AS last FROM instruments i "
                "WHERE i.market = 'CRYPTO' AND i.symbol = :symbol AND NOT i.is_demo"
            ),
            {"symbol": COIN},
        ).one_or_none()
        if row is None:
            raise JobError("the coin is not there: run `qts ingest reference` first")
        last = last_finished_day(now)
        start = row.last - OVERLAP if row.last else FIRST_CRYPTO_DAY
        stored = set(
            connection.execute(
                text("SELECT date FROM prices_daily WHERE instrument_id = :id"), {"id": row.id}
            ).scalars()
        )
        bars = _coin_bars(source, start, last, report)
        rows = _after_first(bars, stored)
        asked = filled = 0
        today = gaps.utc_day(now)
        # The days since `start` were asked for just now.
        windows = gaps.due(connection, [row.id], today, every=retry_missing).get(row.id, [])
        for window in windows:
            if window.days[0] >= start:
                continue
            more = _coin_bars(source, window.start, min(window.end, last), Report(run))
            new = {bar.day for bar in more if bar.day in window.days and bar.day not in stored}
            asked, filled = asked + len(window.days), filled + len(new)
            days_now = {bar.day for bar, _ in rows}
            rows += [one for one in _with_the_next(more, new) if one[0].day not in days_now]
        gaps.asked(connection, [row.id], windows, today)
        values = [_row(row.id, bar, flag) for bar, flag in rows]
        changed = upsert(connection, "prices_daily", COLUMNS, values, key=KEY) if values else 0
        have = stored | {bar.day for bar, _ in rows}
        newest = max(have, default=None)
        missing = (
            [day for day in _every_day(min(have), newest) if day not in have] if newest else []
        )
        given_up = gaps.save(connection, {row.id: missing}, now)
        run.expected, run.received = 1, int(newest == last)
        run.data_through = newest
        for day in missing:
            report.add("MISSING_DAY", f"{COIN} {day}")
        if not run.received:
            report.add("NO_LATEST_BAR", COIN)
            run.status, run.error = PARTIAL if bars else FAILED, report.counts()
        report.facts += [
            f"last day in UTC: {last}",
            f"requests: {source.requests:,}, rows added or changed: {changed:,}",
            _asked_again(asked, filled, given_up),
            _rows(connection, ("prices_daily",)),
        ]
    return report


def _coin_bars(source: Alpaca, start: date, last: date, report: Report) -> list[Bar]:
    found = source.crypto_bars(COIN, start, last)
    # The volume is only that of this exchange and has decimals, so it is left out.
    found = {day: {**bar, "v": None} for day, bar in found.items()}
    return clean(COIN, found, found, frozenset(_every_day(start, last)), last, report)


def _every_day(first: date, last: date) -> list[date]:
    return [first + timedelta(days=n) for n in range((last - first).days + 1)]

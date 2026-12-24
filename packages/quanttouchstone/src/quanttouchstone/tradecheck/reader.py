"""Read and check the CSV file (spec 07, section 10.1).

A problem names its row, column and reason, and never repeats a value from the file. The errors of
the parsers do repeat values, so `CsvInvalid` is always raised outside their `except` blocks: an
exception raised inside one would carry the original error along.
"""

import csv
import io
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Literal, get_args

MAX_BYTES = 2_000_000
MAX_ROWS = 5_000
FIRST_BUDDHIST_YEAR = 2400

TRADE_COLUMNS = (
    "symbol",
    "side",
    "entry_time",
    "exit_time",
    "quantity",
    "entry_price",
    "exit_price",
    "fees",
)
EQUITY_COLUMNS = ("date", "equity", "net_flow")
OPTIONAL = "net_flow"
DIRECTIONS = {"long": 1, "buy": 1, "short": -1, "sell": -1}

type Code = Literal[
    # the whole file
    "FILE_TOO_LARGE",
    "FILE_EMPTY",
    "NOT_UTF8",
    "NOT_CSV",
    "COLUMN_MISSING",
    "COLUMN_REPEATED",
    "NO_ROWS",
    "TOO_FEW_ROWS",
    "TOO_MANY_ROWS",
    "NOT_COMPUTABLE",
    # one row
    "WRONG_CELL_COUNT",
    "VALUE_MISSING",
    "NOT_A_NUMBER",
    "NOT_FINITE",
    "NOT_POSITIVE",
    "NEGATIVE",
    "UNKNOWN_SIDE",
    "INVALID_DATE",
    "BUDDHIST_YEAR",
    "MIXED_TIME_FORMAT",
    "EXIT_BEFORE_ENTRY",
    "DATE_REPEATED",
    "FLOW_TOO_LARGE",
]
CODES: tuple[Code, ...] = get_args(Code.__value__)

NUMBER = re.compile(r"[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?", re.ASCII)
NOT_FINITE = re.compile(r"[+-]?(nan|inf|infinity)", re.ASCII | re.IGNORECASE)
DATE = re.compile(r"(\d{4})-\d{2}-\d{2}", re.ASCII)
TIME = re.compile(r"(\d{4})-\d{2}-\d{2}([T ]\d{2}:\d{2}(:\d{2})?(Z|[+-]\d{2}:\d{2})?)?", re.ASCII)


@dataclass(frozen=True)
class Problem:
    code: Code
    row: int | None = None
    """As in a spreadsheet: the header is row 1. None if it is about the whole file."""
    column: str | None = None
    """The standard name, not the one in the file."""


class CsvInvalid(ValueError):
    """The file has problems, so nothing was computed. `problems` has all that were found."""

    def __init__(self, problems: tuple[Problem, ...]) -> None:
        first = problems[0]
        place = f" at row {first.row}" if first.row is not None else ""
        place += f" in column {first.column}" if first.column is not None else ""
        super().__init__(f"{len(problems)} problem(s) in the CSV, the first: {first.code}{place}")
        self.problems = problems


@dataclass(frozen=True, order=True)
class Trade:
    """The order of the fields is the order of the trades: by exit, then entry, then the rest."""

    exit_time: datetime
    entry_time: datetime
    symbol: str
    direction: int
    quantity: float
    entry_price: float
    exit_price: float
    fees: float


@dataclass(frozen=True, order=True)
class Day:
    date: date
    equity: float
    net_flow: float


@dataclass(frozen=True)
class Table[Row]:
    rows: list[Row]
    """In order of time."""
    ignored_columns: int


def read_trades(data: bytes, columns: Mapping[str, str] | None) -> Table[Trade]:
    cells, ignored, problems = _cells(data, TRADE_COLUMNS, columns)
    trades = []
    style: tuple[bool, bool] | None = None
    for row, texts in cells:
        check = _Row(row, texts, problems)
        symbol = check.text("symbol")
        side = check.text("side")
        direction = DIRECTIONS.get(side.lower()) if side is not None else None
        if side is not None and direction is None:
            check.problem("UNKNOWN_SIDE", "side")
        times = []
        for column in ("entry_time", "exit_time"):
            if (found := check.time(column)) is None:
                continue
            moment, its_style = found
            style = style or its_style  # the first one that can be read
            if its_style != style:
                check.problem("MIXED_TIME_FORMAT", column)
            else:
                times.append(moment)
        if len(times) == 2 and times[1] < times[0]:
            check.problem("EXIT_BEFORE_ENTRY", "exit_time")
        quantity = check.positive("quantity")
        entry_price = check.positive("entry_price")
        exit_price = check.positive("exit_price")
        fees = check.number("fees")
        if fees is not None and fees < 0:
            check.problem("NEGATIVE", "fees")
        if (
            len(times) == 2
            and symbol is not None
            and direction is not None
            and quantity is not None
            and entry_price is not None
            and exit_price is not None
            and fees is not None
        ):
            entry, exit_ = times
            trades.append(
                Trade(exit_, entry, symbol, direction, quantity, entry_price, exit_price, fees)
            )
    _raise_if(problems)
    return Table(sorted(trades), ignored)


def read_equity(data: bytes, columns: Mapping[str, str] | None) -> Table[Day]:
    cells, ignored, problems = _cells(data, EQUITY_COLUMNS, columns)
    days: list[tuple[int, Day]] = []
    seen: set[date] = set()
    for row, texts in cells:
        check = _Row(row, texts, problems)
        day = check.date("date")
        if day is not None and day in seen:
            check.problem("DATE_REPEATED", "date")
        equity = check.positive("equity")
        flow = check.number(OPTIONAL) if OPTIONAL in texts else 0.0
        if day is not None:
            seen.add(day)
            if equity is not None and flow is not None:
                days.append((row, Day(day, equity, flow)))
    # The flow of the first day is not used, because that day has no return.
    first = min(seen, default=None)
    problems += [
        Problem("FLOW_TOO_LARGE", row, OPTIONAL)
        for row, day in days
        if day.date != first and day.net_flow >= day.equity
    ]
    _raise_if(problems)
    return Table(sorted(day for _, day in days), ignored)


def _raise_if(problems: list[Problem]) -> None:
    if problems:
        raise CsvInvalid(tuple(sorted(problems, key=lambda problem: problem.row or 0)))


def _cells(
    data: bytes, names: tuple[str, ...], columns: Mapping[str, str] | None
) -> tuple[list[tuple[int, dict[str, str]]], int, list[Problem]]:
    """The cells of every row by standard name, the number of unused columns and the problems."""
    if len(data) > MAX_BYTES:
        raise CsvInvalid((Problem("FILE_TOO_LARGE"),))
    wanted = _wanted(names, columns)
    header, rows, failure = _parse(data)
    if failure is not None:
        raise CsvInvalid((failure,))

    places: dict[str, int] = {}
    problems = []
    for name, in_file in wanted.items():
        count = header.count(in_file)
        if count == 1:
            places[name] = header.index(in_file)
        elif count > 1:
            problems.append(Problem("COLUMN_REPEATED", column=name))
        elif name != OPTIONAL or name in (columns or {}):
            problems.append(Problem("COLUMN_MISSING", column=name))
    _raise_if(problems)
    if not rows:
        raise CsvInvalid((Problem("NO_ROWS"),))

    result = []
    for row, cells in rows:
        if len(cells) != len(header):  # for example 1,000 without quotes: the cells moved
            problems.append(Problem("WRONG_CELL_COUNT", row))
        else:
            result.append((row, {name: cells[place].strip() for name, place in places.items()}))
    return result, len(header) - len(places), problems


def _wanted(names: tuple[str, ...], columns: Mapping[str, str] | None) -> dict[str, str]:
    """The name in the file of every standard column."""
    columns = columns or {}
    if not set(columns) <= set(names):
        raise ValueError(f"columns may only have the names {', '.join(names)}")
    wanted = {name: columns.get(name, name).strip() for name in names}
    mapped = [wanted[name] for name in names if name != OPTIONAL or name in columns]
    if len(set(mapped)) != len(mapped):
        raise ValueError("columns must have a different column of the file for each name")
    return wanted


def _parse(data: bytes) -> tuple[list[str], list[tuple[int, list[str]]], Problem | None]:
    """The header, the rows with their numbers, and what stopped the reading."""
    header: list[str] = []
    rows: list[tuple[int, list[str]]] = []
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return header, rows, Problem("NOT_UTF8")
    if not text.strip():
        return header, rows, Problem("FILE_EMPTY")
    number = 0
    try:
        for number, cells in enumerate(csv.reader(io.StringIO(text, newline=""), strict=True), 1):
            if number == 1:
                header = [cell.strip() for cell in cells]
            elif cells:  # an empty line has no cells
                if len(rows) == MAX_ROWS:
                    return header, rows, Problem("TOO_MANY_ROWS")
                rows.append((number, cells))
    except csv.Error:
        return header, rows, Problem("NOT_CSV", number + 1)
    return header, rows, None


class _Row:
    """Reads the cells of one row. A cell that cannot be used gives None and one problem."""

    def __init__(self, row: int, texts: dict[str, str], problems: list[Problem]) -> None:
        self._row, self._texts, self._problems = row, texts, problems

    def problem(self, code: Code, column: str) -> None:
        self._problems.append(Problem(code, self._row, column))

    def text(self, column: str) -> str | None:
        text = self._texts[column]
        if not text:
            self.problem("VALUE_MISSING", column)
        return text or None

    def number(self, column: str) -> float | None:
        text = self.text(column)
        if text is None:
            return None
        if NUMBER.fullmatch(text):
            if math.isfinite(value := float(text)):
                return value
            self.problem("NOT_FINITE", column)  # too large
        else:
            self.problem("NOT_FINITE" if NOT_FINITE.fullmatch(text) else "NOT_A_NUMBER", column)
        return None

    def positive(self, column: str) -> float | None:
        value = self.number(column)
        if value is not None and value <= 0:
            self.problem("NOT_POSITIVE", column)
            return None
        return value

    def date(self, column: str) -> date | None:
        found = self._moment(column, DATE)
        return None if found is None else found[0].date()

    def time(self, column: str) -> tuple[datetime, tuple[bool, bool]] | None:
        """The time in UTC if it has an offset, and whether it has a time of day and an offset."""
        found = self._moment(column, TIME)
        if found is None:
            return None
        moment, match = found
        return moment, (match[2] is not None, match[4] is not None)

    def _moment(self, column: str, form: re.Pattern[str]) -> tuple[datetime, re.Match[str]] | None:
        text = self.text(column)
        if text is None:
            return None
        match = form.fullmatch(text)
        if match is None:
            self.problem("INVALID_DATE", column)
            return None
        # Before reading the date: 29 February 2567 is a real day, but only in the Buddhist era.
        if int(match[1]) >= FIRST_BUDDHIST_YEAR:
            self.problem("BUDDHIST_YEAR", column)
            return None
        try:
            moment = datetime.fromisoformat(text)
            if moment.tzinfo is not None:
                moment = moment.astimezone(UTC)
        except ValueError, OverflowError:
            self.problem("INVALID_DATE", column)
            return None
        return moment, match

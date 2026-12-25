"""How does the source answer for a company that changed its symbol? (spec 03, section 3.5)

Its documentation does not say it, so the owner runs this before a rule is written. It reads the
symbols of the database, asks the source and prints counts only. It stores nothing.
"""

from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import date
from itertools import batched

from sqlalchemy import Connection, text

from pipelines.jobs._runs import JobError
from pipelines.providers.alpaca import TYPES, Alpaca, Json

MANY = 100  # symbols in one request
SYMBOLS = """
    SELECT symbol FROM instruments
    WHERE market = 'US' AND calendar = 'XNYS' AND NOT is_demo ORDER BY symbol
"""

type Item = tuple[str, Json]


@dataclass(frozen=True)
class Rename:
    old: str
    new: str
    old_cusip: str
    new_cusip: str
    day: date


def count_names(connection: Connection, source: Alpaca, say: Callable[[str], None]) -> bool:
    """False if the answers were not all readable."""
    symbols = list(connection.execute(text(SYMBOLS)).scalars())
    connection.commit()  # no transaction stays open for the requests
    if not symbols:
        raise JobError("there are no instruments: run `qts ingest reference` first")
    items = _ask(source, ["name_change"], symbols=symbols)
    renames, unreadable = _renames(items)
    ours = [one for one in renames if one.new in symbols and one.old != one.new]
    say(f"symbols asked for: {len(symbols):,}")
    say(f"name changes in the answer: {len(items):,}, not readable: {unreadable:,}")
    say(f"  the new symbol is one of ours: {len(ours):,}")
    say(f"  the old symbol is one of ours: {sum(one.old in symbols for one in renames):,}")
    say(f"  the CUSIP changed too: {sum(one.old_cusip != one.new_cusip for one in ours):,}")
    old = sorted({one.old for one in ours})
    say(f"  an old symbol that is also a symbol of ours: {sum(s in symbols for s in old):,}")
    if not ours:
        return not unreadable
    now = _ask(source, TYPES, symbols=sorted({one.new for one in ours}))
    known = {key for item in now if (key := _key(item))}
    cusips = sorted({one.old_cusip for one in ours if one.old_cusip})
    answers = {
        "asked by the new symbol": now,
        "asked by the old symbol": _ask(source, TYPES, symbols=old),
        "asked by the old CUSIP": _ask(source, TYPES, cusips=cusips) if cusips else [],
    }
    for title, found in answers.items():
        _describe(title, found, ours, known, say)
    return not unreadable


def _describe(
    title: str,
    found: Sequence[Item],
    renames: Sequence[Rename],
    known: set[tuple[str, ...]],
    say: Callable[[str], None],
) -> None:
    counts: Counter[str] = Counter()
    for item in found:
        kind, row = item
        day, cusips = _day(row), _cusips(row)
        counts["all"] += 1
        counts["without an ex-date"] += day is None
        counts["without a CUSIP"] += not cusips
        names = {row.get("symbol"), row.get("source_symbol"), row.get("old_symbol")}
        counts["written with an old symbol"] += any(one.old in names for one in renames)
        counts["written with a new symbol"] += any(one.new in names for one in renames)
        before = [one for one in renames if day is not None and day < one.day]
        match = any(one.old_cusip in cusips for one in before)
        about = any(one.old in names or one.new in names for one in before)
        counts["before the change"] += about
        counts["before the change, with the old CUSIP"] += match
        new = match and _key(item) not in known
        counts["  and not in the answer for the new symbol"] += new
        counts["  and of those cash dividends"] += new and kind == "cash_dividends"
        counts["before the change, with another CUSIP"] += about and not match
    say(f"{title}: {counts.pop('all', 0):,} items")
    for name, count in counts.items():
        say(f"  {name}: {count:,}")


def _ask(
    source: Alpaca,
    types: Sequence[str],
    *,
    symbols: Sequence[str] = (),
    cusips: Sequence[str] = (),
) -> list[Item]:
    found: dict[str, Item] = {}
    for group in batched(symbols or cusips, MANY, strict=False):
        items = source.actions(types, **{"symbols" if symbols else "cusips": group})
        for number, item in enumerate(items):
            # One item can be in the answers for two groups.
            found[str(item[1].get("id") or f"{group[0]} {number}")] = item
    return list(found.values())


def _renames(items: Iterable[Item]) -> tuple[list[Rename], int]:
    found, unreadable = [], 0
    for _, row in items:
        try:
            found.append(
                Rename(
                    old=str(row["old_symbol"]),
                    new=str(row["new_symbol"]),
                    old_cusip=str(row["old_cusip"] or ""),
                    new_cusip=str(row["new_cusip"] or ""),
                    day=date.fromisoformat(row["process_date"]),
                )
            )
        except KeyError, TypeError, ValueError:
            unreadable += 1
    return found, unreadable


def _day(row: Json) -> date | None:
    try:
        return date.fromisoformat(row["ex_date"])
    except KeyError, TypeError, ValueError:
        return None


def _cusips(row: Json) -> set[str]:
    return {str(row[name]) for name in ("cusip", "old_cusip", "source_cusip") if row.get(name)}


def _key(item: Item) -> tuple[str, ...] | None:
    """The same event in two answers, also when it is written with another symbol."""
    kind, row = item
    day = _day(row)
    return (kind, str(day), *sorted(_cusips(row))) if day else None

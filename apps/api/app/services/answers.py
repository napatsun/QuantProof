"""What every answer says about its data: sources, day, freshness and reasons."""

from collections.abc import Iterable, Mapping
from datetime import date, datetime
from typing import Any

from app.db.days import is_stale
from app.db.read import Reader
from app.schemas import Freshness, Meta, WarningItem

UNKNOWN = "unknown"
NO_VALUE = "NO_VALUE"
NO_PRICE = "NO_PRICE"


def sources_of(*groups: Iterable[str] | str | None) -> set[str]:
    """`None` is for a row that is not there. An empty list is a source that nobody knows."""
    found: set[str] = set()
    for group in groups:
        if group is not None:
            found |= {group} if isinstance(group, str) else set(group) or {UNKNOWN}
    return found


def freshness(
    reader: Reader, days: Iterable[date | None], calendar: str, now: datetime
) -> Freshness:
    """`days`: the newest day of each part that a run of the timer brings."""
    if reader.is_demo:
        return "simulated"
    return "stale" if any(is_stale(day, calendar, now) for day in days) else "eod"


def meta(
    is_demo: bool,
    sources: Iterable[str] = (),
    as_of: date | None = None,
    fresh: Freshness | None = None,
    warnings: Iterable[WarningItem] = (),
) -> Meta:
    return Meta(
        sources=sorted(sources),
        as_of=as_of,
        freshness=fresh,
        is_demo=is_demo,
        warnings=list(warnings),
    )


def explain(
    values: Mapping[str, Any], notes: Mapping[str, Any], otherwise: str = NO_VALUE
) -> dict[str, Any]:
    """The notes of these values. An empty value always has a reason."""
    found = {}
    for name, value in values.items():
        note = dict(notes.get(name, {}))
        if value is None and not note.get("empty"):
            note["empty"] = otherwise
        if note:
            found[name] = note
    return found

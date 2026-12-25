"""`qts shares`: what the owner decides about share counts, until the web has a button for it.

A decision is only a new row in `share_approvals`. The values change with the next
`qts ingest sec` and `qts valuations`. Everything shown here is from reports of the SEC.
"""

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any

from app.db.approvals import OWNER, SYSTEM, Approval, add, read, revoke
from sqlalchemy import Connection, text

from pipelines.jobs._runs import JobError
from pipelines.jobs.sec import WAITS, WAITS_VALUES

NEXT = "the values change with: qts ingest sec, then qts valuations"

type Say = Callable[[str], None]

NEWEST = f"""
    SELECT i.symbol, f.accession, f.shares_as_of, f.filed_at, n.note
    FROM instruments i CROSS JOIN LATERAL (
      SELECT * FROM fundamentals WHERE instrument_id = i.id AND source = 'sec_edgar'
      ORDER BY as_of DESC LIMIT 1) f
    CROSS JOIN LATERAL (SELECT f.notes -> 'shares_outstanding' AS note) n
    WHERE NOT i.is_demo AND {WAITS} ORDER BY i.symbol
"""  # noqa: S608 - a constant


@dataclass(frozen=True)
class Choice:
    """What the owner wrote after `qts shares approve SYMBOL`."""

    symbol: str
    use: float | None = None
    reason: str | None = None
    unvested: float | None = None
    other_day: date | None = None
    after_merger: bool = False


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("symbol", type=str.upper)
    parser.add_argument("--use", type=float, metavar="N", help="shares, if not the proposed ones")
    parser.add_argument("--reason", help="needed with --use")
    parser.add_argument(
        "--unvested", type=float, metavar="N", help="shares in it that are not vested: a warning"
    )
    words = "the day of the shares left out, if it is not the day of the cover: a warning"
    parser.add_argument("--other-day", type=date.fromisoformat, metavar="YYYY-MM-DD", help=words)
    words = "shares of after a merger, report of before it: no P/E, P/B, ROE and D/E"
    parser.add_argument("--after-merger", action="store_true", help=words)


def show_all(connection: Connection, say: Say) -> None:
    decisions, waiting = read(connection), _waiting(connection)
    say(f"approved ({len(decisions.valid)}):")
    for one in sorted(decisions.valid, key=lambda one: (one.symbol, one.decided_at)):
        who = "automatically" if one.decided_by == SYSTEM else "by you"
        say(
            f"  {one.symbol} {one.accession}: {one.use_shares:,.0f} of {one.cover_shares:,.0f} "
            f"on {one.cover_as_of}, {who} on {one.decided_at.date()}"
        )
    if decisions.blocked:
        say(f"never automatically until you approve one: {' '.join(sorted(decisions.blocked))}")
    say(f"waiting ({len(waiting)}): {' '.join(waiting) or 'none'}")


def approve(
    connection: Connection, choice: Choice, now: datetime, say: Say, ask: Callable[[str], str]
) -> bool:
    """Show what is known, and store it only after the owner has typed the symbol."""
    row = _waiting(connection).get(choice.symbol)
    if row is None:
        raise JobError(f"no share count of {choice.symbol} waits, see: qts shares list")
    note = row.note
    cover, average, proposed = note["cover"], note["average"], note["proposed"]
    say(f"{choice.symbol}, report {row.accession}, filed on {row.filed_at}")
    say(f"  {note['url']}")
    say(f"  cover: {cover:,.0f} shares on {note['cover_as_of']}{_apart(cover, average)}")
    say(f"  average of the quarter: {_number(average)}")
    say(f"  proposed: {_number(proposed)}{_apart(proposed, average)}")
    say(f"  how: {note['method']}")
    if last := note["last_approved"]:
        say(f"  last approval: {last['shares']:,.0f}, {last['accession']}, {last['approved_at']}")
    use = choice.use if choice.use is not None else proposed
    if use is None:
        raise JobError("nothing is proposed: read the report, then use --use N --reason TEXT")
    if choice.use is not None and not (choice.reason or "").strip():
        raise JobError("--use needs --reason")
    if not 0 < use <= cover:
        raise JobError("the shares must be more than 0 and not more than the cover")
    if choice.unvested is not None and not 0 < choice.unvested <= use:
        raise JobError("the unvested shares must be a part of the shares")
    if choice.other_day and use == cover:
        raise JobError("--other-day is about shares that are left out, and none are")
    one = Approval(
        symbol=choice.symbol,
        accession=row.accession,
        cover_shares=cover,
        cover_as_of=date.fromisoformat(note["cover_as_of"]),
        use_shares=use,
        method=(choice.reason or note["method"]).strip(),
        url=note["url"],
        decided_by=OWNER,
        decided_at=now,
        ratios="after_merger" if choice.after_merger else "ok",
        unvested_shares=choice.unvested,
        other_day=choice.other_day,
    )
    say("to be stored:")
    say(f"  shares: {use:,.0f}{_apart(use, average)}, left out: {cover - use:,.0f}")
    say(f"  reason: {one.method}")
    if one.unvested_shares:
        say(f"  warning: {one.unvested_shares:,.0f} of them are not vested")
    if one.other_day:
        say(f"  warning: the shares left out are of {one.other_day}")
    if choice.after_merger:
        say("  P/E, P/B, ROE and D/E stay empty until the next report")
    connection.commit()  # no transaction stays open while the owner reads
    if ask(f"Type {choice.symbol} to approve, or anything else to stop: ").strip() != choice.symbol:
        say("nothing was stored")
        return False
    add(connection, [one])
    connection.commit()
    say(f"approved; {NEXT}")
    return True


def take_back(
    connection: Connection, symbol: str, accession: str | None, reason: str, now: datetime, say: Say
) -> None:
    """The newest approval of the symbol, or the one of this report."""
    found = [
        one
        for one in read(connection).valid
        if one.symbol == symbol and accession in (None, one.accession)
    ]
    if not found:
        raise JobError(f"{symbol} has no approval that could be taken back, see: qts shares list")
    one = found[-1]
    revoke(connection, one, now, reason)
    connection.commit()
    say(f"taken back: {symbol} {one.accession}, {one.use_shares:,.0f} shares")
    say(f"nothing of {symbol} is approved automatically until you approve one yourself")
    say(NEXT)


def _waiting(connection: Connection) -> dict[str, Any]:
    return {row.symbol: row for row in connection.execute(text(NEWEST), WAITS_VALUES)}


def _number(value: float | None) -> str:
    return "NOT FOUND" if value is None else f"{value:,.0f}"


def _apart(value: float | None, average: float | None) -> str:
    if not value or not average:
        return ""
    if not 1 / 500 < value / average < 500:
        return " (the average is in another unit)"
    return f" ({value / average - 1:+.2%} from the average)"

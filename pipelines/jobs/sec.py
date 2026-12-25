"""Company reports of the S&P 500 (spec 03, section 3.6)."""

import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date

from app.db.approvals import Approval, add
from app.db.write import upsert
from sqlalchemy import Connection, text

from pipelines.jobs._runs import FAILED, PARTIAL, JobError, Run, recorded
from pipelines.providers.sec_edgar import HELD, WAITING, Draft, Result, SecEdgar

JOB = "sec"
MEMBERS = """
    SELECT i.id, i.symbol, i.provider_ids ->> 'sec_edgar' AS cik
    FROM universe_members m JOIN instruments i ON i.id = m.instrument_id
    WHERE m.universe_code = 'SP500' AND NOT i.is_demo AND m.valid_from <= :today
      AND (m.valid_to IS NULL OR m.valid_to >= :today)
    ORDER BY i.symbol
"""
# About `note`, the note of `shares_outstanding`: empty, or still the number of the last approval.
WAITS = "(note ->> 'empty' = ANY(:held) OR note -> 'warnings' @> CAST(:waiting AS jsonb))"
WAITS_VALUES = {"held": list(HELD), "waiting": json.dumps([{"code": WAITING}])}


@dataclass
class Outcome:
    run: Run
    unread: dict[str, str]
    """Symbols that keep the values they had, with the reason."""
    drafts: list[Draft]
    approved: list[Approval]
    """What the cover of a new report approved in this run."""
    classes_changed: list[str]
    moved: list[str]
    """Symbols with another CIK than before, maybe a new holding company."""


def ingest_sec(connection: Connection, provider: SecEdgar, today: date) -> Outcome:
    """Every company that could be read is saved. The others keep what they had."""
    with recorded(connection, JOB, provider.name) as run:
        members = {
            row.symbol: row for row in connection.execute(text(MEMBERS), {"today": today}).all()
        }
        connection.commit()  # reading takes minutes, and no transaction should stay open for it
        if not members:
            raise JobError("there are no members of the S&P 500: run `qts ingest reference` first")
        known = {symbol: int(row.cik) for symbol, row in members.items() if row.cik}
        result = provider.get_fundamentals(members, known)
        _save(connection, result, {symbol: row.id for symbol, row in members.items()})
        run.expected, run.received = len(members), len(result.rows)
        run.data_through = max((row.columns["as_of"] for row in result.rows), default=None)
        if result.unread:
            run.status = PARTIAL if result.rows else FAILED
            run.error = f"{len(result.unread)} of {len(members)} symbols not read"
            if result.stopped:
                run.error += f"; stopped: {result.stopped}"
    rows = sorted(result.rows, key=lambda row: row.symbol)
    return Outcome(
        run=run,
        unread=dict(sorted(result.unread.items())),
        drafts=[row.draft for row in rows if row.draft],
        approved=[row.new_approval for row in rows if row.new_approval],
        classes_changed=[row.symbol for row in rows if _empty(row.columns) == "CLASSES_CHANGED"],
        moved=[row.symbol for row in rows if known.get(row.symbol, row.cik) != row.cik],
    )


def _empty(columns: dict[str, dict[str, dict[str, str]]]) -> str | None:
    return columns["notes"].get("shares_outstanding", {}).get("empty")


def _save(connection: Connection, result: Result, ids: dict[str, int]) -> None:
    if not result.rows:
        return
    columns = ["instrument_id", *result.rows[0].columns]
    rows = [(ids[row.symbol], *row.columns.values()) for row in result.rows]
    upsert(connection, "fundamentals", columns, rows, key=["instrument_id", "as_of", "source"])
    add(connection, [row.new_approval for row in result.rows if row.new_approval])
    connection.execute(
        text(
            "UPDATE instruments SET provider_ids = provider_ids || "
            "jsonb_build_object('sec_edgar', CAST(:cik AS text)) "
            "WHERE id = :id AND provider_ids ->> 'sec_edgar' IS DISTINCT FROM :cik"
        ),
        [{"id": ids[row.symbol], "cik": f"{row.cik:010d}"} for row in result.rows],
    )


def count_waiting(connection: Connection, today: date) -> int:
    """How many members have a share count in their newest report that waits for the owner."""
    count: int = connection.execute(
        text(
            f"SELECT count(*) FROM ({MEMBERS}) m CROSS JOIN LATERAL ("  # noqa: S608 - a constant
            "SELECT f.notes -> 'shares_outstanding' AS note FROM fundamentals f "
            "WHERE f.instrument_id = m.id AND f.source = 'sec_edgar' "
            f"ORDER BY f.as_of DESC LIMIT 1) n WHERE {WAITS}"
        ),
        {"today": today, **WAITS_VALUES},
    ).scalar_one()
    return count


def report(outcome: Outcome, say: Callable[[str], None]) -> None:
    """What the owner has to look at."""
    if outcome.unread:
        say(f"not read, they keep the values they had ({len(outcome.unread)}):")
        for reason in sorted(set(outcome.unread.values())):
            names = [symbol for symbol, why in outcome.unread.items() if why == reason]
            say(f"  {reason}: {' '.join(names)}")
    if outcome.moved:
        say(f"another CIK than before, check these companies: {' '.join(outcome.moved)}")
    if outcome.classes_changed:
        say(
            f"other share classes, check sec_share_classes.csv: {' '.join(outcome.classes_changed)}"
        )
    for one in outcome.approved:
        say(f"{one.symbol}: the share count is approved automatically, check it")
        say(f"  cover: {one.cover_shares:,.0f}, used: {one.use_shares:,.0f}")
        say(f"  how: {one.method}")
        say(f"  report: {one.url}")
        say(f"  to take it back: qts shares revoke {one.symbol}")
    for draft in outcome.drafts:
        proposed = "NOT FOUND" if draft.proposed is None else f"{draft.proposed:,.0f}"
        say(f"{draft.symbol}: the share count waits for your approval")
        say(f"  cover: {draft.cover:,.0f} ({draft.difference()})")
        say(f"  proposed: {proposed}")
        say(f"  how: {draft.method}")
        say(f"  report: {draft.url}")
        say(f"  to approve it: qts shares approve {draft.symbol}")

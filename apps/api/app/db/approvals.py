"""Decisions about the share count of a report (spec 03, section 3.6).

The table is append-only: the newest row of a report decides, and to take an approval back is
another row. The command line and the web use the same functions.
"""

from collections.abc import Iterable
from dataclasses import asdict, dataclass
from datetime import date, datetime

from sqlalchemy import Connection, text

from app.db.write import insert

__all__ = ["OWNER", "SYSTEM", "Approval", "Decisions", "add", "add_missing", "read", "revoke"]

OWNER, SYSTEM = "owner", "system"
APPROVED, REVOKED = "approved", "revoked"


@dataclass(frozen=True)
class Approval:
    symbol: str
    accession: str
    cover_shares: float
    cover_as_of: date
    use_shares: float
    method: str
    """How the number was found, or the reason of the owner."""
    url: str
    decided_by: str
    decided_at: datetime
    ratios: str = "ok"
    unvested_shares: float | None = None
    other_day: date | None = None


@dataclass(frozen=True)
class Decisions:
    valid: list[Approval]
    """The approvals that count now, the oldest first."""
    blocked: frozenset[str]
    """Symbols with an approval that the owner took back, and none of the owner after it. The
    system may not approve anything for them."""

    def last(self, symbol: str) -> Approval | None:
        return next((one for one in reversed(self.valid) if one.symbol == symbol), None)


def read(connection: Connection) -> Decisions:
    rows = connection.execute(
        text(
            "SELECT i.symbol, a.* FROM share_approvals a JOIN instruments i "
            "ON i.id = a.instrument_id AND NOT i.is_demo ORDER BY a.decided_at, a.id"
        )
    ).all()
    newest = {}
    blocked = set()
    for row in sorted(rows, key=lambda row: row.id):
        newest[row.symbol, row.accession] = row.id
    for row in rows:
        if row.decision == REVOKED:
            blocked.add(row.symbol)
        elif row.decided_by == OWNER:
            blocked.discard(row.symbol)
    names = Approval.__dataclass_fields__
    valid = [
        Approval(**{name: getattr(row, name) for name in names})
        for row in rows
        if row.decision == APPROVED and newest[row.symbol, row.accession] == row.id
    ]
    return Decisions(valid, frozenset(blocked))


def add(connection: Connection, approvals: Iterable[Approval], decision: str = APPROVED) -> int:
    """Add a row for each. A symbol that is not an instrument is an error."""
    approvals = list(approvals)
    ids = _ids(connection)
    rows = []
    for one in approvals:
        values = asdict(one)
        rows.append({"instrument_id": ids[values.pop("symbol")], "decision": decision, **values})
    return insert(connection, "share_approvals", rows)


def add_missing(connection: Connection, approvals: Iterable[Approval]) -> int:
    """Add the ones about a report without any decision. So one that was taken back stays so."""
    ids = _ids(connection)
    decided = {
        (row.instrument_id, row.accession)
        for row in connection.execute(
            text("SELECT DISTINCT instrument_id, accession FROM share_approvals")
        )
    }
    return add(
        connection,
        [
            one
            for one in approvals
            if one.symbol in ids and (ids[one.symbol], one.accession) not in decided
        ],
    )


def revoke(connection: Connection, approval: Approval, now: datetime, reason: str) -> None:
    values = {**asdict(approval), "decided_by": OWNER, "decided_at": now, "method": reason}
    add(connection, [Approval(**values)], REVOKED)


def _ids(connection: Connection) -> dict[str, int]:
    rows = connection.execute(
        text("SELECT symbol, id FROM instruments WHERE market = 'US' AND NOT is_demo")
    )
    return {row.symbol: row.id for row in rows}

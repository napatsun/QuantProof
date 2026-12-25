"""`qts shares check`: how well the covers of the real reports are read (spec 12, section 5).

It reads the cover of every company, also where nothing waits, so that a wrong reading shows. It
stores no decision and needs no database. Everything here is from public reports of the SEC.
"""

from collections import Counter
from collections.abc import Callable, Iterable
from datetime import datetime

from app.db.approvals import Decisions

from pipelines.providers.sec_edgar import (
    AMBIGUOUS,
    CLASSES,
    FOUND,
    NOT_FETCHED,
    NOT_READ,
    NOTHING,
    Files,
    SecEdgar,
)

STATES = {
    FOUND: "says how many shares to leave out",
    NOTHING: "leaves nothing out",
    AMBIGUOUS: "ambiguous, never approved",
    NOT_READ: "the count is not in the text",
    NOT_FETCHED: "the report could not be read now",
    CLASSES: "several classes, not read",
}


def check_covers(
    files: Files,
    classes: list[dict[str, str]],
    symbols: Iterable[str],
    now: datetime,
    say: Callable[[str], None],
) -> bool:
    """True if every company was read."""
    symbols = sorted(set(symbols))
    say(f"reading the reports of {len(symbols):,} symbols, the first time takes some minutes")
    # Blocked symbols are always held, and a held count is what makes the cover be read.
    every = Decisions([], frozenset(symbols))
    result = SecEdgar(files, classes, every, lambda: now).get_fundamentals(symbols, {})
    drafts = {row.symbol: row.draft for row in result.rows if row.draft}
    counts = Counter(draft.seen for draft in drafts.values())
    for state, words in STATES.items():
        say(f"  {words}: {counts[state]:,}")
    say(f"  no count of shares: {len(result.rows) - len(drafts):,}")
    say(f"  no values could be read now: {len(result.unread):,}")
    for state in (AMBIGUOUS, NOT_READ):
        names = [symbol for symbol, draft in sorted(drafts.items()) if draft.seen == state]
        say(f"{STATES[state]}: {' '.join(names) or 'none'}")
    say(f"{STATES[FOUND]}:")
    for symbol, draft in sorted(drafts.items()):
        if draft.seen == FOUND and draft.proposed is not None:
            say(f"  {symbol}: {draft.cover:,.0f} - {draft.cover - draft.proposed:,.0f}")
            say(f"    {draft.method}")

    nobody = SecEdgar(files, classes, clock=lambda: now).get_fundamentals(symbols, {})
    approved = [row.new_approval for row in nobody.rows if row.new_approval]
    say(f"would be approved automatically, without any earlier decision: {len(approved)}")
    for one in sorted(approved, key=lambda one: one.symbol):
        say(f"  {one.symbol}: {one.use_shares:,.0f} of {one.cover_shares:,.0f}, {one.url}")
    if result.stopped:
        say(f"stopped: {result.stopped}")
    return not (result.unread or nobody.unread or counts[NOT_FETCHED])

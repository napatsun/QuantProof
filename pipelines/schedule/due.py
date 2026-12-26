"""Is everything there that should be there by now (spec 10, section 5.1)?

"Done" means that every source has the newest day that it can have, not that a run took place.
The sources and their days are in `app.db`, because the API uses the same rules.
"""

from datetime import date, datetime
from typing import Any

from app.db.sources import DAILY, FACTS, SEC, WEEKLY, Facts, to_facts
from sqlalchemy import Connection, text


def read_facts(connection: Connection) -> Facts:
    found = to_facts(connection.execute(text(FACTS)).mappings())
    connection.commit()
    return found


def expected_days(moment: datetime) -> dict[str, str]:
    """What must be there for the day to be done. `moment` is 08:11 of the day."""
    days = {source.name: source.expected(moment) for source in DAILY if source.expected}
    return {name: str(day) for name, day in days.items()} | {"cleanup": str(moment.date())}


def daily_done(facts: Facts, moment: datetime) -> bool:
    """`moment` is 08:11 of the day. The cleanup has no data, so it has to run after that."""
    for source in DAILY:
        fact = facts.get(source)
        if fact is None or fact.succeeded_at is None:
            return False
        if source.expected is None:
            if fact.succeeded_at < moment:
                return False
        elif fact.through is None or fact.through < source.expected(moment):
            return False
    return True


def weekly_done_on(facts: Facts, with_sec: bool, zone: Any) -> date | None:
    """The day of the last complete `qts weekly`. Without an email the reports are skipped."""
    days = []
    for source in WEEKLY:
        if source == SEC and not with_sec:
            continue
        fact = facts.get(source)
        if fact is None or fact.succeeded_at is None:
            return None
        days.append(fact.succeeded_at.astimezone(zone).date())
    return min(days)

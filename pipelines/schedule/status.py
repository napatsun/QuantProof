"""`qts status`: when each source was last complete, and up to which day (spec 10, section 8).

It only reads. No symbol and no price is shown.
"""

from collections.abc import Callable
from datetime import date, datetime
from typing import Any

from app.db.sources import DAILY, WEEKLY, Facts, Source, is_late
from sqlalchemy import Connection, text

from pipelines.jobs.sec import count_waiting
from pipelines.schedule.due import read_facts

type Say = Callable[[str], None]

LIST_CHECKED = """
    SELECT max(data_through) FROM ingest_runs
    WHERE job = 'reference' AND provider = 'wikipedia' AND status = 'succeeded' AND NOT is_demo
"""


def show(connection: Connection, now: datetime, say: Say) -> int:
    """The number of warnings."""
    facts = read_facts(connection)
    say(f"{'source':<26}{'last run':<11}{'last complete run':<19}{'data up to':<12}")
    late = [source for source in (*DAILY, *WEEKLY) if _line(source, facts, now, say)]
    checked: date | None = connection.execute(text(LIST_CHECKED)).scalar_one()
    say(f"the list of the S&P 500 was last checked on: {checked or 'never'}")
    say(f"share counts that wait for your approval: {count_waiting(connection, now.date())}")
    if late:
        say(
            f"WARNING: {len(late)} sources are more than 3 days late. Days on which the market or "
            "the source was closed are not counted"
        )
    return len(late)


def _line(source: Source, facts: Facts, now: datetime, say: Say) -> bool:
    fact = facts.get(source)
    if fact is None:
        say(f"{source.name:<26}never")
        return False
    done = fact.succeeded_at
    when = f"{done.astimezone(now.tzinfo):%Y-%m-%d %H:%M}" if done else "never"
    # What the date of these means is not the age of the data.
    through = str(fact.through or "-") if source.expected else "-"
    late = is_late(source, fact, now)
    warning = "LATE: more than 3 days" if late else ""
    say(f"{source.name:<26}{fact.status:<11}{when:<19}{through:<12}{warning}".rstrip())
    return late


def show_timer(config: dict[str, Any], state: dict[str, Any], installed: bool, say: Say) -> None:
    say(f"timer: {'installed' if installed else 'not installed'}")
    if commit := config.get("commit"):
        say(f"  code: {config.get('branch')} at {commit[:12]}")
    if main := config.get("main"):
        say(f"  main database: container {main['container']}, volume {main['volume']}")
    if checked := state.get("checked_at"):
        say(f"  last look: {checked}")
        problems = [f"{name} {status}" for name, status in state["jobs"].items() if status != "ok"]
        say(f"  known problems: {', '.join(problems) or 'none'}")

"""One run of the timer (spec 10, section 5.1).

launchd starts it at 08:11, 12:11 and 20:11 and every 30 minutes. Most of these end at once and
without a word: the day is done, or the database is not open.
"""

import hashlib
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, fields
from datetime import date, datetime, time, timedelta
from typing import Any

from app.db.days import MORNING, last_morning
from app.db.sources import SEC, WEEK, Facts, is_late
from sqlalchemy import Connection
from sqlalchemy.exc import OperationalError

from pipelines.schedule import due
from pipelines.schedule.database import OFF, OTHER, SCHEMA, Main, check_content, is_busy

SLOTS = (MORNING, time(12, 11), time(20, 11))
TITLE = "QuantTouchstone"
OFF_TEXT = "ยังไม่ได้เปิด Docker ข้อมูลยังไม่อัปเดต"
DATABASE = "database"
OK, PARTIAL, FAILED, STALE = "ok", "partial", "failed", "late"
WORDS = {
    OK: "กลับมาปกติ",
    PARTIAL: "ได้บางส่วน",
    FAILED: "ล้มเหลว",
    STALE: "ข้อมูลล่าช้าเกิน 3 วัน",
    OTHER: "พอร์ต 5432 ไม่ใช่ฐานหลักที่ยืนยันไว้ จึงหยุด",
    SCHEMA: "รุ่นของตารางไม่ตรงกับโค้ด จึงหยุด",
}


@dataclass
class State:
    """No symbol and no price: only the names of jobs, days and counts."""

    done: dict[str, str] = field(default_factory=dict)
    """The expected days for which everything was complete."""
    weekly_done: str | None = None
    weekly_tried: str | None = None
    slot: str | None = None
    """The last slot that was looked at."""
    tried_in: str | None = None
    """The slot of the last real run."""
    cause: str | None = None
    hold: bool = False
    """The same problem twice: wait for the next slot."""
    off_told: str | None = None
    jobs: dict[str, str] = field(default_factory=dict)
    """The status of each source that the owner knows about."""
    waiting: int | None = None
    checked_at: str | None = None

    @classmethod
    def load(cls, content: dict[str, Any]) -> State:
        known = {one.name for one in fields(cls)}
        return cls(**{name: value for name, value in content.items() if name in known})

    def save(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class World:
    """Everything outside of this module, so that a test can replace it."""

    now: Callable[[], datetime]
    """With the time zone of the computer."""
    main: Main
    with_sec: bool
    check_container: Callable[[], str | None]
    connect: Callable[[], Any]
    """A context manager with a Connection."""
    run: Callable[[str], int]
    """Run `qts daily` or `qts weekly` and return the exit code."""
    count_waiting: Callable[[Connection, date], int]
    notify: Callable[[str, str], None]
    log: Callable[[str], None]


def latest_slot(now: datetime) -> datetime:
    """The last slot that has begun, maybe yesterday."""
    today = [datetime.combine(now.date(), at, now.tzinfo) for at in SLOTS]
    yesterday = datetime.combine(now.date() - timedelta(days=1), SLOTS[-1], now.tzinfo)
    return max(slot for slot in (yesterday, *today) if slot <= now)


def tick(world: World, state: State) -> str:
    """Changes `state`. Returns in one word what happened."""
    now = world.now()
    slot = latest_slot(now)
    # All slots of a day want the same days, so a day that is done stays done until 08:11.
    morning = last_morning(now)
    expected = due.expected_days(morning)
    new_slot = state.slot != slot.isoformat()
    state.slot, state.checked_at = slot.isoformat(), now.isoformat(timespec="seconds")
    if state.done == expected and not _weekly_due(state, slot):
        return "done"

    if problem := _check(world):
        return _stop(world, state, problem, now, say=new_slot)
    try:
        with world.connect() as connection:
            if is_busy(connection):
                return "busy"
            facts = due.read_facts(connection)
    except OperationalError:
        return _stop(world, state, OFF, now, say=new_slot)

    done = _note_done(world, state, facts, morning, expected)
    weekly = _weekly_due(state, slot)
    waits = state.hold and state.tried_in == slot.isoformat()
    codes = {}
    if weekly:
        state.weekly_tried = str(slot.date())
        state.done = {}  # new reports change the ratios, so daily has to run after it
        codes["weekly"] = world.run("weekly")
        # That can take more than an hour, and another database can have the port by now.
        if problem := _check(world):
            return _stop(world, state, problem, now, say=True)
    if weekly or not (done or waits):
        codes["daily"] = world.run("daily")
        state.tried_in = slot.isoformat()
    try:
        with world.connect() as connection:
            facts = due.read_facts(connection)
            waiting = world.count_waiting(connection, now.date())
    except OperationalError:
        world.log("the database was closed during the run")
        return OFF
    done = _note_done(world, state, facts, morning, expected)
    if codes:
        cause = _cause(facts, codes)
        state.hold = not done and cause == state.cause
        state.cause = None if done else cause
    _tell(world, state, _statuses(facts, codes, world.now(), world.with_sec), facts, waiting)
    return "ran" if codes else "done" if done else "waits"


def _check(world: World) -> str | None:
    """OFF, OTHER or SCHEMA, or None if the jobs may write now."""
    if problem := world.check_container():
        return problem
    try:
        with world.connect() as connection:
            return check_content(connection, world.main)
    except OperationalError:  # it is starting, or was stopped just now
        return OFF


def _stop(world: World, state: State, problem: str, now: datetime, *, say: bool) -> str:
    if problem != OFF:
        _tell(world, state, {DATABASE: problem}, {}, state.waiting)
        if say:
            world.log(f"stopped: {problem}")
    elif say:
        world.log("skipped: Docker or the main database is not open")
        if state.off_told != str(now.date()):
            state.off_told = str(now.date())
            world.notify(TITLE, OFF_TEXT)
    return problem


def _weekly_due(state: State, slot: datetime) -> bool:
    if state.weekly_tried == str(slot.date()):
        return False
    last = state.weekly_done
    return last is None or slot.date() - date.fromisoformat(last) >= WEEK


def _note_done(
    world: World, state: State, facts: Facts, morning: datetime, expected: dict[str, str]
) -> bool:
    last = due.weekly_done_on(facts, world.with_sec, morning.tzinfo)
    state.weekly_done = str(last) if last else None
    done = due.daily_done(facts, morning)
    state.done = expected if done else {}
    return done


def _statuses(facts: Facts, codes: dict[str, int], now: datetime, with_sec: bool) -> dict[str, str]:
    """`late` is only for a run that succeeded: the source itself has nothing newer."""
    found = {DATABASE: OK}
    for source, fact in facts.items():
        if source == SEC and not with_sec:
            continue
        if fact.status == "succeeded":
            found[source.name] = STALE if is_late(source, fact, now) else OK
        else:  # `running` is a run that was killed
            found[source.name] = PARTIAL if fact.status == "partial" else FAILED
    explained = FAILED in found.values()
    for name, code in codes.items():
        # A command that failed without a source that did: it could not even start.
        found[name] = FAILED if code not in (0, 3) and not explained else OK
    return found


def _cause(facts: Facts, codes: dict[str, int]) -> str:
    """The same for the same problem. Counts are left out: they can change every time."""
    parts = [f"{name} {code}" for name, code in sorted(codes.items()) if name == "daily"]
    parts += [
        f"{source.name} {fact.status} {re.sub(r'[0-9]+', '', fact.error or '')}"
        for source, fact in sorted(facts.items(), key=lambda one: one[0].name)
        if not source.weekly
    ]
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()[:16]


def _tell(
    world: World,
    state: State,
    statuses: dict[str, str],
    facts: Facts,
    waiting: int | None,
) -> None:
    """A notification for what changed since the last one, also when it is good again."""
    counts = {
        source.name: f" {fact.received:,}/{fact.expected:,}"
        for source, fact in facts.items()
        if fact.status == "partial" and fact.received is not None and fact.expected is not None
    }
    changes = []
    for name, status in statuses.items():
        if status != state.jobs.get(name, OK):
            changes.append(f"{name}: {WORDS[status]}{counts.get(name, '')}")
        state.jobs[name] = status
    if waiting is not None and waiting != (state.waiting or 0):
        changes.append(f"รออนุมัติจำนวนหุ้น: {waiting:,}")
    state.waiting = waiting
    if changes:
        world.notify(TITLE, ", ".join(changes))

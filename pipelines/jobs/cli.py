"""`qts ingest ...` and `qts weekly` (spec 10, sections 5 and 6)."""

import argparse
import os
import sys
from collections.abc import Callable, Sequence
from datetime import UTC, date, datetime
from pathlib import Path

from app.db.engine import get_engine
from sqlalchemy import Connection

from pipelines.jobs._runs import ERRORS, EXIT_CODES, FAILED, PARTIAL, Run, explain, one_at_a_time
from pipelines.jobs.official import ingest_fx, ingest_rates
from pipelines.jobs.reference import ingest_reference
from pipelines.jobs.sec import count_waiting, ingest_sec, report
from pipelines.providers import usdthb
from pipelines.providers._http import make_get
from pipelines.providers.sec_edgar import (
    Files,
    ReferenceFileError,
    SecEdgar,
    make_fetch,
    read_reference,
)

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "data/reference"
SEC_CACHE = ROOT / "data/raw/sec_edgar"

type Step = Callable[[Connection], int]


def add_commands(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    ingest = commands.add_parser("ingest", help="read data from its source into the database")
    parts = ingest.add_subparsers(required=True)
    for name, steps, words in (
        ("reference", [reference], "members of the S&P 500 from data/reference"),
        ("sec", [sec], "company reports from SEC EDGAR, needs SEC_CONTACT_EMAIL"),
        ("rates", [rates], "UST13W from the US Treasury"),
        ("fx", [ecb, fed], "USDTHB from the ECB, and from the Fed for the other days"),
    ):
        parts.add_parser(name, help=words).set_defaults(run=_runner(f"ingest {name}", steps))
    weekly = commands.add_parser("weekly", help="reference and sec, once a week")
    weekly.set_defaults(run=_runner("weekly", [reference, sec_or_skip]))


def _runner(name: str, steps: Sequence[Step]) -> Callable[[argparse.Namespace], int]:
    reads_sec = sec in steps or sec_or_skip in steps

    def run(_: argparse.Namespace) -> int:
        if not os.environ.get("DATABASE_URL"):
            print(f"qts {name}: DATABASE_URL is not set", file=sys.stderr)
            return EXIT_CODES[FAILED]
        codes = [EXIT_CODES[FAILED]]
        waiting = "unknown"
        try:
            with one_at_a_time(get_engine()) as connection:
                # One source that fails does not stop the next one.
                codes = [step(connection) for step in steps]
                if reads_sec:
                    waiting = str(count_waiting(connection, _today()))
        except ERRORS as error:
            print(f"qts {name}: FAILED: {explain(error)}", file=sys.stderr)
            codes.append(EXIT_CODES[FAILED])
        sys.stderr.flush()
        if reads_sec:  # always the last line
            print(f"share counts that wait for your approval: {waiting}", flush=True)
        worst = next((status for status in (FAILED, PARTIAL) if EXIT_CODES[status] in codes), None)
        return EXIT_CODES[worst] if worst else 0

    return run


def _today() -> date:
    return datetime.now(UTC).date()


def _step(name: str, work: Callable[[], Run]) -> int:
    """Run one job and say in one line how it went."""
    try:
        run = work()
    except (*ERRORS, ReferenceFileError) as error:
        why = str(error) if isinstance(error, ReferenceFileError) else explain(error)
        print(f"{name}: FAILED: {why}", flush=True)
        return EXIT_CODES[FAILED]
    count = f"{run.received:,}" + (f" of {run.expected:,}" if run.expected is not None else "")
    through = f" up to {run.data_through}" if run.data_through else ""
    problem = f" ({run.error})" if run.error else ""
    print(f"{name}: {run.status.upper()}: {count} read{through}{problem}", flush=True)
    return EXIT_CODES[run.status]


def reference(connection: Connection) -> int:
    return _step("reference", lambda: ingest_reference(connection, REFERENCE / "sp500.csv"))


def rates(connection: Connection) -> int:
    return _step("rates", lambda: ingest_rates(connection, make_get(), _today()))


def ecb(connection: Connection) -> int:
    return _step("fx ecb", lambda: ingest_fx(connection, make_get(), usdthb.ECB))


def fed(connection: Connection) -> int:
    return _step("fx fed", lambda: ingest_fx(connection, make_get(), usdthb.FED))


def _email() -> str:
    return os.environ.get("SEC_CONTACT_EMAIL", "").strip()


def sec_or_skip(connection: Connection) -> int:
    """In `weekly`, a source that is not set up is not a failure."""
    if not _email():
        print("sec: SKIPPED: SEC_CONTACT_EMAIL is empty", flush=True)
        return 0
    return sec(connection)


def sec(connection: Connection) -> int:
    email = _email()
    if not email:
        print("sec: FAILED: SEC_CONTACT_EMAIL is empty", flush=True)
        return EXIT_CODES[FAILED]
    try:
        fetch = make_fetch(email)
    except ValueError as error:
        print(f"sec: FAILED: {error}", flush=True)
        return EXIT_CODES[FAILED]

    def work() -> Run:
        provider = SecEdgar(Files(fetch, SEC_CACHE), *read_reference(REFERENCE))
        outcome = ingest_sec(connection, provider, _today())
        report(outcome, print)
        return outcome.run

    return _step("sec", work)

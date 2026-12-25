"""`qts ingest ...` and `qts weekly` (spec 10, sections 5 and 6)."""

import argparse
import os
import sys
from collections.abc import Callable, Sequence
from datetime import UTC, date, datetime
from functools import partial
from pathlib import Path

from app.db.engine import get_engine
from sqlalchemy import Connection

from pipelines.jobs import names, trial
from pipelines.jobs._report import Report
from pipelines.jobs._runs import (
    ERRORS,
    EXIT_CODES,
    FAILED,
    PARTIAL,
    JobError,
    Run,
    explain,
    one_at_a_time,
)
from pipelines.jobs.official import ingest_fx, ingest_rates
from pipelines.jobs.prices import ingest_btc, ingest_prices
from pipelines.jobs.reference import ingest_assets, ingest_reference
from pipelines.jobs.sec import count_waiting, ingest_sec, report
from pipelines.jobs.valuations import calculate
from pipelines.providers import usdthb
from pipelines.providers._http import make_get
from pipelines.providers.alpaca import Alpaca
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
        ("reference", [reference, assets], "the S&P 500, funds and BTC from data/reference"),
        ("sec", [sec], "company reports from SEC EDGAR, needs SEC_CONTACT_EMAIL"),
        ("rates", [rates], "UST13W from the US Treasury"),
        ("fx", [ecb, fed], "USDTHB from the ECB, and from the Fed for the other days"),
    ):
        parts.add_parser(name, help=words).set_defaults(run=_runner(f"ingest {name}", steps))
    weekly = commands.add_parser("weekly", help="reference and sec, once a week")
    weekly.set_defaults(run=_runner("weekly", [reference, assets, sec_or_skip]))
    for group, name, step, words in (
        (parts, "prices", prices, "stocks, funds, dividends and splits from Alpaca, needs its key"),
        (parts, "btc", btc, "BTC/USD from Alpaca, needs its key"),
        (commands, "valuations", valuations, "ratios from the reports and prices we have"),
    ):
        command = group.add_parser(name, help=words)
        _add_details(command)
        title = name if group is commands else f"ingest {name}"
        command.set_defaults(run=partial(_with_details, title, step))
    small = commands.add_parser(
        "trial", help="tests with the real source: five stocks, SPY and BTC in their own database"
    ).add_subparsers(required=True)
    start = small.add_parser("run", help="make the database, or make it again, and test the ingest")
    _add_details(start)
    start.set_defaults(run=run_trial)
    words = "how Alpaca answers for symbols that changed: counts only, nothing is stored"
    small.add_parser("names", help=words).set_defaults(run=run_names)
    small.add_parser("drop", help="delete that database").set_defaults(run=drop_trial)


def _add_details(parser: argparse.ArgumentParser) -> None:
    words = "also show symbols and days: only for the owner, never for an AI"
    parser.add_argument("--details", action="store_true", help=words)


def _with_details(
    name: str, step: Callable[[Connection, bool], int], arguments: argparse.Namespace
) -> int:
    return _runner(name, [lambda connection: step(connection, arguments.details)])(arguments)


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


def _now() -> datetime:
    return datetime.now(UTC)


def _today() -> date:
    return _now().date()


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


def assets(connection: Connection) -> int:
    return _step("assets", lambda: ingest_assets(connection, REFERENCE / "assets.csv"))


def _reported(name: str, work: Callable[[], Report], details: bool) -> int:
    """Like `_step`, and then the counts of the report."""
    made: list[Report] = []

    def run() -> Run:
        made.append(work())
        return made[0].run

    code = _step(name, run)
    for found in made:
        found.show(partial(print, flush=True), details)
    return code


def _alpaca() -> Alpaca:
    """The keys are only read here. Real prices stay on the computer of the owner."""
    if os.environ.get("RUN_MODE", "local").strip() != "local":
        raise JobError("data of Alpaca is only for RUN_MODE=local")
    names = "ALPACA_API_KEY_ID", "ALPACA_API_SECRET_KEY"
    first, second = (os.environ.get(name, "").strip() for name in names)
    if not (first and second):
        raise JobError(f"{names[0]} or {names[1]} is empty")
    return Alpaca((first, second))


def prices(connection: Connection, details: bool) -> int:
    return _reported("prices", lambda: ingest_prices(connection, _alpaca(), _now()), details)


def btc(connection: Connection, details: bool) -> int:
    return _reported("btc", lambda: ingest_btc(connection, _alpaca(), _now()), details)


def valuations(connection: Connection, details: bool) -> int:
    return _reported("valuations", lambda: calculate(connection, _today()), details)


def run_trial(arguments: argparse.Namespace) -> int:
    details = arguments.details

    def work(url: str) -> bool:
        _alpaca()  # nothing is made without the keys
        return trial.run(
            url,
            REFERENCE / "sp500.csv",
            first=[assets, sec_or_skip],
            each=[partial(step, details=details) for step in (prices, btc, valuations)],
            now=_now,
            say=partial(print, flush=True),
        )

    return _trial("run", work)


def run_names(_: argparse.Namespace) -> int:
    def work(_: str) -> bool:
        source = _alpaca()
        with get_engine().connect() as connection:
            return names.count_names(connection, source, partial(print, flush=True))

    return _trial("names", work)


def drop_trial(_: argparse.Namespace) -> int:
    def work(url: str) -> bool:
        gone = trial.drop(url)
        print("the trial database is deleted" if gone else "there is no trial database")
        return True

    return _trial("drop", work)


def _trial(name: str, work: Callable[[str], bool]) -> int:
    url = os.environ.get("DATABASE_URL")
    if not url:
        print(f"qts trial {name}: DATABASE_URL is not set", file=sys.stderr)
        return EXIT_CODES[FAILED]
    try:
        return 0 if work(url) else EXIT_CODES[FAILED]
    except ERRORS as error:
        print(f"qts trial {name}: FAILED: {explain(error)}", file=sys.stderr)
        return EXIT_CODES[FAILED]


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

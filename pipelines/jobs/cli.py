"""`qts ingest ...`, `qts daily` and `qts weekly` (spec 10, sections 5 and 6)."""

import argparse
import os
import sys
from collections.abc import Callable, Sequence
from datetime import UTC, date, datetime
from functools import partial
from pathlib import Path

from app.db.approvals import add_missing, read
from app.db.engine import get_engine
from sqlalchemy import Connection, text

from pipelines.jobs import covers, names, shares, trial
from pipelines.jobs import purge as purging
from pipelines.jobs._days import finished_sessions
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
    recorded,
)
from pipelines.jobs._sequence import Step, run_steps
from pipelines.jobs.cleanup import delete_expired
from pipelines.jobs.indicators import calculate_indicators
from pipelines.jobs.official import ingest_fx, ingest_rates
from pipelines.jobs.prices import ingest_btc, ingest_prices
from pipelines.jobs.reference import BY_HAND, ingest_assets, ingest_reference, members_on
from pipelines.jobs.sec import count_waiting, ingest_sec, report
from pipelines.jobs.valuations import calculate
from pipelines.providers import usdthb
from pipelines.providers._http import make_get
from pipelines.providers.alpaca import NAME as ALPACA
from pipelines.providers.alpaca import Alpaca
from pipelines.providers.sec_edgar import (
    Files,
    ReferenceFileError,
    SecEdgar,
    make_fetch,
    read_approvals,
    read_classes,
)

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "data/reference"
SEC_CACHE = ROOT / "data/raw/sec_edgar"

type Work = Callable[[Connection], int]


def add_commands(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    ingest = commands.add_parser("ingest", help="read data from its source into the database")
    parts = ingest.add_subparsers(required=True)
    for name, steps, words in (
        (
            "reference",
            [reference, assets, approvals],
            "the S&P 500, funds and BTC from data/reference",
        ),
        ("sec", [sec], "company reports from SEC EDGAR, needs SEC_CONTACT_EMAIL"),
        ("rates", [rates], "UST13W from the US Treasury"),
        ("fx", [ecb, fed], "USDTHB from the ECB, and from the Fed for the other days"),
    ):
        parts.add_parser(name, help=words).set_defaults(run=_runner(f"ingest {name}", steps))
    for name, run, words in (
        ("daily", run_daily, "everything that is new since the last time, from every source"),
        ("weekly", run_weekly, "reference and sec, once a week"),
    ):
        command = commands.add_parser(name, help=words)
        words = "for the timer: no symbol in the output, and a missing key of Alpaca is a failure"
        command.add_argument("--scheduled", action="store_true", help=words)
        command.set_defaults(run=run)
    for name, step, words in (
        ("prices", prices, "stocks, funds, dividends and splits from Alpaca, needs its key"),
        ("btc", btc, "BTC/USD from Alpaca, needs its key"),
    ):
        command = parts.add_parser(name, help=words)
        _add_details(command)
        words = "ask again for every day without a price, not only for those that are due"
        command.add_argument("--retry-missing", action="store_true", help=words)
        command.set_defaults(run=partial(_with_retry, f"ingest {name}", step))
    command = commands.add_parser("valuations", help="ratios from the reports and prices we have")
    _add_details(command)
    command.set_defaults(run=partial(_with_details, "valuations", valuations))
    _add_shares(commands.add_parser("shares", help="your decisions about share counts"))
    _add_purge(commands.add_parser("purge", help="delete everything of a source, for ever"))
    small = commands.add_parser(
        "trial", help="tests with the real source: five stocks, SPY and BTC in their own database"
    ).add_subparsers(required=True)
    start = small.add_parser("run", help="make the database, or make it again, and test the ingest")
    _add_details(start)
    start.set_defaults(run=run_trial)
    words = "how Alpaca answers for symbols that changed: counts only, nothing is stored"
    small.add_parser("names", help=words).set_defaults(run=run_names)
    small.add_parser("drop", help="delete that database").set_defaults(run=drop_trial)


def _add_purge(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--source", required=True, choices=purging.SOURCES)
    parser.add_argument("--dry-run", action="store_true", help="only show what would be deleted")
    parser.add_argument("--yes", action="store_true", help="do not ask for the name of the source")
    parser.set_defaults(run=run_purge)


def run_purge(arguments: argparse.Namespace) -> int:
    def work(connection: Connection) -> int:
        _only_local()
        return purging.purge(
            get_engine(),
            connection,
            os.environ["DATABASE_URL"],
            ROOT,
            arguments.source,
            _say,
            None if arguments.yes else _ask,
            dry_run=arguments.dry_run,
        )

    return _runner("purge", [work])(arguments)


def _add_shares(parser: argparse.ArgumentParser) -> None:
    parts = parser.add_subparsers(required=True)
    words = "what is approved and what waits"
    parts.add_parser("list", help=words).set_defaults(run=_shares("list", _list_shares))
    one = parts.add_parser("approve", help="show the evidence, and store it after you confirm")
    shares.add_arguments(one)
    one.set_defaults(run=_shares("approve", _approve_shares))
    words = "take an approval back, and stop automatic ones for this symbol"
    back = parts.add_parser("revoke", help=words)
    back.add_argument("symbol", type=str.upper)
    back.add_argument("--accession", help="of the report, if it is not the newest approval")
    back.add_argument("--reason", default="taken back by the owner")
    back.set_defaults(run=_shares("revoke", _revoke_shares))
    words = "read the cover of every report and show how well it works, nothing is approved"
    check = parts.add_parser("check", help=words)
    words = "folder with reports of the SEC, to read them again as they are"
    check.add_argument("--cache", type=Path, metavar="FOLDER", help=words)
    check.set_defaults(run=check_covers)


def check_covers(arguments: argparse.Namespace) -> int:
    """Without a database."""
    if not _email():
        print("qts shares check: FAILED: SEC_CONTACT_EMAIL is empty", file=sys.stderr)
        return EXIT_CODES[FAILED]
    try:
        fetch = make_fetch(_email())
    except ValueError as error:
        print(f"qts shares check: FAILED: {error}", file=sys.stderr)
        return EXIT_CODES[FAILED]
    if arguments.cache is None:
        files = Files(fetch, SEC_CACHE)
    elif arguments.cache.is_dir():
        files = Files(fetch, arguments.cache, max_age=float("inf"))
    else:
        print("qts shares check: FAILED: there is no such folder", file=sys.stderr)
        return EXIT_CODES[FAILED]
    symbols = members_on(REFERENCE / "sp500.csv", _today())
    complete = covers.check_covers(files, read_classes(REFERENCE), symbols, _now(), _say)
    return 0 if complete else EXIT_CODES[PARTIAL]


type Decide = Callable[[Connection, argparse.Namespace], bool]


def _shares(name: str, work: Decide) -> Callable[[argparse.Namespace], int]:
    def run(arguments: argparse.Namespace) -> int:
        def step(connection: Connection) -> int:
            return 0 if work(connection, arguments) else EXIT_CODES[FAILED]

        return _runner(f"shares {name}", [step])(arguments)

    return run


def _list_shares(connection: Connection, _: argparse.Namespace) -> bool:
    shares.show_all(connection, _say)
    return True


def _approve_shares(connection: Connection, arguments: argparse.Namespace) -> bool:
    choice = shares.Choice(
        symbol=arguments.symbol,
        use=arguments.use,
        reason=arguments.reason,
        unvested=arguments.unvested,
        other_day=arguments.other_day,
        after_merger=arguments.after_merger,
    )
    return shares.approve(connection, choice, _now(), _say, _ask)


def _revoke_shares(connection: Connection, arguments: argparse.Namespace) -> bool:
    symbol, accession = arguments.symbol, arguments.accession
    shares.take_back(connection, symbol, accession, arguments.reason, _now(), _say)
    return True


def _say(line: str) -> None:
    print(line, flush=True)


def _ask(question: str) -> str:
    """What the owner types. Nothing, if nobody is there."""
    try:
        return input(question)
    except EOFError:
        return ""


def _add_details(parser: argparse.ArgumentParser) -> None:
    words = "also show symbols and days: only for the owner, never for an AI"
    parser.add_argument("--details", action="store_true", help=words)


def _with_details(
    name: str, step: Callable[[Connection, bool], int], arguments: argparse.Namespace
) -> int:
    return _runner(name, [lambda connection: step(connection, arguments.details)])(arguments)


def _with_retry(
    name: str, step: Callable[[Connection, bool, bool], int], arguments: argparse.Namespace
) -> int:
    details, retry = arguments.details, arguments.retry_missing
    return _runner(name, [lambda connection: step(connection, details, retry)])(arguments)


def _runner(name: str, steps: Sequence[Work]) -> Callable[[argparse.Namespace], int]:
    reads_sec = sec in steps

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
        if reads_sec:
            _say_waiting(waiting)
        return _worst(codes)

    return run


def _say_waiting(count: str) -> None:
    """Always the last line."""
    print(f"share counts that wait for your approval: {count}", flush=True)


def _worst(codes: Sequence[int]) -> int:
    """`failed` before `partial`: a source that gave nothing must not look like a few symbols."""
    worst = next((status for status in (FAILED, PARTIAL) if EXIT_CODES[status] in codes), None)
    return EXIT_CODES[worst] if worst else 0


def run_daily(arguments: argparse.Namespace) -> int:
    """Phase 1 of the table in spec 10, section 5. The minutes are 30 together."""
    by_hand = ". Run `qts ingest prices` yourself, it has no limit"
    skip = not arguments.scheduled and not any(_keys())
    return _run_all(
        "daily",
        [
            Step("prices", partial(_daily_prices, skip=skip), 15, by_hand),
            Step("btc", partial(_daily_btc, skip=skip), 3),
            Step("rates", rates, 3),
            Step("fx ecb", ecb, 1.5),
            Step("fx fed", fed, 1.5),
            Step("valuations", partial(_daily_values, "valuations", calculate, skip), 2.5),
            Step(
                "indicators", partial(_daily_values, "indicators", calculate_indicators, skip), 2.5
            ),
            Step("cleanup", cleanup, 1),
        ],
    )


def run_weekly(arguments: argparse.Namespace) -> int:
    """The minutes are 90 together."""
    hide = arguments.scheduled
    code = _run_all(
        "weekly",
        [
            Step("reference", partial(reference, hide=hide), 1),
            Step("assets", partial(assets, hide=hide), 1),
            Step("approvals", partial(approvals, hide=hide), 1),
            Step("sec", partial(sec_or_skip, hide=hide), 87),
        ],
    )
    waiting = "unknown"
    if os.environ.get("DATABASE_URL"):
        try:
            with get_engine().connect() as connection:
                waiting = str(count_waiting(connection, _today()))
        except ERRORS as error:
            print(f"qts weekly: {explain(error)}", file=sys.stderr, flush=True)
    _say_waiting(waiting)
    return code


def _run_all(name: str, steps: Sequence[Step]) -> int:
    if not os.environ.get("DATABASE_URL"):
        print(f"qts {name}: DATABASE_URL is not set", file=sys.stderr)
        return EXIT_CODES[FAILED]
    try:
        if name == "daily":
            _only_local()
        return _worst(run_steps(get_engine(), steps, _say))
    except ERRORS as error:
        print(f"qts {name}: FAILED: {explain(error)}", file=sys.stderr, flush=True)
        return EXIT_CODES[FAILED]


def _now() -> datetime:
    return datetime.now(UTC)


def _today() -> date:
    return _now().date()


def _step(name: str, work: Callable[[], Run], *, hide: bool = False) -> int:
    """Run one job and say in one line how it went.

    `hide` is for the jobs whose errors name a symbol: the ones about data/reference.
    """
    try:
        run = work()
    except (*ERRORS, ReferenceFileError) as error:
        why = str(error) if isinstance(error, ReferenceFileError) else explain(error)
        if hide and type(error) in (JobError, ReferenceFileError):
            why = "a file in data/reference is not correct, or was not read yet. "
            why += "Run `qts ingest reference` and `qts ingest sec` to see more"
        print(f"{name}: FAILED: {why}", flush=True)
        return EXIT_CODES[FAILED]
    count = f"{run.received:,}" + (f" of {run.expected:,}" if run.expected is not None else "")
    through = f" up to {run.data_through}" if run.data_through else ""
    problem = f" ({run.error})" if run.error else ""
    print(f"{name}: {run.status.upper()}: {count} read{through}{problem}", flush=True)
    return EXIT_CODES[run.status]


def reference(connection: Connection, *, hide: bool = False) -> int:
    file = REFERENCE / "sp500.csv"
    return _step("reference", lambda: ingest_reference(connection, file), hide=hide)


def assets(connection: Connection, *, hide: bool = False) -> int:
    file = REFERENCE / "assets.csv"
    return _step("assets", lambda: ingest_assets(connection, file), hide=hide)


def approvals(connection: Connection, *, hide: bool = False) -> int:
    """The decisions from before there was a table. It never changes a decision that is there."""

    def work() -> Run:
        with recorded(connection, "approvals", BY_HAND) as run:
            found = read_approvals(REFERENCE)
            add_missing(connection, found)
            run.expected = run.received = len(found)
        return run

    return _step("approvals", work, hide=hide)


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


def _only_local() -> None:
    if os.environ.get("RUN_MODE", "local").strip() != "local":
        raise JobError("data of Alpaca and Finnhub is only for RUN_MODE=local")


KEYS = "ALPACA_API_KEY_ID", "ALPACA_API_SECRET_KEY"


def _keys() -> tuple[str, str]:
    """The keys are only read here. Real prices stay on the computer of the owner."""
    return os.environ.get(KEYS[0], "").strip(), os.environ.get(KEYS[1], "").strip()


def _alpaca() -> Alpaca:
    _only_local()
    keys = _keys()
    if not all(keys):
        raise JobError(f"{KEYS[0]} or {KEYS[1]} is empty")
    return Alpaca(keys)


def _recorded_alpaca(connection: Connection, job: str) -> Alpaca:
    """In `daily` a missing key is in `ingest_runs` too, so that `qts status` can see it."""
    try:
        return _alpaca()
    except JobError:
        with recorded(connection, job, ALPACA):
            raise


NO_KEY = f"SKIPPED: {KEYS[0]} and {KEYS[1]} are empty"


def _daily_prices(connection: Connection, *, skip: bool) -> int:
    if skip:
        _say(f"prices: {NO_KEY}")
        return 0
    before = connection.execute(
        text(
            "SELECT max(data_through) FROM ingest_runs "
            "WHERE job = 'prices' AND status = 'succeeded' AND NOT is_demo"
        )
    ).scalar_one()
    connection.commit()

    def work() -> Run:
        return ingest_prices(connection, _recorded_alpaca(connection, "prices"), _now()).run

    code = _step("prices", work)
    last = finished_sessions(_now())[-1]
    if code == 0 and before == last:
        _say(f"prices: no trading day has ended after {last}, so there are no new prices")
    return code


def _daily_btc(connection: Connection, *, skip: bool) -> int:
    if skip:
        _say(f"btc: {NO_KEY}")
        return 0
    return _step(
        "btc", lambda: ingest_btc(connection, _recorded_alpaca(connection, "btc"), _now()).run
    )


def _daily_values(
    name: str, work: Callable[[Connection, date], Report], skip: bool, connection: Connection
) -> int:
    """`skip`: without a key there may never have been a price, and that is no failure."""
    if skip:
        prices_found = connection.execute(
            text("SELECT EXISTS (SELECT 1 FROM prices_daily WHERE source = :source)"),
            {"source": ALPACA},
        ).scalar_one()
        connection.commit()
        if not prices_found:
            _say(f"{name}: SKIPPED: there are no prices")
            return 0
    return _step(name, lambda: work(connection, _today()).run)


def cleanup(connection: Connection) -> int:
    return _step("cleanup", lambda: delete_expired(connection, _now()))


def prices(connection: Connection, details: bool, retry_missing: bool = False) -> int:
    def work() -> Report:
        return ingest_prices(connection, _alpaca(), _now(), retry_missing=retry_missing)

    return _reported("prices", work, details)


def btc(connection: Connection, details: bool, retry_missing: bool = False) -> int:
    def work() -> Report:
        return ingest_btc(connection, _alpaca(), _now(), retry_missing=retry_missing)

    return _reported("btc", work, details)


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


def sec_or_skip(connection: Connection, *, hide: bool = False) -> int:
    """In `weekly`, a source that is not set up is not a failure."""
    if not _email():
        print("sec: SKIPPED: SEC_CONTACT_EMAIL is empty", flush=True)
        return 0
    return sec(connection, hide=hide)


def sec(connection: Connection, *, hide: bool = False) -> int:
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
        # Without this, a database from before the table would lose the first approvals.
        add_missing(connection, read_approvals(REFERENCE))
        connection.commit()
        decisions = read(connection)
        provider = SecEdgar(Files(fetch, SEC_CACHE), read_classes(REFERENCE), decisions, _now)
        outcome = ingest_sec(connection, provider, _today())
        if not hide:
            report(outcome, print)
        return outcome.run

    return _step("sec", work, hide=hide)

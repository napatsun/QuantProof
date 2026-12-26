"""`qts backtest`, `qts audit` and `qts mc`: the research of the API without its limits (spec 10,
section 6).

Only this file of `pipelines` may use the services of the API (spec 02, section 4). They check the
request, do the work and show the result, so a result is the same from both.

Only a backtest of a family and an audit of real data are stored, as a job of the owner. They hold
the lock of the worker, so neither the worker nor `qts purge` is at work meanwhile. Everything else
is only printed, and lets go of the database before the long part.
"""

import argparse
import json
import os
import signal
import sys
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from multiprocessing import get_context, parent_process
from pathlib import Path
from typing import Any
from uuid import UUID

from app.db import queue
from app.db.engine import get_engine
from app.db.jobs import (
    BACKTEST,
    PRICE,
    SYNTHETIC,
    AuditResult,
    CheckResult,
    HiddenFamilyError,
    NoFamilyError,
    OwnerWriter,
    Result,
    RunResult,
)
from app.db.read import Reader
from app.db.research import Audit, Run, Simulation
from app.db.research import job as find_job
from app.db.research import run as find_run
from app.errors import ApiError
from app.schemas import Envelope, Model
from app.services import audits, calculate, montecarlo, requests, runs
from app.services.requests import NO_LIMITS, Prepared
from app.worker import Load, Stop, Tick
from pydantic import ValidationError
from quanttouchstone.audit.simulated import Mapper
from quanttouchstone.backtest import BacktestError
from sqlalchemy import Engine, text

from pipelines.jobs._runs import ERRORS, JobError, explain
from pipelines.schedule.database import (
    OFF,
    OTHER,
    SCHEMA,
    check_container,
    check_content,
    docker,
    load_main,
    local_address,
)
from pipelines.schedule.place import Place, ScheduleError, read_json

LONG_SECONDS = 600
"""The limit of the API. Above it, the owner is asked first."""
WAIT_SECONDS = 60
REPORT_SECONDS, SAY_SECONDS = 1.0, 5.0
STOPPED = 130  # as a shell says it after Ctrl+C
NO_ID = UUID(int=0)
"""Of something that is not stored. It is never printed."""
WARNING = (
    "WARNING: this is made from real market data. It is only for you: do not publish it and do "
    "not give it to an AI (docs/specs/03-data-sources.md)."
)
NOT_COUNTED = (
    "No trial was counted and nothing was stored. There is no run_id, so `qts audit` cannot be "
    "used with this result."
)
NOT_STORED = "Nothing was stored."
PROBLEMS = {
    OFF: "it is off, start it with `make dev`",
    OTHER: "another database is on its port",
    SCHEMA: "its tables are of another version, run `make dev`",
}


class BacktestCommand(requests.BacktestFields):
    family_id: UUID | None = None


@dataclass(frozen=True)
class Plan:
    """What a command found out before the long part."""

    job: Prepared
    load: Load
    is_demo: bool
    session: str | None = None
    is_stored: bool = False
    processes: int = 1
    note: str = NOT_STORED


def add_commands(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    backtest = _command(commands, "backtest", "a strategy on past prices, without the limits")
    _add_body(
        backtest,
        "like the body of POST /backtests, also with `symbol`. With a `family_id` the run is "
        "stored and its trials are counted, without it both are not",
    )
    backtest.set_defaults(run=partial(_run, "backtest", _plan_backtest))

    audit = _command(commands, "audit", "the audit of a stored run, without the limits")
    audit.add_argument("run_id", type=UUID)
    audit.add_argument("--paths", type=int, help="random rounds, by default 10,000")
    audit.add_argument("--seed", type=int, default=42)
    audit.set_defaults(run=partial(_run, "audit", _plan_audit))

    simulation = _command(commands, "mc", "a Monte Carlo, only printed, without the limits")
    simulation.add_argument("--kind", required=True, choices=montecarlo.KINDS)
    _add_body(simulation, "like the body of POST /montecarlo/{kind}, also with `symbol`")
    simulation.add_argument(
        "--processes",
        type=int,
        default=os.process_cpu_count() or 1,
        help="only for synthetic, by default %(default)s",
    )
    simulation.set_defaults(run=partial(_run, "mc", _plan_simulation))


def _command(
    commands: argparse._SubParsersAction[argparse.ArgumentParser], name: str, words: str
) -> argparse.ArgumentParser:
    parser = commands.add_parser(name, help=words).add_subparsers(required=True).add_parser("run")
    parser.add_argument("--demo", action="store_true", help="made-up data, nothing is stored")
    words = f"do not ask, also if it takes more than {LONG_SECONDS // 60} minutes"
    parser.add_argument("--yes", action="store_true", help=words)
    return parser


def _add_body(parser: argparse.ArgumentParser, words: str) -> None:
    body = parser.add_mutually_exclusive_group(required=True)
    body.add_argument("file", nargs="?", type=Path, help=f"JSON {words}")
    body.add_argument("--json", help="the same, but the text and not a file")


# --- the way of every command


def _run(name: str, plan: Callable[..., Plan], arguments: argparse.Namespace) -> int:
    try:
        with _stopped_by_signals():
            if not arguments.demo:
                _say(WARNING)
            _do(plan, arguments)
    except KeyboardInterrupt:
        _say(f"qts {name}: stopped, nothing was stored")
        return STOPPED
    except _EXPECTED as error:
        _say(f"qts {name}: FAILED: {_describe(error)}")
        return 1
    return 0


def _do(make: Callable[..., Plan], arguments: argparse.Namespace) -> None:
    if not os.environ.get("DATABASE_URL"):
        raise JobError("DATABASE_URL is not set")
    if not arguments.demo and os.environ.get("RUN_MODE", "local").strip() != "local":
        raise JobError("real data is only for RUN_MODE=local. Use --demo")
    engine = get_engine()
    with engine.connect() as connection:
        plan = make(connection, arguments)
    if plan.is_stored:
        _need_main(engine)
    _announce(plan, ask=not arguments.yes)
    data = _store(engine, plan) if plan.is_stored else _only_print(engine, plan)
    print(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), flush=True)
    if plan.is_stored:
        _say(f"Stored as {plan.job.kind} {data['data']['id']}.")
    else:
        _say(plan.note)


def _announce(plan: Plan, *, ask: bool) -> None:
    seconds = plan.job.content["seconds"] / plan.processes
    minutes = "less than a minute" if seconds < 60 else f"about {seconds / 60:,.0f} minutes"
    _say(f"Estimated time: {minutes}")
    if ask and seconds > LONG_SECONDS and _ask("Type yes to start: ") != "yes":
        raise JobError("not started. Without a question: --yes")


def _only_print(engine: Engine, plan: Plan) -> dict[str, Any]:
    with engine.connect() as connection:
        work = plan.load(_reader(connection, plan), _as_stored(plan.job.request))
    # No connection is open during the work: `VACUUM FULL` of `qts purge` would wait for it.
    result = work(_ticker())
    with engine.connect() as connection:
        shown = _show(_reader(connection, plan), plan, result)
    return {**shown, "note": plan.note}


def _store(engine: Engine, plan: Plan) -> dict[str, Any]:
    """The same row, the same writer and the same single transaction as for a job of the API."""
    family_id = plan.job.family_id
    if family_id is None:
        raise JobError("only a job of a family is stored")
    with _alone(engine):
        writer = OwnerWriter(engine)
        job_id = writer.start_job(family_id, plan.job.kind, plan.job.request, plan.job.sources)
        try:
            tick = _ticker(lambda share: queue.report(engine, job_id, share))
            with engine.connect() as connection:
                reader = _reader(connection, plan)
                result = plan.load(reader, _as_stored(plan.job.request))(tick)
            if not writer.save(job_id, result):
                raise Stop
        except Stop:
            raise JobError("the job was cancelled, nothing was stored") from None
        except KeyboardInterrupt:
            if not queue.end(engine, job_id, "interrupted") and _has_succeeded(engine, job_id):
                raise JobError(f"stopped, but {plan.job.kind} {job_id} was stored") from None
            raise
        except Exception as error:
            code = getattr(error, "code", None)
            queue.end(engine, job_id, "failed", code if isinstance(code, str) else "INTERNAL")
            raise
    with engine.connect() as connection:
        reader = _reader(connection, plan)
        if plan.job.kind == BACKTEST:
            return _dump(runs.show_run(reader, job_id), "equity")
        return _dump(audits.show_audit(reader, job_id))


def _has_succeeded(engine: Engine, job_id: UUID) -> bool:
    with engine.connect() as connection:
        found = find_job(Reader(connection, is_demo=False), job_id)
        return found is not None and found["status"] == "succeeded"


@contextmanager
def _alone(engine: Engine) -> Iterator[None]:
    """The turn of the worker. It is never taken away from somebody else."""
    if found := queue.running(engine):
        _say(f"Waiting for the {found[0]} {found[1]}, at most {WAIT_SECONDS} seconds")
    with queue.no_worker(engine, WAIT_SECONDS) as free:
        if not free:
            found = queue.running(engine)
            who = f"the {found[0]} {found[1]}" if found else "another command, like `qts purge`,"
            raise JobError(f"{who} still runs. Wait for its end or cancel it, and run this again")
        yield


def _need_main(engine: Engine) -> None:
    """Spec 10, section 5.1: nothing is stored in a database that the owner did not confirm."""
    config = read_json(Place.of(Path.home()).config)
    main = load_main(config)
    local_address(os.environ["DATABASE_URL"])
    problem = check_container(docker(config.get("docker", "docker")), main)
    if problem is None:
        with engine.connect() as connection:
            problem = check_content(connection, main)
    if problem:
        raise JobError(f"this is not the main database as you confirmed it: {PROBLEMS[problem]}")


# --- what each command asks for


def _plan_backtest(connection: Any, arguments: argparse.Namespace) -> Plan:
    reader = Reader(connection, is_demo=arguments.demo)
    asked = BacktestCommand.model_validate(_body(reader, arguments))
    if arguments.demo and asked.family_id:
        raise JobError("with --demo nothing is stored, so leave family_id out")
    found = requests.resolve(reader, asked, asked.family_id, NO_LIMITS)
    job = requests.prepare(reader, found, asked, _now())
    return Plan(
        job,
        calculate.load_backtest,
        arguments.demo,
        is_stored=asked.family_id is not None,
        note=NOT_COUNTED,
    )


def _plan_audit(connection: Any, arguments: argparse.Namespace) -> Plan:
    session = _session_of(connection, arguments.run_id) if arguments.demo else None
    reader = Reader(connection, is_demo=arguments.demo, session=session)
    sent = audits.AuditRequest.model_validate({"paths": arguments.paths, "seed": arguments.seed})
    job = audits.prepare(reader, arguments.run_id, sent, audits.LOCAL, NO_LIMITS)
    return Plan(job, audits.load_audit, arguments.demo, session, is_stored=not arguments.demo)


def _plan_simulation(connection: Any, arguments: argparse.Namespace) -> Plan:
    if arguments.processes < 1:
        raise JobError("--processes must be at least 1")
    kind: montecarlo.Kind = arguments.kind
    session = None
    if kind == PRICE:
        reader = Reader(connection, is_demo=arguments.demo)
        price = montecarlo.PriceRequest.model_validate(_body(reader, arguments))
        job = montecarlo.prepare_price(reader, price, NO_LIMITS, _now())
        return Plan(job, montecarlo.load(kind), arguments.demo)
    sent = montecarlo.REQUESTS[kind].model_validate(_json(arguments))
    if arguments.demo:
        session = _session_of(connection, sent.run_id)
    reader = Reader(connection, is_demo=arguments.demo, session=session)
    job = montecarlo.prepare_of_run(reader, kind, sent, audits.LOCAL, NO_LIMITS)
    processes = 1
    if kind == SYNTHETIC:
        processes = min(arguments.processes, job.content["markets"])
    return Plan(job, _with_processes(kind, processes), arguments.demo, session, processes=processes)


def _session_of(connection: Any, run_id: UUID) -> str | None:
    """A demo run belongs to the session of a browser. On this computer, all are of the owner."""
    query = "SELECT session_id FROM jobs WHERE id = :id AND scope = 'demo'"
    found: str | None = connection.execute(text(query), {"id": run_id}).scalar_one_or_none()
    connection.rollback()  # `Reader` starts its own transaction
    return found


def _json(arguments: argparse.Namespace) -> dict[str, Any]:
    try:
        content = arguments.json
        if content is None:
            content = arguments.file.read_text(encoding="utf-8")
        body = json.loads(content)
    except OSError:
        raise JobError(f"{arguments.file} cannot be read") from None
    except ValueError, RecursionError:
        raise JobError("the request is not JSON") from None
    if not isinstance(body, dict):
        raise JobError("the request must be a JSON object")
    return body


def _body(reader: Reader, arguments: argparse.Namespace) -> dict[str, Any]:
    """With the number of the instrument, which can also be given by its symbol."""
    body = _json(arguments)
    if "symbol" in body:
        symbol = body.pop("symbol")
        if "instrument_id" in body:
            raise JobError("use symbol or instrument_id, not both")
        rows = reader.all("SELECT id FROM instruments WHERE symbol = :symbol", symbol=str(symbol))
        if len(rows) != 1:
            how_many = "more than one instrument has" if rows else "no instrument has"
            raise JobError(f"{how_many} this symbol")
        body["instrument_id"] = rows[0]["id"]
    return body


# --- more processes


def _with_processes(kind: montecarlo.Kind, processes: int) -> Load:
    if processes == 1:
        return montecarlo.load(kind)

    def load(reader: Reader, request: Mapping[str, Any]) -> Callable[[Tick], Result]:
        def mapper(work: Callable[..., Any], items: Any) -> Iterator[Any]:
            with _pool(processes) as each:
                yield from each(work, items)

        return montecarlo.load(kind, mapper)(reader, request)

    return load


@contextmanager
def _pool(processes: int) -> Iterator[Mapper]:
    """All of its processes are gone at the end, also after Ctrl+C in the middle."""
    pool = ProcessPoolExecutor(
        processes, mp_context=get_context("spawn"), initializer=_start_process
    )
    try:
        yield partial(pool.map, chunksize=1)
        pool.shutdown()
    except BaseException:
        pool.kill_workers()
        raise


def _start_process() -> None:
    """Ctrl+C reaches every process of the terminal, but only the first one deals with it."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    first = parent_process()

    def end_with_it() -> None:
        if first is not None:
            first.join()
            os._exit(1)

    threading.Thread(target=end_with_it, daemon=True).start()


# --- the result


def _show(reader: Reader, plan: Plan, result: Result) -> dict[str, Any]:
    """In the form of the API, without what only a stored result has."""
    now = _now()
    if isinstance(result, RunResult):
        row = {**result.run, "family_id": NO_ID}
        found = Run(**row, id=NO_ID, purged_at=None, created_at=now)
        unknown = ("id", "family_id", "created_at", "purged_at", "equity")
        return _dump(runs.answer(reader, found), *unknown)
    if isinstance(result, AuditResult):
        run = find_run(reader, result.report["run_id"])
        if run is None:
            raise JobError("the run is gone")
        report = Audit(**result.report, id=NO_ID, sources=list(result.sources), created_at=now)
        return _dump(audits.answer(reader, report, run), "id", "created_at")
    if isinstance(result, CheckResult):
        simulation = Simulation(
            NO_ID,
            plan.job.kind,
            plan.job.request,
            _as_stored(result.content),
            list(result.sources),
            now,
        )
        return _dump(montecarlo.answer(reader, simulation), "id", "created_at")
    raise JobError("this result cannot be shown")


def _dump[T: Model](answer: Envelope[T], *without: str) -> dict[str, Any]:
    return answer.model_dump(mode="json", exclude={"data": set(without)})


def _as_stored(content: Mapping[str, Any]) -> dict[str, Any]:
    """As it would come back from the database."""
    stored: dict[str, Any] = json.loads(json.dumps(content, allow_nan=False))
    return stored


# --- small things

_EXPECTED = (
    *ERRORS,
    ApiError,
    BacktestError,
    HiddenFamilyError,
    LookupError,
    NoFamilyError,
    ScheduleError,
    ValidationError,
)


def _describe(error: Exception) -> str:
    match error:
        case ApiError():
            return f"{error.code} {json.dumps(error.details, ensure_ascii=False)}"
        case BacktestError():
            return f"{error.code}: {error}"
        case ValidationError():
            fields = [
                f"{'.'.join(map(str, one['loc'])) or 'the request'}: {one['msg']}"
                for one in error.errors(include_url=False, include_context=False)
            ]
            return "; ".join(fields)
        case HiddenFamilyError() | NoFamilyError():
            return "the family is hidden or not there"
        case ScheduleError():
            return str(error)
        case LookupError():
            return "what this job needs is not there any more"
    return explain(error)


def _reader(connection: Any, plan: Plan) -> Reader:
    return Reader(connection, is_demo=plan.is_demo, session=plan.session)


def _ticker(report: Callable[[float], bool] | None = None) -> Tick:
    """Tells the database, and somebody who looks at the terminal, how far it is."""
    reported = said = time.monotonic()

    def tick(share: float) -> None:
        nonlocal reported, said
        now = time.monotonic()
        if report and now - reported >= REPORT_SECONDS:
            reported = now
            if not report(min(share, 1.0)):
                raise Stop
        if sys.stderr.isatty() and now - said >= SAY_SECONDS:
            said = now
            _say(f"{min(share, 1.0):.0%}")

    return tick


@contextmanager
def _stopped_by_signals() -> Iterator[None]:
    """The end of the terminal or `kill` stops a command in the same way as Ctrl+C."""

    def stop(_number: int, _frame: object) -> None:
        raise KeyboardInterrupt

    names = [name for name in ("SIGTERM", "SIGHUP") if hasattr(signal, name)]
    if threading.current_thread() is not threading.main_thread():
        names = []
    before = {name: signal.signal(getattr(signal, name), stop) for name in names}
    try:
        yield
    finally:
        for name, handler in before.items():
            signal.signal(getattr(signal, name), handler)


def _now() -> datetime:
    return datetime.now(UTC).astimezone()


def _say(line: str) -> None:
    """The result is on stdout, so that it can go into a file. This is for the owner."""
    print(line, file=sys.stderr, flush=True)


def _ask(question: str) -> str:
    """What the owner types. Nothing, if nobody is there."""
    print(question, end="", file=sys.stderr, flush=True)
    return sys.stdin.readline().strip()

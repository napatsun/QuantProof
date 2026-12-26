"""One thread that does the jobs, one after the other (spec 02, section 7).

It sleeps until `wake`, and asks the database again by itself only while that cannot be reached.
A job looks again and again whether it must stop: a run between two configs, an audit each time that
it reads its market. After a cancel or the end of the API it stops there, and nothing is kept.
"""

import logging
import time
from collections.abc import Callable, Mapping
from threading import Event, Thread
from typing import Any
from uuid import UUID

from psycopg import OperationalError as ConnectionLost
from quanttouchstone.backtest import BacktestError
from sqlalchemy import Engine
from sqlalchemy.exc import ArgumentError, InterfaceError, OperationalError

from app.db import queue
from app.db.engine import get_engine
from app.db.jobs import DemoWriter, OwnerWriter, Result, Writer
from app.db.queue import Job
from app.db.read import Reader
from app.errors import INTERNAL, NOT_FOUND, ApiError
from app.logs import kind_and_place

NO_DATABASE = (OperationalError, InterfaceError, ArgumentError, ConnectionLost)
RETRY_SECONDS = 5.0
REPORT_SECONDS = 1.0
STOP_SECONDS = 5.0
logger = logging.getLogger("app.worker")


type Tick = Callable[[float], None]
"""Called with the finished share, again and again. Raises if the job must stop."""
type Task = Callable[[Reader, Mapping[str, Any], Tick], Result]
type Work = Callable[[Tick], Result]
type Load = Callable[[Reader, Mapping[str, Any]], Work]
"""Reads what the job needs. `qts` can then let go of the database before the long part.

Only the trials of a family of the owner are still read later, one after the other."""


class Stop(Exception):
    """The job must not go on."""


def task(load: Load) -> Task:
    return lambda reader, request, tick: load(reader, request)(tick)


class Worker:
    def __init__(
        self, tasks: Mapping[str, Task], engine: Callable[[], Engine] = get_engine
    ) -> None:
        self._tasks = tasks
        self._engine = engine
        self._work = Event()
        self._closing = Event()
        self._cancelled: UUID | None = None
        self._thread: Thread | None = None

    def start(self) -> None:
        """Also continues what was waiting when the API ended."""
        self._work.set()
        # daemon: if a database does not answer, the API can still end
        self._thread = Thread(target=self._loop, name="worker", daemon=True)
        self._thread.start()

    def wake(self) -> None:
        self._work.set()

    def cancel(self, job_id: UUID) -> None:
        """Stop this job now, if it is the one that runs. The database knows already."""
        self._cancelled = job_id

    def stop(self) -> None:
        self._closing.set()
        self._work.set()
        if self._thread is not None:
            self._thread.join(STOP_SECONDS)

    def _loop(self) -> None:
        was_there = True
        while not self._closing.is_set():
            self._work.wait()
            self._work.clear()
            try:
                self.drain()
                was_there = True
            except Exception as error:
                if was_there or not isinstance(error, NO_DATABASE):  # one line for each time
                    _log("the worker waits", error=_describe(error))
                was_there = False
                self._closing.wait(RETRY_SECONDS)
                self._work.set()

    def drain(self) -> None:
        """Do every job that waits. Between two of them, `qts purge` can take its turn."""
        engine = self._engine()
        while not self._closing.is_set():
            with queue.only_worker(engine) as mine:
                if mine:
                    queue.interrupt_running(engine)
                    job = queue.take_next(engine)
                    if job is None:
                        return
                    self._do(engine, job)
            if not mine:
                self._closing.wait(REPORT_SECONDS)

    def _do(self, engine: Engine, job: Job) -> None:
        started = reported = time.monotonic()

        def tick(share: float) -> None:
            nonlocal reported
            if self._closing.is_set() or self._cancelled == job.id:
                raise Stop
            if time.monotonic() - reported >= REPORT_SECONDS:
                reported = time.monotonic()
                if not queue.report(engine, job.id, min(share, 1.0)):
                    raise Stop

        status, problem = "succeeded", None
        try:
            if not self._finish(engine, job, tick):
                status = "cancelled"
        except Stop:
            status = "interrupted" if self._closing.is_set() else "cancelled"
            if status == "interrupted":
                queue.end(engine, job.id, "interrupted")
        except NO_DATABASE:
            raise  # it stays `running`, and becomes `interrupted` when the database is back
        except Exception as error:
            status, problem = "failed", kind_and_place(error)
            queue.end(engine, job.id, "failed", _code(error))
        seconds = round(time.monotonic() - started, 1)
        _log("job", job_id=str(job.id), kind=job.kind, status=status, s=seconds, error=problem)

    def _finish(self, engine: Engine, job: Job, tick: Tick) -> bool:
        is_demo = job.scope == "demo"
        with engine.connect() as connection:
            reader = Reader(connection, is_demo=is_demo, session=job.session_id)
            result = self._tasks[job.kind](reader, job.request, tick)
        tick(1.0)
        writer: Writer = (
            DemoWriter(engine, job.session_id or "") if is_demo else OwnerWriter(engine)
        )
        return writer.save(job.id, result)


def _code(error: Exception) -> str:
    if isinstance(error, BacktestError | ApiError):
        return error.code
    return NOT_FOUND if type(error) is LookupError else INTERNAL


def _describe(error: Exception) -> str:
    """The message of a lost connection has the address in it."""
    return type(error).__name__ if isinstance(error, NO_DATABASE) else kind_and_place(error)


def _log(message: str, **fields: Any) -> None:
    given = {name: value for name, value in fields.items() if value is not None}
    logger.log(
        logging.ERROR if "error" in given else logging.INFO, message, extra={"fields": given}
    )

"""`qts schedule run`: what launchd starts. It connects `tick` to the real computer."""

import os
import re
import signal
import subprocess
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from datetime import datetime, timedelta
from pathlib import Path

from sqlalchemy import Connection, create_engine

from pipelines.jobs.sec import count_waiting
from pipelines.schedule import tick as ticking
from pipelines.schedule.database import check_container, docker, load_main
from pipelines.schedule.place import Place, ScheduleError, read_json, write_json

LIMITS = {"daily": 32 * 60, "weekly": 92 * 60}
"""Seconds. The steps have their own limits, this is for a process that hangs."""
KEEP_LOGS = timedelta(days=30)
SYSTEM_VARIABLES = ("HOME", "USER", "TMPDIR", "PATH", "LANG", "LC_ALL")

# Only lines that the jobs write on purpose. Anything else, such as a traceback, could have a
# symbol or a value in it, so it is only counted.
SAFE = re.compile(
    r"(prices|btc|rates|fx ecb|fx fed|valuations|indicators|cleanup|reference|assets|approvals|sec"
    r"|qts daily|qts weekly|share counts that wait for your approval): "
)


class Log:
    """One file for each day."""

    def __init__(self, folder: Path, now: Callable[[], datetime]) -> None:
        self.folder, self.now = folder, now

    def __call__(self, line: str) -> None:
        now = self.now()
        self.folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        with (self.folder / f"{now.date()}.log").open("a", encoding="utf-8") as file:
            file.write(f"{now:%Y-%m-%d %H:%M:%S} {line}\n")

    def delete_old(self) -> None:
        for path in self.folder.glob("????-??-??.log"):
            try:
                day = datetime.strptime(path.stem, "%Y-%m-%d").date()
            except ValueError:
                continue
            if day < (self.now() - KEEP_LOGS).date():
                path.unlink()


def run_command(
    command: Sequence[str],
    values: Mapping[str, str],
    folder: Path,
    seconds: float,
    log: Callable[[str], None],
) -> int:
    """Run a job and log its safe lines. It gets the keys of the timer and nothing else."""
    system = {name: os.environ[name] for name in SYSTEM_VARIABLES if name in os.environ}
    process = subprocess.Popen(  # noqa: S603 - our own command
        command,
        cwd=folder,
        env=system | dict(values),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
    )
    try:
        shown, _ = process.communicate(timeout=seconds)
    except subprocess.TimeoutExpired:
        process.kill()
        shown, _ = process.communicate()
        log(f"stopped after {seconds / 60:g} minutes")
    finally:
        if process.poll() is None:  # we are asked to stop ourselves
            process.terminate()
            process.wait()
    lines = shown.splitlines()
    safe = [line for line in lines if SAFE.match(line)]
    for line in safe:
        log(line)
    if len(safe) < len(lines):
        log(f"{len(lines) - len(safe)} other lines are not shown. Run the command yourself")
    return process.returncode


def show_notification(title: str, body: str) -> None:
    """Without a sound, and nothing that has to be clicked away."""
    script = (
        "on run argv\ndisplay notification (item 2 of argv) with title (item 1 of argv)\nend run"
    )
    # If it cannot be shown, the log and `qts status` have it too.
    with suppress(OSError, subprocess.TimeoutExpired):
        subprocess.run(  # noqa: S603 - a fixed script, the texts are arguments
            ["/usr/bin/osascript", "-e", script, title, body],
            capture_output=True,
            timeout=30,
        )


@contextmanager
def awake() -> Iterator[None]:
    """The Mac does not fall asleep by itself in this block. Closing the lid still works."""
    try:
        process = subprocess.Popen(["/usr/bin/caffeinate", "-i", "-w", str(os.getpid())])  # noqa: S603
    except OSError:
        yield
        return
    try:
        yield
    finally:
        process.terminate()
        process.wait()


def local_now() -> datetime:
    return datetime.now().astimezone()


def make_world(
    place: Place, log: Callable[[str], None], now: Callable[[], datetime]
) -> ticking.World:
    config, values = read_json(place.config), read_json(place.keys)
    main = load_main(config)
    if not values.get("DATABASE_URL"):
        raise ScheduleError("the keys are missing: run `qts schedule copy-env`")
    ask = docker(config.get("docker", "docker"))

    @contextmanager
    def connect() -> Iterator[Connection]:
        engine = create_engine(values["DATABASE_URL"], connect_args={"connect_timeout": 5})
        try:
            with engine.connect() as connection:
                yield connection
        finally:
            engine.dispose()

    def run(name: str) -> int:
        command = [str(place.command), name, "--scheduled"]
        log(f"start: qts {name}")
        with awake():
            code = run_command(command, values, place.app, LIMITS[name], log)
        log(f"end: qts {name}, exit code {code}")
        return code

    return ticking.World(
        now=now,
        main=main,
        with_sec=bool(values.get("SEC_CONTACT_EMAIL")),
        check_container=lambda: check_container(ask, main),
        connect=connect,
        run=run,
        count_waiting=count_waiting,
        notify=show_notification,
        log=log,
    )


def run_once(place: Place, now: Callable[[], datetime] = local_now) -> int:
    def stop(number: int, _frame: object) -> None:
        raise SystemExit(128 + number)

    signal.signal(signal.SIGTERM, stop)  # so that the running job is stopped too
    log = Log(place.logs, now)
    with place.lock() as free:
        if not free:
            return 0
        log.delete_old()
        try:
            state = ticking.State.load(read_json(place.state))
        except ScheduleError:
            state = ticking.State()  # it only costs one more run
        try:
            world = make_world(place, log, now)
            try:
                ticking.tick(world, state)
            finally:
                write_json(place.state, state.save())
        except ScheduleError as error:
            log(f"stopped: {error}")
            return 1
    return 0

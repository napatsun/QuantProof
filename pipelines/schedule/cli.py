"""`qts schedule ...` and `qts status` (spec 10, sections 5.1 and 8)."""

import argparse
import os
import shutil
import sys
from collections.abc import Callable
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.exc import SQLAlchemyError

from pipelines.schedule import run as running
from pipelines.schedule import status
from pipelines.schedule.database import docker
from pipelines.schedule.install import Launchd, Updater, confirm_database, copy_env
from pipelines.schedule.place import Place, ScheduleError, read_json

type Command = Callable[[Place, argparse.Namespace], int]


def add_commands(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    words = "when each source was last complete, and up to which day"
    commands.add_parser("status", help=words).set_defaults(run=_command(_status, mac=False))
    parts = commands.add_parser("schedule", help="the timer on a Mac").add_subparsers(required=True)
    update = parts.add_parser("update", help="get the code that the timer runs, or newer code")
    update.add_argument("--branch", help="main, or for example sprint4-staging. It is remembered")
    update.add_argument("--yes", action="store_true", help="do not ask")
    update.set_defaults(run=_command(_update))
    for name, run, words in (
        ("copy-env", _copy_env, "copy the keys that the timer needs, without showing them"),
        ("database", _database, "confirm which container and volume is the main database"),
        ("install", _install, "start the timer, also after the next login"),
        ("run", _run, "what the timer runs every time"),
    ):
        parts.add_parser(name, help=words).set_defaults(run=_command(run))
    remove = parts.add_parser("uninstall", help="remove the timer, the database is not touched")
    remove.add_argument("--all", action="store_true", help="also its code, settings and logs")
    remove.set_defaults(run=_command(_uninstall))


def _command(work: Command, *, mac: bool = True) -> Callable[[argparse.Namespace], int]:
    def run(arguments: argparse.Namespace) -> int:
        if mac and sys.platform != "darwin":
            print("qts schedule: only for macOS, see docs/runbooks/schedule.md", file=sys.stderr)
            return 1
        try:
            return work(Place.of(Path.home()), arguments)
        except ScheduleError as error:
            print(f"qts: FAILED: {error}", file=sys.stderr)
            return 1

    return run


def _say(line: str) -> None:
    print(line, flush=True)


def _ask(question: str) -> str:
    """Nothing, if nobody is there."""
    try:
        return input(question)
    except EOFError:
        return ""


def _update(place: Place, arguments: argparse.Namespace) -> int:
    done = Updater(place, _say, _ask).update(arguments.branch, yes=arguments.yes)
    return 0 if done else 1


def _copy_env(place: Place, _: argparse.Namespace) -> int:
    copy_env(place, os.environ, _say)
    return 0


def _database(place: Place, _: argparse.Namespace) -> int:
    program = shutil.which("docker")
    if program is None:
        raise ScheduleError("docker is not installed")
    return 0 if confirm_database(place, program, docker(program), _say, _ask) else 1


def _install(place: Place, _: argparse.Namespace) -> int:
    Launchd(place, _say).install()
    return 0


def _uninstall(place: Place, arguments: argparse.Namespace) -> int:
    Launchd(place, _say).uninstall(everything=arguments.all)
    return 0


def _run(place: Place, _: argparse.Namespace) -> int:
    return running.run_once(place)


def _status(place: Place, _: argparse.Namespace) -> int:
    """0 if all is well, 3 with a warning, and 1 if the database cannot be read."""
    status.show_timer(read_json(place.config), read_json(place.state), place.plist.exists(), _say)
    url = os.environ.get("DATABASE_URL") or read_json(place.keys).get("DATABASE_URL")
    if not url:
        raise ScheduleError("DATABASE_URL is not set")
    engine = create_engine(url, connect_args={"connect_timeout": 5})
    try:
        with engine.connect() as connection:
            return 3 if status.show(connection, running.local_now(), _say) else 0
    except SQLAlchemyError:
        raise ScheduleError("the database is not open, so nothing can be read from it") from None
    finally:
        engine.dispose()

"""Is the main database open, and is it really the one that the owner confirmed?

Docker is only asked questions here. Nothing is started, stopped, made or deleted.
"""

import json
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from alembic.script import ScriptDirectory
from sqlalchemy import Connection, make_url, text
from sqlalchemy.exc import ArgumentError

from pipelines.jobs._runs import INGEST_LOCK
from pipelines.schedule.place import ScheduleError

ROOT = Path(__file__).resolve().parents[2]
PORT = "5432"
SECONDS = 20
DATA = "/var/lib/postgresql"

OFF, OTHER, SCHEMA = "off", "other_database", "other_version"

type Docker = Callable[[Sequence[str]], str | None]
"""The output of a docker command, or None if it failed."""


@dataclass(frozen=True)
class Container:
    name: str
    volume: str
    folder: str
    """Of the compose file, so the owner can see which checkout it belongs to."""


@dataclass(frozen=True)
class Main:
    """The main database, as the owner confirmed it."""

    container: str
    volume: str
    database: str
    system: str
    """The identifier that Postgres gives itself when it is made: a new database has another."""


def docker(program: str) -> Docker:
    def ask(arguments: Sequence[str]) -> str | None:
        try:
            done = subprocess.run(  # noqa: S603 - only the questions below
                [program, *arguments], capture_output=True, text=True, timeout=SECONDS
            )
        except OSError, subprocess.TimeoutExpired:
            return None
        return done.stdout if done.returncode == 0 else None

    return ask


def on_port(ask: Docker) -> Container | None:
    """The running container that has port 5432 of this computer. None if there is none."""
    ids = (ask(["ps", "--quiet", "--no-trunc"]) or "").split()
    if not ids:
        return None
    # Not the whole answer: it has the environment of the containers in it.
    parts = (
        "[{{json .Name}},{{json .NetworkSettings.Ports}},{{json .Mounts}},{{json .Config.Labels}}]"
    )
    for line in (ask(["inspect", "--format", parts, *ids]) or "").splitlines():
        if not line.strip():
            continue
        name, ports, mounts, labels = json.loads(line)
        used = {one["HostPort"] for group in (ports or {}).values() for one in group or ()}
        if PORT not in used:
            continue
        volumes = [
            mount.get("Name", "")
            for mount in mounts or ()
            if mount["Type"] == "volume" and mount["Destination"].startswith(DATA)
        ]
        return Container(
            name.removeprefix("/"),
            volumes[0] if volumes else "",
            (labels or {}).get("com.docker.compose.project.working_dir", ""),
        )
    return None


def check_container(ask: Docker, main: Main) -> str | None:
    """OFF, OTHER, or None if the right container has the port."""
    found = on_port(ask)
    if found is None:
        return OFF
    return None if (found.name, found.volume) == (main.container, main.volume) else OTHER


def local_address(url: str) -> str:
    """The address with 127.0.0.1, because `localhost` could lead to another server on ::1."""
    try:
        parsed = make_url(url)
    except ArgumentError, ValueError:
        raise ScheduleError("DATABASE_URL is empty or not a valid address") from None
    redirected = {"host", "hostaddr", "port", "service"} & parsed.query.keys()
    good = parsed.host in ("127.0.0.1", "localhost") and parsed.port in (None, int(PORT))
    if not good or redirected or not parsed.database:
        raise ScheduleError(f"DATABASE_URL must be a database on 127.0.0.1:{PORT}")
    place = parsed.set(host="127.0.0.1", port=int(PORT))
    return place.render_as_string(hide_password=False)


def identity(connection: Connection) -> tuple[str, str]:
    """The name of the database and the identifier of its server."""
    row = connection.execute(
        text("SELECT current_database(), system_identifier::text FROM pg_control_system()")
    ).one()
    connection.commit()
    return row[0], row[1]


def check_content(connection: Connection, main: Main) -> str | None:
    """OTHER or SCHEMA, or None if this code may write to this database."""
    if identity(connection) != (main.database, main.system):
        return OTHER
    there = connection.execute(text("SELECT to_regclass('alembic_version')")).scalar_one()
    found = (
        connection.execute(text("SELECT version_num FROM alembic_version")).scalars().all()
        if there
        else []
    )
    connection.commit()
    return None if list(found) == [version()] else SCHEMA


def version() -> str:
    """Of the tables that this code was written for."""
    return str(ScriptDirectory(str(ROOT / "db/migrations")).get_current_head())


def is_busy(connection: Connection) -> bool:
    """Another ingest has the lock now, for example one that the owner started."""
    key = {"key": INGEST_LOCK}
    free = connection.execute(text("SELECT pg_try_advisory_lock(:key)"), key).scalar_one()
    if free:
        connection.execute(text("SELECT pg_advisory_unlock(:key)"), key)
    connection.commit()
    return not free


def load_main(config: dict[str, Any]) -> Main:
    try:
        return Main(**config["main"])
    except KeyError, TypeError:
        raise ScheduleError(
            "the main database is not confirmed: run `qts schedule database`"
        ) from None


def as_json(main: Main) -> dict[str, str]:
    return asdict(main)

"""Loads the demo data into the database (spec 03, section 10).

The version of this folder and of the formulas in FORMULAS is part of what `--if-needed` compares,
so a change there builds the demo again. Keep the code that writes demo data in this folder.
"""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from pathlib import Path

from app.db import indicators
from app.db.write import InvalidValueError
from psycopg import Error as DatabaseError
from quanttouchstone import provenance
from quanttouchstone.synthetic import DemoData, build_demo_data
from sqlalchemy import Connection, Engine, text
from sqlalchemy.exc import DBAPIError, SQLAlchemyError

from pipelines.demo._load import DemoError, count_rows, load

__all__ = ["ERRORS", "DemoError", "Outcome", "build_demo", "describe", "provider"]

# What can go wrong without a mistake in the code. `describe` explains each of them.
ERRORS = (DemoError, InvalidValueError, DatabaseError, SQLAlchemyError)

JOB = "demo_build"
BUILD_LOCK = 21_000_002  # held by one demo build at a time
FORMULAS = (Path(indicators.__file__),)
"""Files outside of this folder that the demo is calculated with."""


def loader_version(folder: Path, formulas: Iterable[Path]) -> str:
    """The same for the same code on every machine, like `provenance.code_version`."""
    parts = [provenance.code_version(folder).encode()]
    parts += [path.read_bytes().replace(b"\r\n", b"\n") for path in formulas]
    return sha256(b"".join(sha256(part).digest() for part in parts)).hexdigest()[:12]


LOADER_VERSION = loader_version(Path(__file__).parent, FORMULAS)


@dataclass(frozen=True)
class Outcome:
    built: bool
    """False if the demo was already there and nothing was done."""
    rows: int
    data_through: date


def provider(seed: int) -> str:
    """What the demo was made with: the core code, the loader and the seed."""
    return f"synthetic:{provenance.CODE_VERSION}:{LOADER_VERSION}:{seed}"


def build_demo(
    engine: Engine,
    seed: int,
    *,
    if_needed: bool = False,
    make: Callable[[int], DemoData] = build_demo_data,
) -> Outcome:
    """Write the demo in one transaction and record the run in `ingest_runs`.

    With `if_needed`, nothing is done if the latest successful run used the same code and seed and
    its rows are all still there. A failed run cannot hide that: its data was rolled back.
    """
    with engine.connect() as connection:
        connection.detach()  # closing it really ends the session, and that releases the lock
        connection.execute(text("SELECT pg_advisory_lock(:key)"), {"key": BUILD_LOCK})
        connection.commit()
        if if_needed:
            current = _current(connection, seed)
            connection.commit()
            if current is not None:
                return current
        run = _start(connection, seed)
        connection.commit()
        try:
            data = make(seed)
            rows = load(connection, data)
            through = data.prices_daily["date"].max().date()
            _finish(connection, run, rows, through)
            connection.commit()  # the data and its success together
        except BaseException as error:  # Ctrl+C too
            connection.rollback()
            _fail(connection, run, error)
            connection.commit()
            raise
        return Outcome(built=True, rows=rows, data_through=through)


def _current(connection: Connection, seed: int) -> Outcome | None:
    row = connection.execute(
        text(
            "SELECT provider, received, data_through FROM ingest_runs "
            "WHERE is_demo AND job = :job AND status = 'succeeded' ORDER BY id DESC LIMIT 1"
        ),
        {"job": JOB},
    ).one_or_none()
    if row is None or row.provider != provider(seed) or row.received != count_rows(connection):
        return None
    return Outcome(built=False, rows=row.received, data_through=row.data_through)


def _start(connection: Connection, seed: int) -> int:
    """The lock is held, so a run that still says `running` was killed."""
    connection.execute(
        text(
            "UPDATE ingest_runs SET status = 'failed', error = 'interrupted', "
            "finished_at = clock_timestamp() WHERE is_demo AND job = :job AND status = 'running'"
        ),
        {"job": JOB},
    )
    run: int = connection.execute(
        text(
            "INSERT INTO ingest_runs (is_demo, job, provider, status) "
            "VALUES (true, :job, :provider, 'running') RETURNING id"
        ),
        {"job": JOB, "provider": provider(seed)},
    ).scalar_one()
    return run


def _finish(connection: Connection, run: int, rows: int, through: date) -> None:
    connection.execute(
        text(
            "UPDATE ingest_runs SET status = 'succeeded', expected = :rows, received = :rows, "
            "data_through = :through, finished_at = clock_timestamp() WHERE id = :run"
        ),
        {"run": run, "rows": rows, "through": through},
    )


def _fail(connection: Connection, run: int, error: BaseException) -> None:
    connection.execute(
        text(
            "UPDATE ingest_runs SET status = 'failed', error = :error, "
            "finished_at = clock_timestamp() WHERE id = :run"
        ),
        {"run": run, "error": describe(error)},
    )


def describe(error: BaseException) -> str:
    """The cause, without any stored value and without the address of the database."""
    if isinstance(error, DBAPIError) and isinstance(error.orig, DatabaseError):
        error = error.orig
    if isinstance(error, DemoError | InvalidValueError):
        return str(error)
    if isinstance(error, DatabaseError):
        if error.sqlstate is None:
            return f"no connection to the database ({type(error).__name__})"
        # Classes 22 and 23 are about bad data, and their messages can repeat it.
        about_data = error.sqlstate[:2] in ("22", "23")
        message = None if about_data else error.diag.message_primary
        parts = [message, error.diag.table_name, error.diag.constraint_name]
        return ": ".join([type(error).__name__, *(part for part in parts if part)])
    return type(error).__name__

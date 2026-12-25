"""A small run with real data in a database of its own, before the full one.

Its name is that of DATABASE_URL with `_trial` after it. A database with that name that was not
made here is never deleted.
"""

import csv
import os
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from sqlalchemy import URL, Connection, create_engine, make_url, text
from sqlalchemy.exc import ArgumentError

from pipelines.jobs._days import finished_sessions, last_finished_day
from pipelines.jobs._runs import JobError, one_at_a_time
from pipelines.jobs.reference import ingest_reference
from pipelines.jobs.valuations import dividend_basis

ROOT = Path(__file__).resolve().parents[2]
SYMBOLS = ("AAPL", "BRK.B", "GOOG", "GOOGL", "NVDA")  # splits, a dot, and two symbols of a company
MARK = "made by qts trial"
TABLES = ("prices_daily", "corporate_events", "data_gaps", "valuations_latest")

type Say = Callable[[str], None]


def run(
    url: str,
    members: Path,
    first: Sequence[Callable[[Connection], int]],
    each: Sequence[Callable[[Connection], int]],
    now: Callable[[], datetime],
    say: Say,
) -> bool:
    """Two rounds. True if every check is good."""
    drop(url)
    place = _place(url)
    with _server(url) as server:
        server.execute(text(f'CREATE DATABASE "{place.database}" TEMPLATE template0'))
        server.execute(text(f"COMMENT ON DATABASE \"{place.database}\" IS '{MARK}'"))
    _migrate(place)
    engine = create_engine(place)
    try:
        with one_at_a_time(engine) as connection:
            with tempfile.TemporaryDirectory() as folder:
                ingest_reference(connection, _few(members, Path(folder) / "members.csv"))
            codes = [step(connection) for step in first]
            counts = []
            for number in (1, 2):
                say(f"--- round {number}")
                codes += [step(connection) for step in each]
                counts.append(_count(connection))
            good = _check(connection, codes, counts, now(), say)
            size = connection.execute(
                text("SELECT pg_database_size(current_database())")
            ).scalar_one()
    finally:
        engine.dispose()
    say(f"size of the trial database: {size / 1e6:,.0f} MB. Delete it with: qts trial drop")
    say(f"trial: {'PASSED' if good else 'FAILED'}")
    return good


def _check(
    connection: Connection, codes: list[int], counts: list[list[int]], now: datetime, say: Say
) -> bool:
    newest = {
        row.market: row.last
        for row in connection.execute(
            text(
                "SELECT i.market, max(p.date) AS last FROM prices_daily p "
                "JOIN instruments i ON i.id = p.instrument_id GROUP BY 1"
            )
        )
    }
    limits = {"US": finished_sessions(now)[-1], "CRYPTO": last_finished_day(now)}
    basis = dividend_basis(connection)
    checks = {
        "every step is complete": not any(codes),
        "the second round has the same number of rows": counts[0] == counts[1],
        "there are prices, and none of a day that is not over": all(
            market in newest and newest[market] <= day for market, day in limits.items()
        ),
        "it is clear how dividends before a split are written": basis.answer is not None,
    }
    say("--- checks")
    for name, count in zip(TABLES, zip(*counts, strict=True), strict=True):
        say(f"  {name}: {count[0]:,} rows, then {count[1]:,}")
    for name, good in checks.items():
        say(f"  {'ok' if good else 'NOT OK'}: {name}")
    return all(checks.values())


def state(url: str) -> bool | None:
    """None if there is no such database, and False if it was not made here."""
    with _server(url) as server:
        return _state(server, _place(url))


def _state(server: Connection, place: URL) -> bool | None:
    found = server.execute(
        text(
            "SELECT shobj_description(oid, 'pg_database') AS mark FROM pg_database "
            "WHERE datname = :name"
        ),
        {"name": place.database},
    ).one_or_none()
    return None if found is None else found.mark == MARK


def drop(url: str) -> bool:
    """False if there is none."""
    place = _place(url)
    name = place.database
    with _server(url) as server:
        found = _state(server, place)
        if found is None:
            return False
        if not found:
            raise JobError("a database with the name of the trial exists and is not from a trial")
        server.execute(text(f'DROP DATABASE "{name}" WITH (FORCE)'))
        return True


def _place(url: str) -> URL:
    try:
        place = make_url(url)
    except ArgumentError:
        raise JobError("DATABASE_URL is not a valid address") from None
    if not place.database or '"' in place.database:
        raise JobError("DATABASE_URL has no usable name of a database")
    return place.set(database=f"{place.database}_trial")


@contextmanager
def _server(url: str) -> Iterator[Connection]:
    """The normal database is only used to reach the server. Nothing in it is read or changed."""
    engine = create_engine(url, isolation_level="AUTOCOMMIT")
    try:
        with engine.connect() as connection:
            yield connection
    finally:
        engine.dispose()


def _migrate(place: URL) -> None:
    done = subprocess.run(
        [sys.executable, "-m", "alembic", "-c", "db/alembic.ini", "upgrade", "head"],
        cwd=ROOT,
        env={**os.environ, "DATABASE_URL": place.render_as_string(hide_password=False)},
        capture_output=True,
    )
    if done.returncode != 0:
        raise JobError("the tables of the trial database could not be made")


def _few(members: Path, path: Path) -> Path:
    with members.open(encoding="utf-8", newline="") as file:
        rows = [row for row in csv.DictReader(file) if row["symbol"] in SYMBOLS]
    if {row["symbol"] for row in rows} != set(SYMBOLS):
        raise JobError(f"{members.name} does not have the symbols of the trial")
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return path


def _count(connection: Connection) -> list[int]:
    counts = [
        connection.execute(text(f"SELECT count(*) FROM {name}")).scalar_one()  # noqa: S608
        for name in TABLES
    ]
    connection.commit()
    return counts

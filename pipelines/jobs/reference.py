"""The members of the S&P 500 from data/reference (spec 03, section 5)."""

import csv
from datetime import date
from pathlib import Path

from app.db.write import insert, stage, upsert
from sqlalchemy import Connection, text

from pipelines.jobs._runs import JobError, Run, recorded

JOB, PROVIDER = "reference", "wikipedia"
BY_HAND = "manual"  # names that we wrote ourselves in assets.csv
UNIVERSE = {"code": "SP500", "name_en": "S&P 500", "name_th": "S&P 500"}


def ingest_reference(connection: Connection, path: Path) -> Run:
    """Make the universe equal to the file. An instrument that left the index stays.

    `sources` keeps what other jobs added to it.
    """
    with recorded(connection, JOB, PROVIDER) as run:
        members = _read(path)
        names = {row["symbol"]: row for row in members}  # the last period of a symbol wins
        insert(connection, "universes", [UNIVERSE])
        sources = _with_source(connection, PROVIDER)
        upsert(
            connection,
            "instruments",
            [
                *("market", "symbol", "name_en", "sector", "asset_class", "currency"),
                *("calendar", "sources"),
            ],
            [
                (
                    *("US", symbol, row["name"], row["sector"], "equity", "USD", "XNYS"),
                    sources.get(("US", symbol), [PROVIDER]),
                )
                for symbol, row in names.items()
            ],
            key=["market", "symbol"],
        )
        ids = {
            row.symbol: row.id
            for row in connection.execute(
                text("SELECT symbol, id FROM instruments WHERE market = 'US' AND NOT is_demo")
            )
        }
        columns = ["universe_code", "instrument_id", "valid_from", "valid_to"]
        rows = [
            (UNIVERSE["code"], ids[row["symbol"]], row["valid_from"], row["valid_to"] or None)
            for row in members
        ]
        upsert(connection, "universe_members", columns, rows, key=columns[:3])
        staged = stage(connection, "universe_members", columns, rows)
        connection.execute(
            text(
                "DELETE FROM universe_members t WHERE t.universe_code = :code AND NOT EXISTS "  # noqa: S608
                f"(SELECT 1 FROM {staged} n WHERE n.instrument_id = t.instrument_id "
                "AND n.valid_from = t.valid_from)"
            ),
            {"code": UNIVERSE["code"]},
        )
        run.expected = run.received = len(members)
        run.data_through = max(date.fromisoformat(row["checked_at"]) for row in members)
    return run


def members_on(path: Path, day: date) -> list[str]:
    """The symbols that are in the index on this day."""
    return [
        row["symbol"]
        for row in _read(path)
        if row["valid_from"] <= str(day) <= (row["valid_to"] or str(day))
    ]


def ingest_assets(connection: Connection, path: Path) -> Run:
    """The funds and the coin of assets.csv, which are in no index."""
    with recorded(connection, JOB, BY_HAND) as run:
        if not path.is_file():
            raise JobError(f"{path.name} is missing")
        with path.open(encoding="utf-8", newline="") as file:
            rows = list(csv.DictReader(file))
        if not rows:
            raise JobError(f"{path.name} has no rows")
        sources = _with_source(connection, BY_HAND)
        text_columns = ["market", "symbol", "name_en", "name_th", "asset_class"]
        text_columns += ["currency", "calendar"]
        values = []
        for row in rows:
            cells = [row.get(name) for name in text_columns]
            if not all(cells) or not (row.get("periods_per_year") or "").isdigit():
                raise JobError(
                    f"{path.name}: the row of {row.get('symbol') or '?'} is not complete"
                )
            key = row["market"], row["symbol"]
            values.append((*cells, int(row["periods_per_year"]), sources.get(key, [BY_HAND])))
        columns = [*text_columns, "periods_per_year", "sources"]
        upsert(connection, "instruments", columns, values, key=["market", "symbol"])
        run.expected = run.received = len(rows)
        run.data_through = max(date.fromisoformat(row["checked_at"]) for row in rows)
    return run


def _with_source(connection: Connection, source: str) -> dict[tuple[str, str], list[str]]:
    """The sources that every real instrument has now, together with this one."""
    found = connection.execute(
        text("SELECT market, symbol, sources FROM instruments WHERE NOT is_demo")
    )
    return {
        (row.market, row.symbol): row.sources + [source] * (source not in row.sources)
        for row in found
    }


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    keys = set()
    for row in rows:
        try:
            first = date.fromisoformat(row["valid_from"])
            date.fromisoformat(row["checked_at"])
            good = row["valid_to"] == "" or date.fromisoformat(row["valid_to"]) >= first
        except KeyError, TypeError, ValueError:
            good = False
        key = row.get("symbol"), row.get("valid_from")
        if not (good and row["symbol"] and row["name"] and row["sector"]) or key in keys:
            raise JobError(f"{path.name}: the row of {row.get('symbol') or '?'} is not complete")
        keys.add(key)
    if not rows:
        raise JobError(f"{path.name} has no rows")
    return rows

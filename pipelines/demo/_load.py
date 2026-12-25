"""The nine tables of `build_demo_data`, from memory into the database."""

from dataclasses import dataclass, fields, replace
from typing import Any

import pandas as pd
from app.db.write import merge, stage
from quanttouchstone.synthetic import DemoData
from sqlalchemy import Connection, text


class DemoError(RuntimeError):
    """The demo cannot be written. The message has no data in it."""


@dataclass(frozen=True)
class Table:
    name: str
    key: tuple[str, ...]
    demo: str
    """SQL that is true for a demo row `t`. No other row is changed, deleted or counted."""
    may_be_empty: frozenset[str] = frozenset()
    """Columns where the demo has no value on purpose. Anywhere else a NaN is an error."""


OF_DEMO_INSTRUMENT = (
    "EXISTS (SELECT 1 FROM instruments i WHERE i.id = t.instrument_id AND i.is_demo)"
)

INSTRUMENTS = Table("instruments", ("market", "symbol"), "t.is_demo", frozenset({"sector"}))

# In the order of writing: a table comes after the ones it refers to.
TABLES = (
    INSTRUMENTS,
    Table("universes", ("code",), "t.code = 'DEMO'"),
    Table(
        "universe_members",
        ("universe_code", "instrument_id", "valid_from"),
        f"t.universe_code = 'DEMO' AND {OF_DEMO_INSTRUMENT}",
        frozenset({"valid_to"}),
    ),
    Table("prices_daily", ("instrument_id", "date"), OF_DEMO_INSTRUMENT, frozenset({"volume"})),
    Table("fundamentals", ("instrument_id", "as_of", "source"), OF_DEMO_INSTRUMENT),
    Table("valuations_latest", ("instrument_id",), OF_DEMO_INSTRUMENT, frozenset({"pe_ttm"})),
    Table(
        "corporate_events",
        ("instrument_id", "type", "event_date"),
        OF_DEMO_INSTRUMENT,
        frozenset({"amount", "currency"}),
    ),
    Table("sentiment_daily", ("is_demo", "kind", "date"), "t.is_demo"),
    Table("news_items", ("url",), "t.is_demo"),
)


def load(connection: Connection, data: DemoData) -> int:
    """Make the demo in the database equal to `data` and return its number of rows.

    An instrument that is not in `data` stays with its id and becomes inactive, because the config
    of a trial refers to the id. Any other demo row that is not in `data` is deleted.
    """
    tables = {field.name for field in fields(data)} - {"high_volatility"}
    if tables != {table.name for table in TABLES}:
        raise DemoError("the loader does not know every table of build_demo_data")

    data = _with_report_columns(data)
    ids: dict[str, int] = {}
    for table in TABLES:
        frame = getattr(data, table.name)
        if "symbol" in frame and table is not INSTRUMENTS:
            frame = frame.assign(symbol=frame["symbol"].map(ids)).rename(
                columns={"symbol": "instrument_id"}
            )
        _replace(connection, table, frame)
        if table is INSTRUMENTS:
            found = connection.execute(text("SELECT symbol, id FROM instruments WHERE is_demo"))
            ids = {row.symbol: row.id for row in found}

    expected = sum(len(getattr(data, table.name)) for table in TABLES)
    if count_rows(connection) != expected:
        raise DemoError("the number of demo rows in the database is not the number written")
    return expected


def _with_report_columns(data: DemoData) -> DemoData:
    """What the reports of the SEC have more. A demo company has one class and nothing preferred.

    Calculated here and not in the core, so that the code version of every trial stays the same.
    """
    reports = data.fundamentals
    return replace(
        data,
        fundamentals=reports.assign(
            class_shares=reports["shares_outstanding"],
            common_equity=reports["equity"],
            common_income_ttm=reports["eps_ttm"] * reports["shares_outstanding"],
        ),
        valuations_latest=data.valuations_latest.assign(
            class_market_cap=data.valuations_latest["market_cap"]
        ),
    )


def count_rows(connection: Connection) -> int:
    """The demo rows of all nine tables, without instruments that are no longer in the demo."""
    parts = [
        f"(SELECT count(*) FROM {table.name} t WHERE {table.demo}"  # noqa: S608 - constants
        f"{' AND t.is_active' if table is INSTRUMENTS else ''})"
        for table in TABLES
    ]
    count: int = connection.execute(text(f"SELECT {' + '.join(parts)}")).scalar_one()
    return count


def _replace(connection: Connection, table: Table, frame: pd.DataFrame) -> None:
    columns = list(frame.columns)
    staged = stage(connection, table.name, columns, _rows(frame, table.may_be_empty))
    same_key = " AND ".join(f"n.{name} = t.{name}" for name in table.key)
    taken = connection.execute(
        text(
            f"SELECT EXISTS (SELECT 1 FROM {table.name} t JOIN {staged} n ON {same_key} "  # noqa: S608
            f"WHERE NOT ({table.demo}))"
        )
    ).scalar_one()
    if taken:
        raise DemoError(f"{table.name}: a row that is not demo data has the key of a demo row")

    merge(connection, table.name, staged, columns, key=table.key)
    gone = f"{table.demo} AND NOT EXISTS (SELECT 1 FROM {staged} n WHERE {same_key})"  # noqa: S608
    if table is INSTRUMENTS:
        change = f"UPDATE instruments t SET is_active = false WHERE t.is_active AND {gone}"  # noqa: S608
    else:
        change = f"DELETE FROM {table.name} t WHERE {gone}"  # noqa: S608
    connection.execute(text(change))


def _rows(frame: pd.DataFrame, may_be_empty: frozenset[str]) -> Any:
    """Plain Python values. Only the columns in `may_be_empty` turn a missing value into NULL."""
    columns = []
    for name in frame.columns:
        values = frame[name].astype(object)
        if name in may_be_empty:
            values = values.where(frame[name].notna(), None)
        columns.append(values.tolist())
    return zip(*columns, strict=True)

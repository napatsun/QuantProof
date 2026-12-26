"""The demo from memory into the database: `build_demo_data` and what is calculated from it."""

from collections.abc import Mapping
from dataclasses import dataclass, fields
from datetime import timedelta
from typing import Any

import pandas as pd
from app.db.indicators import VALUES, values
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
    Table("indicators_latest", ("instrument_id",), OF_DEMO_INSTRUMENT, frozenset({"vol_ratio20"})),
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
    made = {field.name for field in fields(data)} - {"high_volatility"}
    if made | {"indicators_latest"} != {table.name for table in TABLES}:
        raise DemoError("the loader does not know every table of build_demo_data")
    frames = _frames(data)

    ids: dict[str, int] = {}
    for table in TABLES:
        frame = frames[table.name]
        if "symbol" in frame and table is not INSTRUMENTS:
            frame = frame.assign(symbol=frame["symbol"].map(ids)).rename(
                columns={"symbol": "instrument_id"}
            )
        _replace(connection, table, frame)
        if table is INSTRUMENTS:
            found = connection.execute(text("SELECT symbol, id FROM instruments WHERE is_demo"))
            ids = {row.symbol: row.id for row in found}

    expected = sum(map(len, frames.values()))
    if count_rows(connection) != expected:
        raise DemoError("the number of demo rows in the database is not the number written")
    return expected


def _frames(data: DemoData) -> dict[str, pd.DataFrame]:
    """Every table, with the columns that the core does not make.

    They are calculated here, so that the code version of every trial stays the same.
    """
    frames = {field.name: getattr(data, field.name) for field in fields(data)}
    del frames["high_volatility"]
    reports, ratios = data.fundamentals, data.valuations_latest
    # What the reports of the SEC have more. A demo company has one class and nothing preferred.
    frames["fundamentals"] = reports.assign(
        class_shares=reports["shares_outstanding"],
        common_equity=reports["equity"],
        common_income_ttm=reports["eps_ttm"] * reports["shares_outstanding"],
    )
    # The only reason for an empty ratio in the demo, with the code that a real company gets.
    loss: Mapping[str, Any] = {"pe_ttm": {"empty": "EPS_NOT_POSITIVE"}}
    frames["valuations_latest"] = ratios.assign(
        class_market_cap=ratios["market_cap"],
        notes=[loss if empty else {} for empty in ratios["pe_ttm"].isna()],
    )
    frames["indicators_latest"] = _indicators(data)
    return frames


def _indicators(data: DemoData) -> pd.DataFrame:
    """The same formulas as for the real data. No weekday is missing, and the coin has every day."""
    weekdays = data.instruments.set_index("symbol")["calendar"] != "24/7"
    rows = []
    for symbol, prices in data.prices_daily.sort_values("date").groupby("symbol"):
        days = [day.date() for day in prices["date"]]
        volumes = [None if pd.isna(volume) else int(volume) for volume in prices["volume"]]
        before = days[-1] - timedelta(days=1)
        while weekdays[symbol] and before.weekday() > 4:
            before -= timedelta(days=1)
        found = values(days, prices["close"].tolist(), volumes, before)
        rows.append((symbol, days[-1], *found, [prices["source"].iloc[-1]]))
    return pd.DataFrame(rows, columns=["symbol", "as_of", *VALUES, "sources"])


def count_rows(connection: Connection) -> int:
    """The demo rows of all tables, without instruments that are no longer in the demo."""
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

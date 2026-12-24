"""The one place that writes rows (spec 04, section 5)."""

import math
from decimal import Decimal
from typing import Any

import numpy as np
import pytest
from app.db.write import InvalidValueError, insert, stage, upsert
from sqlalchemy import Engine

COLUMNS = ["series", "date", "value", "source"]
KEY = ["series", "date"]
BAD = [math.nan, math.inf, -math.inf, np.float32("nan"), Decimal("NaN"), Decimal("Infinity"), "NaN"]


def test_every_numeric_column_refuses_nan_and_infinity(database: Engine) -> None:
    """The columns come from the database, so a table that is added later is tested too."""
    with database.begin() as connection:
        columns = connection.exec_driver_sql(
            """
            SELECT table_name, column_name FROM information_schema.columns
            WHERE table_schema = 'public' AND data_type IN
                ('smallint', 'integer', 'bigint', 'real', 'double precision', 'numeric')
            """
        ).all()
        assert ("prices_daily", "adj_close") in columns
        assert ("holdings", "avg_cost") in columns
        for table, column in columns:
            for value in BAD:
                # A refused COPY ends the transaction, so nothing of it can be kept by accident.
                with pytest.raises(InvalidValueError) as error, connection.begin_nested():
                    stage(connection, table, [column], [[value]])
                assert str(error.value) == f"{table}.{column}: must be a finite number"
                with pytest.raises(InvalidValueError):
                    insert(connection, table, [{column: value}])


@pytest.mark.parametrize("value", [{"a": [1, math.nan]}, {"a": {"b": math.inf}}, {"a": object()}])
def test_json_refuses_them_too(database: Engine, value: Any) -> None:
    with database.begin() as connection:
        with pytest.raises(InvalidValueError) as error:
            insert(connection, "backtest_runs", [{"metrics": value}])
        assert str(error.value) == "backtest_runs.metrics: must be JSON without NaN or infinity"


def test_error_does_not_repeat_the_value(database: Engine) -> None:
    with database.begin() as connection, pytest.raises(InvalidValueError) as error:
        upsert(connection, "rates_daily", COLUMNS, [["X", "2026-01-05", "0.0123", "s"]], key=KEY)
    assert "0.0123" not in str(error.value)


def test_unknown_table_or_column(database: Engine) -> None:
    with database.begin() as connection:
        with pytest.raises(InvalidValueError, match=r"^rates_daily.price: there is no such"):
            stage(connection, "rates_daily", ["price"], [])
        with pytest.raises(
            InvalidValueError, match=r"^nothing.x: there is no such table or column"
        ):
            insert(connection, "nothing", [{"x": 1}])


def test_upsert(database: Engine) -> None:
    first = [["UST13W", "2026-01-05", 0.04, "a"], ["UST13W", "2026-01-06", np.float64(0.0), "a"]]
    second = [first[0], ["UST13W", "2026-01-06", -0.01, "a"], ["UST13W", "2026-01-07", 0.03, "a"]]
    with database.connect() as connection:  # also starts a transaction by itself
        assert upsert(connection, "rates_daily", COLUMNS, first, key=KEY) == 2
        assert upsert(connection, "rates_daily", COLUMNS, first, key=KEY) == 0
        assert upsert(connection, "rates_daily", COLUMNS, second, key=KEY) == 2
        connection.commit()
        values = connection.exec_driver_sql("SELECT value FROM rates_daily ORDER BY date")
        assert values.scalars().all() == [0.04, -0.01, 0.03]


def test_upsert_with_nothing_but_a_key(database: Engine) -> None:
    columns = ["market", "symbol", "name_en", "asset_class", "currency", "calendar"]
    with database.begin() as connection:
        row = ["US", "X", "Made up", "equity", "USD", "XNYS"]
        upsert(connection, "instruments", columns, [row], key=["market", "symbol"])
        upsert(
            connection, "universes", ["code", "name_en", "name_th"], [["U", "u", "u"]], key=["code"]
        )
        member = ["universe_code", "instrument_id", "valid_from"]
        rows = [["U", 1, "2026-01-05"]]
        assert upsert(connection, "universe_members", member, rows, key=member) == 1
        assert upsert(connection, "universe_members", member, rows, key=member) == 0


def test_insert(database: Engine) -> None:
    row = {"series": "UST13W", "date": "2026-01-05", "value": 0.04, "source": "a"}
    with database.begin() as connection:
        assert insert(connection, "rates_daily", []) == 0
        assert insert(connection, "rates_daily", [row, row]) == 1
        assert insert(connection, "rates_daily", [row | {"value": 0.05}]) == 0
        value = connection.exec_driver_sql("SELECT value FROM rates_daily").scalar_one()
        assert value == 0.04
        with pytest.raises(ValueError, match="same columns"):
            insert(connection, "rates_daily", [row, {"series": "x"}])

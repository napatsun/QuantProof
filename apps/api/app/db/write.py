"""Every row that the project writes goes through here (spec 04, section 5).

A number that is NaN or infinite is refused in every table, because Postgres would accept it even
where a CHECK asks for a price above 0. The error names the table and the column, never the value.
"""

import json
import math
from collections.abc import Iterable, Mapping, Sequence
from decimal import Decimal
from numbers import Real
from typing import Any, LiteralString

from psycopg import Cursor
from psycopg.sql import SQL, Composable, Composed, Identifier, Placeholder
from sqlalchemy import Connection

__all__ = ["InvalidValueError", "insert", "merge", "stage", "update", "upsert"]


class InvalidValueError(ValueError):
    """A value that must not be stored. The message never contains the value."""

    def __init__(self, table: str, column: str, problem: str) -> None:
        super().__init__(f"{table}.{column}: {problem}")


def insert(connection: Connection, table: str, rows: Iterable[Mapping[str, Any]]) -> int:
    """Add rows and return how many are new. A row that breaks a unique constraint is left out."""
    rows = list(rows)
    if not rows:
        return 0
    columns = list(rows[0])
    if any(row.keys() != rows[0].keys() for row in rows):
        raise ValueError(f"{table}: all rows must have the same columns")
    cursor = _cursor(connection)
    kinds = _kinds(cursor, table, columns)
    values = [_checked(table, columns, kinds, [row[name] for name in columns]) for row in rows]
    cursor.executemany(
        SQL("INSERT INTO {} ({}) VALUES ({}) ON CONFLICT DO NOTHING").format(
            Identifier(table), _names(columns), SQL(", ").join(SQL("%s") for _ in columns)
        ),
        values,
    )
    return cursor.rowcount


def update(
    connection: Connection,
    table: str,
    values: Mapping[str, Any],
    where: LiteralString,
    **arguments: Any,
) -> int:
    """Change the rows of `where`, which has %(name)s for each argument. Returns how many."""
    cursor = _cursor(connection)
    columns = list(values)
    checked = _checked(table, columns, _kinds(cursor, table, columns), list(values.values()))
    new = {f"new_{name}": value for name, value in zip(columns, checked, strict=True)}
    cursor.execute(
        SQL("UPDATE {} SET {} WHERE {}").format(
            Identifier(table),
            SQL(", ").join(
                SQL("{} = {}").format(Identifier(name), Placeholder(f"new_{name}"))
                for name in columns
            ),
            SQL(where),
        ),
        {**arguments, **new},
    )
    return cursor.rowcount


def upsert(
    connection: Connection,
    table: str,
    columns: Sequence[str],
    rows: Iterable[Sequence[Any]],
    *,
    key: Sequence[str],
) -> int:
    """Add rows, or update the ones whose `key` exists. Returns how many were added or changed."""
    return merge(connection, table, stage(connection, table, columns, rows), columns, key=key)


def stage(
    connection: Connection, table: str, columns: Sequence[str], rows: Iterable[Sequence[Any]]
) -> str:
    """Copy rows into a temporary table and return its name. It is gone after the transaction."""
    cursor = _cursor(connection)
    kinds = _kinds(cursor, table, columns)
    name = f"new_{table}"
    cursor.execute(SQL("DROP TABLE IF EXISTS pg_temp.{}").format(Identifier(name)))
    cursor.execute(
        SQL("CREATE TEMP TABLE {} ON COMMIT DROP AS SELECT {} FROM {} WITH NO DATA").format(
            Identifier(name), _names(columns), Identifier(table)
        )
    )
    command = SQL("COPY {} ({}) FROM STDIN").format(Identifier(name), _names(columns))
    with cursor.copy(command) as copy:
        for row in rows:
            copy.write_row(_checked(table, columns, kinds, row))
    cursor.execute(SQL("ANALYZE {}").format(Identifier(name)))
    return name


def merge(
    connection: Connection, table: str, staged: str, columns: Sequence[str], *, key: Sequence[str]
) -> int:
    """Upsert the rows of a table made by `stage`. A row that is already the same is not touched."""
    cursor = _cursor(connection)
    others = [name for name in columns if name not in key]
    action: Composable = SQL("DO NOTHING")
    if others:
        new = SQL(", ").join(SQL("excluded.{}").format(Identifier(name)) for name in others)
        old = SQL(", ").join(Identifier(table, name) for name in others)
        action = SQL("DO UPDATE SET ({0}) = ROW({1}) WHERE ({2}) IS DISTINCT FROM ({1})").format(
            _names(others), new, old
        )
    cursor.execute(
        SQL("INSERT INTO {0} ({1}) SELECT {1} FROM {2} ON CONFLICT ({3}) {4}").format(
            Identifier(table), _names(columns), Identifier(staged), _names(key), action
        )
    )
    return cursor.rowcount


def _cursor(connection: Connection) -> Cursor[Any]:
    """In the transaction of `connection`."""
    if not connection.in_transaction():
        connection.begin()
    cursor: Cursor[Any] = connection.connection.cursor()  # type: ignore[assignment]
    return cursor


def _names(columns: Sequence[str]) -> Composed:
    return SQL(", ").join(Identifier(name) for name in columns)


def _kinds(cursor: Cursor[Any], table: str, columns: Sequence[str]) -> list[str]:
    """`number`, `json` or `other` for each column, from the database itself."""
    cursor.execute(
        """
        SELECT a.attname, CASE WHEN t.typcategory = 'N' THEN 'number'
                               WHEN t.typname IN ('json', 'jsonb') THEN 'json' ELSE 'other' END
        FROM pg_attribute a JOIN pg_type t ON t.oid = a.atttypid
        WHERE a.attrelid = to_regclass(%s) AND a.attnum > 0 AND NOT a.attisdropped
        """,
        (table,),
    )
    known = dict(cursor.fetchall())
    for name in columns:
        if name not in known:
            raise InvalidValueError(table, name, "there is no such table or column")
    return [known[name] for name in columns]


def _checked(
    table: str, columns: Sequence[str], kinds: Sequence[str], row: Sequence[Any]
) -> list[Any]:
    """The row as it is sent to the database."""
    values = []
    for name, kind, value in zip(columns, kinds, row, strict=True):
        if value is None or kind == "other":
            values.append(value)
        elif kind == "number":
            number = isinstance(value, Real | Decimal) and not isinstance(value, bool)
            if not (number and math.isfinite(value)):
                raise InvalidValueError(table, name, "must be a finite number")
            values.append(value)
        else:
            try:
                values.append(json.dumps(value, allow_nan=False))
            except TypeError, ValueError:  # the original message can contain the value
                problem = "must be JSON without NaN or infinity"
                raise InvalidValueError(table, name, problem) from None
    return values

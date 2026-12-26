"""The one place that keeps the demo and the real data apart (spec 04, section 5).

`Reader` puts a filtered version of each table in front of a query, under the name of the table.
A query is written as usual and cannot see a row of the other side. A table without a filter here
cannot be read at all.
"""

import math
import re
from typing import Any

from sqlalchemy import Connection, text

type Row = dict[str, Any]

OF_INSTRUMENT = "instrument_id IN (SELECT id FROM instruments)"

# In this order: a filter uses the tables above it, which are filtered already.
FILTERS = {
    "instruments": "is_demo = :is_demo",
    "universes": "(code = 'DEMO') = :is_demo",
    "universe_members": f"universe_code IN (SELECT code FROM universes) AND {OF_INSTRUMENT}",  # noqa: S608
    "prices_daily": OF_INSTRUMENT,
    "fundamentals": OF_INSTRUMENT,
    "valuations_latest": OF_INSTRUMENT,
    "indicators_latest": OF_INSTRUMENT,
    "data_gaps": OF_INSTRUMENT,
    "ingest_runs": "is_demo = :is_demo",
}
# NOT MATERIALIZED: the indexes of the table are still used.
SCOPED = ", ".join(
    f"{name} AS NOT MATERIALIZED (SELECT * FROM {name} WHERE {rule})"  # noqa: S608 - constants
    for name, rule in FILTERS.items()
)
READ_FROM = re.compile(r"\b(?:FROM|JOIN)\s+([\w.\"]+)", re.IGNORECASE)


class Reader:
    """Reads for one caller. All queries see the same state, also while new data is written."""

    def __init__(self, connection: Connection, *, is_demo: bool) -> None:
        self.is_demo = is_demo
        self._connection = connection.execution_options(
            isolation_level="REPEATABLE READ", postgresql_readonly=True
        )

    def all(self, query: str, **values: Any) -> list[Row]:
        """`query` is one SELECT. A number that is not finite is None."""
        for name in READ_FROM.findall(query):
            if name not in FILTERS:
                raise ValueError(f"{name} has no filter for the demo")
        found = self._connection.execute(
            text(f"WITH {SCOPED} {query}"), {**values, "is_demo": self.is_demo}
        )
        return [{name: _finite(value) for name, value in row.items()} for row in found.mappings()]

    def first(self, query: str, **values: Any) -> Row | None:
        return next(iter(self.all(query, **values)), None)

    def database_bytes(self) -> int | None:
        """Only for the owner."""
        if self.is_demo:
            return None
        size = text("SELECT pg_database_size(current_database())")
        return int(self._connection.execute(size).scalar_one())


def _finite(value: Any) -> Any:
    return None if isinstance(value, float) and not math.isfinite(value) else value

"""The one place that keeps the demo and the real data apart (spec 04, section 5).

`Reader` puts a filtered version of each table in front of a query, under the name of the table.
A query is written as usual and cannot see a row of the other side. A table without a filter here
cannot be read at all.
"""

import math
import re
from functools import lru_cache
from typing import Any
from uuid import UUID

from sqlalchemy import Connection, text

from app.db.trials import DatabaseLedger

type Row = dict[str, Any]

OF_INSTRUMENT = "instrument_id IN (SELECT id FROM instruments)"
ONLY_OWNER = "NOT :is_demo"
# A visitor sees the jobs of their own session, and the shared examples that have no session. A job
# that is over its time is gone at once, also before `qts daily` deletes it.
OF_CALLER = """
    scope = CASE WHEN :is_demo THEN 'demo' ELSE 'owner' END
    AND (NOT :is_demo OR session_id = CAST(:session AS text)
         OR (session_id IS NULL AND expires_at IS NULL))
    AND (expires_at IS NULL OR expires_at > clock_timestamp())
"""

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
    "rates_daily": ONLY_OWNER,
    "strategy_families": ONLY_OWNER,
    "backtest_runs": ONLY_OWNER,
    "trials": ONLY_OWNER,
    "audit_reports": ONLY_OWNER,
    "jobs": OF_CALLER,
}
# NOT MATERIALIZED: the indexes of the table are still used.
SCOPED = ", ".join(
    f"{name} AS NOT MATERIALIZED (SELECT * FROM {name} WHERE {rule})"  # noqa: S608 - constants
    for name, rule in FILTERS.items()
)
TEXT = re.compile(r"'(?:[^']|'')*'")
# Comments, quoted names, dollar quotes and a second command: a query here needs none.
REFUSED = re.compile(r"--|/\*|[\"'$;]")
# Python takes some other characters, such as U+00A0, for a space or a sign. Postgres takes them for
# a part of a name. Then the words here would not be the words that Postgres reads.
OTHER_CHARACTER = re.compile(r"[^\n\x20-\x7e]")
WORD = re.compile(r"\w+|[^\w\s]")
AFTER_TABLES = {
    *("where", "group", "having", "window", "order", "limit", "offset", "fetch", "for"),
    *("union", "intersect", "except", "select"),
}
# What may stand before a bracket. A function can read a table that is named in a text, for example
# query_to_xml('SELECT ...'), so only the functions that are known not to are allowed.
FUNCTIONS = {"count", "max", "min", "sum", "upper"}
BEFORE_BRACKET = FUNCTIONS | {
    *("from", "join", "on", "where", "select", "union", "except", "intersect", "by"),
    *("and", "or", "not", "in", "exists", "any", "all", "over", "filter", "as"),
}


@lru_cache(maxsize=128)
def check_tables(query: str) -> None:
    """Every place of a table must have the plain name of a filtered table, or a SELECT in brackets.

    What this does not understand is refused, for example a schema, LATERAL, a function that is not
    in FUNCTIONS or EXTRACT(x FROM y).
    """
    if "\\" in query:  # it can move the end of a text, so look before the texts are taken out
        raise ValueError("a backslash is not allowed in a query")
    plain = TEXT.sub(" 0 ", query)
    if found := REFUSED.search(plain):
        raise ValueError(f"{found[0]} is not allowed in a query")
    if OTHER_CHARACTER.search(plain):
        raise ValueError("outside of a text, only ASCII without control characters is allowed")
    words = [*WORD.findall(plain.lower()), "", ""]
    if words[0] != "select" or "table" in words:
        raise ValueError("a query must be a SELECT")
    in_tables = [False]  # for each open bracket: are we between FROM and WHERE?
    for before, word, following, after in zip(
        ["", *words], words, words[1:], words[2:], strict=False
    ):
        if following == "(" and re.match(r"\w", word) and word not in BEFORE_BRACKET:
            raise ValueError(f"{word} is not allowed before a bracket in a query")
        if word == "(":
            in_tables.append(False)
        elif word == ")":
            if len(in_tables) == 1:
                raise ValueError("a bracket is closed that was not opened")
            in_tables.pop()
        elif word in ("from", "join") or (word == "," and in_tables[-1]):
            in_tables[-1] = True
            is_query = (following, after) == ("(", "select")
            if not is_query and (following not in FILTERS or after in (".", "(")):
                raise ValueError(f"{following} has no filter for the demo")
        elif word in AFTER_TABLES and before != ".":  # i.order is a column
            in_tables[-1] = False


class Reader:
    """Reads for one caller. All queries see the same state, also while new data is written."""

    def __init__(
        self, connection: Connection, *, is_demo: bool, session: str | None = None
    ) -> None:
        """`session` is the one of the visitor. Without it, no job of a session is seen."""
        self.is_demo = is_demo
        self._session = session
        self._connection = connection.execution_options(
            isolation_level="REPEATABLE READ", postgresql_readonly=True
        )

    def all(self, query: str, **values: Any) -> list[Row]:
        """`query` is one SELECT. A number that is not finite is None."""
        check_tables(query)
        found = self._connection.execute(
            text(f"WITH {SCOPED} {query}"),
            {**values, "is_demo": self.is_demo, "session": self._session},
        )
        return [{name: _finite(value) for name, value in row.items()} for row in found.mappings()]

    def first(self, query: str, **values: Any) -> Row | None:
        return next(iter(self.all(query, **values)), None)

    def ledger(self, family_id: UUID) -> DatabaseLedger:
        """The trials of a family of the owner, to read only."""
        if self.is_demo:
            raise ValueError("a family of the demo is not in these tables")
        return DatabaseLedger(self._connection, family_id)

    def database_bytes(self) -> int | None:
        """Only for the owner."""
        if self.is_demo:
            return None
        size = text("SELECT pg_database_size(current_database())")
        return int(self._connection.execute(size).scalar_one())


def _finite(value: Any) -> Any:
    return None if isinstance(value, float) and not math.isfinite(value) else value

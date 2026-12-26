"""Prices from the database in the form that the backtest reads."""

from typing import Any

import pandas as pd
from quanttouchstone.backtest.configs import RATE_SERIES
from quanttouchstone.backtest.validation import Market
from sqlalchemy import Connection, text

from app.db.read import Reader

__all__ = ["read_market"]

PRICES = ["open", "high", "low", "close", "adj_close"]


def read_market(source: Reader | Connection, instrument_id: int) -> Market:
    """All days of one instrument, and the yearly rates of UST13W if there are any.

    With a `Reader`, only what its caller may see. With a connection, the caller has to check that.
    """

    def ask(query: str, **values: Any) -> list[dict[str, Any]]:
        if isinstance(source, Reader):
            return source.all(query, **values)
        return [dict(row) for row in source.execute(text(query), values).mappings()]

    found = ask(
        "SELECT symbol, currency, periods_per_year FROM instruments WHERE id = :id",
        id=instrument_id,
    )
    if not found:
        raise LookupError(f"there is no instrument {instrument_id}")
    prices = ask(
        "SELECT date, open, high, low, close, adj_close FROM prices_daily "
        "WHERE instrument_id = :id ORDER BY date",
        id=instrument_id,
    )
    rates = ask(
        "SELECT date, value FROM rates_daily WHERE series = :series ORDER BY date",
        series=RATE_SERIES,
    )
    return Market(
        instrument_id=instrument_id,
        **found[0],
        prices=_by_day(prices, PRICES),
        rates=_by_day(rates, ["value"])["value"] if rates else None,
    )


def _by_day(rows: list[dict[str, Any]], columns: list[str]) -> pd.DataFrame:
    table = pd.DataFrame(rows, columns=["date", *columns])
    table["date"] = pd.to_datetime(table["date"])
    return table.set_index("date").astype("float64")
